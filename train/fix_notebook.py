import glob, os, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch, torch.nn as nn, torch.nn.functional as F

tr = np.load('data/train.npz')
te = np.load('data/test.npz')
st = np.load('data/static.npz')

Xtr, Ytr, ttr = tr['X'], tr['Y'], tr['times'].astype(str)
Xte, tte = te['X'], te['times'].astype(str)
dem = st['dem']
VARS = ['RH', 'T', 'U', 'V']; UNITS = ['%', 'K', '10m/s', '10m/s']

hour = lambda t: np.array([int(k[-2:]) for k in t])
val = ttr >= '2024061602'
trn = ~val

def climatology(Y, t):
    h = hour(t)
    return np.stack([Y[h == k].mean(0) for k in range(24)])   # (24, 70, 35, 4)

clim_trn = climatology(Ytr[trn], ttr[trn])
clim_rmse_val = np.sqrt(((clim_trn[hour(ttr[val])] - Ytr[val]) ** 2).mean(axis=(0, 1, 2)))

def local_score(pred, true):
    rmse = np.sqrt(((pred - true) ** 2).mean(axis=(0, 1, 2)))
    return 1 - (rmse / clim_rmse_val).mean(), dict(zip(VARS, rmse.round(3)))

print('Baseline 1 · climatología:', local_score(clim_trn[hour(ttr[val])], Ytr[val]))

def windows(X, t, interval = 3, offset = 1):
    ts = pd.to_datetime(t, format='%Y%m%d%H')
    pos = {k: i for i, k in enumerate(ts)}
    out = np.empty((len(X), interval) + X.shape[1:], np.float32)

    for i, k in enumerate(ts):
        prev = i

        for j, lag in enumerate(np.arange(interval -1, -1, -1)):
            idx = pos.get(k - pd.Timedelta(hours=lag - offset), None)
            out[i, j] = X[idx] if idx is not None else X[i]
        
    return out   # (n, interval, 17, 13, 4)

Wtr, Wte = windows(Xtr, ttr), windows(Xte, tte)

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
EPOCHS = 25
torch.manual_seed(0); np.random.seed(0)

# Normalización (con estadísticas de train)
mu_x = Xtr[trn].mean((0, 1, 2)); sd_x = Xtr[trn].std((0, 1, 2))
clim_all = climatology(Ytr[trn], ttr[trn])
anom_sd = (Ytr[trn] - clim_all[hour(ttr[trn])]).std((0, 1, 2))

# Coordenadas de la grilla WRF dentro de la grilla GFS, para grid_sample
glat, glon = st['gfs_lats'], st['gfs_lons']            # GFS: fila 0 = norte
wlat, wlon = st['wrf_lats'], st['wrf_lons']            # WRF: fila 0 = sur

LAT, LON = np.meshgrid(wlat, wlon, indexing='ij')

gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1

GRID = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32, device=dev)   # (1,70,35,2)
DEM = torch.tensor((dem - dem.mean()) / dem.std(), dtype=torch.float32, device=dev)[None, None]

class Net(nn.Module):
    def __init__(self, w=64):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(14, w, 3, padding=1), 
            nn.GELU(), 
            nn.Conv2d(w, w, 3, padding=1), 
            nn.GELU()
        )

        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))

        self.dec = nn.Sequential(
            nn.Conv2d(w + 9, w, 3, padding=1), 
            nn.ReLU(),

            nn.Conv2d(w, w, 3, padding=1), 
            nn.ReLU(),

            nn.Conv2d(w, 4, 1)
        )

    def forward(self, x, h):                     # x: (B,3,17,13,4), h: (B,) hora UTC
        B = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(B, 12, 17, 13)
        ang = 2 * np.pi * h / 24
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None].expand(B, 2, 17, 13)

        f = self.enc(torch.cat([x, hh], 1))
        f = F.grid_sample(f, GRID.expand(B, -1, -1, -1), align_corners=True)   # (B,w,70,35)
        f = torch.cat([f, DEM.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1)], 1)
        return self.dec(f).permute(0, 2, 3, 1)  # (B,70,35,4) anomalía normalizada

def to_t(a): 
    return torch.tensor(a, dtype=torch.float32, device=dev)

CLIM = to_t(clim_all); ASD = to_t(anom_sd)

def prep(W, t):
    return to_t((W - mu_x) / sd_x), torch.tensor(hour(t), dtype=torch.long, device=dev)

def predict(model, W, t, bs=128):
    model.eval(); out = []
    with torch.no_grad():

        for s in range(0, len(W), bs):
            x, h = prep(W[s:s+bs], t[s:s+bs])
            out.append((CLIM[h] + model(x, h.float()) * ASD).cpu().numpy())

    return np.concatenate(out)


losses, scores = [], []
if __name__ == '__main__':
    model = Net().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=EPOCHS * int(np.ceil(trn.sum() / 32)))
    itr = np.where(trn)[0]
    best, best_state = -9e9, None

    for ep in range(EPOCHS):
        model.train()
        np.random.shuffle(itr)
        t0 = time.time()

        for s in range(0, len(itr), 32):
            b = itr[s:s+32]
            x, h = prep(Wtr[b], ttr[b])
            y = (to_t(Ytr[b]) - CLIM[h]) / ASD

            loss = F.mse_loss(model(x, h.float()), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()

        sc, per_var = local_score(predict(model, Wtr[val], ttr[val]), Ytr[val])

        if sc > best:
            best, best_state = sc, {k: v.clone() for k, v in model.state_dict().items()}
        print(f'Epoch {ep+1:02d} | loss {loss.item():.3f} | score val {sc:.4f} | RH:{per_var['RH']:.3f}, T:{per_var['T']:.3f}, U:{per_var['U']:.3f}, V:{per_var['V']:.3f} | {time.time()-t0:.0f}s')

        losses.append(loss.item())
        scores.append(sc)

    model.load_state_dict(best_state)
    print('Mejor score en validación:', round(best, 4))

    # plt.figure(figsize=(15, 5))

    # plt.subplot(1, 2, 1)
    # plt.ylabel('Losses')
    # plt.xlabel('Epoch')
    # plt.plot(np.arange(len(losses)), losses)
    # plt.grid()

    # plt.subplot(1, 2, 2)
    # plt.ylabel('Scores')
    # plt.xlabel('Epoch')
    # plt.grid()
    # plt.axhline(np.max(scores), color='red', linestyle='--', label=f'max={np.max(scores):.3f}')
    # plt.legend()
    # plt.plot(np.arange(len(scores)), scores)

    # plt.show()