"""Independent proof that predicciones_test.npz is real ModelFinal output.

1. Integrity: keys/shapes/dtypes, X+times identical to data/test.npz, Y finite.
2. Recomputation: rebuild ModeloFinal from PUCPandas_modelo.ipynb + modelo_final.pt,
   predict a buffered slice of test.npz (one full UTC day + 3h context on each side),
   and compare against the saved Y for that day. Must match to ~float rounding.
3. Sanity: per-variable ranges/means vs train.npz Y, and correlation with the
   bilinearly-upscaled GFS input (should be high, esp. T/RH).
"""
import hashlib, json, sys, time, zipfile
from pathlib import Path
import numpy as np
import torch

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()[:16]

print('== 1. INTEGRIDAD ==')
salida = np.load(AQUI / 'predicciones_test.npz')
test = np.load(RAIZ / 'data' / 'test.npz')
print('archivo:', AQUI / 'predicciones_test.npz', f"({(AQUI/'predicciones_test.npz').stat().st_size/1e6:.1f} MB, sha256[:16]={sha(AQUI/'predicciones_test.npz')})")
print('keys:', list(salida.files))
for k in salida.files:
    a = salida[k]; print(f'  {k}: {a.shape} {a.dtype}')
assert list(salida.files) == ['X', 'Y', 'times']
assert salida['X'].shape == (792, 17, 13, 4) and salida['Y'].shape == (792, 70, 35, 4) and salida['times'].shape == (792,)
assert np.array_equal(salida['X'], test['X']), 'X difiere de test.npz'
assert np.array_equal(salida['times'], test['times']), 'times difiere de test.npz'
assert np.isfinite(salida['Y']).all()
print('X y times identicos a test.npz: OK · Y finito: OK')

train = np.load(RAIZ / 'data' / 'train.npz')
print('\n== 3a. DISTRIBUCION vs train Y (media / desv) ==')
for k, v in enumerate(['RH', 'T', 'U', 'V']):
    print(f'  {v}: pred media {salida["Y"][...,k].mean():8.2f} desv {salida["Y"][...,k].std():6.2f} | train media {train["Y"][...,k].mean():8.2f} desv {train["Y"][...,k].std():6.2f} | pred min {salida["Y"][...,k].min():7.1f} max {salida["Y"][...,k].max():7.1f}')

print('\n== 2. RECALCULO INDEPENDIENTE (un dia completo + contexto) ==')
nb = json.loads((AQUI / 'PUCPandas_modelo.ipynb').read_text(encoding='utf-8'))
g = {'__name__': 'verif', '__file__': str(AQUI / 'verify_predicciones.py')}
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        src = ''.join(cell['source'])
        if 'class ModeloFinal' in src:
            exec(compile(src, 'PUCPandas_modelo.ipynb', 'exec'), g); break

pesos = RAIZ / 'models' / 'modelo_final.pt'
try:
    torch.load(pesos, map_location='cpu', weights_only=True)
except Exception:
    reparado = AQUI / 'modelo_final_reparado.pt'
    with zipfile.ZipFile(pesos) as zin, zipfile.ZipFile(reparado, 'w', zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if not item.is_dir():
                zout.writestr('modelo_final/' + item.filename, zin.read(item.filename))
    pesos = reparado
    print('checkpoint reempacado (prefijo modelo_final/), pesos intactos')

t0 = time.time()
modelo = g['ModeloFinal'](pesos)
print(f'ModeloFinal cargado ({time.time()-t0:.1f}s, {modelo.dev})')

# Dia objetivo: indice 240..263 = 2024-07-12 (test empieza 2024-07-02 00 UTC)
dia = slice(240, 264)
troz = slice(240 - 3, 264 + 3)          # 3h de contexto a cada lado (lags +-3, ventana +-2, ridge +-1)
X, times = test['X'][troz], test['times'][troz]
print(f'trozo: {times[0]} -> {times[-1]} ({len(X)} horas), dia objetivo {times[3]} -> {times[26]}')
t0 = time.time()
Y2 = modelo.predecir(X, times)
print(f'predecir trozo: {time.time()-t0:.1f}s')
guardado = salida['Y'][dia]
dif = np.abs(Y2[3:27] - guardado)
print(f'comparacion vs predicciones_test.npz[{dia}]: max|dif|={dif.max():.6f}  media|dif|={dif.mean():.8f}  exactas={np.array_equal(Y2[3:27], guardado)}')
for k, v in enumerate(['RH', 'T', 'U', 'V']):
    d = dif[..., k]
    print(f'  {v}: max|dif|={d.max():.6f} media|dif|={d.mean():.8f}')
assert np.allclose(Y2[3:27], guardado, atol=1e-3), 'NO coincide con el archivo guardado'
print('RECALCULO COINCIDE con el .npz guardado (tol 1e-3): OK')

print('\n== 3b. CORRELACION con el GFS de entrada (misma hora, subido a 3km) ==')
G = modelo.a_3km(test['X'][:48])
for k, v in enumerate(['RH', 'T', 'U', 'V']):
    c = np.corrcoef(salida['Y'][:48, ..., k].ravel(), G[..., k].ravel())[0, 1]
    print(f'  {v}: corr(prediccion, GFS 3km) = {c:.3f}')
print('\nTODO OK')
