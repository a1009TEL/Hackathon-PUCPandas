"""Prueba los pesos del Transformer guardados en models/.

Este archivo **solo testea**: el entrenamiento vive en PUCPandas_modelo.ipynb.
Carga el .pt, reconstruye la red, la pasa por unas horas reales de train.npz y
reporta forma, rangos, RMSE, score y tiempo.

Uso:
    python test_model.py                                   # ../models/pesos_transformer.pt
    python test_model.py --weights ../models/otro.pt --n 16
    python test_model.py --device cpu
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------------------- #
# Constantes
# --------------------------------------------------------------------------- #

RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / 'data'
MODELOS = RAIZ / 'models'

VARIABLES = ['RH', 'T', 'U', 'V']
DIVISORES = np.array([25.360, 2.0652, 2.6776, 2.0876])   # los que usa Kaggle
FORMULA = ('score = 1 − ( RMSE_RH/25.360 + RMSE_T/2.0652 '
           '+ RMSE_U/2.6776 + RMSE_V/2.0876 ) / 4')

hora = lambda fechas: np.array([int(f[-2:]) for f in fechas])


# --------------------------------------------------------------------------- #
# Datos y entrada
# --------------------------------------------------------------------------- #

def cargar_datos() -> dict:
    """Lee train.npz y static.npz."""
    entreno = np.load(DATOS / 'train.npz')
    fijo = np.load(DATOS / 'static.npz')
    return dict(X=entreno['X'], Y=entreno['Y'], t=entreno['times'].astype(str), fijo=fijo)


def ventana(X: np.ndarray, t: np.ndarray) -> np.ndarray:
    """GFS de t−2, t−1, t, t+1 y t+2. Si falta una hora, se repite la actual."""
    fechas = pd.to_datetime(t, format='%Y%m%d%H')
    fila = {f: i for i, f in enumerate(fechas)}
    return np.stack([
        [X[fila.get(f + pd.Timedelta(hours=d), i)] for d in (-2, -1, 0, 1, 2)]
        for i, f in enumerate(fechas)
    ])


def fotos_del_dia(X: np.ndarray, t: np.ndarray) -> np.ndarray:
    """GFS de las 00, 03, …, 21 UTC de ese día (si falta una, la más cercana)."""
    h = hora(t)
    dia = np.array([f[:8] for f in t])
    salida = []
    for i in range(len(t)):
        del_dia = np.where(dia == dia[i])[0]
        salida.append([X[del_dia[np.abs(h[del_dia] - k).argmin()]] for k in range(0, 24, 3)])
    return np.array(salida)


def malla(fijo, equipo) -> tuple:
    """Coordenadas WRF dentro de la GFS (para grid_sample) y mapas del relieve."""
    lat_g, lon_g = fijo['gfs_lats'], fijo['gfs_lons']
    lat_w, lon_w = fijo['wrf_lats'], fijo['wrf_lons']

    LAT, LON = np.meshgrid(lat_w, lon_w, indexing='ij')
    gy = (LAT - lat_g[0]) / (lat_g[-1] - lat_g[0]) * 2 - 1
    gx = (LON - lon_g[0]) / (lon_g[-1] - lon_g[0]) * 2 - 1
    puntos = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32, device=equipo)

    altura = fijo['dem']
    normal = lambda a: (a - a.mean()) / a.std()
    suavizar = lambda a, k: pd.DataFrame(a).rolling(k, center=True, min_periods=1).mean().T.rolling(
        k, center=True, min_periods=1).mean().T.values

    sube_norte, sube_este = np.gradient(altura)
    orientacion = np.arctan2(sube_norte, sube_este)
    curvatura = np.gradient(sube_este, axis=1) + np.gradient(sube_norte, axis=0)

    relieve = np.stack([
        normal(altura), normal(sube_este), normal(sube_norte), normal(LAT), normal(LON),
        normal(altura - suavizar(altura, 5)),                                # ¿valle o cumbre?
        *[normal(altura - suavizar(altura, k)) for k in (7, 15, 31)],        # …y más lejos
        np.sin(orientacion), np.cos(orientacion), normal(curvatura),
    ])
    pendiente = np.stack([sube_este, sube_norte]) / 3000.0                   # m de subida por m recorrido
    return puntos, relieve, pendiente


# --------------------------------------------------------------------------- #
# Red (igual que en PUCPandas_modelo.ipynb)
# --------------------------------------------------------------------------- #

class Bloque(nn.Module):
    """Dos capas que aprenden una corrección y la suman a lo que ya había."""

    def __init__(s, c: int):
        super().__init__()
        s.a = nn.Conv2d(c, c, 3, padding=1)
        s.b = nn.Conv2d(c, c, 3, padding=1)
        s.n = nn.GroupNorm(8, c)

    def forward(s, x):
        return x + s.b(F.gelu(s.n(s.a(F.gelu(x)))))


class Lector(nn.Module):
    """Lee el GFS, lo lleva a 3 km y lo junta con el relieve."""

    def __init__(s, n_fotos: int, media: np.ndarray, desv: np.ndarray,
                 relieve: np.ndarray, pendiente: np.ndarray):
        super().__init__()
        guardar = lambda nombre, v: s.register_buffer(
            nombre, torch.tensor(v, dtype=torch.float32), persistent=False)
        guardar('relieve', relieve[None])
        guardar('pendiente', pendiente[None])
        guardar('media_uv', media[2:4].reshape(1, 2, 1, 1))
        guardar('desv_uv', desv[2:4].reshape(1, 2, 1, 1))

        s.mapa_propio = nn.Parameter(torch.zeros(1, 8, 70, 35))
        s.leer = nn.Sequential(
            nn.Conv2d(4 * n_fotos + 24, 128, 3, padding=1),
            Bloque(128), Bloque(128), Bloque(128), nn.GELU(),
        )
        s.canales = 128 + 8 + 12 + 4 + 1

    def forward(s, x, h, puntos):
        n = len(x)
        reloj = F.one_hot(h.long(), 24).float()[..., None, None].expand(-1, -1, 17, 13)
        leido = s.leer(torch.cat([x.permute(0, 1, 4, 2, 3).reshape(n, -1, 17, 13), reloj], 1))

        ahora = F.grid_sample(x[:, 2].permute(0, 3, 1, 2),
                              puntos.expand(n, -1, -1, -1), align_corners=True)
        viento = ahora[:, 2:4] * s.desv_uv + s.media_uv

        partes = [
            F.grid_sample(leido, puntos.expand(n, -1, -1, -1), align_corners=True),
            s.relieve.expand(n, -1, -1, -1),
            s.mapa_propio.expand(n, -1, -1, -1),
            ahora,
            (viento * s.pendiente).sum(1, keepdim=True) * 20,               # ¿sube por la ladera?
        ]
        return torch.cat(partes, 1)


class Atencion(nn.Module):
    """Atención dentro de cuadros de 7 × 7 puntos."""

    def __init__(s, c: int, corrimiento: int):
        super().__init__()
        s.corrimiento = corrimiento
        s.n1 = nn.LayerNorm(c)
        s.atencion = nn.MultiheadAttention(c, 4, batch_first=True)
        s.n2 = nn.LayerNorm(c)
        s.mezcla = nn.Sequential(nn.Linear(c, 2 * c), nn.GELU(), nn.Linear(2 * c, c))
        s.posicion = nn.Parameter(torch.zeros(4, 49, 49))                   # qué vecinos importan

    def forward(s, x):
        n, c, alto, ancho = x.shape
        k = s.corrimiento

        v = torch.roll(x.permute(0, 2, 3, 1), (-k, -k), (1, 2))             # corremos los cuadros
        v = v.reshape(n, alto // 7, 7, ancho // 7, 7, c).permute(0, 1, 3, 2, 4, 5).reshape(-1, 49, c)

        q = s.n1(v)
        v = v + s.atencion(q, q, q, attn_mask=s.posicion.repeat(len(v), 1, 1),
                           need_weights=False)[0]
        v = v + s.mezcla(s.n2(v))

        v = v.reshape(n, alto // 7, ancho // 7, 7, 7, c).permute(0, 1, 3, 2, 4, 5).reshape(n, alto, ancho, c)
        return torch.roll(v, (k, k), (1, 2)).permute(0, 3, 1, 2)


class GrupoAtencion(nn.Module):
    """Dos cuadros corridos + una convolución, con residuo."""

    def __init__(s, c: int):
        super().__init__()
        s.bloques = nn.Sequential(Atencion(c, 0), Atencion(c, 3))
        s.conv = nn.Conv2d(c, c, 3, padding=1)

    def forward(s, x):
        return x + s.conv(s.bloques(x))


class Transformer(nn.Module):
    """Lector + 4 grupos de atención + un convolucional de salida."""

    def __init__(s, lector: Lector, w: int = 64):
        super().__init__()
        s.lector = lector
        s.entrada = nn.Conv2d(lector.canales, w, 3, padding=1)
        s.cuerpo = nn.Sequential(*[GrupoAtencion(w) for _ in range(4)])
        s.despues = nn.Conv2d(w, w, 3, padding=1)
        s.salida = nn.Sequential(nn.Dropout2d(0.1), nn.Conv2d(w, 4, 1))

    def forward(s, x, h, puntos):
        a = s.entrada(s.lector(x, h, puntos))
        return s.salida(a + s.despues(s.cuerpo(a))).permute(0, 2, 3, 1)


# --------------------------------------------------------------------------- #
# Prueba
# --------------------------------------------------------------------------- #

def probar(path: Path, datos: dict, n: int, equipo: str, guardado: dict) -> tuple:
    """Corre las 3 redes y devuelve (predicción, verdad, segundos)."""
    X, Y, t, fijo = datos['X'], datos['Y'], datos['t'], datos['fijo']
    media, desv = guardado['media'].numpy(), guardado['desv'].numpy()
    tabla, escala = guardado['tabla'].numpy(), guardado['escala'].numpy()
    puntos, relieve, pendiente = malla(fijo, equipo)

    idx = np.arange(min(n, len(X)))
    entrada = np.concatenate([ventana(X[idx], t[idx]), fotos_del_dia(X[idx], t[idx])], 1)

    with torch.no_grad():
        gfs = np.concatenate([
            F.grid_sample(torch.tensor(X[idx][a:a + 256], device=equipo).permute(0, 3, 1, 2),
                          puntos.expand(len(X[idx][a:a + 256]), -1, -1, -1),
                          align_corners=True).permute(0, 2, 3, 1).cpu().numpy()
            for a in range(0, len(idx), 256)
        ])
    borrador = tabla[hora(t[idx])] + gfs

    t0 = time.time()
    respuestas = []
    for pesos in guardado['redes']:
        red = Transformer(Lector(13, media, desv, relieve, pendiente)).to(equipo)
        red.load_state_dict({k: v.float() for k, v in pesos.items()})
        red.eval()
        with torch.no_grad():
            corr = np.concatenate([
                red(torch.tensor((entrada[a:a + 64] - media) / desv, dtype=torch.float32, device=equipo),
                    torch.tensor(hora(t[idx][a:a + 64]), device=equipo).float(),
                    puntos).cpu().numpy()
                for a in range(0, len(idx), 64)
            ])
        respuestas.append(borrador + corr * escala)

    pred = np.mean(respuestas, 0)
    pred[..., 0] = pred[..., 0].clip(0, 100)                                # la humedad va de 0 a 100 %
    return pred, Y[idx], time.time() - t0


def reporte(path: Path, pred: np.ndarray, y_true: np.ndarray, segundos: float, n_redes: int) -> None:
    """Imprime el resultado de la prueba."""
    rmse = np.sqrt(((pred - y_true) ** 2).mean((0, 1, 2)))
    score = 1 - (rmse / DIVISORES).mean()
    rango = '  '.join(f'{v} {pred[..., k].min():.1f}–{pred[..., k].max():.1f}'
                      for k, v in enumerate(VARIABLES))
    rmse_txt = '  '.join(f'{v} {r:.3f}' for v, r in zip(VARIABLES, rmse))
    filas = [
        ('redes', f'{n_redes} (se promedian las {n_redes})'),
        ('salida', f'{pred.shape}  {"OK" if pred.shape == y_true.shape else "FORMA INCORRECTA"}'),
        ('NaN/Inf', 'ninguno' if np.isfinite(pred).all() else 'HAY VALORES INVALIDOS'),
        ('rango', rango),
        ('RMSE', rmse_txt),
        ('score', f'{score:.4f}   (0 = climatología, 1 = perfecto)'),
        # ('fórmula', FORMULA),
        ('tiempo', f'{segundos:.2f} s para {len(pred)} horas'),
    ]

    print(f'\n== {path}')
    for etiqueta, valor in filas:
        print(f'   {etiqueta:<9}{valor}')


def main() -> None:
    ap = argparse.ArgumentParser(description='Prueba los pesos del Transformer (solo test)')
    ap.add_argument('--weights', nargs='+', default=[str(MODELOS / 'pesos_transformer.pt')],
                    help='uno o más .pt a probar')
    ap.add_argument('--n', type=int, default=8, help='número de horas de train a evaluar')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    datos = cargar_datos()
    print(f'Datos:       train {datos["X"].shape}')
    print(f'Dispositivo: {args.device}')

    for path in args.weights:
        p = Path(path)
        if not p.exists():
            print(f'\n== {p}\n   NO EXISTE')
            continue
        try:
            guardado = torch.load(p, map_location='cpu')
            n_redes = len(guardado['redes'])
        except Exception as e:
            print(f'\n== {p}\n   NO SE PUDO CARGAR: {e}')
            continue
        pred, y_true, seg = probar(p, datos, args.n, args.device, guardado)
        reporte(p, pred, y_true, seg, n_redes)


if __name__ == '__main__':
    main()