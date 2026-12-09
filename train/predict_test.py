"""INFERENCE ONLY: run PUCPandas_modelo.ipynb's ModeloFinal on data/test.npz.

Training / model definitions live in PUCPandas_modelo.ipynb, which is the
reference for this script. The model code is extracted verbatim from that
notebook's "class ModeloFinal" cell at runtime, so this file never drifts
from the notebook.

    python predict_test.py                     # all 792 test hours -> predicciones_test.npz
    python predict_test.py --limit 24          # smoke test on the first day
    python predict_test.py --out otra.npz --device cpu

Checkpoint note: ../models/modelo_final.pt as shipped is a plain zip of the
extracted torch archive (entries at the zip root: data.pkl, data/0, ...),
because ../models/hey.py re-zipped it with shutil.make_archive(root_dir=...).
PyTorch's zip reader expects entries prefixed with the archive name
(modelo_final/data.pkl, ...), so torch.load() fails with
'Expected hasRecord("version") to be true'. This script detects that, repacks
the same tensors with the correct prefix (modelo_final_reparado.pt next to
this script) and loads that. The weights themselves are untouched.

Output .npz mirrors data/train.npz format:
    X     (792, 17, 13, 4)  float32   GFS input, copied from test.npz
    Y     (792, 70, 35, 4)  float32   predictions (RH %, T K, U m/s, V m/s; row 0 = south)
    times (792,)            <U10      'YYYYMMDDHH' UTC, copied from test.npz

Prediction follows Paso 5 of the notebook literally:
    Y = modelo.predecir(X, times)
i.e. sesgo=False, fp16=False (the shape/values a product would get today).
"""

from __future__ import annotations

import argparse
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

AQUI = Path(__file__).resolve().parent
NOTEBOOK = AQUI / 'PUCPandas_modelo.ipynb'
PESOS_ORIGINAL = AQUI.parent / 'models' / 'modelo_final.pt'
PESOS_REPARADO = AQUI / 'modelo_final_reparado.pt'
TEST = AQUI.parent / 'data' / 'test.npz'
SALIDA_DEFECTO = AQUI / 'predicciones_test.npz'
VARIABLES = ['RH', 'T', 'U', 'V']


def cargar_codigo_notebook() -> dict:
    """Exec the ModeloFinal cell from PUCPandas_modelo.ipynb, verbatim."""
    nb = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    for cell in nb['cells']:
        if cell['cell_type'] != 'code':
            continue
        src = ''.join(cell['source'])
        if 'class ModeloFinal' in src and 'def cargar_pesos' in src:
            g = {'__name__': 'pucpandas_notebook', '__file__': str(AQUI / 'predict_test.py')}
            exec(compile(src, 'PUCPandas_modelo.ipynb', 'exec'), g)
            return g
    raise RuntimeError(f'No encontre la celda de ModeloFinal en {NOTEBOOK}')


def reempacar_si_hace_falta(pesos: Path) -> Path:
    """Return a torch.load-able path; repack the zip with prefix if needed."""
    try:
        torch.load(pesos, map_location='cpu', weights_only=True)
        return pesos
    except Exception as e:
        print(f'{pesos.name}: torch.load falla ({e}); lo reempaco con prefijo "modelo_final/"')
    with zipfile.ZipFile(pesos) as zin, zipfile.ZipFile(PESOS_REPARADO, 'w', zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if item.is_dir():
                continue
            zout.writestr('modelo_final/' + item.filename, zin.read(item.filename))
    torch.load(PESOS_REPARADO, map_location='cpu', weights_only=True)  # sanity check
    print(f'Reparado -> {PESOS_REPARADO} ({PESOS_REPARADO.stat().st_size / 1e6:.0f} MB)')
    return PESOS_REPARADO


def main() -> None:
    ap = argparse.ArgumentParser(description='Predice test.npz con ModeloFinal (PUCPandas_modelo.ipynb)')
    ap.add_argument('--weights', default=str(PESOS_ORIGINAL))
    ap.add_argument('--test', default=str(TEST))
    ap.add_argument('--out', default=str(SALIDA_DEFECTO))
    ap.add_argument('--limit', type=int, default=None, help='solo las primeras N horas (smoke test)')
    ap.add_argument('--device', default=None)
    args = ap.parse_args()

    g = cargar_codigo_notebook()
    ModeloFinal = g['ModeloFinal']

    datos = np.load(args.test)
    X, times = datos['X'], datos['times']
    if args.limit:
        X, times = X[:args.limit], times[:args.limit]
    print(f'Test: X {X.shape} {X.dtype} · times {times[0]} -> {times[-1]}')

    pesos = reempacar_si_hace_falta(Path(args.weights))
    t0 = time.time()
    modelo = ModeloFinal(pesos, dispositivo=args.device)
    print(f'Modelo cargado en {time.time() - t0:.1f}s · dispositivo {modelo.dev}')

    t0 = time.time()
    Y = modelo.predecir(X, times)          # Paso 5 del notebook: sin sesgo, sin fp16
    dt = time.time() - t0
    print(f'predecir: {dt:.1f}s ({dt / len(X):.2f}s/hora)')

    assert Y.shape == (len(X), 70, 35, 4), Y.shape
    assert Y.dtype == np.float32, Y.dtype
    assert np.isfinite(Y).all(), 'hay NaN/Inf en la prediccion'
    for k, v in enumerate(VARIABLES):
        print(f'  {v}: {Y[..., k].min():.2f} .. {Y[..., k].max():.2f}')

    np.savez_compressed(args.out, X=X, Y=Y, times=times)
    print(f'Guardado: {args.out} ({Path(args.out).stat().st_size / 1e6:.1f} MB)')
    print(f'  X {X.shape} {X.dtype} · Y {Y.shape} {Y.dtype} · times {times.shape} {times.dtype}')


if __name__ == '__main__':
    main()
