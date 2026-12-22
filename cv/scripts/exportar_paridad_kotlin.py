"""Exporta casos de paridad Python -> Kotlin para las pruebas JUnit de android/cv-core.

    python scripts/exportar_paridad_kotlin.py

Escribe JSON en android/cv-core/src/test/resources/paridad/. Todo sale de las pruebas
de referencia SINTÉTICAS y del modelo de calidad SINTÉTICO.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from neuroscan_cv.data import sintetico, sintetico_calidad
from neuroscan_cv.golden import CONFIG_GOLDEN, cargar_npz
from neuroscan_cv.ocular.filters import savgol
from neuroscan_cv.ocular.metrics import bcea, dispersion_direccional, mascara_sacadas
from neuroscan_cv.pipeline import senal_ocular
from neuroscan_cv.quality.features import NOMBRES
from neuroscan_cv.quality.model import ModeloCalidad
from neuroscan_cv.quality.rules import RUTA_REGLAS

RAIZ = Path(__file__).resolve().parents[2]
DESTINO = RAIZ / "android" / "cv-core" / "src" / "test" / "resources" / "paridad"
GOLDEN = RAIZ / "cv" / "tests" / "golden" / "datos"


def lista(a: np.ndarray) -> list:
    return [None if not np.isfinite(v) else float(v) for v in np.asarray(a, dtype=float)]


def main() -> None:
    DESTINO.mkdir(parents=True, exist_ok=True)
    cfg = CONFIG_GOLDEN
    for nombre in [
        "g02_fijacion_30",
        "g04_swj_cabeza_60",
        "g05_opsoclono_60",
        "g06_opsoclono_30",
        "g07_nistagmo_60",
    ]:
        clip, est = cargar_npz(GOLDEN / f"{nombre}.npz")
        s = senal_ocular(sintetico.a_tabla_cara(clip), est, cfg)
        intr = [sc for sc, k in zip(s.sacadas, s.intrusion, strict=True) if k]
        ang = np.array([sc.direccion for sc in intr])
        fij = np.isin(s.bloque, ["fijacion"]) & ~mascara_sacadas(len(s.t), s.sacadas)
        caso = {
            "nombre": nombre,
            "sintetico": True,
            "fs": s.fs,
            "config": {
                "lam": cfg.lam,
                "vel_min": cfg.vel_min_deg_s,
                "dur_min_s": cfg.dur_min_s,
                "sep_min_s": cfg.sep_min_s,
                "amp_min": cfg.amp_min_deg,
                "ventana_s": cfg.ventana_s,
            },
            "t": lista(s.t),
            "x": lista(s.x),
            "y": lista(s.y),
            "estimulo_x": lista(s.estimulo_x),
            "estimulo_y": lista(s.estimulo_y),
            "fijacion_sin_sacadas": [bool(v) for v in fij],
            "esperado": {
                "sacadas": [[sc.inicio, sc.fin, sc.dx, sc.dy, sc.vel_pico] for sc in s.sacadas],
                "intrusion": [bool(k) for k in s.intrusion],
                "dispersion_axial": float(dispersion_direccional(ang, axial=True)),
                "dispersion_vectorial": float(dispersion_direccional(ang, axial=False)),
                "bcea_fijacion": float(bcea(s.x[fij], s.y[fij])),
            },
        }
        (DESTINO / f"{nombre}.json").write_text(json.dumps(caso), encoding="utf-8")
        print("escrito", nombre, len(s.sacadas), "sacadas")

    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(size=300))
    x[[40, 41, 150]] = np.nan
    x[200:202] = np.nan
    casos = []
    for fs in (30.0, 60.0):
        for ventana in (0.05, 0.1):
            for deriv in (0, 1):
                casos.append(
                    {
                        "fs": fs,
                        "ventana_s": ventana,
                        "deriv": deriv,
                        "esperado": lista(savgol(x, fs, ventana, 2, deriv)),
                    }
                )
    (DESTINO / "savgol.json").write_text(
        json.dumps({"x": lista(x), "casos": casos}), encoding="utf-8"
    )

    ruta_modelo = RAIZ / "cv" / "models" / "calidad_SINTETICO.json"
    shutil.copyfile(ruta_modelo, DESTINO.parent / ruta_modelo.name)
    modelo = ModeloCalidad.cargar(ruta_modelo)
    df = sintetico_calidad.generar(n_personas=5, semilla=9)
    X = df[list(NOMBRES)].to_numpy(float).copy()
    X[0, 2] = np.nan  # faltante: Kotlin debe usar la media igual que Python
    (DESTINO / "calidad.json").write_text(
        json.dumps(
            {
                "X": [lista(r) for r in X],
                "p": lista(modelo.probabilidad_valida(X)),
            }
        ),
        encoding="utf-8",
    )
    shutil.copyfile(RUTA_REGLAS, DESTINO / RUTA_REGLAS.name)
    print("escritos savgol.json, calidad.json y calidad_reglas.json")


if __name__ == "__main__":
    main()
