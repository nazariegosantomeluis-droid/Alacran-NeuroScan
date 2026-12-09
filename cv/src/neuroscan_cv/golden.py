"""Definición de las pruebas de referencia (golden) SINTÉTICAS.

Diez clips del protocolo guiado sintético, con distintos patrones, fps, ruido y
movimiento de cabeza. Los mismos archivos servirán para comprobar que Kotlin da los
mismos números que Python (paso 8 del plan).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from neuroscan_cv.data import sintetico
from neuroscan_cv.pipeline import Config, procesar
from neuroscan_cv.schema import Resultado

CLIPS: dict[str, dict] = {
    "g01_fijacion_60": dict(patron_fijacion="fijacion", semilla=101, fps=60.0),
    "g02_fijacion_30": dict(patron_fijacion="fijacion", semilla=102, fps=30.0),
    "g03_swj_60": dict(patron_fijacion="swj", semilla=103, fps=60.0, amplitud_deg=3.0),
    "g04_swj_cabeza_60": dict(
        patron_fijacion="swj", semilla=104, fps=60.0, amplitud_deg=4.0, mov_cabeza_deg=6.0
    ),
    "g05_opsoclono_60": dict(patron_fijacion="opsoclono", semilla=105, fps=60.0, amplitud_deg=6.0),
    "g06_opsoclono_30": dict(patron_fijacion="opsoclono", semilla=106, fps=30.0, amplitud_deg=8.0),
    "g07_nistagmo_60": dict(patron_fijacion="nistagmo", semilla=107, fps=60.0, amplitud_deg=6.0),
    "g08_nistagmo_ruido_60": dict(
        patron_fijacion="nistagmo", semilla=108, fps=60.0, amplitud_deg=6.0, ruido_deg=0.5
    ),
    "g09_fijacion_cabeza_30": dict(
        patron_fijacion="fijacion", semilla=109, fps=30.0, mov_cabeza_deg=8.0
    ),
    "g10_opsoclono_cabeza_60": dict(
        patron_fijacion="opsoclono", semilla=110, fps=60.0, amplitud_deg=5.0, mov_cabeza_deg=4.0
    ),
}

CONFIG_GOLDEN = Config(n_bootstrap=200, semilla=0)


def cargar_npz(ruta: Path) -> tuple[sintetico.ClipSintetico, pd.DataFrame]:
    d = np.load(ruta, allow_pickle=False)
    clip = sintetico.ClipSintetico(
        tipo="golden",
        semilla=0,
        fps=float(np.round(1 / np.median(np.diff(d["t_s"])))),
        t_s=d["t_s"],
        ojo_x=d["medido_x"],
        ojo_y=d["medido_y"],
        medido_x=d["medido_x"],
        medido_y=d["medido_y"],
        estimulo_x=d["estimulo_x"],
        estimulo_y=d["estimulo_y"],
        cabeza_guinada=d["cabeza_guinada"],
    )
    est = pd.DataFrame(
        {
            "t_s": d["t_s"],
            "x_deg": d["estimulo_x"],
            "y_deg": d["estimulo_y"],
            "bloque": d["bloque"].astype(str),
        }
    )
    return clip, est


def procesar_golden(ruta_npz: Path, nombre: str) -> Resultado:
    clip, est = cargar_npz(ruta_npz)
    return procesar(
        nombre, sintetico.a_tabla_cara(clip), est, cfg=CONFIG_GOLDEN, datos_sinteticos=True
    )
