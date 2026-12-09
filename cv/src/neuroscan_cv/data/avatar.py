"""Lector de la verdad de referencia del avatar y del fantoma.

Formato PROPUESTO del CSV (a acordar con quien hace el avatar y el fantoma):
    t_s, ojo_x_deg, ojo_y_deg, estimulo_x_deg, estimulo_y_deg, evento
``evento``: vacío, o "intrusion" / "sacada_pedida" en la muestra de inicio de cada
sacada. La trayectoria se alinea con las marcas de tiempo del video por interpolación
lineal (las columnas de evento se asignan al cuadro más cercano).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNAS = ["t_s", "ojo_x_deg", "ojo_y_deg", "estimulo_x_deg", "estimulo_y_deg"]


@dataclass
class VerdadAlineada:
    t_s: np.ndarray
    ojo_x: np.ndarray
    ojo_y: np.ndarray
    estimulo_x: np.ndarray
    estimulo_y: np.ndarray
    t_intrusiones: np.ndarray


def leer_verdad(ruta: str | Path) -> pd.DataFrame:
    df = pd.read_csv(ruta)
    faltan = [c for c in COLUMNAS if c not in df.columns]
    if faltan:
        raise ValueError(f"Al CSV de verdad le faltan columnas: {faltan}")
    if "evento" not in df.columns:
        df["evento"] = ""
    if np.any(np.diff(df["t_s"].to_numpy()) <= 0):
        raise ValueError("t_s debe ser estrictamente creciente")
    return df


def alinear(verdad: pd.DataFrame, t_video_s: np.ndarray, desfase_s: float = 0.0) -> VerdadAlineada:
    """Interpola la verdad en los tiempos del video (``desfase_s`` = t_video - t_verdad)."""
    tv = np.asarray(t_video_s, dtype=float) - desfase_s
    t = verdad["t_s"].to_numpy(dtype=float)

    def interp(col: str) -> np.ndarray:
        y = np.interp(tv, t, verdad[col].to_numpy(dtype=float))
        y[(tv < t[0]) | (tv > t[-1])] = np.nan
        return y

    ev = verdad["evento"].fillna("").astype(str)
    t_intr = t[ev.str.lower().eq("intrusion").to_numpy()] + desfase_s
    return VerdadAlineada(
        t_s=np.asarray(t_video_s, dtype=float),
        ojo_x=interp("ojo_x_deg"),
        ojo_y=interp("ojo_y_deg"),
        estimulo_x=interp("estimulo_x_deg"),
        estimulo_y=interp("estimulo_y_deg"),
        t_intrusiones=t_intr,
    )
