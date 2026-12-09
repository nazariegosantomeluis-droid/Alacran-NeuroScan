"""Marcas de tiempo reales por cuadro y detección de cuadros perdidos.

Los teléfonos bajan su fps con poca luz, así que todo el pipeline usa la marca de
tiempo real de cada cuadro y nunca el número de cuadro.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ResumenTiempos:
    n_cuadros: int
    duracion_s: float
    fps_medido: float
    fps_esperado: float
    cuadros_perdidos: int
    fraccion_perdidos: float


def cargar_csv_tiempos(ruta: str | Path, columna: str = "t_ms") -> np.ndarray:
    """Lee el CSV de marcas de tiempo que exporta la app (una fila por cuadro).

    Devuelve los tiempos en segundos, relativos al primer cuadro.
    """
    df = pd.read_csv(ruta)
    if columna not in df.columns:
        raise ValueError(f"El CSV no tiene la columna '{columna}'. Columnas: {list(df.columns)}")
    t = df[columna].to_numpy(dtype=float) / 1000.0
    return validar_tiempos(t - t[0])


def validar_tiempos(t_s: np.ndarray) -> np.ndarray:
    """Comprueba que los tiempos sean finitos y estrictamente crecientes."""
    t = np.asarray(t_s, dtype=float)
    if t.ndim != 1 or t.size < 2:
        raise ValueError("Se necesitan al menos 2 marcas de tiempo en un vector 1D.")
    if not np.all(np.isfinite(t)):
        raise ValueError("Hay marcas de tiempo no finitas.")
    if np.any(np.diff(t) <= 0):
        raise ValueError("Las marcas de tiempo deben ser estrictamente crecientes.")
    return t


def cuadros_perdidos(t_s: np.ndarray, fps_esperado: float, tolerancia: float = 1.5) -> np.ndarray:
    """Número estimado de cuadros perdidos antes de cada cuadro.

    Un intervalo mayor que ``tolerancia`` veces 1/fps cuenta como hueco; el número de
    cuadros perdidos es ``round(dt * fps) - 1``.
    """
    t = validar_tiempos(t_s)
    if fps_esperado <= 0:
        raise ValueError("fps_esperado debe ser positivo.")
    dt = np.diff(t)
    periodo = 1.0 / fps_esperado
    perdidos = np.where(dt > tolerancia * periodo, np.round(dt / periodo) - 1, 0).astype(int)
    return np.concatenate([[0], perdidos])


def resumir(t_s: np.ndarray, fps_esperado: float) -> ResumenTiempos:
    t = validar_tiempos(t_s)
    perd = cuadros_perdidos(t, fps_esperado)
    n = t.size
    total_perdidos = int(perd.sum())
    return ResumenTiempos(
        n_cuadros=n,
        duracion_s=float(t[-1] - t[0]),
        fps_medido=float(1.0 / np.median(np.diff(t))),
        fps_esperado=float(fps_esperado),
        cuadros_perdidos=total_perdidos,
        fraccion_perdidos=total_perdidos / (n + total_perdidos),
    )
