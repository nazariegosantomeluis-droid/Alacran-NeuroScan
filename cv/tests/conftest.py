"""Utilidades compartidas por las pruebas. Todos los datos de prueba son SINTÉTICOS."""

from __future__ import annotations

import numpy as np
import pytest

from neuroscan_cv.landmarks.tabla import TablaPuntos


def tabla_vacia(modelo: str, n: int, k: int, ranuras: int = 1, fps: float = 30.0) -> TablaPuntos:
    return TablaPuntos(
        modelo=modelo,
        t_s=np.arange(n) / fps,
        puntos=np.full((n, ranuras, k, 3), np.nan),
        presente=np.zeros((n, ranuras), dtype=bool),
        ancho=640,
        alto=480,
    )


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(12345)
