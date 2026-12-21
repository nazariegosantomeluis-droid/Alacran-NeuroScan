"""Detección de máximos/mínimos con prominencia y separación mínima, sin SciPy.

Reimplementa el comportamiento de ``scipy.signal.find_peaks`` (argumentos ``prominence`` y
``distance``) para poder portarlo a Kotlin con las mismas reglas. La prueba
``tests/unit/test_picos.py`` verifica que da los mismos índices que SciPy.

Orden de las reglas (igual que SciPy): 1) máximos locales (en una meseta se toma el punto
medio, redondeado a la izquierda), 2) separación mínima: se conservan primero los picos más
altos, 3) prominencia mínima.
"""

from __future__ import annotations

import math

import numpy as np


def maximos_locales(x: np.ndarray) -> np.ndarray:
    """Índices de máximos locales; en una meseta, el punto medio (a la izquierda si es par)."""
    n = len(x)
    out: list[int] = []
    i, i_max = 1, n - 1
    while i < i_max:
        if x[i - 1] < x[i]:
            ahead = i + 1
            while ahead < i_max and x[ahead] == x[i]:
                ahead += 1
            if x[ahead] < x[i]:
                out.append((i + ahead - 1) // 2)
                i = ahead
        i += 1
    return np.asarray(out, dtype=int)


def _por_distancia(picos: np.ndarray, alturas: np.ndarray, distancia: float) -> np.ndarray:
    """Máscara de picos que se conservan: los más altos tienen prioridad."""
    dist = math.ceil(distancia)
    n = len(picos)
    conservar = np.ones(n, dtype=bool)
    prioridad = np.argsort(alturas, kind="stable")
    for i in range(n - 1, -1, -1):
        j = int(prioridad[i])
        if not conservar[j]:
            continue
        k = j - 1
        while k >= 0 and picos[j] - picos[k] < dist:
            conservar[k] = False
            k -= 1
        k = j + 1
        while k < n and picos[k] - picos[j] < dist:
            conservar[k] = False
            k += 1
    return conservar


def prominencia(x: np.ndarray, pico: int) -> float:
    """Prominencia de un pico (ventana completa): altura sobre la base más alta de sus lados."""
    n = len(x)
    h = x[pico]
    izq = h
    i = pico
    while i >= 0 and x[i] <= h:
        izq = min(izq, x[i])
        i -= 1
    der = h
    i = pico
    while i < n and x[i] <= h:
        der = min(der, x[i])
        i += 1
    return float(h - max(izq, der))


def picos(
    x: np.ndarray, prominencia_min: float | None = None, distancia: float | None = None
) -> np.ndarray:
    """Máximos de ``x`` con separación (en muestras) y prominencia mínimas. Sin NaN en ``x``."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("x debe ser 1D")
    if not np.all(np.isfinite(x)):
        raise ValueError("x no puede tener NaN ni infinitos")
    p = maximos_locales(x)
    if p.size == 0:
        return p
    if distancia is not None:
        if distancia < 1:
            raise ValueError("distancia debe ser >= 1")
        p = p[_por_distancia(p, x[p], distancia)]
    if prominencia_min is not None and p.size:
        p = p[np.array([prominencia(x, int(k)) >= prominencia_min for k in p], dtype=bool)]
    return p


def minimos(
    x: np.ndarray, prominencia_min: float | None = None, distancia: float | None = None
) -> np.ndarray:
    """Mínimos de ``x``: los picos de ``-x``."""
    return picos(-np.asarray(x, dtype=float), prominencia_min, distancia)
