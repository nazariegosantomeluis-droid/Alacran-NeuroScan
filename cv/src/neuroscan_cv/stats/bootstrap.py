"""Intervalos de confianza por bootstrap de bloques sobre ventanas de 10 s.

La captura se parte en ventanas contiguas de 10 s; cada remuestreo toma ventanas con
reemplazo y recalcula la métrica con las ventanas elegidas. Muestrear ventanas enteras
conserva la autocorrelación dentro de cada bloque (bootstrap de bloques no solapados,
Carlstein 1986, Ann Stat 14(3):1171-79; Künsch 1989, Ann Stat 17(3):1217-41).
Intervalo percentil al 95 %, 1 000 remuestreos y semilla fija.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np


def ventanas(
    t_s: np.ndarray, duracion_s: float = 10.0, min_fraccion: float = 0.5
) -> list[np.ndarray]:
    """Índices de cada ventana contigua de ``duracion_s``.

    La última ventana solo se conserva si cubre al menos ``min_fraccion`` de la duración.
    """
    t = np.asarray(t_s, dtype=float)
    t0, t1 = t[0], t[-1]
    out = []
    a = t0
    while a < t1 + 1e-9:
        idx = np.flatnonzero((t >= a) & (t < a + duracion_s))
        cubierto = min(a + duracion_s, t1) - a
        if idx.size and cubierto >= min_fraccion * duracion_s:
            out.append(idx)
        a += duracion_s
    return out


def ic_bootstrap(
    bloques: Sequence[Any],
    estadistico: Callable[[list[Any]], float],
    n_remuestreos: int = 1000,
    nivel: float = 0.95,
    semilla: int = 0,
) -> tuple[float, float, float]:
    """(valor, inferior, superior) del estadístico calculado sobre ``bloques``.

    ``estadistico`` recibe una lista de bloques (los originales o un remuestreo) y
    devuelve un número; los remuestreos que dan NaN se descartan. Si quedan menos de
    la mitad de remuestreos válidos o hay menos de 2 bloques, el intervalo es NaN.
    """
    bloques = list(bloques)
    valor = float(estadistico(bloques))
    k = len(bloques)
    if k < 2:
        return valor, float("nan"), float("nan")
    rng = np.random.default_rng(semilla)
    reps = []
    for _ in range(n_remuestreos):
        sel = rng.integers(0, k, size=k)
        reps.append(float(estadistico([bloques[i] for i in sel])))
    r = np.asarray(reps)
    r = r[np.isfinite(r)]
    if r.size < n_remuestreos / 2:
        return valor, float("nan"), float("nan")
    alfa = 1 - nivel
    return valor, float(np.quantile(r, alfa / 2)), float(np.quantile(r, 1 - alfa / 2))
