"""Limpieza de la señal ocular: huecos, remuestreo, Savitzky-Golay y derivadas.

Referencias:
- Savitzky A, Golay MJE. Smoothing and differentiation of data by simplified least
  squares procedures. Anal Chem. 1964;36(8):1627-39. doi:10.1021/ac60214a047
- Nyström M, Holmqvist K. An adaptive algorithm for fixation, saccade, and glissade
  detection in eyetracking data. Behav Res Methods. 2010;42(1):188-204.
  doi:10.3758/BRM.42.1.188 (usa Savitzky-Golay para posición, velocidad y aceleración).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter


def segmentos_validos(mascara: np.ndarray) -> list[tuple[int, int]]:
    """Tramos contiguos [inicio, fin) donde ``mascara`` es True."""
    m = np.asarray(mascara, dtype=bool)
    if m.size == 0:
        return []
    d = np.diff(np.concatenate([[0], m.astype(int), [0]]))
    inicios = np.flatnonzero(d == 1)
    fines = np.flatnonzero(d == -1)
    return list(zip(inicios.tolist(), fines.tolist(), strict=True))


def interpolar_huecos(t_s: np.ndarray, x: np.ndarray, max_hueco_s: float = 0.1) -> np.ndarray:
    """Interpola linealmente huecos (NaN) que duran menos de ``max_hueco_s``.

    La duración del hueco se mide entre la última muestra válida antes y la primera
    después. Los huecos más largos, y los de los extremos, quedan en NaN.
    """
    t = np.asarray(t_s, dtype=float)
    y = np.asarray(x, dtype=float).copy()
    nan = ~np.isfinite(y)
    for a, b in segmentos_validos(nan):
        if a == 0 or b == len(y):
            continue
        if t[b] - t[a - 1] <= max_hueco_s:
            y[a:b] = np.interp(t[a:b], [t[a - 1], t[b]], [y[a - 1], y[b]])
    return y


def remuestrear(
    t_s: np.ndarray, x: np.ndarray, fs: float, t0: float | None = None, t1: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Remuestrea a frecuencia fija con interpolación lineal.

    Un punto de la rejilla queda en NaN si alguna de las dos muestras que lo rodean es
    NaN, así un hueco no se "rellena" en silencio.
    """
    t = np.asarray(t_s, dtype=float)
    y = np.asarray(x, dtype=float)
    t0 = t[0] if t0 is None else t0
    t1 = t[-1] if t1 is None else t1
    n = int(np.floor((t1 - t0) * fs + 1e-9)) + 1
    tg = t0 + np.arange(n) / fs
    valido = np.isfinite(y)
    yg = np.interp(tg, t[valido], y[valido]) if valido.sum() >= 2 else np.full(n, np.nan)
    j = np.clip(np.searchsorted(t, tg, side="right"), 1, len(t) - 1)
    exacto = np.isclose(t[j - 1], tg)
    ok = (valido[j - 1] & valido[j]) | (exacto & valido[j - 1])
    ok &= (tg >= t[0]) & (tg <= t[-1])
    yg[~ok] = np.nan
    return tg, yg


def ventana_impar(fs: float, ventana_s: float, orden: int) -> int:
    """Longitud de ventana en muestras: impar y mayor que el orden del polinomio.

    Con ventana de 3 muestras y orden 2, la derivada de Savitzky-Golay es la diferencia
    central (x[k+1] - x[k-1]) / 2Δt, lo más corto posible a 30 fps.
    """
    n = int(round(ventana_s * fs))
    n = max(n, orden + 1, 3)
    if n % 2 == 0:
        n += 1
    return n


def savgol(
    x: np.ndarray, fs: float, ventana_s: float = 0.05, orden: int = 2, deriv: int = 0
) -> np.ndarray:
    """Savitzky-Golay por tramos válidos (los NaN parten la señal).

    Los tramos más cortos que la ventana: con ``deriv=0`` se dejan sin filtrar y con
    ``deriv>0`` se dejan en NaN (no hay muestras suficientes para derivar bien).
    """
    y = np.asarray(x, dtype=float)
    out = np.full_like(y, np.nan)
    n = ventana_impar(fs, ventana_s, orden)
    for a, b in segmentos_validos(np.isfinite(y)):
        if b - a >= n:
            out[a:b] = savgol_filter(y[a:b], n, orden, deriv=deriv, delta=1.0 / fs, mode="interp")
        elif deriv == 0:
            out[a:b] = y[a:b]
    return out


def coeficientes_savgol(fs: float, ventana_s: float = 0.05, orden: int = 2) -> dict:
    """Coeficientes de convolución para portar el filtro a Kotlin sin reimplementarlo.

    Solo para la parte central de la señal; en los bordes ``savgol_filter`` ajusta un
    polinomio (``mode='interp'``), que también se documenta en ``docs/android.md``.
    """
    from scipy.signal import savgol_coeffs

    n = ventana_impar(fs, ventana_s, orden)
    return {
        "fs": fs,
        "ventana_muestras": n,
        "orden": orden,
        "suavizado": savgol_coeffs(n, orden, deriv=0, use="dot").tolist(),
        "derivada": savgol_coeffs(n, orden, deriv=1, delta=1.0 / fs, use="dot").tolist(),
    }
