"""Métricas oculares a partir de posición (grados o unidades relativas) y sacadas.

Fuentes:
- Dispersión direccional: estadística circular, longitud del vector medio R
  (Berens P. CircStat. J Stat Softw 2009;31(10). doi:10.18637/jss.v031.i10).
  Se calcula por defecto en modo AXIAL (ángulos duplicados): una oscilación de ida y
  vuelta en la misma línea (square-wave jerk o flutter horizontal) da dispersión ~0 y
  solo los movimientos en varias direcciones (tipo opsoclono) la acercan a 1. Con el
  modo vectorial, ida y vuelta se anulan y darían ~1 por error. Se reportan ambos.
- BCEA: área de la elipse de contorno bivariado, BCEA = 2·k·pi·sx·sy·sqrt(1 - rho²),
  con P = 1 - exp(-k) => k = -ln(1 - P); P = 0.682 da k ≈ 1.146. Uso clínico reciente:
  Zhou et al. 2025, IOVS 66(1):14, doi:10.1167/iovs.66.1.14.
"""

from __future__ import annotations

import numpy as np

from neuroscan_cv.ocular.filters import savgol
from neuroscan_cv.ocular.saccades import Sacada


def error_seguimiento_rmse(
    x: np.ndarray,
    y: np.ndarray,
    objetivo_x: np.ndarray,
    objetivo_y: np.ndarray,
    mascara: np.ndarray | None = None,
) -> float:
    """Raíz del error cuadrático medio entre mirada y estímulo (misma unidad que x)."""
    e2 = (x - objetivo_x) ** 2 + (y - objetivo_y) ** 2
    ok = np.isfinite(e2)
    if mascara is not None:
        ok &= mascara
    return float(np.sqrt(np.mean(e2[ok]))) if ok.any() else float("nan")


def mascara_sacadas(n: int, sacadas: list[Sacada], margen: int = 1) -> np.ndarray:
    m = np.zeros(n, dtype=bool)
    for s in sacadas:
        m[max(s.inicio - margen, 0) : min(s.fin + 1 + margen, n)] = True
    return m


def ganancia_persecucion(
    x: np.ndarray,
    y: np.ndarray,
    objetivo_x: np.ndarray,
    objetivo_y: np.ndarray,
    fs: float,
    sacadas: list[Sacada],
    mascara: np.ndarray | None = None,
    vel_objetivo_min: float = 1.0,
    ventana_s: float = 0.1,
) -> float:
    """Ganancia = proyección de la velocidad del ojo sobre la del estímulo.

    g = sum(v_ojo · v_est) / sum(|v_est|²) en muestras sin sacadas (más un cuadro de
    margen) y con el estímulo moviéndose a más de ``vel_objetivo_min`` unidades/s.
    Vale 1 si el ojo sigue perfecto y < 1 si se queda atrás.
    """
    vx, vy = savgol(x, fs, ventana_s, 2, 1), savgol(y, fs, ventana_s, 2, 1)
    tx = np.gradient(objetivo_x) * fs
    ty = np.gradient(objetivo_y) * fs
    ok = np.isfinite(vx) & np.isfinite(vy) & np.isfinite(tx) & np.isfinite(ty)
    ok &= np.hypot(tx, ty) >= vel_objetivo_min
    ok &= ~mascara_sacadas(len(x), sacadas)
    if mascara is not None:
        ok &= mascara
    den = float(np.sum(tx[ok] ** 2 + ty[ok] ** 2))
    if not ok.any() or den == 0:
        return float("nan")
    return float(np.sum(vx[ok] * tx[ok] + vy[ok] * ty[ok]) / den)


def tasa_por_segundo(n_eventos: int, tiempo_valido_s: float) -> float:
    return float(n_eventos / tiempo_valido_s) if tiempo_valido_s > 0 else float("nan")


def amplitud_mediana(sacadas: list[Sacada]) -> float:
    return float(np.median([s.amplitud for s in sacadas])) if sacadas else float("nan")


def longitud_vector_medio(angulos: np.ndarray, axial: bool = True) -> float:
    a = np.asarray(angulos, dtype=float)
    if a.size == 0:
        return float("nan")
    if axial:
        a = 2 * a
    return float(np.abs(np.mean(np.exp(1j * a))))


def dispersion_direccional(angulos: np.ndarray, axial: bool = True, min_eventos: int = 3) -> float:
    """1 - R. 0 = todas en la misma dirección (o eje si axial); cerca de 1 = todas direcciones.

    Con menos de ``min_eventos`` intrusiones devuelve NaN: con 1 o 2 eventos el valor
    no significa nada.
    """
    a = np.asarray(angulos, dtype=float)
    if a.size < min_eventos:
        return float("nan")
    return 1.0 - longitud_vector_medio(a, axial=axial)


K_68 = -np.log(1 - 0.682)


def bcea(x: np.ndarray, y: np.ndarray, proporcion: float = 0.682) -> float:
    """Área de la elipse que contiene ``proporcion`` de las posiciones (unidades²)."""
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan")
    xs, ys = x[ok], y[ok]
    sx, sy = np.std(xs, ddof=1), np.std(ys, ddof=1)
    if sx == 0 or sy == 0:
        return 0.0
    rho = float(np.corrcoef(xs, ys)[0, 1])
    k = -np.log(1 - proporcion)
    return float(2 * k * np.pi * sx * sy * np.sqrt(max(1 - rho**2, 0.0)))
