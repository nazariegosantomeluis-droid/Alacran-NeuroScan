"""Actividad motora global con MediaPipe Pose Landmarker (modo pasivo).

Velocidad de nariz (0), codos (13, 14), muñecas (15, 16), rodillas (25, 26) y tobillos
(27, 28), dividida entre el ancho de hombros (11-12) para quitar el efecto de la
distancia. Índice de actividad = mediana en el tiempo de la mediana entre puntos de la
velocidad normalizada (anchos de hombro por segundo). Porcentaje en movimiento =
fracción de cuadros con velocidad sobre ``umbral`` (propuesta: 0.5 anchos/s, a ajustar
con voluntarios).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neuroscan_cv.landmarks.tabla import TablaPuntos

PUNTOS_ACTIVIDAD = (0, 13, 14, 15, 16, 25, 26, 27, 28)
HOMBRO_IZQ, HOMBRO_DER = 11, 12


@dataclass(frozen=True)
class ResultadoActividad:
    indice_actividad: float
    porcentaje_en_movimiento: float
    velocidad_por_cuadro: np.ndarray


def analizar(cuerpo: TablaPuntos, umbral: float = 0.5) -> ResultadoActividad:
    p = cuerpo.puntos[:, 0, :, :2]
    hombros = np.linalg.norm(p[:, HOMBRO_IZQ] - p[:, HOMBRO_DER], axis=1)
    escala = np.nanmedian(hombros)
    if not np.isfinite(escala) or escala <= 0:
        return ResultadoActividad(float("nan"), float("nan"), np.full(cuerpo.n, np.nan))
    dt = np.diff(cuerpo.t_s)
    d = np.linalg.norm(np.diff(p[:, PUNTOS_ACTIVIDAD], axis=0), axis=2)  # (N-1, P)
    vel = d / dt[:, None] / escala
    with np.errstate(all="ignore"):
        v_cuadro = np.nanmedian(vel, axis=1) if vel.size else np.array([])
    ok = np.isfinite(v_cuadro)
    if not ok.any():
        return ResultadoActividad(float("nan"), float("nan"), v_cuadro)
    return ResultadoActividad(
        indice_actividad=float(np.median(v_cuadro[ok])),
        porcentaje_en_movimiento=float(100 * np.mean(v_cuadro[ok] > umbral)),
        velocidad_por_cuadro=v_cuadro,
    )
