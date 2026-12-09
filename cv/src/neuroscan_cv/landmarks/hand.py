"""Hand Landmarker: 21 puntos por mano, hasta 2 manos (ranura 0 = más a la izquierda)."""

from __future__ import annotations

from collections.abc import Iterable

from neuroscan_cv.io.video import Cuadro
from neuroscan_cv.landmarks.mediapipe_runner import extraer
from neuroscan_cv.landmarks.tabla import TablaPuntos


def extraer_manos(cuadros: Iterable[Cuadro]) -> TablaPuntos:
    return extraer("manos", cuadros)
