"""Face Landmarker: 478 puntos, 52 blendshapes y matriz 4x4 por cuadro."""

from __future__ import annotations

from collections.abc import Iterable

from neuroscan_cv.io.video import Cuadro
from neuroscan_cv.landmarks.mediapipe_runner import extraer
from neuroscan_cv.landmarks.tabla import TablaPuntos


def extraer_cara(cuadros: Iterable[Cuadro]) -> TablaPuntos:
    return extraer("cara", cuadros)
