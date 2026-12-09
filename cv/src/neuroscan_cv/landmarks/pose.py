"""Pose Landmarker: 33 puntos del cuerpo."""

from __future__ import annotations

from collections.abc import Iterable

from neuroscan_cv.io.video import Cuadro
from neuroscan_cv.landmarks.mediapipe_runner import extraer
from neuroscan_cv.landmarks.tabla import TablaPuntos


def extraer_cuerpo(cuadros: Iterable[Cuadro]) -> TablaPuntos:
    return extraer("cuerpo", cuadros)
