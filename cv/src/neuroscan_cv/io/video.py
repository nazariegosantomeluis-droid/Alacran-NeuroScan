"""Lectura de video con OpenCV y marca de tiempo real por cuadro."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Cuadro:
    indice: int
    t_s: float
    rgb: np.ndarray  # (alto, ancho, 3) uint8 en RGB


@dataclass(frozen=True)
class InfoVideo:
    ruta: str
    ancho: int
    alto: int
    fps_declarado: float
    n_cuadros_declarado: int


def _cv2():  # import perezoso: OpenCV solo hace falta para video real
    try:
        import cv2
    except ImportError as e:  # pragma: no cover - depende del entorno
        raise ImportError("Instala el extra de video: pip install -e '.[video]'") from e
    return cv2


def hash_archivo(ruta: str | Path, bloque: int = 1 << 20) -> str:
    """SHA-256 del archivo; se usa como llave de la caché de puntos."""
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        while chunk := f.read(bloque):
            h.update(chunk)
    return h.hexdigest()


def info(ruta: str | Path) -> InfoVideo:
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(ruta))
    if not cap.isOpened():
        raise FileNotFoundError(f"No se pudo abrir el video: {ruta}")
    try:
        return InfoVideo(
            ruta=str(ruta),
            ancho=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            alto=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps_declarado=float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
            n_cuadros_declarado=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        cap.release()


def leer_cuadros(ruta: str | Path, tiempos_s: np.ndarray | None = None) -> Iterator[Cuadro]:
    """Itera los cuadros en RGB con su marca de tiempo en segundos.

    Si se pasan ``tiempos_s`` (del CSV de la app) se usan esos; si no, se usa
    ``CAP_PROP_POS_MSEC``. Si el contenedor no da tiempos útiles (todos cero o no
    crecientes), se cae a ``índice / fps`` y se avisa en el tiempo devuelto.
    """
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(ruta))
    if not cap.isOpened():
        raise FileNotFoundError(f"No se pudo abrir el video: {ruta}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    i = 0
    t_prev = -np.inf
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if tiempos_s is not None:
                if i >= len(tiempos_s):
                    break
                t = float(tiempos_s[i])
            else:
                t = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
                if not np.isfinite(t) or t <= t_prev:
                    t = i / fps
            t_prev = t
            yield Cuadro(indice=i, t_s=t, rgb=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            i += 1
    finally:
        cap.release()


def escribir_video_prueba(ruta: str | Path, cuadros: list[np.ndarray], fps: float = 30.0) -> None:
    """Escribe un MP4 a partir de cuadros RGB (útil para pruebas)."""
    cv2 = _cv2()
    alto, ancho = cuadros[0].shape[:2]
    out = cv2.VideoWriter(str(ruta), cv2.VideoWriter_fourcc(*"mp4v"), fps, (ancho, alto))
    try:
        for c in cuadros:
            out.write(cv2.cvtColor(c, cv2.COLOR_RGB2BGR))
    finally:
        out.release()
