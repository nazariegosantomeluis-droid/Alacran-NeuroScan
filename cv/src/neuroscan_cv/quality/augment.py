"""Degradaciones de imagen para entrenar y probar el control de calidad.

Cada aumento devuelve la imagen degradada y una etiqueta automática con su motivo.
Trabajan sobre cuadros RGB uint8; la compresión JPEG necesita OpenCV.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.ndimage import convolve, gaussian_filter

MOTIVOS = {
    "oscuro": "Poca luz",
    "contraluz": "Demasiada luz o contraluz",
    "desenfoque": "Imagen borrosa",
    "movimiento": "Imagen borrosa",
    "ruido": "Imagen con ruido",
    "jpeg": "Compresión fuerte",
    "recorte": "Rostro fuera de cuadro o no detectado",
}


def _u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def oscurecer(rgb: np.ndarray, factor: float = 0.25) -> np.ndarray:
    return _u8(rgb.astype(float) * factor)


def contraluz(
    rgb: np.ndarray,
    intensidad: float = 0.8,
    completa: tuple[int, int] | None = None,
    origen: tuple[int, int] = (0, 0),
) -> np.ndarray:
    """Fondo muy brillante y rostro oscuro: gradiente radial que aclara los bordes.

    Si ``rgb`` es un recorte, ``completa`` (alto, ancho) y ``origen`` (y, x) dicen de qué
    imagen salió: el resultado es igual a recortar después de aplicar el contraluz.
    """
    alto, ancho = completa or rgb.shape[:2]
    yy, xx = np.mgrid[: rgb.shape[0], : rgb.shape[1]]
    yy, xx = yy + origen[0], xx + origen[1]
    r = np.hypot((xx - ancho / 2) / (ancho / 2), (yy - alto / 2) / (alto / 2))
    luz = np.clip(r, 0, 1)[..., None]
    base = rgb.astype(float) * (1 - 0.6 * intensidad)
    return _u8(base + intensidad * 255 * luz)


def desenfocar(rgb: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    return _u8(gaussian_filter(rgb.astype(float), sigma=(sigma, sigma, 0)))


def desenfoque_movimiento(rgb: np.ndarray, largo: int = 15) -> np.ndarray:
    k = np.zeros((largo, largo))
    k[largo // 2, :] = 1.0 / largo
    return _u8(
        np.stack(
            [convolve(rgb[..., c].astype(float), k, mode="nearest") for c in range(3)], axis=-1
        )
    )


def ruido(rgb: np.ndarray, sigma: float = 25.0, semilla: int = 0) -> np.ndarray:
    rng = np.random.default_rng(semilla)
    return _u8(rgb.astype(float) + rng.normal(0, sigma, rgb.shape))


def jpeg(rgb: np.ndarray, calidad: int = 5) -> np.ndarray:
    import cv2

    ok, buf = cv2.imencode(
        ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, calidad]
    )
    if not ok:
        raise RuntimeError("No se pudo codificar JPEG")
    dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if dec is None:
        raise RuntimeError("No se pudo decodificar JPEG")
    return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)


def recortar(rgb: np.ndarray, fraccion: float = 0.5) -> np.ndarray:
    """Tapa la mitad superior (simula rostro fuera de cuadro) conservando el tamaño."""
    out = rgb.copy()
    out[: int(rgb.shape[0] * fraccion)] = 0
    return out


def perder_cuadros(t_s: np.ndarray, fraccion: float = 0.1, semilla: int = 0) -> np.ndarray:
    """Quita al azar una fracción de marcas de tiempo (cuadros perdidos)."""
    rng = np.random.default_rng(semilla)
    n = len(t_s)
    quitar = rng.choice(np.arange(1, n - 1), size=int(fraccion * n), replace=False)
    return np.delete(np.asarray(t_s), quitar)


AUMENTOS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "oscuro": oscurecer,
    "contraluz": contraluz,
    "desenfoque": desenfocar,
    "movimiento": desenfoque_movimiento,
    "ruido": ruido,
    "jpeg": jpeg,
    "recorte": recortar,
}


def aplicar(nombre: str, rgb: np.ndarray) -> tuple[np.ndarray, str]:
    return AUMENTOS[nombre](rgb), MOTIVOS[nombre]
