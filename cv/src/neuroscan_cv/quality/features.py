"""Características de calidad por cuadro y por captura.

Por cuadro (zona de los ojos): brillo medio, contraste (desviación estándar) y nitidez
como varianza del laplaciano (Pech-Pacheco et al. 2000, "Diatom autofocusing in
brightfield microscopy: a comparative study", ICPR; medida estándar de desenfoque).
La nitidez se mide con el recorte reducido a ``ANCHO_NITIDEZ_PX``: así depende mucho
menos de la distancia a la cámara y del ruido del sensor.
Por captura: porcentaje de cuadros con rostro, tamaño del rostro, giro de cabeza,
ojos abiertos, fps real contra esperado, cuadros perdidos y temblor de cámara.
"""

from __future__ import annotations

import numpy as np

from neuroscan_cv.io.timestamps import cuadros_perdidos
from neuroscan_cv.landmarks import (
    OJO_DER_EXT,
    OJO_IZQ_EXT,
    PARPADO_DER_INF,
    PARPADO_DER_SUP,
    PARPADO_IZQ_INF,
    PARPADO_IZQ_SUP,
    PUNTOS_ESTABLES,
)
from neuroscan_cv.landmarks.tabla import TablaPuntos
from neuroscan_cv.ocular.geometry import parpadeos, pose_cabeza, posicion_relativa

NOMBRES = (
    "brillo_ojos",
    "contraste_ojos",
    "nitidez_ojos",
    "pct_rostro",
    "distancia_ojos_px",
    "giro_cabeza_abs_deg",
    "pct_ojos_abiertos",
    "razon_fps",
    "fraccion_perdidos",
    "temblor_camara",
)


# Ancho (px) al que se lleva la zona de los ojos antes del laplaciano. Con la distancia
# mínima aceptada entre ojos (60 px) el recorte mide ~78 px, así que siempre se reduce.
ANCHO_NITIDEZ_PX = 64


def gris(rgb: np.ndarray) -> np.ndarray:
    """Luma BT.601 en 0-255.

    En Android se usará directamente el plano Y de la cámara (YUV_420_888), que ya es
    luma BT.601: no hace falta convertir a RGB. Falta medir cuánto difiere en un teléfono.
    """
    rgb = rgb.astype(float)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def laplaciano(g: np.ndarray) -> np.ndarray:
    """Laplaciano de 4 vecinos: arriba + abajo + izquierda + derecha - 4·centro.

    Los bordes repiten el píxel de la orilla (d c b a | a b c d | d c b a). SciPy llama a
    eso ``reflect`` y NumPy ``symmetric``; el ``reflect`` de NumPy es otro. Equivale a
    ``scipy.ndimage.laplace`` y se porta a Kotlin con dos ciclos.
    """
    b = np.pad(np.asarray(g, dtype=float), 1, mode="symmetric")
    return b[:-2, 1:-1] + b[2:, 1:-1] + b[1:-1, :-2] + b[1:-1, 2:] - 4.0 * b[1:-1, 1:-1]


def _pesos_area(n: int, m: int) -> np.ndarray:
    """Matriz (m, n): qué fracción de cada píxel de origen cae en cada píxel de destino."""
    bordes = np.arange(m + 1) * (n / m)
    i = np.arange(n)
    w = np.minimum(bordes[1:, None], i + 1.0) - np.maximum(bordes[:-1, None], i)
    w = np.clip(w, 0.0, None)
    return w / w.sum(axis=1, keepdims=True)


def reducir_a_ancho(g: np.ndarray, ancho: int = ANCHO_NITIDEZ_PX) -> np.ndarray:
    """Cambia el tamaño por promedio de área, conservando la proporción (alto mínimo 3)."""
    h, w = g.shape
    alto = max(int(np.floor(h * ancho / w + 0.5)), 3)
    return _pesos_area(h, alto) @ g @ _pesos_area(w, ancho).T


def roi_ojos(puntos_cuadro: np.ndarray | None, ancho: int, alto: int, margen: float = 0.6):
    """Rectángulo (y0, y1, x0, x1) que cubre ambos ojos; sin rostro, el centro de la imagen."""
    if puntos_cuadro is None or not np.all(
        np.isfinite(puntos_cuadro[[OJO_DER_EXT, OJO_IZQ_EXT], :2])
    ):
        return alto // 4, alto // 2, ancho // 4, 3 * ancho // 4
    idx = [
        OJO_DER_EXT,
        OJO_IZQ_EXT,
        PARPADO_DER_SUP,
        PARPADO_DER_INF,
        PARPADO_IZQ_SUP,
        PARPADO_IZQ_INF,
    ]
    q = puntos_cuadro[idx, :2]
    x0, y0 = np.min(q, axis=0)
    x1, y1 = np.max(q, axis=0)
    w = x1 - x0
    pad = margen * w * 0.25
    return (
        int(max(y0 - 2 * pad, 0)),
        int(min(y1 + 2 * pad, alto)),
        int(max(x0 - pad, 0)),
        int(min(x1 + pad, ancho)),
    )


def caracteristicas_cuadro(
    rgb: np.ndarray, puntos_cuadro: np.ndarray | None
) -> tuple[float, float, float]:
    """(brillo, contraste, nitidez) en la zona de los ojos."""
    alto, ancho = rgb.shape[:2]
    y0, y1, x0, x1 = roi_ojos(puntos_cuadro, ancho, alto)
    g = gris(rgb[y0:y1, x0:x1])
    if g.size < 9:
        return float("nan"), float("nan"), float("nan")
    return float(g.mean()), float(g.std()), float(laplaciano(reducir_a_ancho(g)).var())


def resumen_captura(
    cara: TablaPuntos,
    fps_esperado: float,
    por_cuadro: np.ndarray | None = None,
) -> dict[str, float]:
    """Vector de características de una captura.

    ``por_cuadro``: (N, 3) con brillo, contraste y nitidez de ``caracteristicas_cuadro``.
    """
    pres = cara.presente[:, 0]
    out: dict[str, float] = dict.fromkeys(NOMBRES, float("nan"))
    if por_cuadro is not None and len(por_cuadro):
        pc = np.asarray(por_cuadro, dtype=float)
        out["brillo_ojos"] = float(np.nanmedian(pc[:, 0]))
        out["contraste_ojos"] = float(np.nanmedian(pc[:, 1]))
        out["nitidez_ojos"] = float(np.nanmedian(pc[:, 2]))
    out["pct_rostro"] = float(100 * pres.mean())
    perd = cuadros_perdidos(cara.t_s, fps_esperado)
    dur = cara.t_s[-1] - cara.t_s[0]
    out["razon_fps"] = float((cara.n - 1) / dur / fps_esperado) if dur > 0 else float("nan")
    out["fraccion_perdidos"] = float(perd.sum() / (cara.n + perd.sum()))
    if pres.any():
        p = cara.puntos[:, 0, :, :2]
        dist = np.linalg.norm(p[:, OJO_DER_EXT] - p[:, OJO_IZQ_EXT], axis=1)
        out["distancia_ojos_px"] = float(np.nanmedian(dist))
        if cara.matriz is not None:
            g, _, _ = pose_cabeza(cara.matriz)
            out["giro_cabeza_abs_deg"] = float(np.nanmedian(np.abs(g)))
        pos = posicion_relativa(cara)
        cerr = parpadeos(pos.apertura, margen=0)
        out["pct_ojos_abiertos"] = float(100 * np.mean(~cerr[pres]))
        est = p[:, list(PUNTOS_ESTABLES)]
        centro = np.nanmean(est, axis=1)
        mov = np.linalg.norm(np.diff(centro, axis=0), axis=1)
        out["temblor_camara"] = (
            float(np.nanmedian(mov) / np.nanmedian(dist))
            if np.isfinite(mov).any()
            else float("nan")
        )
    return out
