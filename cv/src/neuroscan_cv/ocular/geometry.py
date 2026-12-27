"""Geometría ocular: posición relativa del iris, apertura del ojo y pose de cabeza.

Posición relativa: el centro del iris se proyecta sobre el eje que une las esquinas de
SU ojo y se divide entre el ancho del ojo (Face Mesh 33-133 y 362-263; centros de iris
468 y 473). Así no cambia si la cabeza solo se traslada o se acerca a la cámara.

Convenciones (fijadas aquí para que el signo no cambie entre teléfonos):
- Se trabaja sobre la imagen SIN espejo. Si la app guarda la imagen espejada, se
  invierte x antes de llegar aquí (``espejo=True`` en ``posicion_relativa``).
- ``h`` > 0: el iris se mueve hacia la derecha de la imagen (izquierda del paciente).
- ``v`` > 0: el iris se mueve hacia ARRIBA.
- Unidades: fracciones del ancho del ojo (adimensional) hasta que se calibra a grados.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neuroscan_cv.landmarks import (
    IRIS_A,
    IRIS_B,
    OJO_DER_EXT,
    OJO_DER_INT,
    OJO_IZQ_EXT,
    OJO_IZQ_INT,
    PARPADO_DER_INF,
    PARPADO_DER_SUP,
    PARPADO_IZQ_INF,
    PARPADO_IZQ_SUP,
)
from neuroscan_cv.landmarks.tabla import TablaPuntos


@dataclass
class PosicionOcular:
    t_s: np.ndarray
    h_der: np.ndarray
    v_der: np.ndarray
    h_izq: np.ndarray
    v_izq: np.ndarray
    apertura_der: np.ndarray
    apertura_izq: np.ndarray
    ancho_ojo_px: np.ndarray  # promedio de ambos ojos, para control de calidad

    @property
    def h(self) -> np.ndarray:
        """Promedio de ambos ojos (ignora NaN de un solo ojo)."""
        return _media_nan(self.h_der, self.h_izq)

    @property
    def v(self) -> np.ndarray:
        return _media_nan(self.v_der, self.v_izq)

    @property
    def apertura(self) -> np.ndarray:
        return _media_nan(self.apertura_der, self.apertura_izq)


def _media_nan(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    pila = np.vstack([a, b])
    n = np.sum(np.isfinite(pila), axis=0)
    s = np.nansum(pila, axis=0)
    out = np.full(a.shape, np.nan)
    ok = n > 0
    out[ok] = s[ok] / n[ok]
    return out


def _proyectar(
    iris: np.ndarray, esquina_izq_img: np.ndarray, esquina_der_img: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Proyecta el iris sobre el eje del ojo. Entradas (N, 2) en píxeles."""
    eje = esquina_der_img - esquina_izq_img
    ancho = np.linalg.norm(eje, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        u = eje / ancho[:, None]
    n_abajo = np.stack([-u[:, 1], u[:, 0]], axis=1)  # perpendicular; en imagen y crece hacia abajo
    centro = 0.5 * (esquina_izq_img + esquina_der_img)
    d = iris - centro
    with np.errstate(invalid="ignore", divide="ignore"):
        h = np.sum(d * u, axis=1) / ancho
        v = -np.sum(d * n_abajo, axis=1) / ancho  # positivo hacia arriba
    return h, v, ancho


def posicion_relativa(cara: TablaPuntos, espejo: bool = False) -> PosicionOcular:
    """Posición relativa de cada iris y apertura de cada ojo, cuadro por cuadro."""
    if cara.modelo != "cara":
        raise ValueError("Se necesita la tabla de cara (Face Landmarker).")
    p = cara.puntos[:, 0, :, :2].copy()
    if espejo:
        p[..., 0] = cara.ancho - p[..., 0]
    # Esquinas de cada ojo ordenadas de izquierda a derecha de la imagen
    der_a, der_b = p[:, OJO_DER_EXT], p[:, OJO_DER_INT]
    izq_a, izq_b = p[:, OJO_IZQ_INT], p[:, OJO_IZQ_EXT]
    if espejo:  # tras invertir x, el orden izquierda/derecha de cada par se invierte
        der_a, der_b = der_b, der_a
        izq_a, izq_b = izq_b, izq_a
    centro_der = 0.5 * (der_a + der_b)
    centro_izq = 0.5 * (izq_a + izq_b)
    iris1, iris2 = p[:, IRIS_A[0]], p[:, IRIS_B[0]]
    # Asignar cada iris al ojo más cercano (no depender del orden de índices)
    d11 = np.linalg.norm(iris1 - centro_der, axis=1) + np.linalg.norm(iris2 - centro_izq, axis=1)
    d12 = np.linalg.norm(iris2 - centro_der, axis=1) + np.linalg.norm(iris1 - centro_izq, axis=1)
    swap = d12 < d11
    iris_der = np.where(swap[:, None], iris2, iris1)
    iris_izq = np.where(swap[:, None], iris1, iris2)

    h_d, v_d, w_d = _proyectar(iris_der, der_a, der_b)
    h_i, v_i, w_i = _proyectar(iris_izq, izq_a, izq_b)
    with np.errstate(invalid="ignore", divide="ignore"):
        ap_d = np.linalg.norm(p[:, PARPADO_DER_SUP] - p[:, PARPADO_DER_INF], axis=1) / w_d
        ap_i = np.linalg.norm(p[:, PARPADO_IZQ_SUP] - p[:, PARPADO_IZQ_INF], axis=1) / w_i
    return PosicionOcular(
        t_s=cara.t_s.copy(),
        h_der=h_d,
        v_der=v_d,
        h_izq=h_i,
        v_izq=v_i,
        apertura_der=ap_d,
        apertura_izq=ap_i,
        ancho_ojo_px=_media_nan(w_d, w_i),
    )


# Apertura (alto / ancho del ojo) por debajo de la cual el ojo cuenta como cerrado sin importar
# la mediana. PROPUESTA sin calibrar: en rostros simulados los cerrados dan 0.03-0.05 y los
# abiertos 0.28-0.43. Es baja a propósito, para no rechazar ojos pequeños o párpados caídos.
APERTURA_OJO_MIN = 0.12


def parpadeos(apertura: np.ndarray, fraccion: float = 0.5, margen: int = 2) -> np.ndarray:
    """Máscara de cuadros con parpadeo (o ojo cerrado) que se excluyen.

    Umbral relativo: apertura < ``fraccion`` x mediana de la apertura de la captura
    (propuesta; equivale en espíritu al umbral de EAR de Soukupová y Čech 2016, pero
    relativo a cada persona). Se dilata ``margen`` cuadros a cada lado porque el iris
    se estima mal al cerrar y abrir el párpado.

    Además hay un mínimo absoluto, ``APERTURA_OJO_MIN``: si los ojos están cerrados más de la
    mitad de la captura, la mediana es la de un ojo cerrado y el umbral relativo no los nota.
    """
    a = np.asarray(apertura, dtype=float)
    med = np.nanmedian(a) if np.any(np.isfinite(a)) else np.nan
    cerrado = ~np.isfinite(a) | (a < np.fmax(fraccion * med, APERTURA_OJO_MIN))
    if margen > 0 and cerrado.any():
        k = np.ones(2 * margen + 1)
        cerrado = np.convolve(cerrado.astype(float), k, mode="same") > 0
    return cerrado


def pose_cabeza(matriz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Guiñada, cabeceo y alabeo (grados) desde la matriz 4x4 de MediaPipe.

    Se normalizan las columnas de la parte 3x3 para quitar escala y se usa la
    descomposición Z-Y-X: cabeceo = atan2(R21, R22), guiñada = asin(-R20),
    alabeo = atan2(R10, R00). El signo exacto no importa para la compensación porque
    los coeficientes se aprenden por regresión.
    """
    m = np.asarray(matriz, dtype=float)
    r = m[:, :3, :3]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = r / np.linalg.norm(r, axis=1, keepdims=True)
    guinada = np.degrees(np.arcsin(np.clip(-r[:, 2, 0], -1, 1)))
    cabeceo = np.degrees(np.arctan2(r[:, 2, 1], r[:, 2, 2]))
    alabeo = np.degrees(np.arctan2(r[:, 1, 0], r[:, 0, 0]))
    return guinada, cabeceo, alabeo


@dataclass(frozen=True)
class CompensacionCabeza:
    coef_guinada: float
    coef_cabeceo: float
    ref_guinada: float
    ref_cabeceo: float

    def aplicar(self, senal: np.ndarray, guinada: np.ndarray, cabeceo: np.ndarray) -> np.ndarray:
        return (
            senal
            - self.coef_guinada * (guinada - self.ref_guinada)
            - self.coef_cabeceo * (cabeceo - self.ref_cabeceo)
        )


def ajustar_compensacion(
    senal: np.ndarray,
    guinada: np.ndarray,
    cabeceo: np.ndarray,
    mascara: np.ndarray,
    std_minima_grados: float = 0.5,
) -> CompensacionCabeza:
    """Regresión lineal senal ~ a + b*guiñada + c*cabeceo en los cuadros de ``mascara``.

    ``mascara`` debe marcar cuadros en los que la mirada está fija sobre un punto
    (los primeros segundos de fijación). Si la cabeza casi no se movió (desviación
    estándar < ``std_minima_grados``), ese coeficiente queda en 0 para no inventar una
    corrección mal condicionada.
    """
    ok = mascara & np.isfinite(senal) & np.isfinite(guinada) & np.isfinite(cabeceo)
    if ok.sum() < 10:
        return CompensacionCabeza(0.0, 0.0, 0.0, 0.0)
    y, g, c = senal[ok], guinada[ok], cabeceo[ok]
    ref_g, ref_c = float(np.median(g)), float(np.median(c))
    cols = [np.ones_like(y)]
    usa_g = np.std(g) >= std_minima_grados
    usa_c = np.std(c) >= std_minima_grados
    if usa_g:
        cols.append(g - ref_g)
    if usa_c:
        cols.append(c - ref_c)
    beta, *_ = np.linalg.lstsq(np.column_stack(cols), y, rcond=None)
    i = 1
    bg = bc = 0.0
    if usa_g:
        bg = float(beta[i])
        i += 1
    if usa_c:
        bc = float(beta[i])
    return CompensacionCabeza(bg, bc, ref_g, ref_c)
