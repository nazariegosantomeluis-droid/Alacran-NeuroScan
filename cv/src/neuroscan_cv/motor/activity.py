"""Actividad motora global con MediaPipe Pose Landmarker (modo pasivo).

Velocidad de nariz (0), codos (13, 14), muñecas (15, 16), rodillas (25, 26) y tobillos
(27, 28), dividida entre el ancho de hombros (11-12) para quitar el efecto de la
distancia. Índice de actividad = mediana en el tiempo de la mediana entre puntos de la
velocidad normalizada (anchos de hombro por segundo). Porcentaje en movimiento =
fracción de cuadros con velocidad sobre ``umbral`` (propuesta: 0.5 anchos/s, a ajustar
con voluntarios).

Cambios respecto a la primera versión (ver ``docs/decisiones/0002-pose-puntos-visibles.md``):

- **Solo puntos visibles.** MediaPipe devuelve siempre los 33 puntos, aunque rodillas y
  tobillos estén fuera del cuadro; sin filtrar por visibilidad esos puntos "inventados"
  saltan de un cuadro a otro y suman velocidad falsa.
- **Suavizado antes de derivar.** El temblor del detector (1-2 px) al derivar parece
  movimiento: una persona quieta daba ~0.4 anchos/s, cerca del umbral de 0.5.
  Se suaviza cada coordenada con Savitzky-Golay (orden 2, ventana ``ventana_s``) por
  tramos visibles; con ``ventana_s=0`` no se suaviza (comportamiento anterior).
- **Mínimo de puntos.** Un cuadro solo cuenta si tiene velocidad en al menos
  ``min_puntos`` puntos. Si faltan los hombros o quedan pocos cuadros válidos, el
  resultado es ``estado="pose_perdida"`` y no se inventa un número.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from neuroscan_cv.landmarks.tabla import TablaPuntos
from neuroscan_cv.ocular.filters import savgol

PUNTOS_ACTIVIDAD = (0, 13, 14, 15, 16, 25, 26, 27, 28)
# Nombres estables para el JSON, en el mismo orden (izquierda y derecha del paciente).
NOMBRES_PUNTOS = (
    "nariz",
    "codo_izq",
    "codo_der",
    "muneca_izq",
    "muneca_der",
    "rodilla_izq",
    "rodilla_der",
    "tobillo_izq",
    "tobillo_der",
)
HOMBRO_IZQ, HOMBRO_DER = 11, 12

# Propuestas de partida, a calibrar con video de una persona quieta.
VISIBILIDAD_MIN = 0.5
MIN_PUNTOS = 3
VENTANA_SUAVIZADO_S = 0.2
PCT_CUADROS_VALIDOS_MIN = 70.0


@dataclass(frozen=True)
class ResultadoActividad:
    indice_actividad: float
    porcentaje_en_movimiento: float
    velocidad_por_cuadro: np.ndarray
    estado: str = "ok"  # "ok" | "pose_perdida"
    pct_cuadros_validos: float = float("nan")
    n_puntos_medio: float = float("nan")  # puntos usados por cuadro válido, en promedio
    # fracción de los cuadros válidos en que se usó cada punto; suma = n_puntos_medio
    cobertura_puntos: dict[str, float] = field(default_factory=dict)


def _perdida(n: int, pct: float = float("nan")) -> ResultadoActividad:
    return ResultadoActividad(
        float("nan"), float("nan"), np.full(max(n - 1, 0), np.nan), "pose_perdida", pct
    )


def analizar(
    cuerpo: TablaPuntos,
    umbral: float = 0.5,
    visibilidad_min: float = VISIBILIDAD_MIN,
    min_puntos: int = MIN_PUNTOS,
    ventana_s: float = VENTANA_SUAVIZADO_S,
    pct_validos_min: float = PCT_CUADROS_VALIDOS_MIN,
) -> ResultadoActividad:
    n = cuerpo.n
    if n < 3:
        return _perdida(n)
    p = cuerpo.puntos[:, 0, :, :2]
    vis = cuerpo.puntos_visibles(visibilidad_min)[:, 0, :]  # (N, K)
    t = cuerpo.t_s
    dt = np.diff(t)
    fs = float(1.0 / np.median(dt))

    # Escala: ancho de hombros, solo en cuadros donde se ven los dos.
    ambos = vis[:, HOMBRO_IZQ] & vis[:, HOMBRO_DER]
    if not ambos.any():
        return _perdida(n, 0.0)
    hombros = np.linalg.norm(p[ambos, HOMBRO_IZQ] - p[ambos, HOMBRO_DER], axis=1)
    escala = float(np.median(hombros))
    if not np.isfinite(escala) or escala <= 0:
        return _perdida(n, 0.0)

    # Suavizado por punto y eje, solo sobre tramos visibles.
    ps = np.full((n, len(PUNTOS_ACTIVIDAD), 2), np.nan)
    for j, k in enumerate(PUNTOS_ACTIVIDAD):
        for eje in (0, 1):
            x = np.where(vis[:, k], p[:, k, eje], np.nan)
            ps[:, j, eje] = savgol(x, fs, ventana_s, 2, 0)

    d = np.linalg.norm(np.diff(ps, axis=0), axis=2)  # (N-1, P): NaN si falta un extremo
    vel = d / dt[:, None] / escala
    con_vel = np.isfinite(vel)
    n_ok = con_vel.sum(axis=1)
    suficiente = n_ok >= min_puntos
    v_cuadro = np.full(n - 1, np.nan)
    if suficiente.any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            v_cuadro[suficiente] = np.nanmedian(vel[suficiente], axis=1)
    pct = float(100 * suficiente.mean())
    if pct < pct_validos_min:
        return _perdida(n, pct)
    ok = np.isfinite(v_cuadro)
    return ResultadoActividad(
        indice_actividad=float(np.median(v_cuadro[ok])),
        porcentaje_en_movimiento=float(100 * np.mean(v_cuadro[ok] > umbral)),
        velocidad_por_cuadro=v_cuadro,
        estado="ok",
        pct_cuadros_validos=pct,
        n_puntos_medio=float(n_ok[suficiente].mean()),
        cobertura_puntos={
            nombre: float(f)
            for nombre, f in zip(NOMBRES_PUNTOS, con_vel[suficiente].mean(axis=0), strict=True)
        },
    )
