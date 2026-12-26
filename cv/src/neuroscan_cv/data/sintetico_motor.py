"""Capturas motoras SINTÉTICAS con verdad conocida: toques de dedos y actividad.

NO son datos reales. Los movimientos y el ruido son supuestos: el temblor del detector es
blanco e independiente por punto, y las pérdidas de la mano ocurren al azar. Sirven para
medir cuánto se equivoca el código cuando la respuesta se conoce exactamente.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neuroscan_cv.landmarks.tabla import TablaPuntos
from neuroscan_cv.motor.activity import PUNTOS_ACTIVIDAD

MANO_PX = 100.0  # muñeca (0) a base del dedo medio (9)
HOMBROS_PX = 120.0


@dataclass(frozen=True)
class CapturaToques:
    manos: TablaPuntos
    t_toques: np.ndarray  # instantes verdaderos de contacto
    decremento: float  # cambio relativo de amplitud, del primer al último toque
    estado: str  # estado que debería reportar el motor


@dataclass(frozen=True)
class CapturaActividad:
    cuerpo: TablaPuntos
    indice: float  # mediana de la velocidad verdadera, en anchos de hombro/s
    porcentaje: float  # % del tiempo con velocidad verdadera sobre el umbral
    estado: str


def _tiempos(dur_s: float, fps: float, perdidos: float, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(int(round(dur_s * fps))) / fps
    if perdidos <= 0:
        return t
    quedan = rng.random(len(t)) >= perdidos
    quedan[[0, -1]] = True
    return t[quedan]


def _ausencias(
    t: np.ndarray, fraccion: float, hueco_s: float, rng: np.random.Generator
) -> np.ndarray:
    """Máscara de cuadros sin detección: huecos de ``hueco_s`` hasta cubrir ``fraccion``."""
    fuera = np.zeros(len(t), dtype=bool)
    if fraccion >= 1:
        return ~fuera
    while fuera.mean() < fraccion:
        a = rng.uniform(t[0], t[-1])
        fuera |= (t >= a) & (t < a + hueco_s)
    return fuera


def generar_toques(
    semilla: int,
    fps: float = 60.0,
    dur_s: float = 15.0,
    frecuencia_hz: float = 3.0,
    cv: float = 0.08,
    decremento: float = 0.0,
    ruido_px: float = 1.0,
    perdidos: float = 0.0,
    fuera: float = 0.0,
    hueco_s: float = 0.5,
    quieta: bool = False,
) -> CapturaToques:
    """Mano a 100 px que abre y cierra pulgar e índice.

    ``perdidos``: fracción de cuadros que la cámara no grabó. ``fuera``: fracción de cuadros
    en que no se detecta la mano, en huecos de ``hueco_s``. ``quieta``: sin toques.
    """
    rng = np.random.default_rng(semilla)
    t = _tiempos(dur_s, fps, perdidos, rng)
    toques = np.array([])
    apertura = np.full(len(t), 0.6)
    if not quieta:
        n = int((dur_s - 1.0) * frecuencia_hz) + 1
        intervalos = np.clip(rng.normal(1.0, cv, n), 0.6, 1.4) / frecuencia_hz
        toques = 0.5 + np.concatenate([[0.0], np.cumsum(intervalos)])
        toques = toques[toques <= dur_s - 0.5]
        # fase entera en cada toque; la mano parte y termina abierta
        nodos = np.concatenate(
            [[toques[0] - 0.5 / frecuencia_hz], toques, [toques[-1] + 0.5 / frecuencia_hz]]
        )
        fase = np.concatenate([[0.5], np.arange(1, len(toques) + 1), [len(toques) + 0.5]])
        envolvente = np.interp(t, [toques[0], toques[-1]], [1.0, 1.0 + decremento])
        cierre = 0.5 + 0.5 * np.cos(2 * np.pi * np.interp(t, nodos, fase))
        apertura = 0.05 + 0.9 * envolvente * (1.0 - cierre)
    p = np.full((len(t), 2, 21, 3), np.nan)
    p[:, 0] = 0.0
    p[:, 0, 0, :2] = (300, 400)
    p[:, 0, 9, :2] = (300, 400 - MANO_PX)
    p[:, 0, 4, :2] = (260, 280)
    p[:, 0, 8, 0] = 260 + MANO_PX * apertura
    p[:, 0, 8, 1] = 280
    p[:, 0, :, :2] += rng.normal(0, ruido_px, (len(t), 21, 2))
    presente = np.zeros((len(t), 2), dtype=bool)
    presente[:, 0] = ~_ausencias(t, fuera, hueco_s, rng)
    p[~presente] = np.nan
    pct = 100 * presente[:, 0].mean()
    estado = "mano_perdida" if pct < 70 else ("sin_toques" if quieta else "ok")
    return CapturaToques(TablaPuntos("manos", t, p, presente, 640, 480), toques, decremento, estado)


def generar_actividad(
    semilla: int,
    fps: float = 30.0,
    dur_s: float = 30.0,
    velocidad: float = 0.0,
    fraccion_activa: float = 1.0,
    ruido_px: float = 1.0,
    perdidos: float = 0.0,
    piernas: bool = False,
    hombros_visibles: float = 1.0,
    umbral: float = 0.5,
) -> CapturaActividad:
    """Cuerpo cuyos puntos visibles van y vienen a ``velocidad`` anchos de hombro/s.

    El movimiento es un vaivén (onda triangular de 1 s por sentido) durante la primera
    ``fraccion_activa`` de la captura. Los puntos no visibles saltan sin sentido, como los
    que inventa MediaPipe.
    """
    rng = np.random.default_rng(semilla)
    t = _tiempos(dur_s, fps, perdidos, rng)
    corte = fraccion_activa * dur_s
    fase = np.minimum(t, corte) % 2.0
    x = velocidad * HOMBROS_PX * np.where(fase < 1.0, fase, 2.0 - fase)
    p = np.zeros((len(t), 1, 33, 3))
    vis = np.full((len(t), 1, 33), 0.99)
    p[:, 0, 11, :2] = (400, 200)
    p[:, 0, 12, :2] = (400 - HOMBROS_PX, 200)
    for k in PUNTOS_ACTIVIDAD:
        p[:, 0, k, 0] = 300 + x
        p[:, 0, k, 1] = 100 + 10 * k
    p[:, 0, :, :2] += rng.normal(0, ruido_px, (len(t), 33, 2))
    if not piernas:
        p[:, 0, 25:29, :2] = rng.uniform(0, 480, (len(t), 4, 2))
        vis[:, 0, 25:29] = 0.1
    ve = rng.random(len(t)) < hombros_visibles
    vis[~ve] = 0.1
    v_real = np.where(t[:-1] < corte, velocidad, 0.0)
    return CapturaActividad(
        TablaPuntos("cuerpo", t, p, np.ones((len(t), 1), bool), 640, 480, visibilidad=vis),
        float(np.median(v_real)),
        float(100 * np.mean(v_real > umbral)),
        "ok" if hombros_visibles > 0 else "pose_perdida",
    )
