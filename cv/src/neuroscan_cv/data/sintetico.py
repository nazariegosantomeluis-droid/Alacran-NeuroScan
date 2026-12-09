"""Generador de trayectorias oculares SINTÉTICAS con verdad de referencia conocida.

TODO LO QUE SALE DE AQUÍ ES SINTÉTICO. Sirve para desarrollar y probar el código
mientras llegan los clips del avatar, el fantoma y los voluntarios. Ningún resultado
calculado con estos datos debe presentarse como desempeño real.

Supuestos del modelo (documentados para poder cuestionarlos):
- Secuencia principal: duración (ms) ≈ 2.2·A + 21 (Carpenter 1988, "Movements of the
  Eyes"), perfil de posición de mínimo jerk 10τ³ - 15τ⁴ + 6τ⁵.
- Se simula a 1000 Hz y se muestrea en el instante de cada cuadro de la cámara.
- Ruido del rastreo: gaussiano blanco con desviación ``ruido_deg`` (por defecto 0.3 °),
  un valor supuesto para el temblor de MediaPipe, a medir con el fantoma.
- Proyección a la imagen: desplazamiento del iris = 0.4·ancho_ojo·sin(ángulo), que sale
  de un radio de globo ocular de ~12 mm y un ancho de hendidura palpebral de ~30 mm.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from neuroscan_cv.landmarks import (
    OJO_DER_EXT,
    OJO_DER_INT,
    OJO_IZQ_EXT,
    OJO_IZQ_INT,
    PARPADO_DER_INF,
    PARPADO_DER_SUP,
    PARPADO_IZQ_INF,
    PARPADO_IZQ_SUP,
    PUNTOS_ESTABLES,
)
from neuroscan_cv.landmarks.tabla import TablaPuntos

if TYPE_CHECKING:
    import pandas as pd

FS_SIM = 1000.0
GANANCIA_IRIS = 0.4  # fracción del ancho del ojo por unidad de sin(ángulo)

TIPOS = (
    "fijacion",
    "persecucion_h",
    "persecucion_v",
    "sacadas",
    "nistagmo",
    "opsoclono",
    "swj",
)


@dataclass
class EventoVerdad:
    t_inicio: float
    t_fin: float
    dx: float
    dy: float
    intrusion: bool

    @property
    def amplitud(self) -> float:
        return float(np.hypot(self.dx, self.dy))

    @property
    def direccion(self) -> float:
        return float(np.arctan2(self.dy, self.dx))


@dataclass
class ClipSintetico:
    tipo: str
    semilla: int
    fps: float
    t_s: np.ndarray  # tiempos de cuadro
    ojo_x: np.ndarray  # mirada verdadera (grados), sin ruido
    ojo_y: np.ndarray
    medido_x: np.ndarray  # con ruido (lo que "vería" el rastreador)
    medido_y: np.ndarray
    estimulo_x: np.ndarray
    estimulo_y: np.ndarray
    cabeza_guinada: np.ndarray  # grados
    eventos: list[EventoVerdad] = field(default_factory=list)
    sintetico: bool = True

    @property
    def intrusiones(self) -> list[EventoVerdad]:
        return [e for e in self.eventos if e.intrusion]


def _perfil(tau: np.ndarray) -> np.ndarray:
    tau = np.clip(tau, 0, 1)
    return 10 * tau**3 - 15 * tau**4 + 6 * tau**5


def duracion_sacada_s(amplitud_deg: float) -> float:
    return (2.2 * amplitud_deg + 21.0) / 1000.0


class _Sim:
    def __init__(self, duracion_s: float):
        self.t = np.arange(int(round(duracion_s * FS_SIM))) / FS_SIM
        self.x = np.zeros_like(self.t)
        self.y = np.zeros_like(self.t)
        self.eventos: list[EventoVerdad] = []

    def sacada(self, t0: float, dx: float, dy: float, intrusion: bool) -> float:
        d = duracion_sacada_s(float(np.hypot(dx, dy)))
        p = _perfil((self.t - t0) / d)
        self.x += dx * p
        self.y += dy * p
        self.eventos.append(EventoVerdad(t0, t0 + d, dx, dy, intrusion))
        return t0 + d


def generar(
    tipo: str,
    semilla: int = 0,
    duracion_s: float = 20.0,
    fps: float = 60.0,
    ruido_deg: float = 0.3,
    amplitud_deg: float = 5.0,
    frecuencia_hz: float = 0.3,
    tasa_eventos_hz: float = 0.5,
    mov_cabeza_deg: float = 0.0,
    jitter_cuadros: float = 0.0,
) -> ClipSintetico:
    """Genera un clip sintético del tipo indicado (ver ``TIPOS``)."""
    if tipo not in TIPOS:
        raise ValueError(f"tipo debe ser uno de {TIPOS}")
    rng = np.random.default_rng(semilla)
    sim = _Sim(duracion_s)
    t = sim.t
    ex = np.zeros_like(t)
    ey = np.zeros_like(t)

    if tipo in ("persecucion_h", "persecucion_v"):
        s = amplitud_deg * np.sin(2 * np.pi * frecuencia_hz * t)
        if tipo == "persecucion_h":
            ex, sim.x = s, s.copy()
        else:
            ey, sim.y = s, s.copy()
    elif tipo == "sacadas":
        # saltos del estímulo cada 1.5 s entre posiciones de ±amplitud/2; el ojo los
        # sigue con latencia de 200 ms (sacadas pedidas, NO intrusiones)
        pos = 0.0
        tk = 1.0
        signo = 1.0
        while tk + 1.0 < duracion_s:
            nuevo = signo * amplitud_deg / 2
            ex[t >= tk] = nuevo
            sim.sacada(tk + 0.2, nuevo - pos, 0.0, intrusion=False)
            pos = nuevo
            signo = -signo
            tk += 1.5
    elif tipo == "nistagmo":
        # nistagmo en resorte horizontal: deriva lenta a la izquierda y fase rápida a la
        # derecha. Las fases rápidas cuentan como intrusiones (no las pidió el estímulo)
        vel_lenta = amplitud_deg * frecuencia_hz * 2
        periodo = 1.0 / max(tasa_eventos_hz * 2, 0.1)
        tk = 0.3
        while tk < duracion_s:
            fin = min(tk + periodo, duracion_s)
            m = (t >= tk) & (t < fin)
            sim.x[m] -= vel_lenta * (t[m] - tk)
            sim.x[t >= fin] -= vel_lenta * (fin - tk)
            if fin + 0.1 < duracion_s:
                sim.sacada(fin, vel_lenta * (fin - tk), 0.0, intrusion=True)
            tk = fin + duracion_saccada_segura(vel_lenta * (fin - tk))
    elif tipo == "opsoclono":
        # ráfagas de sacadas espalda con espalda en direcciones aleatorias
        tk = 0.5
        while tk < duracion_s - 1.0:
            n = int(rng.integers(3, 7))
            pos_r = np.zeros(2)
            for _ in range(n):
                ang = rng.uniform(0, 2 * np.pi)
                a = amplitud_deg * rng.uniform(0.6, 1.0)
                destino = np.array([np.cos(ang), np.sin(ang)]) * a / 2
                d = destino - pos_r
                tk = sim.sacada(tk, float(d[0]), float(d[1]), intrusion=True) + 0.005
                pos_r = destino
            d = -pos_r
            tk = sim.sacada(tk, float(d[0]), float(d[1]), intrusion=True)
            tk += rng.exponential(1.0 / tasa_eventos_hz) + 0.3
    elif tipo == "swj":
        tk = 0.5
        while tk < duracion_s - 1.0:
            ang = rng.choice([0.0, np.pi]) + rng.normal(0, 0.15)
            a = amplitud_deg * rng.uniform(0.7, 1.0)
            dx, dy = a * np.cos(ang), a * np.sin(ang)
            fin = sim.sacada(tk, dx, dy, intrusion=True)
            sim.sacada(fin + rng.uniform(0.15, 0.35), -dx, -dy, intrusion=True)
            tk = fin + 0.5 + rng.exponential(1.0 / tasa_eventos_hz)
    # "fijacion": el ojo queda en 0 (solo ruido)

    # Movimiento de cabeza (guiñada); la mirada no cambia (reflejo vestíbulo-ocular)
    cabeza = mov_cabeza_deg * np.sin(2 * np.pi * 0.2 * t + rng.uniform(0, 2 * np.pi))

    # Tiempos de cuadro reales (con jitter opcional) y muestreo
    n_cuadros = int(np.floor(duracion_s * fps))
    tc = np.arange(n_cuadros) / fps
    if jitter_cuadros > 0:
        tc = tc + rng.normal(0, jitter_cuadros / fps, n_cuadros)
        tc = np.sort(np.clip(tc, 0, duracion_s - 1e-3))
        tc = np.maximum.accumulate(tc + np.arange(n_cuadros) * 1e-9)
    idx = np.clip(np.round(tc * FS_SIM).astype(int), 0, len(t) - 1)
    ox, oy = sim.x[idx], sim.y[idx]
    return ClipSintetico(
        tipo=tipo,
        semilla=semilla,
        fps=fps,
        t_s=tc,
        ojo_x=ox,
        ojo_y=oy,
        medido_x=ox + rng.normal(0, ruido_deg, n_cuadros),
        medido_y=oy + rng.normal(0, ruido_deg, n_cuadros),
        estimulo_x=ex[idx],
        estimulo_y=ey[idx],
        cabeza_guinada=cabeza[idx],
        eventos=sim.eventos,
    )


def duracion_saccada_segura(a: float) -> float:
    return duracion_sacada_s(abs(a)) + 0.01


# --------------------------------------------------------------------------- puntos faciales
def a_tabla_cara(
    clip: ClipSintetico,
    ancho: int = 720,
    alto: int = 1280,
    ancho_ojo_px: float = 60.0,
    ruido_px: float = 0.0,
    semilla: int = 0,
) -> TablaPuntos:
    """Convierte un clip sintético en una tabla de 478 puntos como la de MediaPipe.

    Solo se llenan los puntos que usa el pipeline (esquinas, párpados, iris y puntos
    estables). El iris refleja la posición del ojo DENTRO de la cabeza: mirada menos
    guiñada de cabeza. La matriz 4x4 lleva la guiñada para que la compensación pueda
    aprenderla. Los puntos medidos usan ``medido_x/y`` (con ruido).
    """
    rng = np.random.default_rng(semilla)
    n = len(clip.t_s)
    p = np.full((n, 1, 478, 3), np.nan)
    cx, cy = ancho / 2, alto * 0.4
    sep = 1.6 * ancho_ojo_px  # distancia entre centros de los ojos
    w = ancho_ojo_px
    for centro_x, (a_idx, b_idx), (sup, inf), iris in (
        (cx - sep / 2, (OJO_DER_EXT, OJO_DER_INT), (PARPADO_DER_SUP, PARPADO_DER_INF), 468),
        (cx + sep / 2, (OJO_IZQ_INT, OJO_IZQ_EXT), (PARPADO_IZQ_SUP, PARPADO_IZQ_INF), 473),
    ):
        p[:, 0, a_idx, :2] = [centro_x - w / 2, cy]
        p[:, 0, b_idx, :2] = [centro_x + w / 2, cy]
        p[:, 0, sup, :2] = [centro_x, cy - 0.15 * w]
        p[:, 0, inf, :2] = [centro_x, cy + 0.15 * w]
        en_cabeza_x = clip.medido_x - clip.cabeza_guinada
        dx = GANANCIA_IRIS * w * np.sin(np.radians(en_cabeza_x))
        dy = -GANANCIA_IRIS * w * np.sin(np.radians(clip.medido_y))  # y de imagen hacia abajo
        p[:, 0, iris, 0] = centro_x + dx
        p[:, 0, iris, 1] = cy + dy
    for k, (ox, oy) in zip(
        PUNTOS_ESTABLES, [(0, 0), (0, -10), (0, 20), (0, -80), (0, 160)], strict=True
    ):
        p[:, 0, k, :2] = [cx + ox, cy + oy]
    p[..., 2] = 0.0
    if ruido_px > 0:
        p[..., :2] += rng.normal(0, ruido_px, p[..., :2].shape)
    g = np.radians(clip.cabeza_guinada)
    m = np.tile(np.eye(4), (n, 1, 1))
    # rotación sobre el eje y: R20 = -sin(guiñada) => asin(-R20) = guiñada
    m[:, 0, 0] = np.cos(g)
    m[:, 0, 2] = np.sin(g)
    m[:, 2, 0] = -np.sin(g)
    m[:, 2, 2] = np.cos(g)
    return TablaPuntos(
        modelo="cara",
        t_s=clip.t_s.copy(),
        puntos=p,
        presente=np.ones((n, 1), dtype=bool),
        ancho=ancho,
        alto=alto,
        blendshapes=np.zeros((n, 52)),
        nombres_blendshapes=[f"bs{j}" for j in range(52)],
        matriz=m,
        version_modelo="sintetico",
    )


# --------------------------------------------------------------------------- protocolo guiado
def concatenar(
    clips: list[ClipSintetico], bloques: list[str]
) -> tuple[ClipSintetico, pd.DataFrame]:
    """Une clips (mismo fps) uno tras otro y devuelve el clip y el CSV de estímulo.

    El CSV de estímulo tiene las columnas que espera el pipeline: t_s, x_deg, y_deg,
    bloque. Los eventos de verdad se desplazan al tiempo global.
    """
    import pandas as pd

    if len(clips) != len(bloques):
        raise ValueError("Un bloque por clip.")
    fps = clips[0].fps
    partes_t, eventos = [], []
    desfase = 0.0
    for c in clips:
        if c.fps != fps:
            raise ValueError("Todos los clips deben tener el mismo fps.")
        partes_t.append(c.t_s + desfase)
        for e in c.eventos:
            eventos.append(
                EventoVerdad(e.t_inicio + desfase, e.t_fin + desfase, e.dx, e.dy, e.intrusion)
            )
        desfase = partes_t[-1][-1] + 1.0 / fps

    def cat(attr: str) -> np.ndarray:
        return np.concatenate([getattr(c, attr) for c in clips])

    clip = ClipSintetico(
        tipo="+".join(c.tipo for c in clips),
        semilla=clips[0].semilla,
        fps=fps,
        t_s=np.concatenate(partes_t),
        ojo_x=cat("ojo_x"),
        ojo_y=cat("ojo_y"),
        medido_x=cat("medido_x"),
        medido_y=cat("medido_y"),
        estimulo_x=cat("estimulo_x"),
        estimulo_y=cat("estimulo_y"),
        cabeza_guinada=cat("cabeza_guinada"),
        eventos=eventos,
    )
    estimulo = pd.DataFrame(
        {
            "t_s": clip.t_s,
            "x_deg": clip.estimulo_x,
            "y_deg": clip.estimulo_y,
            "bloque": np.concatenate(
                [[b] * len(c.t_s) for c, b in zip(clips, bloques, strict=True)]
            ),
        }
    )
    return clip, estimulo


def protocolo_guiado(
    patron_fijacion: str = "fijacion",
    semilla: int = 0,
    fps: float = 60.0,
    ruido_deg: float = 0.3,
    amplitud_deg: float = 5.0,
    mov_cabeza_deg: float = 0.0,
    duracion_fijacion_s: float = 30.0,
) -> tuple[ClipSintetico, pd.DataFrame]:
    """Protocolo guiado SINTÉTICO: fijación (con el patrón indicado), persecución
    horizontal y persecución vertical (20 s cada una, 10 ° a 0.3 Hz)."""
    kw = dict(fps=fps, ruido_deg=ruido_deg, mov_cabeza_deg=mov_cabeza_deg)
    fij = generar(patron_fijacion, semilla, duracion_fijacion_s, amplitud_deg=amplitud_deg, **kw)
    if patron_fijacion != "fijacion":
        fij.estimulo_x[:] = 0.0
        fij.estimulo_y[:] = 0.0
    ph = generar("persecucion_h", semilla + 1, 20.0, amplitud_deg=10.0, frecuencia_hz=0.3, **kw)
    pv = generar("persecucion_v", semilla + 2, 20.0, amplitud_deg=10.0, frecuencia_hz=0.3, **kw)
    return concatenar([fij, ph, pv], ["fijacion", "persecucion_h", "persecucion_v"])
