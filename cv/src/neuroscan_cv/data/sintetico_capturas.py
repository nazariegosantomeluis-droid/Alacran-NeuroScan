"""Capturas SIMULADAS para el control de calidad: imágenes dibujadas, características medidas.

NO son datos reales. A diferencia de ``sintetico_calidad`` (que inventa el valor de cada
característica), aquí se dibuja el rostro de cada "persona", se degrada la imagen con
``quality.augment`` y las diez características las calcula el mismo código que usa la app
(``caracteristicas_cuadro`` y ``resumen_captura``).

Lo que sigue siendo SUPUESTO: el dibujo del rostro, los puntos faciales (salen de la
geometría dibujada más un temblor; no se corre MediaPipe) y los rangos de ``DEGRADACIONES``,
que definen qué es una captura buena o mala. Una captura es mala si tiene al menos un defecto
fuerte; las buenas también traen defectos leves. No hay casos intermedios: los rangos leve y
fuerte están separados a propósito, así que el problema es más fácil que el real.
"""

from __future__ import annotations

import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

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
    PUNTOS_ESTABLES,
)
from neuroscan_cv.landmarks.tabla import TablaPuntos
from neuroscan_cv.quality import augment
from neuroscan_cv.quality.features import NOMBRES, caracteristicas_cuadro, resumen_captura

ANCHO, ALTO = 640, 480

# nombre: (rango leve, rango fuerte). Las medidas "/d" son fracciones de la distancia entre
# las esquinas externas de los ojos, para que no dependan de qué tan cerca está el rostro.
DEGRADACIONES: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "oscuro": ((0.65, 1.0), (0.08, 0.25)),  # factor de luz
    "contraluz": ((0.0, 0.2), (0.7, 1.0)),  # intensidad
    "desenfoque": ((0.0, 0.006), (0.02, 0.05)),  # sigma/d
    "movimiento": ((0.0, 0.015), (0.10, 0.25)),  # largo/d
    "fuera_de_cuadro": ((0.0, 0.04), (0.2, 0.8)),  # fracción de cuadros sin rostro
    "lejos": ((75.0, 230.0), (25.0, 50.0)),  # distancia entre ojos, px
    "cabeza_girada": ((0.0, 12.0), (25.0, 45.0)),  # grados
    "ojos_cerrados": ((0.01, 0.08), (0.25, 0.45)),  # fracción de cuadros
    "fps_bajo": ((0.93, 1.0), (0.4, 0.7)),  # fps real / esperado
    "cuadros_perdidos": ((0.0, 0.02), (0.1, 0.3)),  # fracción
    "temblor": ((0.0, 0.004), (0.03, 0.08)),  # movimiento por cuadro / d
}
# Defectos que no se usan para entrenar; la evaluación los reporta aparte. El reflejo no lo mide
# ninguna característica. Los ojos siempre cerrados los rechazan las reglas (APERTURA_OJO_MIN).
SIN_ENTRENAR = ("reflejo", "ojos_cerrados_siempre")


@dataclass(frozen=True)
class Persona:
    piel: np.ndarray  # RGB
    iris: np.ndarray
    esclera: float
    cejas: float  # oscuridad 0-1
    apertura: float  # alto medio del ojo / d
    radio_iris: float
    textura: float  # contraste de la piel
    pared: np.ndarray
    semilla: int


def crear_persona(semilla: int) -> Persona:
    rng = np.random.default_rng([semilla, 101])
    luma = rng.uniform(75, 195)
    return Persona(
        piel=luma * np.array([1.18, 0.95, 0.80]),
        iris=np.array([1.15, 0.95, 0.75]) * rng.uniform(35, 105),
        esclera=float(rng.uniform(185, 225)),
        cejas=float(rng.uniform(0.35, 0.85)),
        apertura=float(rng.uniform(0.045, 0.07)),
        radio_iris=float(rng.uniform(0.060, 0.072)),
        textura=float(rng.uniform(0.01, 0.03)),
        pared=rng.uniform(60, 200) * np.array([1.0, 1.0, 1.03]),
        semilla=semilla,
    )


def dibujar(
    persona: Persona,
    d: float,
    centro: tuple[float, float],
    mirada: float = 0.0,
    cerrados: bool = False,
    reflejo: bool = False,
    ventana: tuple[int, int, int, int] = (0, ALTO, 0, ANCHO),
) -> np.ndarray:
    """Rostro en 0-255 dentro de ``ventana`` (y0, y1, x0, x1) de la imagen completa.

    ``d`` es la distancia en px entre las esquinas externas de los ojos.
    """
    y0, y1, x0, x1 = ventana
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(float)
    x, y = (xx - centro[0]) / d, (yy - centro[1]) / d

    def borde(dist: np.ndarray, suave_px: float = 1.0) -> np.ndarray:
        return np.clip(0.5 + dist * d / suave_px, 0.0, 1.0)[..., None]

    def mezclar(img: np.ndarray, color: np.ndarray | float, m: np.ndarray) -> np.ndarray:
        return img * (1 - m) + color * m

    img = np.empty((*x.shape, 3))
    img[:] = persona.pared
    cara = borde((1 - np.hypot(x / 0.85, (y - 0.35) / 1.15)) * 0.85, 2.0)
    luz = 1.0 - 0.15 * np.clip(np.abs(x) / 0.85, 0, 1) ** 2
    # la nariz da sombra a un lado; la cuenca del ojo es más oscura que la mejilla
    luz -= 0.12 * np.exp(-(((x - 0.09) / 0.05) ** 2)) * np.clip((y + 0.1) / 0.1, 0, 1)
    luz -= 0.20 * np.exp(-(((np.abs(x) - 0.30) / 0.17) ** 2 + ((y + 0.08) / 0.06) ** 2))
    # poros y manchas: ondas de fase propia de cada persona, sin depender de la resolución
    fase = np.random.default_rng([persona.semilla, 202]).uniform(0, 2 * np.pi, (12, 2))
    frec = np.random.default_rng([persona.semilla, 203]).uniform(-130, 130, (12, 2))
    textura = np.zeros_like(x)
    for (fx, fy), (a, _) in zip(frec, fase, strict=True):
        textura += np.sin(fx * x + fy * y + a)
    luz += persona.textura * textura / np.sqrt(6)
    img = mezclar(img, persona.piel * luz[..., None], cara)
    alto = 0.0 if cerrados else persona.apertura
    pelo = np.minimum(persona.piel * 0.6, 28.0)
    for lado in (-1.0, 1.0):
        # cada ojo se pinta solo en su zona: el resto de la imagen no cambia
        cols = np.abs(x[0] - lado * 0.335) < 0.23
        zona = np.ix_(np.abs(y[:, 0] + 0.09) < 0.21, cols)
        xo, yo, parte = x[zona] - lado * 0.335, y[zona], img[zona]
        u = xo / 0.165
        arco = np.sqrt(np.clip(1 - u**2, 0, 1))
        uc = np.clip(xo * lado / 0.21, -1, 1)  # -1 junto a la nariz, 1 en la sien
        eje = -0.19 - 0.035 * np.cos(np.pi * (uc - 0.3) / 1.6) + 0.02 * uc
        grosor = 0.026 * np.clip(1 - np.abs(uc) ** 3, 0, 1) * (1 - 0.3 * uc)
        pelos = 0.75 + 0.25 * np.sin(150 * xo + 90 * (yo - eje) * lado)
        pelos = (pelos * (np.abs(uc) < 1))[..., None]
        parte = mezclar(
            parte,
            pelo,
            borde(grosor - np.abs(yo - eje), 0.02 * d) * persona.cejas * pelos,
        )
        # pliegue del párpado
        pliegue = borde(0.005 * arco - np.abs(yo + persona.apertura * arco + 0.03), 1.5)
        parte = mezclar(parte, persona.piel * 0.45, 0.7 * pliegue * (np.abs(u) < 1)[..., None])
        dentro = borde(alto * arco - np.abs(yo)) * (np.abs(u) < 1)[..., None]
        ojo = np.full_like(parte, persona.esclera) * (1 - 0.2 * np.abs(u))[..., None]
        ojo *= np.clip(0.75 + 2.5 * (yo + alto), 0.6, 1.0)[..., None]  # sombra del párpado
        xi = xo - mirada
        r = np.hypot(xi, yo)
        ojo = mezclar(ojo, persona.iris * 0.45, borde(persona.radio_iris - r))
        ojo = mezclar(ojo, persona.iris, borde(persona.radio_iris * 0.82 - r, 0.02 * d))
        ojo = mezclar(ojo, 8.0, borde(persona.radio_iris * 0.42 - r))
        ojo = mezclar(ojo, 245.0, borde(0.011 - np.hypot(xi - 0.018, yo + 0.02)))
        parte = mezclar(parte, ojo, dentro)
        for signo, ancho, fuerza in ((-1.0, 0.014, 0.9), (1.0, 0.006, 0.6)):
            m = borde(ancho * (0.4 + 0.6 * arco) - np.abs(yo - signo * alto * arco))
            parte = mezclar(parte, pelo, fuerza * m * (np.abs(u) < 1.03)[..., None])
        if reflejo:
            parte = mezclar(parte, 255.0, 0.9 * borde(0.075 - np.hypot(xo, yo)))
        img[zona] = parte
    return np.clip(img, 0, 255)


def _tabla(
    persona: Persona,
    t: np.ndarray,
    d: float,
    centro: tuple[float, float],
    presente: np.ndarray,
    cerrado: np.ndarray,
    giro_deg: float,
    temblor: float,
    rng: np.random.Generator,
) -> TablaPuntos:
    """Puntos faciales de la geometría dibujada, con 0.3 % de d de temblor del detector."""
    n = len(t)
    q = np.zeros((478, 2))
    a = persona.apertura
    q[OJO_DER_EXT], q[OJO_DER_INT] = (-0.5, 0), (-0.17, 0)
    q[OJO_IZQ_INT], q[OJO_IZQ_EXT] = (0.17, 0), (0.5, 0)
    q[PARPADO_DER_SUP], q[PARPADO_DER_INF] = (-0.335, -a), (-0.335, a)
    q[PARPADO_IZQ_SUP], q[PARPADO_IZQ_INF] = (0.335, -a), (0.335, a)
    q[list(IRIS_A)], q[list(IRIS_B)] = (-0.335, 0), (0.335, 0)
    for k, y in zip(PUNTOS_ESTABLES, (0.0, -0.05, 0.08, -0.5, 1.2), strict=True):
        q[k] = (0, y)
    p = np.zeros((n, 1, 478, 3))
    p[:, 0, :, :2] = q
    parpados = [PARPADO_DER_SUP, PARPADO_DER_INF, PARPADO_IZQ_SUP, PARPADO_IZQ_INF]
    for k in parpados:
        p[cerrado, 0, k, 1] *= 0.1
    p[..., :2] += rng.normal(0, 0.003, (n, 1, 478, 2))
    # pasos de tamaño ``temblor`` y dirección al azar: todo el rostro se mueve junto
    ang = rng.uniform(0, 2 * np.pi, n)
    p[:, 0, :, 0] += (temblor * np.cos(ang) / np.sqrt(2))[:, None]
    p[:, 0, :, 1] += (temblor * np.sin(ang) / np.sqrt(2))[:, None]
    p[:, 0, :, :2] = p[:, 0, :, :2] * d + np.array(centro)
    p[~presente] = np.nan
    g = np.radians(giro_deg + rng.normal(0, 1.0, n))
    m = np.tile(np.eye(4), (n, 1, 1))
    m[:, 0, 0], m[:, 0, 2], m[:, 2, 0], m[:, 2, 2] = np.cos(g), np.sin(g), -np.sin(g), np.cos(g)
    m[~presente] = np.nan
    return TablaPuntos("cara", t, p, presente[:, None], ANCHO, ALTO, matriz=m)


def simular_captura(
    persona: Persona,
    semilla: int,
    defectos: tuple[str, ...] = (),
    fps: float = 30.0,
    dur_s: float = 10.0,
    n_imagenes: int = 5,
) -> dict[str, float]:
    """Características de una captura con ``defectos`` fuertes y el resto leves.

    Solo se dibujan ``n_imagenes`` repartidas en la captura: la app usa la mediana.
    """
    rng = np.random.default_rng([semilla, persona.semilla, 303])
    v = {k: float(rng.uniform(*r[k in defectos])) for k, r in DEGRADACIONES.items()}
    t = np.arange(int(dur_s * fps * v["fps_bajo"])) / (fps * v["fps_bajo"])
    t = augment.perder_cuadros(t, v["cuadros_perdidos"], semilla)
    n = len(t)
    d = v["lejos"] * float(np.cos(np.radians(v["cabeza_girada"])))
    centro = (ANCHO / 2 + float(rng.normal(0, 15)), ALTO * 0.4 + float(rng.normal(0, 10)))
    presente = np.ones(n, dtype=bool)
    fuera = int(round(v["fuera_de_cuadro"] * n))
    presente[(int(rng.integers(n)) + np.arange(fuera)) % n] = False
    # parpadeos repartidos: bloques de 6 cuadros elegidos al azar
    f_cerrado = 1.0 if "ojos_cerrados_siempre" in defectos else v["ojos_cerrados"]
    bloques = rng.random(n // 6 + 1) < f_cerrado
    cerrado = np.repeat(bloques, 6)[:n]
    tabla = _tabla(persona, t, d, centro, presente, cerrado, v["cabeza_girada"], v["temblor"], rng)
    ruido = float(rng.uniform(1, 6))
    calidad_jpeg = int(rng.integers(60, 96))
    por_cuadro = np.full((n, 3), np.nan)
    # solo se dibuja la zona de los ojos, con margen para el desenfoque
    ventana = (
        max(int(centro[1] - 0.75 * d), 0),
        min(int(centro[1] + 0.65 * d), ALTO),
        max(int(centro[0] - 1.0 * d), 0),
        min(int(centro[0] + 1.0 * d), ANCHO),
    )
    y0, y1, x0, x1 = ventana
    for j, i in enumerate(np.linspace(0, n - 1, n_imagenes).round().astype(int)):
        if presente[i]:
            img = dibujar(
                persona,
                d,
                centro,
                mirada=float(rng.uniform(-0.04, 0.04)),
                cerrados=bool(cerrado[i]),
                reflejo="reflejo" in defectos,
                ventana=ventana,
            )
            puntos = tabla.puntos[i, 0] - np.array([x0, y0, 0.0])
        else:  # sin rostro la app mide el centro de la imagen: aquí, la pared
            img = np.tile(persona.pared, (y1 - y0, x1 - x0, 1))
            puntos = None
        # orden físico: luz de la escena, óptica, movimiento, sensor, compresión
        rgb = augment.oscurecer(img, v["oscuro"])
        if v["contraluz"] > 0:  # depende de la posición en la imagen completa
            rgb = augment.contraluz(rgb, v["contraluz"], (ALTO, ANCHO), (y0, x0))
        rgb = augment.desenfocar(rgb, float(np.hypot(0.6, v["desenfoque"] * d)))
        largo = int(round(v["movimiento"] * d)) | 1
        if largo > 1:
            rgb = augment.desenfoque_movimiento(rgb, largo)
        rgb = augment.jpeg(augment.ruido(rgb, ruido, semilla * 100 + j), calidad_jpeg)
        por_cuadro[i] = caracteristicas_cuadro(rgb, puntos)
    with warnings.catch_warnings():
        # los cuadros sin rostro son NaN en todos los puntos: es lo que se quiere simular
        warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
        return resumen_captura(tabla, fps, por_cuadro)


def _captura(args: tuple[Persona, int, tuple[str, ...]]) -> dict[str, float]:
    return simular_captura(*args)


def generar(
    n_personas: int = 40,
    capturas_por_persona: int = 12,
    fraccion_malas: float = 0.5,
    semilla: int = 0,
    procesos: int | None = None,
    solo_defecto: str | None = None,
) -> pd.DataFrame:
    """Tabla con una fila por captura; ninguna persona se repite entre semillas distintas.

    El resultado no depende de ``procesos`` (por defecto, hasta 4). ``solo_defecto`` pone el
    mismo defecto en todas las capturas malas, también uno de ``SIN_ENTRENAR``.
    """
    rng = np.random.default_rng(semilla)
    tipos = list(DEGRADACIONES)
    tareas: list[tuple[Persona, int, tuple[str, ...]]] = []
    base = []
    for p in range(n_personas):
        persona = crear_persona(semilla * 10_000 + p)
        for c in range(capturas_por_persona):
            defectos: tuple[str, ...] = ()
            if rng.random() < fraccion_malas:
                n_def = 1 if rng.random() < 0.7 else 2
                elegidos = rng.choice(tipos, size=n_def, replace=False)
                defectos = (solo_defecto,) if solo_defecto else tuple(str(x) for x in elegidos)
            tareas.append((persona, c, defectos))
            base.append(
                {
                    "persona": f"S{semilla}_{p:03d}",
                    "captura": f"S{semilla}_{p:03d}_C{c}",
                    "piel_luma": float(persona.piel @ [0.299, 0.587, 0.114]),
                    "valida": not defectos,
                    "motivo": "+".join(defectos),
                    "sintetico": True,
                }
            )
    n_proc = procesos or min(4, os.cpu_count() or 1)
    if n_proc > 1:
        with ProcessPoolExecutor(n_proc) as ex:
            medidas = list(ex.map(_captura, tareas, chunksize=8))
    else:
        medidas = [_captura(x) for x in tareas]
    df = pd.DataFrame([b | m for b, m in zip(base, medidas, strict=True)])
    return df[["persona", "captura", *NOMBRES, "piel_luma", "valida", "motivo", "sintetico"]]
