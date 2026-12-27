"""Casos completos (tablas de puntos -> ``Resultado``) para comprobar el puerto a Kotlin.

Cada caso trae TODO lo que recibe ``pipeline.procesar`` y lo que debe devolver. Los datos son
SINTÉTICOS. Los escribe ``scripts/exportar_casos_kotlin.py``; el formato está descrito en
``docs/android.md``.

Dos decisiones para que otro lenguaje pueda repetirlos:

- Las entradas se redondean y se recortan a los puntos que usa el motor ANTES de calcular el
  resultado esperado, así que el archivo contiene exactamente lo que se usó.
- Los intervalos de confianza dependen del generador aleatorio de NumPy. ``remuestreos`` da la
  tabla de sorteos para que no haga falta imitarlo.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from neuroscan_cv.data import sintetico, sintetico_motor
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
from neuroscan_cv.motor.activity import HOMBRO_DER, HOMBRO_IZQ, PUNTOS_ACTIVIDAD
from neuroscan_cv.orofacial.blendshapes import BOCA, PARES
from neuroscan_cv.pipeline import Config, procesar
from neuroscan_cv.quality.model import ModeloCalidad
from neuroscan_cv.schema import Resultado
from neuroscan_cv.stats.compare import comparar

FORMATO = 1
N_PUNTOS = {"cara": 478, "manos": 21, "cuerpo": 33}
PUNTOS_USADOS: dict[str, tuple[int, ...]] = {
    "cara": (
        OJO_DER_EXT,
        OJO_DER_INT,
        OJO_IZQ_INT,
        OJO_IZQ_EXT,
        PARPADO_DER_SUP,
        PARPADO_DER_INF,
        PARPADO_IZQ_SUP,
        PARPADO_IZQ_INF,
        IRIS_A[0],
        IRIS_B[0],
        *PUNTOS_ESTABLES,
    ),
    "manos": (0, 4, 8, 9),
    "cuerpo": (HOMBRO_IZQ, HOMBRO_DER, *PUNTOS_ACTIVIDAD),
}
# 200 remuestreos en vez de 1000: prueban lo mismo y las pruebas corren rápido.
CONFIG_CASOS = Config(n_bootstrap=200, semilla=0)


@dataclass
class Caso:
    nombre: str
    descripcion: str
    cara: TablaPuntos
    estimulo: pd.DataFrame | None = None
    manos: TablaPuntos | None = None
    cuerpo: TablaPuntos | None = None
    fps_esperado: float | None = None
    por_cuadro: np.ndarray | None = None
    con_modelo: bool = False
    cfg: Config = field(default_factory=lambda: CONFIG_CASOS)

    def procesar(self, modelo: ModeloCalidad) -> Resultado:
        return procesar(
            self.nombre,
            self.cara,
            self.estimulo,
            self.manos,
            self.cuerpo,
            self.fps_esperado,
            self.por_cuadro,
            modelo if self.con_modelo else None,
            self.cfg,
            datos_sinteticos=True,
        )


# --- JSON ------------------------------------------------------------------
def _lista(a: np.ndarray, decimales: int) -> list[float | None]:
    return [round(float(v), decimales) if np.isfinite(v) else None for v in np.ravel(a)]


def _arreglo(v: list[float | None]) -> np.ndarray:
    return np.array([np.nan if x is None else x for x in v], dtype=float)


def tabla_a_dict(t: TablaPuntos) -> dict[str, Any]:
    s = t.puntos.shape[1]
    ks = PUNTOS_USADOS[t.modelo]
    d: dict[str, Any] = {
        "modelo": t.modelo,
        "version_modelo": t.version_modelo,
        "ancho": t.ancho,
        "alto": t.alto,
        "t_s": _lista(t.t_s, 6),
        "presente": [t.presente[:, r].astype(int).tolist() for r in range(s)],
        "puntos": [
            {str(k): {e: _lista(t.puntos[:, r, k, i], 3) for i, e in enumerate("xy")} for k in ks}
            for r in range(s)
        ],
    }
    if t.visibilidad is not None:
        d["visibilidad"] = [
            {str(k): _lista(t.visibilidad[:, r, k], 3) for k in ks} for r in range(s)
        ]
    if t.blendshapes is not None:
        d["blendshapes"] = {n: _lista(t.blend(n), 4) for n in t.nombres_blendshapes}
    if t.matriz is not None:  # solo la rotación 3x3, por filas
        d["rotacion"] = [_lista(t.matriz[:, i, j], 6) for i in range(3) for j in range(3)]
    return d


def tabla_de_dict(d: dict[str, Any]) -> TablaPuntos:
    t = np.array(d["t_s"], dtype=float)
    n, s, k = len(t), len(d["puntos"]), N_PUNTOS[d["modelo"]]
    p = np.full((n, s, k, 3), np.nan)
    vis = np.full((n, s, k), np.nan) if "visibilidad" in d else None
    for r in range(s):
        for kk, xy in d["puntos"][r].items():
            p[:, r, int(kk), 0], p[:, r, int(kk), 1] = _arreglo(xy["x"]), _arreglo(xy["y"])
        if vis is not None:
            for kk, v in d["visibilidad"][r].items():
                vis[:, r, int(kk)] = _arreglo(v)
    blend = d.get("blendshapes")
    matriz = None
    if "rotacion" in d:
        matriz = np.tile(np.eye(4), (n, 1, 1))
        for i, col in enumerate(d["rotacion"]):
            matriz[:, i // 3, i % 3] = _arreglo(col)
    return TablaPuntos(
        d["modelo"],
        t,
        p,
        np.array(d["presente"], dtype=bool).T,
        d["ancho"],
        d["alto"],
        visibilidad=vis,
        blendshapes=np.column_stack([_arreglo(v) for v in blend.values()]) if blend else None,
        nombres_blendshapes=list(blend) if blend else [],
        matriz=matriz,
        version_modelo=d["version_modelo"],
    )


def entrada_a_dict(c: Caso) -> dict[str, Any]:
    e = c.estimulo
    return {
        "fps_esperado": c.fps_esperado,
        "con_modelo": c.con_modelo,
        "cara": tabla_a_dict(c.cara),
        "manos": tabla_a_dict(c.manos) if c.manos is not None else None,
        "cuerpo": tabla_a_dict(c.cuerpo) if c.cuerpo is not None else None,
        "por_cuadro": None
        if c.por_cuadro is None
        else {
            k: _lista(c.por_cuadro[:, i], 3)
            for i, k in enumerate(("brillo", "contraste", "nitidez"))
        },
        "estimulo": None
        if e is None
        else {
            "t_s": _lista(e["t_s"].to_numpy(float), 6),
            "x_deg": _lista(e["x_deg"].to_numpy(float), 4),
            "y_deg": _lista(e["y_deg"].to_numpy(float), 4),
            "bloque": [str(b) for b in e["bloque"]],
        },
    }


def caso_de_dict(d: dict[str, Any]) -> Caso:
    if d["formato"] != FORMATO:
        raise ValueError(f"Formato de caso no soportado: {d['formato']}")
    e = d["entrada"]
    est, pc = e["estimulo"], e["por_cuadro"]
    return Caso(
        nombre=d["nombre"],
        descripcion=d["descripcion"],
        cara=tabla_de_dict(e["cara"]),
        manos=tabla_de_dict(e["manos"]) if e["manos"] else None,
        cuerpo=tabla_de_dict(e["cuerpo"]) if e["cuerpo"] else None,
        estimulo=None
        if est is None
        else pd.DataFrame(
            {k: _arreglo(est[k]) for k in ("t_s", "x_deg", "y_deg")} | {"bloque": est["bloque"]}
        ),
        fps_esperado=e["fps_esperado"],
        por_cuadro=None
        if pc is None
        else np.column_stack([_arreglo(pc[k]) for k in ("brillo", "contraste", "nitidez")]),
        con_modelo=e["con_modelo"],
        cfg=Config(**d["config"]),
    )


def caso_a_dict(c: Caso, modelo: ModeloCalidad) -> dict[str, Any]:
    """El resultado esperado se calcula con las entradas ya redondeadas y recortadas."""
    d: dict[str, Any] = {
        "formato": FORMATO,
        "nombre": c.nombre,
        "descripcion": c.descripcion,
        "sintetico": True,
        "config": asdict(c.cfg),
        "entrada": entrada_a_dict(c),
    }
    d["esperado"] = caso_de_dict(d).procesar(modelo).model_dump(mode="json")
    return d


def guardar_gz(ruta: Path, d: dict[str, Any]) -> None:
    """JSON comprimido; ``mtime=0`` hace que el mismo contenido dé el mismo archivo."""
    texto = json.dumps(d, ensure_ascii=False, separators=(",", ":"))
    ruta.write_bytes(gzip.compress(texto.encode("utf-8"), mtime=0))


def leer_gz(ruta: Path) -> dict[str, Any]:
    return json.loads(gzip.decompress(ruta.read_bytes()).decode("utf-8"))


def remuestreos(k_max: int = 9, n: int = 1000, semilla: int = 0) -> dict[str, list[list[int]]]:
    """Ventanas elegidas en cada remuestreo, para k = 2..``k_max`` ventanas.

    Es la misma secuencia que usa ``ic_bootstrap``; con menos remuestreos se toman las
    primeras filas. 9 ventanas de 10 s cubren la captura de 90 s.
    """
    out = {}
    for k in range(2, k_max + 1):
        rng = np.random.default_rng(semilla)
        out[str(k)] = [rng.integers(0, k, size=k).tolist() for _ in range(n)]
    return out


# Pares para ``stats.compare.comparar``. Los CMD son inventados: solo prueban la lógica.
CMD_PRUEBA = {
    "bcea_68": 1.0,
    "tasa_intrusiones": 0.05,
    "toques_frecuencia": 0.5,
    "indice_actividad": 0.1,
    "porcentaje_en_movimiento": 50.0,
    "no_existe": 1.0,
}
PARES_COMPARAR = (
    ("c01_completo_60", "c03_sin_estimulo_30"),  # mismo encuadre; ojos en otra unidad
    ("c03_sin_estimulo_30", "c01_completo_60"),  # al revés: cambia el signo
    ("c01_completo_60", "c05_mano_perdida_30"),  # encuadre distinto y toques sin valor
    ("c01_completo_60", "c07_oscura_y_borrosa_30"),  # la segunda no es válida
)


def comparaciones(resultados: dict[str, Resultado]) -> dict[str, Any]:
    return {
        "cmd": CMD_PRUEBA,
        "pares": [
            {
                "a": a,
                "b": b,
                "esperado": [asdict(c) for c in comparar(resultados[a], resultados[b], CMD_PRUEBA)],
            }
            for a, b in PARES_COMPARAR
        ],
    }


# --- Construcción de los casos ----------------------------------------------
def _cara(
    patron: str,
    semilla: int,
    fps: float,
    cabeza: float = 0.0,
    con_toques: bool = False,
    amplitud: float = 5.0,
) -> tuple[TablaPuntos, pd.DataFrame]:
    kw: dict[str, Any] = dict(fps=fps, ruido_deg=0.3, mov_cabeza_deg=cabeza)
    fij = sintetico.generar(patron, semilla, 15.0, amplitud_deg=amplitud, **kw)
    fij.estimulo_x[:] = 0.0
    fij.estimulo_y[:] = 0.0
    clips, bloques = [fij], ["fijacion"]
    for i, p in enumerate(("persecucion_h", "persecucion_v")):
        clips.append(
            sintetico.generar(p, semilla + i + 1, 10.0, amplitud_deg=10.0, frecuencia_hz=0.3, **kw)
        )
        bloques.append(p)
    if con_toques:
        clips.append(sintetico.generar("fijacion", semilla + 3, 12.0, **kw))
        bloques.append("toques")
    clip, est = sintetico.concatenar(clips, bloques)
    cara = sintetico.a_tabla_cara(clip)
    return _con_boca(cara, semilla), est


def _con_boca(cara: TablaPuntos, semilla: int) -> TablaPuntos:
    rng = np.random.default_rng([semilla, 7])
    nombres = [*BOCA, *(n for par in PARES for n in par)]
    b = np.clip(rng.normal(0.08, 0.02, (cara.n, len(nombres))), 0, 1)
    # la boca se abre unas 12 veces por minuto; un lado de la sonrisa se mueve menos
    b[:, 0] += 0.4 * np.clip(np.sin(2 * np.pi * 0.2 * cara.t_s), 0, None) ** 4
    b[:, 4] *= 1.5
    return replace(cara, blendshapes=np.clip(b, 0, 1), nombres_blendshapes=nombres)


def _imagen(n: int, brillo: float, contraste: float, nitidez: float, semilla: int) -> np.ndarray:
    rng = np.random.default_rng([semilla, 8])
    return np.array([brillo, contraste, nitidez]) * rng.normal(1.0, 0.03, (n, 3))


def _sin_rostro(cara: TablaPuntos, tramos: list[tuple[float, float]]) -> TablaPuntos:
    fuera = np.zeros(cara.n, dtype=bool)
    for a, b in tramos:
        fuera |= (cara.t_s >= a) & (cara.t_s < b)
    p, m = cara.puntos.copy(), None if cara.matriz is None else cara.matriz.copy()
    p[fuera] = np.nan
    if m is not None:
        m[fuera] = np.nan
    return replace(cara, puntos=p, presente=cara.presente & ~fuera[:, None], matriz=m)


def _parpadeos(cara: TablaPuntos, cada_s: float = 4.0, dura_s: float = 0.2) -> TablaPuntos:
    p = cara.puntos.copy()
    cerrado = (cara.t_s % cada_s) < dura_s
    for sup, inf in ((PARPADO_DER_SUP, PARPADO_DER_INF), (PARPADO_IZQ_SUP, PARPADO_IZQ_INF)):
        medio = 0.5 * (p[cerrado, 0, sup] + p[cerrado, 0, inf])
        p[cerrado, 0, sup], p[cerrado, 0, inf] = medio, medio
    return replace(cara, puntos=p)


def _quitar_cuadros(t: TablaPuntos, quedan: np.ndarray) -> TablaPuntos:
    return replace(
        t,
        t_s=t.t_s[quedan],
        puntos=t.puntos[quedan],
        presente=t.presente[quedan],
        blendshapes=None if t.blendshapes is None else t.blendshapes[quedan],
        matriz=None if t.matriz is None else t.matriz[quedan],
    )


def _girar(cara: TablaPuntos, grados: float) -> TablaPuntos:
    assert cara.matriz is not None
    g = np.radians(grados)
    r = np.eye(4)
    r[0, 0], r[0, 2], r[2, 0], r[2, 2] = np.cos(g), np.sin(g), -np.sin(g), np.cos(g)
    return replace(cara, matriz=cara.matriz @ r)


def _temblar(cara: TablaPuntos, px: float) -> TablaPuntos:
    p = cara.puntos.copy()
    p[1::2, :, :, 0] += px
    return replace(cara, puntos=p)


def _manos(cara: TablaPuntos, desde_s: float, semilla: int, **kw: Any) -> TablaPuntos:
    """Mano que toca desde ``desde_s``; antes se ve quieta. Tiempos iguales a los de la cara."""
    fps = float(np.round(1 / np.median(np.diff(cara.t_s))))
    dur = float(cara.t_s[-1] - desde_s) + 1.0
    m = sintetico_motor.generar_toques(semilla, fps=fps, dur_s=dur, **kw).manos
    i0 = int(np.searchsorted(cara.t_s, desde_s))
    j = np.clip(np.arange(cara.n) - i0, 0, m.n - 1)
    return replace(m, t_s=cara.t_s.copy(), puntos=m.puntos[j], presente=m.presente[j])


def _cuerpo(cara: TablaPuntos, semilla: int, **kw: Any) -> TablaPuntos:
    fps = float(np.round(1 / np.median(np.diff(cara.t_s))))
    dur = float(cara.t_s[-1]) + 1.0
    c = sintetico_motor.generar_actividad(semilla, fps=fps, dur_s=dur, **kw).cuerpo
    assert c.visibilidad is not None
    return replace(
        c,
        t_s=cara.t_s.copy(),
        puntos=c.puntos[: cara.n],
        presente=c.presente[: cara.n],
        visibilidad=c.visibilidad[: cara.n],
    )


def _completo() -> Caso:
    cara, est = _cara("swj", 201, 60.0, cabeza=5.0, con_toques=True, amplitud=4.0)
    return Caso(
        "c01_completo_60",
        "Captura buena con todo: estímulo, bloque de toques, mano, cuerpo, boca y cabeza en "
        "movimiento, a 60 cuadros/s y con modelo de calidad.",
        cara,
        est,
        _manos(cara, 35.0, 1, decremento=-0.3),
        _cuerpo(cara, 1, velocidad=0.9, fraccion_activa=0.6),
        60.0,
        _imagen(cara.n, 120, 25, 700, 1),
        con_modelo=True,
    )


def _parpadeos_y_huecos() -> Caso:
    cara, est = _cara("opsoclono", 211, 60.0, amplitud=7.0)
    cara = _sin_rostro(_parpadeos(cara), [(6.0, 6.05), (12.0, 12.7)])
    return Caso(
        "c02_parpadeos_y_huecos_60",
        "Opsoclono con parpadeos, un hueco corto que se interpola y uno largo que no.",
        cara,
        est,
        fps_esperado=60.0,
        por_cuadro=_imagen(cara.n, 110, 22, 500, 2),
    )


def _sin_estimulo() -> Caso:
    cara, _ = _cara("nistagmo", 221, 30.0, amplitud=6.0)
    return Caso(
        "c03_sin_estimulo_30",
        "Modo pasivo: sin estímulo ni imagen medida; las métricas van en anchos de ojo y los "
        "toques se cuentan en toda la captura.",
        cara,
        manos=_manos(cara, 0.0, 3, frecuencia_hz=2.0),
        cuerpo=_cuerpo(cara, 3, velocidad=0.6),
    )


def _espejo_y_cuadros_perdidos() -> Caso:
    cara, est = _cara("swj", 231, 30.0, cabeza=4.0, amplitud=5.0)
    rng = np.random.default_rng(23)
    quedan = rng.random(cara.n) >= 0.03
    quedan[[0, -1]] = True
    cara = _quitar_cuadros(cara, quedan)
    cara = replace(cara, t_s=np.round(cara.t_s + rng.uniform(0, 0.004, cara.n), 6))
    return Caso(
        "c04_espejo_y_cuadros_perdidos_30",
        "Imagen espejada, 3 % de cuadros perdidos y tiempos irregulares.",
        cara,
        est,
        fps_esperado=30.0,
        por_cuadro=_imagen(cara.n, 130, 30, 800, 4),
        cfg=replace(CONFIG_CASOS, espejo=True),
    )


def _mano_perdida_cuerpo_completo() -> Caso:
    cara, est = _cara("fijacion", 241, 30.0)
    return Caso(
        "c05_mano_perdida_30",
        "La mano se ve en menos del 70 % de los cuadros (HAND_LOST). Cuerpo completo visible.",
        cara,
        est,
        _manos(cara, 0.0, 5, fuera=0.5),
        _cuerpo(cara, 5, velocidad=0.9, fraccion_activa=0.6, piernas=True),
        30.0,
        _imagen(cara.n, 120, 25, 600, 5),
    )


def _mano_quieta_pose_perdida() -> Caso:
    cara, est = _cara("fijacion", 251, 30.0)
    return Caso(
        "c06_mano_quieta_y_pose_perdida_30",
        "Mano quieta: 0 toques es un resultado real. Sin hombros visibles (POSE_LOST).",
        cara,
        est,
        _manos(cara, 0.0, 6, quieta=True),
        _cuerpo(cara, 6, velocidad=1.0, hombros_visibles=0.0),
        30.0,
        _imagen(cara.n, 120, 25, 600, 6),
    )


def _oscura_y_borrosa() -> Caso:
    cara, est = _cara("swj", 261, 30.0)
    return Caso(
        "c07_oscura_y_borrosa_30",
        "No válida por las reglas: sin métricas aunque haya mano y ojos.",
        cara,
        est,
        _manos(cara, 0.0, 7),
        fps_esperado=30.0,
        por_cuadro=_imagen(cara.n, 25, 6, 40, 7),
        con_modelo=True,
    )


def _rechaza_solo_el_modelo() -> Caso:
    cara, est = _cara("fijacion", 271, 30.0)
    cara = _girar(_temblar(_sin_rostro(cara, [(20.0, 22.6)]), 2.4), 18.0)
    return Caso(
        "c08_rechaza_solo_el_modelo_30",
        "Pasa todas las reglas por poco, pero junta defectos medianos: la rechaza el modelo.",
        cara,
        est,
        fps_esperado=30.0,
        por_cuadro=_imagen(cara.n, 100, 11, 140, 8),
        con_modelo=True,
    )


def _sin_rostro_nunca() -> Caso:
    cara, est = _cara("fijacion", 281, 30.0)
    cara = _sin_rostro(cara, [(0.0, np.inf)])
    return Caso(
        "c09_sin_rostro_30",
        "Nunca se vio un rostro: no válida, y varias características quedan sin valor.",
        cara,
        est,
        fps_esperado=30.0,
        por_cuadro=np.full((cara.n, 3), np.nan),
        con_modelo=True,
    )


def _ojos_cerrados() -> Caso:
    cara, est = _cara("fijacion", 291, 30.0)
    return Caso(
        "c10_ojos_cerrados_30",
        "Ojos cerrados el 75 % del tiempo con buena imagen: los detecta el mínimo absoluto de "
        "apertura, porque la mediana de la captura ya es la de un ojo cerrado.",
        _parpadeos(cara, dura_s=3.0),
        est,
        fps_esperado=30.0,
        por_cuadro=_imagen(cara.n, 120, 25, 600, 10),
        con_modelo=True,
    )


CASOS: tuple[Callable[[], Caso], ...] = (
    _completo,
    _parpadeos_y_huecos,
    _sin_estimulo,
    _espejo_y_cuadros_perdidos,
    _mano_perdida_cuerpo_completo,
    _mano_quieta_pose_perdida,
    _oscura_y_borrosa,
    _rechaza_solo_el_modelo,
    _sin_rostro_nunca,
    _ojos_cerrados,
)
