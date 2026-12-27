"""De tablas de puntos (y estímulo, si hay) a un ``Resultado`` validado.

Este módulo no toca video ni MediaPipe: recibe las tablas de la caché, así que se
prueba completo con datos sintéticos y es lo que se porta a Kotlin.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from neuroscan_cv import __version__
from neuroscan_cv.landmarks.tabla import TablaPuntos
from neuroscan_cv.motor import activity, tapping
from neuroscan_cv.ocular import calibration, metrics
from neuroscan_cv.ocular.filters import interpolar_huecos, remuestrear
from neuroscan_cv.ocular.geometry import (
    ajustar_compensacion,
    parpadeos,
    pose_cabeza,
    posicion_relativa,
)
from neuroscan_cv.ocular.saccades import (
    Sacada,
    clasificar_intrusiones,
    detectar_sacadas,
    emparejar_swj,
    fases_rapidas_nistagmo,
    oscilaciones_sacadicas,
)
from neuroscan_cv.orofacial import blendshapes
from neuroscan_cv.quality import rules
from neuroscan_cv.quality.features import resumen_captura
from neuroscan_cv.quality.model import ModeloCalidad
from neuroscan_cv.schema import Calidad, Intervalo, Metrica, Resultado
from neuroscan_cv.stats.bootstrap import ic_bootstrap, ventanas

# 1 ° de rotación desplaza el iris ≈ 0.4·sin(1°) anchos de ojo (supuesto geométrico,
# ver data/sintetico.py). Solo se usa para fijar umbrales cuando NO hay calibración.
REL_POR_GRADO = 0.4 * np.sin(np.radians(1.0))
BLOQUES_FIJACION = ("fijacion",)
BLOQUES_PERSECUCION = ("persecucion_h", "persecucion_v")


@dataclass
class Config:
    lam: float = 6.0
    vel_min_deg_s: float = 30.0  # piso propuesto en la guía técnica (solo con calibración)
    amp_min_deg: float = 1.0
    dur_min_s: float = 0.012
    sep_min_s: float = 0.012
    max_hueco_s: float = 0.1
    ventana_s: float = 0.05
    compensacion_s: float = 5.0
    ventana_bootstrap_s: float = 10.0
    n_bootstrap: int = 1000
    semilla: int = 0
    espejo: bool = False


@dataclass
class SenalOcular:
    t: np.ndarray
    fs: float
    x: np.ndarray
    y: np.ndarray
    unidad: str
    calibrada: bool
    estimulo_x: np.ndarray | None
    estimulo_y: np.ndarray | None
    bloque: np.ndarray  # str por muestra ("" si no hay estímulo)
    calibracion: calibration.Calibracion | None = None
    sacadas: list[Sacada] = field(default_factory=list)
    intrusion: list[bool] = field(default_factory=list)


def preparar_estimulo(estimulo: pd.DataFrame | None, t: np.ndarray):
    """Interpola el estímulo (t_s, x_deg, y_deg, bloque) en la rejilla ``t``."""
    if estimulo is None:
        return None, None, np.full(len(t), "", dtype=object)
    e = estimulo.sort_values("t_s")
    te = e["t_s"].to_numpy(dtype=float)
    ex = np.interp(t, te, e["x_deg"].to_numpy(dtype=float), left=np.nan, right=np.nan)
    ey = np.interp(t, te, e["y_deg"].to_numpy(dtype=float), left=np.nan, right=np.nan)
    # bloque: el último declarado antes de cada muestra (escalón)
    j = np.searchsorted(te, t, side="right") - 1
    bl = e["bloque"].astype(str).to_numpy()
    bloque = np.where(j >= 0, bl[np.clip(j, 0, len(bl) - 1)], "").astype(object)
    return ex, ey, bloque


def senal_ocular(cara: TablaPuntos, estimulo: pd.DataFrame | None, cfg: Config) -> SenalOcular:
    pos = posicion_relativa(cara, espejo=cfg.espejo)
    invalido = parpadeos(pos.apertura) | ~cara.presente[:, 0]
    h = np.where(invalido, np.nan, pos.h)
    v = np.where(invalido, np.nan, pos.v)
    # compensación de cabeza en los primeros segundos de fijación (o de la captura)
    t = cara.t_s
    if cara.matriz is not None and np.isfinite(cara.matriz).any():
        g, c, _ = pose_cabeza(cara.matriz)
        if estimulo is not None and (estimulo["bloque"] == "fijacion").any():
            t_fij = estimulo.loc[estimulo["bloque"] == "fijacion", "t_s"].to_numpy()
            m = (t >= t_fij.min()) & (t <= min(t_fij.max(), t_fij.min() + cfg.compensacion_s))
        else:
            m = t <= t[0] + cfg.compensacion_s
        h = ajustar_compensacion(h, g, c, m).aplicar(h, g, c)
        v = ajustar_compensacion(v, g, c, m).aplicar(v, g, c)
    fs = float(np.round(1.0 / np.median(np.diff(t))))
    h = interpolar_huecos(t, h, cfg.max_hueco_s)
    v = interpolar_huecos(t, v, cfg.max_hueco_s)
    tg, hg = remuestrear(t, h, fs)
    _, vg = remuestrear(t, v, fs)
    ex, ey, bloque = preparar_estimulo(estimulo, tg)
    cal = None
    x, y, unidad, calibrada = hg, vg, "ancho de ojo", False
    if ex is not None and ey is not None:
        try:
            cal = calibration.ajustar(hg, vg, ex, ey)
            x, y = cal.aplicar(hg, vg)
            unidad, calibrada = "°", True
        except ValueError:
            cal = None
    s = SenalOcular(
        tg,
        fs,
        x,
        y,
        unidad,
        calibrada,
        ex if calibrada else None,
        ey if calibrada else None,
        bloque,
        cal,
    )
    escala = 1.0 if calibrada else REL_POR_GRADO
    s.sacadas = detectar_sacadas(
        tg,
        x,
        y,
        fs,
        lam=cfg.lam,
        vel_min=cfg.vel_min_deg_s if calibrada else 0.0,
        dur_min_s=cfg.dur_min_s,
        sep_min_s=cfg.sep_min_s,
        amp_min=cfg.amp_min_deg * escala,
        ventana_s=cfg.ventana_s,
    )
    s.intrusion = clasificar_intrusiones(s.sacadas, x, y, s.estimulo_x, s.estimulo_y, fs)
    return s


def _metrica(nombre, modulo, unidad, ventanas_idx, estad: Callable, cfg: Config, **kw) -> Metrica:
    valor, lo, hi = ic_bootstrap(ventanas_idx, estad, cfg.n_bootstrap, 0.95, cfg.semilla)
    intervalo = Intervalo(inferior=lo, superior=hi) if np.isfinite(lo) and np.isfinite(hi) else None
    return Metrica(
        nombre=nombre,
        modulo=modulo,
        valor=float(valor) if np.isfinite(valor) else None,
        unidad=unidad,
        intervalo=intervalo,
        n_ventanas=len(ventanas_idx),
        **kw,
    )


def metricas_oculares(s: SenalOcular, cfg: Config) -> list[Metrica]:
    n = len(s.t)
    win = ventanas(s.t, cfg.ventana_bootstrap_s)
    valido = np.isfinite(s.x) & np.isfinite(s.y)
    es_fij = np.isin(s.bloque, BLOQUES_FIJACION)
    es_per = np.isin(s.bloque, BLOQUES_PERSECUCION)
    hay_estimulo = s.estimulo_x is not None
    region_intr = (es_fij | es_per) if hay_estimulo else np.ones(n, dtype=bool)
    region_fij = es_fij if hay_estimulo else np.ones(n, dtype=bool)
    sac_mask = metrics.mascara_sacadas(n, s.sacadas)

    on = np.array([sc.inicio for sc in s.sacadas], dtype=int)
    intr_idx = np.array([i for i, k in enumerate(s.intrusion) if k], dtype=int)
    intr_idx = intr_idx[region_intr[on[intr_idx]]] if intr_idx.size else intr_idx
    ang = np.array([s.sacadas[i].direccion for i in intr_idx])
    amp = np.array([s.sacadas[i].amplitud for i in intr_idx])
    on_intr = on[intr_idx] if intr_idx.size else np.array([], dtype=int)

    def sel(ws: list[np.ndarray]) -> np.ndarray:
        return np.concatenate(ws) if ws else np.array([], dtype=int)

    def eventos_en(ws, onsets):
        """Índices de eventos cuyo inicio cae en las ventanas elegidas (con repetición)."""
        out = []
        for w in ws:
            out.extend(np.flatnonzero((onsets >= w[0]) & (onsets <= w[-1])).tolist())
        return np.asarray(out, dtype=int)

    def tiempo_valido(ws, region) -> float:
        idx = sel(ws)
        return float(np.sum(valido[idx] & region[idx]) / s.fs)

    u = s.unidad
    out: list[Metrica] = []
    out.append(
        _metrica(
            "tasa_intrusiones",
            "ocular",
            "eventos/s",
            win,
            lambda ws: metrics.tasa_por_segundo(
                len(eventos_en(ws, on_intr)), tiempo_valido(ws, region_intr)
            ),
            cfg,
        )
    )
    out.append(
        _metrica(
            "amplitud_mediana_intrusiones",
            "ocular",
            u,
            win,
            lambda ws: (
                float(np.median(amp[eventos_en(ws, on_intr)]))
                if len(eventos_en(ws, on_intr))
                else float("nan")
            ),
            cfg,
        )
    )
    out.append(
        _metrica(
            "dispersion_direccional",
            "ocular",
            "adimensional (0-1)",
            win,
            lambda ws: metrics.dispersion_direccional(ang[eventos_en(ws, on_intr)], axial=True),
            cfg,
            nota=(
                "Axial (ángulos duplicados): ida y vuelta en la misma línea "
                "cuenta como una sola dirección."
            ),
        )
    )
    out.append(
        _metrica(
            "dispersion_direccional_vectorial",
            "ocular",
            "adimensional (0-1)",
            win,
            lambda ws: metrics.dispersion_direccional(ang[eventos_en(ws, on_intr)], axial=False),
            cfg,
            exploratoria=True,
            nota="Versión de la guía técnica; da ~1 en square-wave jerks horizontales.",
        )
    )

    def bcea_ws(ws):
        idx = sel(ws)
        idx = idx[region_fij[idx] & ~sac_mask[idx] & valido[idx]]
        return metrics.bcea(s.x[idx], s.y[idx]) if idx.size >= 3 else float("nan")

    out.append(_metrica("bcea_68", "ocular", f"{u}²", win, bcea_ws, cfg))

    if hay_estimulo:
        ex, ey = s.estimulo_x, s.estimulo_y
        assert ex is not None and ey is not None

        def rmse_ws(ws):
            idx = sel(ws)
            m = np.zeros(n, dtype=bool)
            m[idx] = True
            e2 = (s.x[idx] - ex[idx]) ** 2 + (s.y[idx] - ey[idx]) ** 2
            ok = np.isfinite(e2) & (es_fij | es_per)[idx]
            return float(np.sqrt(np.mean(e2[ok]))) if ok.any() else float("nan")

        out.append(_metrica("error_seguimiento_rmse", "ocular", u, win, rmse_ws, cfg))

        # ganancia: numerador y denominador por ventana para que el bootstrap sea exacto
        from neuroscan_cv.ocular.filters import savgol

        vx = savgol(s.x, s.fs, 0.1, 2, 1)
        vy = savgol(s.y, s.fs, 0.1, 2, 1)
        tx, ty = np.gradient(ex) * s.fs, np.gradient(ey) * s.fs
        okg = (
            np.isfinite(vx)
            & np.isfinite(vy)
            & np.isfinite(tx)
            & np.isfinite(ty)
            & es_per
            & ~sac_mask
            & (np.hypot(tx, ty) >= 1.0)
        )

        def gan_ws(ws):
            idx = sel(ws)
            idx = idx[okg[idx]]
            den = float(np.sum(tx[idx] ** 2 + ty[idx] ** 2))
            return (
                float(np.sum(vx[idx] * tx[idx] + vy[idx] * ty[idx]) / den)
                if den > 0
                else float("nan")
            )

        out.append(_metrica("ganancia_persecucion", "ocular", "adimensional", win, gan_ws, cfg))

    if s.calibrada:
        intr_sacadas = [
            s.sacadas[i] for i in range(len(s.sacadas)) if region_intr[s.sacadas[i].inicio]
        ]
        swj = emparejar_swj(intr_sacadas)
        on_swj = np.array([p.ida.inicio for p in swj], dtype=int)
        out.append(
            _metrica(
                "tasa_square_wave_jerks",
                "ocular",
                "eventos/min",
                win,
                lambda ws: (
                    60
                    * metrics.tasa_por_segundo(
                        len(eventos_en(ws, on_swj)), tiempo_valido(ws, region_intr)
                    )
                ),
                cfg,
                nota=(
                    "Definición de Nguyen et al. 2026 (1-8 °, 20-600 ms, ±45 °, similitud ≤ 0.25)."
                ),
            )
        )

    osc = oscilaciones_sacadicas(s.sacadas)
    on_osc = np.array([o.sacadas[0].inicio for o in osc], dtype=int)
    out.append(
        _metrica(
            "oscilaciones_sacadicas",
            "ocular",
            "eventos/min",
            win,
            lambda ws: (
                60
                * metrics.tasa_por_segundo(
                    len(eventos_en(ws, on_osc)), tiempo_valido(ws, np.ones(n, bool))
                )
            ),
            cfg,
            exploratoria=True,
            nota=(
                "Rachas de ≥3 sacadas espalda con espalda con cambio de sentido "
                "(tipo flutter/opsoclono)."
            ),
        )
    )
    fij_sac = [sc for sc in s.sacadas if region_fij[sc.inicio]]
    marcas = fases_rapidas_nistagmo(
        fij_sac, s.t, s.x, s.y, s.fs, vel_lenta_min=1.5 if s.calibrada else 1.5 * REL_POR_GRADO
    )
    on_nis = np.array([sc.inicio for sc, k in zip(fij_sac, marcas, strict=True) if k], dtype=int)
    out.append(
        _metrica(
            "fases_rapidas_nistagmo",
            "ocular",
            "eventos/min",
            win,
            lambda ws: (
                60
                * metrics.tasa_por_segundo(
                    len(eventos_en(ws, on_nis)), tiempo_valido(ws, region_fij)
                )
            ),
            cfg,
            exploratoria=True,
            nota="Sacadas precedidas por deriva lenta en sentido opuesto, en fijación.",
        )
    )
    return out


def metricas_motoras(
    manos: TablaPuntos | None,
    cuerpo: TablaPuntos | None,
    cfg: Config,
    estimulo: pd.DataFrame | None = None,
) -> list[Metrica]:
    """Métricas motoras. Si la señal no alcanza, ``valor`` es None con ``motivo_sin_valor``.

    Toques: con estímulo que trae el bloque ``toques`` solo se analiza ese bloque; con
    estímulo sin ese bloque o sin estímulo se analiza toda la captura (y se avisa en la nota).
    """
    out: list[Metrica] = []
    if manos is not None:
        mascara = None
        aviso: str | None = None
        if estimulo is not None:
            _, _, bloque = preparar_estimulo(estimulo, manos.t_s)
            m = np.asarray(bloque == "toques", dtype=bool)
            if m.any():
                mascara = m
            else:
                aviso = "El estímulo no tiene bloque 'toques': se analizó toda la captura."
        r = tapping.analizar(manos, mascara=mascara)
        perdida = r.estado == "mano_perdida"
        nota_mano = (
            f"Mano detectada en {r.pct_con_mano:.0f} % de los cuadros del bloque "
            f"(mínimo {tapping.PCT_MANO_MIN:.0f} %): no se puede saber cuántos toques hubo."
            if perdida
            else aviso
        )

        def mt(nombre: str, valor: float | None, unidad: str, nota: str | None = None) -> Metrica:
            return Metrica(
                nombre=nombre,
                modulo="motor",
                valor=None if perdida else valor,
                unidad=unidad,
                nota=nota_mano
                if (perdida or nota is None)
                else f"{nota} {nota_mano or ''}".strip(),
                motivo_sin_valor="HAND_LOST" if perdida else None,
            )

        out += [
            mt("toques_numero", float(r.n_toques), "toques"),
            mt("toques_frecuencia", _f(r.frecuencia_hz), "Hz"),
            mt("toques_intervalo_medio", _f(r.intervalo_medio_s), "s"),
            mt("toques_cv_intervalo", _f(r.cv_intervalo), "adimensional"),
            mt(
                "toques_decremento_amplitud",
                _f(r.decremento_amplitud),
                "fracción",
                "Cambio relativo de la recta de amplitud, primer a último toque.",
            ),
        ]
    if cuerpo is not None:
        a = activity.analizar(cuerpo)
        perdida = a.estado == "pose_perdida"
        nota_pose = (
            f"Cuerpo visible en {_pct(a.pct_cuadros_validos)} de los cuadros "
            f"(mínimo {activity.PCT_CUADROS_VALIDOS_MIN:.0f} %, con al menos "
            f"{activity.MIN_PUNTOS} puntos): no se calculó la actividad."
            if perdida
            else f"Puntos visibles en promedio: {a.n_puntos_medio:.1f} de "
            f"{len(activity.PUNTOS_ACTIVIDAD)}. Solo se compara con capturas de encuadre similar."
        )
        for nombre, valor, unidad in (
            ("indice_actividad", a.indice_actividad, "anchos de hombro/s"),
            ("porcentaje_en_movimiento", a.porcentaje_en_movimiento, "%"),
        ):
            out.append(
                Metrica(
                    nombre=nombre,
                    modulo="motor",
                    valor=None if perdida else _f(valor),
                    unidad=unidad,
                    nota=nota_pose,
                    motivo_sin_valor="POSE_LOST" if perdida else None,
                    cobertura_puntos=None if perdida else a.cobertura_puntos,
                )
            )
    return out


def _pct(x: float) -> str:
    return f"{x:.0f} %" if np.isfinite(x) else "0 %"


def metricas_orofaciales(cara: TablaPuntos) -> list[Metrica]:
    try:
        r = blendshapes.analizar(cara)
    except KeyError:
        return []
    return [
        Metrica(
            nombre="actividad_boca",
            modulo="orofacial",
            valor=_f(r.indice_actividad_boca),
            unidad="varianza",
            exploratoria=True,
        ),
        Metrica(
            nombre="cierres_mandibula",
            modulo="orofacial",
            valor=_f(r.cierres_por_minuto),
            unidad="eventos/min",
            exploratoria=True,
        ),
        Metrica(
            nombre="asimetria_boca",
            modulo="orofacial",
            valor=_f(r.indice_asimetria),
            unidad="adimensional (0-1)",
            exploratoria=True,
        ),
    ]


def _f(x: float) -> float | None:
    return float(x) if x is not None and np.isfinite(x) else None


def evaluar_calidad(
    cara: TablaPuntos,
    fps_esperado: float,
    por_cuadro: np.ndarray | None,
    modelo: ModeloCalidad | None,
) -> Calidad:
    """Decide si la captura sirve. Con ``modelo``, debe pasar las reglas **y** el modelo.

    Ninguno basta solo: el modelo suma todas las características y puede compensar un
    defecto; las reglas ven cada una por separado y no notan varios defectos medianos.
    """
    feats = resumen_captura(cara, fps_esperado, por_cuadro)
    base = rules.evaluar(feats)
    if modelo is None:
        return base
    x = np.array([feats.get(v, np.nan) for v in modelo.variables], dtype=float)
    p = float(modelo.probabilidad_valida(x[None, :])[0])
    pasa_modelo = p >= modelo.umbral
    motivos, codigos = base.motivos, base.codigos
    if base.valida and not pasa_modelo:
        # Los motivos de las reglas son más precisos; los del modelo solo se usan si las
        # reglas pasaron. En ese caso la luz ya se revisó: culparla confundiría a la persona.
        pares = [
            (m, c) for m, c in modelo.motivos_y_codigos(x) if c not in ("LOW_LIGHT", "HIGH_LIGHT")
        ] or [("Calidad insuficiente", "LOW_QUALITY")]
        motivos, codigos = [m for m, _ in pares], [c for _, c in pares]
    return Calidad(
        valida=base.valida and pasa_modelo,
        probabilidad_valida=p,
        motivos=motivos,
        codigos=codigos,
        caracteristicas=base.caracteristicas,
        metodo="reglas_y_modelo",
    )


def procesar(
    captura_id: str,
    cara: TablaPuntos,
    estimulo: pd.DataFrame | None = None,
    manos: TablaPuntos | None = None,
    cuerpo: TablaPuntos | None = None,
    fps_esperado: float | None = None,
    por_cuadro: np.ndarray | None = None,
    modelo_calidad: ModeloCalidad | None = None,
    cfg: Config | None = None,
    datos_sinteticos: bool = False,
) -> Resultado:
    cfg = cfg or Config()
    fps_medido = float(1.0 / np.median(np.diff(cara.t_s)))
    calidad = evaluar_calidad(cara, fps_esperado or round(fps_medido), por_cuadro, modelo_calidad)
    metricas_: list[Metrica] = []
    # Una captura que no pasó el control de calidad no produce métricas: la app nunca estima
    # con una mala captura. El motivo viaja en ``calidad.motivos`` y ``calidad.codigos``.
    if calidad.valida:
        if cara.presente[:, 0].sum() >= 10:
            s = senal_ocular(cara, estimulo, cfg)
            metricas_ += metricas_oculares(s, cfg)
            metricas_ += metricas_orofaciales(cara)
        metricas_ += metricas_motoras(manos, cuerpo, cfg, estimulo)
    modelos = {"cara": cara.version_modelo}
    if manos is not None:
        modelos["manos"] = manos.version_modelo
    if cuerpo is not None:
        modelos["cuerpo"] = cuerpo.version_modelo
    return Resultado(
        paquete_version=__version__,
        captura_id=captura_id,
        duracion_s=float(cara.t_s[-1] - cara.t_s[0]),
        fps_medido=fps_medido,
        calidad=calidad,
        metricas=metricas_,
        modelos=modelos,
        datos_sinteticos=datos_sinteticos,
    )
