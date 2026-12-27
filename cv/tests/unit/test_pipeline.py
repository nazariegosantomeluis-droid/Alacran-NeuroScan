import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neuroscan_cv.data import sintetico
from neuroscan_cv.landmarks.tabla import TablaPuntos
from neuroscan_cv.pipeline import Config, metricas_motoras, procesar
from neuroscan_cv.quality.model import ModeloCalidad
from neuroscan_cv.schema import Calidad, Resultado
from neuroscan_cv.stats.compare import comparar

CFG = Config(n_bootstrap=100)


def _correr(patron, semilla=0, con_estimulo=True, **kw):
    clip, est = sintetico.protocolo_guiado(patron, semilla=semilla, **kw)
    return procesar(
        "t",
        sintetico.a_tabla_cara(clip),
        est if con_estimulo else None,
        cfg=CFG,
        datos_sinteticos=True,
    )


def test_resultado_valido_y_serializable():
    r = _correr("swj", amplitud_deg=4)
    d = json.loads(r.model_dump_json())
    assert Resultado.model_validate(d) == r
    assert r.datos_sinteticos and r.calidad.valida
    assert r.metrica("tasa_intrusiones").unidad == "eventos/s"
    assert r.metrica("bcea_68").unidad == "°²"
    m = r.metrica("tasa_intrusiones")
    assert m.intervalo is not None and m.intervalo.inferior <= m.valor <= m.intervalo.superior


def test_opsoclono_mas_disperso_que_nistagmo():
    op = _correr("opsoclono", 1, amplitud_deg=6).metrica("dispersion_direccional").valor
    ni = _correr("nistagmo", 1, amplitud_deg=6).metrica("dispersion_direccional").valor
    sw = _correr("swj", 1, amplitud_deg=4).metrica("dispersion_direccional").valor
    assert op > 0.6 and ni < 0.35 and sw < 0.35


def test_fijacion_limpia_pocas_intrusiones_y_buena_persecucion():
    r = _correr("fijacion", 2)
    assert r.metrica("tasa_intrusiones").valor < 0.1
    assert r.metrica("ganancia_persecucion").valor == pytest.approx(1.0, abs=0.05)
    assert r.metrica("error_seguimiento_rmse").valor < 1.0


def test_modo_pasivo_en_unidades_relativas():
    r = _correr("opsoclono", 3, con_estimulo=False, amplitud_deg=6)
    assert r.metrica("amplitud_mediana_intrusiones").unidad == "ancho de ojo"
    with pytest.raises(KeyError):
        r.metrica("ganancia_persecucion")


def test_sin_rostro_no_hay_metricas_oculares():
    clip, est = sintetico.protocolo_guiado("fijacion", fps=30)
    cara = sintetico.a_tabla_cara(clip)
    cara.puntos[:] = np.nan
    cara.presente[:] = False
    r = procesar("t", cara, est, cfg=CFG)
    assert not r.calidad.valida
    assert not [m for m in r.metricas if m.modulo == "ocular"]


def test_dos_capturas_identicas_con_ruido_sin_cambio():
    """Prueba pedida en el plan: capturas iguales con ruido pequeño -> sin cambio detectable."""
    a = _correr("swj", 10, amplitud_deg=4, ruido_deg=0.2)
    clip, est = sintetico.protocolo_guiado("swj", semilla=10, amplitud_deg=4, ruido_deg=0.2)
    clip.medido_x = clip.medido_x + np.random.default_rng(99).normal(0, 0.02, len(clip.t_s))
    b = procesar("t", sintetico.a_tabla_cara(clip), est, cfg=CFG)
    cmd = {"tasa_intrusiones": 0.2, "dispersion_direccional": 0.2, "bcea_68": 1.0}
    assert {c.veredicto for c in comparar(a, b, cmd)} == {"sin cambio detectable"}


def test_compensacion_de_cabeza_en_pipeline():
    sin = _correr("fijacion", 4, mov_cabeza_deg=0.0).metrica("bcea_68").valor
    con = _correr("fijacion", 4, mov_cabeza_deg=8.0).metrica("bcea_68").valor
    assert con == pytest.approx(sin, rel=0.25)


# ---------------------------------------------------------------------------
# Métricas motoras en el pipeline
# ---------------------------------------------------------------------------
def _manos_con_apertura(ap, fs=30.0):
    n = len(ap)
    p = np.full((n, 2, 21, 3), np.nan)
    p[:, 0] = 0.0
    p[:, 0, 0, :2] = [100, 300]
    p[:, 0, 9, :2] = [100, 200]
    p[:, 0, 4, :2] = [100, 100]
    p[:, 0, 8, 0] = 100 + 100 * ap
    p[:, 0, 8, 1] = 100
    pres = np.zeros((n, 2), bool)
    pres[:, 0] = np.isfinite(ap)
    return TablaPuntos("manos", np.arange(n) / fs, p, pres, 640, 480)


def _estimulo(*tramos):
    """tramos: (t_inicio_s, bloque)."""
    return pd.DataFrame(
        {
            "t_s": [t for t, _ in tramos],
            "x_deg": 0.0,
            "y_deg": 0.0,
            "bloque": [b for _, b in tramos],
        }
    )


def _metrica(ms, nombre):
    return next(m for m in ms if m.nombre == nombre)


def test_toques_solo_cuentan_en_el_bloque_toques_del_estimulo():
    fs = 30.0
    t = np.arange(int(30 * fs)) / fs
    ap = 0.5 + 0.5 * np.cos(2 * np.pi * 2.0 * t)  # golpea todo el tiempo, también en fijación
    manos = _manos_con_apertura(ap, fs)
    est = _estimulo((0, "fijacion"), (10, "toques"), (20, "fijacion"))
    ms = metricas_motoras(manos, None, CFG, est)
    n = _metrica(ms, "toques_numero")
    assert n.valor is not None and 18 <= n.valor <= 21  # 10 s a 2 toques/s, no 30 s
    assert _metrica(ms, "toques_frecuencia").valor == pytest.approx(2.0, abs=0.2)
    assert _metrica(ms, "toques_intervalo_medio").valor == pytest.approx(0.5, abs=0.03)
    assert n.motivo_sin_valor is None and n.nota is None


def test_estimulo_sin_bloque_toques_analiza_todo_y_avisa():
    fs = 30.0
    t = np.arange(int(10 * fs)) / fs
    manos = _manos_con_apertura(0.5 + 0.5 * np.cos(2 * np.pi * 2.0 * t), fs)
    ms = metricas_motoras(manos, None, CFG, _estimulo((0, "fijacion")))
    n = _metrica(ms, "toques_numero")
    assert n.valor is not None and n.valor > 15
    assert n.nota is not None and "toques" in n.nota


def test_mano_perdida_da_valor_nulo_y_codigo_no_cero_toques():
    fs = 30.0
    t = np.arange(int(10 * fs)) / fs
    ap = 0.5 + 0.5 * np.cos(2 * np.pi * 2.0 * t)
    ap[: int(0.7 * len(t))] = np.nan
    ms = metricas_motoras(_manos_con_apertura(ap, fs), None, CFG)
    for m in ms:
        assert m.valor is None and m.motivo_sin_valor == "HAND_LOST"
    assert "no se puede saber" in (_metrica(ms, "toques_numero").nota or "")
    # una mano que se ve bien pero no toca SÍ es un 0 real
    ms0 = metricas_motoras(_manos_con_apertura(np.full(300, 0.4)), None, CFG)
    n0 = _metrica(ms0, "toques_numero")
    assert n0.valor == 0.0 and n0.motivo_sin_valor is None


def test_pose_perdida_da_valor_nulo_y_codigo():
    n = 300
    cuerpo = TablaPuntos(
        "cuerpo",
        np.arange(n) / 30.0,
        np.full((n, 1, 33, 3), np.nan),
        np.zeros((n, 1), bool),
        640,
        480,
    )
    ms = metricas_motoras(None, cuerpo, CFG)
    assert {m.nombre for m in ms} == {"indice_actividad", "porcentaje_en_movimiento"}
    assert all(m.valor is None and m.motivo_sin_valor == "POSE_LOST" for m in ms)


def test_actividad_informa_cuantos_puntos_se_vieron():
    """Decisión 0002: sin ese dato no se sabe si dos capturas son comparables."""
    n = 300
    p = np.zeros((n, 1, 33, 3))
    p[:, 0, 12, 0] = 100.0  # hombros a 100 px
    vis = np.ones((n, 1, 33))
    vis[:, 0, [25, 26, 27, 28]] = 0.05  # piernas fuera del cuadro
    cuerpo = TablaPuntos(
        "cuerpo", np.arange(n) / 30.0, p, np.ones((n, 1), bool), 640, 480, visibilidad=vis
    )
    for m in metricas_motoras(None, cuerpo, CFG):
        assert m.valor == 0.0 and "5.0 de 9" in (m.nota or "")


def test_mismo_movimiento_con_otro_encuadre_no_es_comparable():
    """El riesgo de la decisión 0002, de punta a punta: solo se mueven los brazos."""
    n, fs = 300, 30.0
    t = np.arange(n) / fs
    p = np.zeros((n, 1, 33, 3))
    p[:, 0, 12, 0] = 100.0  # hombros a 100 px
    for k in (13, 14, 15, 16):
        p[:, 0, k, 0] = 100.0 * t  # 1 ancho de hombros por segundo

    def captura(ocultos):
        vis = np.ones((n, 1, 33))
        vis[:, 0, ocultos] = 0.05
        cuerpo = TablaPuntos("cuerpo", t, p, np.ones((n, 1), bool), 640, 480, visibilidad=vis)
        return Resultado(
            paquete_version="t",
            captura_id="c",
            duracion_s=10,
            fps_medido=fs,
            calidad=Calidad(valida=True),
            metricas=metricas_motoras(None, cuerpo, CFG),
        )

    sin_piernas, completo = captura([25, 26, 27, 28]), captura([])
    a, b = (r.metrica("indice_actividad") for r in (sin_piernas, completo))
    assert a.valor == pytest.approx(1.0, abs=0.01) and b.valor == pytest.approx(0.0, abs=0.01)
    assert a.cobertura_puntos is not None and sum(a.cobertura_puntos.values()) == pytest.approx(5)
    assert a.cobertura_puntos["rodilla_izq"] == 0.0 and a.cobertura_puntos["nariz"] == 1.0
    cmd = {"indice_actividad": 0.2, "porcentaje_en_movimiento": 5.0}
    assert {c.motivo for c in comparar(sin_piernas, completo, cmd)} == {"encuadre distinto"}
    assert {c.veredicto for c in comparar(completo, completo, cmd)} == {"sin cambio detectable"}
    # el JSON conserva la cobertura
    assert Resultado.model_validate_json(completo.model_dump_json()) == completo


def test_resultado_con_motora_perdida_sigue_validando_y_serializa():
    clip, est = sintetico.protocolo_guiado("swj", amplitud_deg=4)
    manos = _manos_con_apertura(np.full(300, np.nan))
    r = procesar(
        "t", sintetico.a_tabla_cara(clip), est, manos=manos, cfg=CFG, datos_sinteticos=True
    )
    d = json.loads(r.model_dump_json())
    assert Resultado.model_validate(d) == r
    m = next(x for x in d["metricas"] if x["nombre"] == "toques_numero")
    assert m["valor"] is None and m["motivo_sin_valor"] == "HAND_LOST"
    assert d["calidad"]["codigos"] == []  # captura válida: sin motivos ni códigos


# ---------------------------------------------------------------------------
# Captura no válida: no se estima nada
# ---------------------------------------------------------------------------
def test_captura_invalida_no_devuelve_ninguna_metrica():
    clip, est = sintetico.protocolo_guiado("swj", amplitud_deg=4)
    cara = sintetico.a_tabla_cara(clip)
    t = np.arange(300) / 30.0
    manos = _manos_con_apertura(0.5 + 0.5 * np.cos(2 * np.pi * 2.0 * t))
    oscuro = np.tile([10.0, 35.0, 1500.0], (cara.n, 1))  # brillo de ojos 10: poca luz
    r = procesar("t", cara, est, manos=manos, por_cuadro=oscuro, cfg=CFG)
    assert not r.calidad.valida
    assert r.calidad.codigos == ["LOW_LIGHT"] and r.calidad.motivos == ["Poca luz"]
    assert r.metricas == []  # ni oculares, ni orofaciales, ni motoras
    d = json.loads(r.model_dump_json())
    assert Resultado.model_validate(d) == r and d["metricas"] == []


def test_la_misma_captura_con_buena_luz_si_tiene_metricas():
    clip, est = sintetico.protocolo_guiado("swj", amplitud_deg=4)
    cara = sintetico.a_tabla_cara(clip)
    claro = np.tile([120.0, 35.0, 1500.0], (cara.n, 1))
    r = procesar("t", cara, est, por_cuadro=claro, cfg=CFG)
    assert r.calidad.valida and r.calidad.codigos == []
    assert len(r.metricas) > 0


MODELO_INCLUIDO = Path(__file__).resolve().parents[2] / "models" / "calidad_SINTETICO.json"


def _calidad(modelo, fila=(120.0, 35.0, 1500.0), fps_esperado=60.0):
    """Protocolo a 60 fps con ``fila`` = (brillo, contraste, nitidez) en todos los cuadros."""
    clip, est = sintetico.protocolo_guiado("swj", amplitud_deg=4)
    cara = sintetico.a_tabla_cara(clip)
    return procesar(
        "t",
        cara,
        est,
        por_cuadro=np.tile(list(fila), (cara.n, 1)),
        fps_esperado=fps_esperado,
        modelo_calidad=modelo,
        cfg=CFG,
    )


def test_con_modelo_se_exigen_las_reglas_y_el_modelo():
    m = ModeloCalidad.cargar(MODELO_INCLUIDO)
    buena = _calidad(m)
    assert buena.calidad.valida and buena.metricas and buena.calidad.codigos == []
    assert buena.calidad.metodo == "reglas_y_modelo"
    assert buena.calidad.probabilidad_valida >= m.umbral

    # el modelo la acepta (compensa la poca luz con todo lo demás), las reglas no
    oscura = _calidad(m, (35.0, 35.0, 1500.0))
    assert oscura.calidad.probabilidad_valida >= m.umbral
    assert not oscura.calidad.valida and oscura.metricas == []
    assert oscura.calidad.codigos == ["LOW_LIGHT"]

    # las reglas la aceptan, el modelo no
    m.umbral = 1.1
    dudosa = _calidad(m)
    assert _calidad(None).calidad.valida
    assert not dudosa.calidad.valida and dudosa.metricas == []
    assert dudosa.calidad.codigos and len(dudosa.calidad.codigos) == len(dudosa.calidad.motivos)


def test_motivos_del_modelo_no_culpan_a_la_luz_que_las_reglas_aprobaron():
    m = ModeloCalidad.cargar(MODELO_INCLUIDO)
    m.umbral = 1.1  # el modelo rechaza siempre
    m.coef = np.where(np.array(m.variables) == "brillo_ojos", -1.0, 0.0)
    c = _calidad(m, (200.0, 35.0, 1500.0)).calidad
    assert [k for _, k in m.motivos_y_codigos(np.array([200.0] + [np.nan] * 9))] == ["HIGH_LIGHT"]
    assert c.codigos == ["LOW_QUALITY"] and c.motivos == ["Calidad insuficiente"]


def test_sin_modelo_deciden_solo_las_reglas():
    c = _calidad(None).calidad
    assert c.valida and c.metodo == "reglas" and c.probabilidad_valida is None
    # un JSON anterior, donde decidía solo el modelo, se sigue leyendo
    assert Calidad(valida=True, metodo="modelo").metodo == "modelo"


def test_el_esquema_rechaza_resultado_invalido_con_metricas():
    from neuroscan_cv.schema import Calidad, Metrica

    with pytest.raises(ValueError, match="no válida"):
        Resultado(
            paquete_version="t",
            captura_id="c",
            duracion_s=90,
            fps_medido=30,
            calidad=Calidad(valida=False, motivos=["Poca luz"], codigos=["LOW_LIGHT"]),
            metricas=[Metrica(nombre="x", modulo="ocular", valor=1.0, unidad="u")],
        )
