import json

import numpy as np
import pytest

from neuroscan_cv.data import sintetico
from neuroscan_cv.pipeline import Config, procesar
from neuroscan_cv.schema import Resultado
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
