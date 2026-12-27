"""Los casos completos que usará Kotlin siguen dando lo mismo en Python.

Si falla por un cambio intencional: ``python scripts/exportar_casos_kotlin.py``.
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neuroscan_cv import __version__, casos
from neuroscan_cv.evaluate import RUTA_MODELO_CALIDAD
from neuroscan_cv.quality.model import ModeloCalidad
from neuroscan_cv.schema import Resultado
from neuroscan_cv.stats.bootstrap import ic_bootstrap

DATOS = Path(__file__).resolve().parents[3] / "android/cv-core/src/test/resources/casos"
INDICE = json.loads((DATOS / "indice.json").read_text(encoding="utf-8"))
MODELO = ModeloCalidad.cargar(RUTA_MODELO_CALIDAD)
# lo que cambia al subir de versión sin que cambie ningún número
SIN_COMPARAR = {"paquete_version"}


def igual(obtenido, esperado, ruta="", rel=1e-6):
    if isinstance(esperado, dict):
        assert obtenido.keys() == esperado.keys(), ruta
        for k in esperado.keys() - SIN_COMPARAR:
            igual(obtenido[k], esperado[k], f"{ruta}/{k}", rel)
    elif isinstance(esperado, list):
        assert len(obtenido) == len(esperado), ruta
        for i, (o, e) in enumerate(zip(obtenido, esperado, strict=True)):
            igual(o, e, f"{ruta}[{i}]", rel)
    elif isinstance(esperado, float) and obtenido is not None:
        assert obtenido == pytest.approx(esperado, rel=rel, abs=1e-9), ruta
    else:
        assert obtenido == esperado, ruta


def test_el_indice_coincide_con_los_archivos():
    assert sorted(INDICE) == sorted(p.name.removesuffix(".json.gz") for p in DATOS.glob("*.gz"))
    assert len(INDICE) == len(casos.CASOS)


@pytest.mark.parametrize("nombre", INDICE)
def test_caso_completo(nombre):
    d = casos.leer_gz(DATOS / f"{nombre}.json.gz")
    assert d["sintetico"] and d["esperado"]["datos_sinteticos"]
    c = casos.caso_de_dict(d)
    igual(c.procesar(MODELO).model_dump(mode="json"), d["esperado"])

    # Un caso que cambia con diferencias de redondeo no serviría para comparar dos lenguajes.
    rng = np.random.default_rng(0)

    def mover(t):
        return (
            None if t is None else replace(t, puntos=t.puntos + rng.normal(0, 1e-9, t.puntos.shape))
        )

    c.cara, c.manos, c.cuerpo = mover(c.cara), mover(c.manos), mover(c.cuerpo)
    igual(c.procesar(MODELO).model_dump(mode="json"), d["esperado"], rel=1e-5)


def test_los_casos_cubren_lo_importante():
    r = {n: casos.leer_gz(DATOS / f"{n}.json.gz")["esperado"] for n in INDICE}
    codigos = {c for x in r.values() for c in x["calidad"]["codigos"]}
    sin_valor = {m["motivo_sin_valor"] for x in r.values() for m in x["metricas"]}
    assert {"FACE_LOST", "LOW_LIGHT", "BLUR", "EYES_CLOSED"} <= codigos
    assert {"HAND_LOST", "POSE_LOST"} <= sin_valor
    assert all(not x["metricas"] for x in r.values() if not x["calidad"]["valida"])
    for m in ("tasa_square_wave_jerks", "oscilaciones_sacadicas", "fases_rapidas_nistagmo"):
        assert any(x["valor"] for y in r.values() for x in y["metricas"] if x["nombre"] == m), m
    # c08: pasa las reglas y solo la rechaza el modelo
    c = casos.caso_de_dict(casos.leer_gz(DATOS / "c08_rechaza_solo_el_modelo_30.json.gz"))
    assert not c.procesar(MODELO).calidad.valida
    c.con_modelo = False
    assert c.procesar(MODELO).calidad.valida


def test_comparaciones():
    esperado = json.loads((DATOS / "comparaciones.json").read_text(encoding="utf-8"))
    r = {
        n: Resultado.model_validate(casos.leer_gz(DATOS / f"{n}.json.gz")["esperado"])
        for n in {x for par in casos.PARES_COMPARAR for x in par}
    }
    igual(casos.comparaciones(r), esperado)
    c = [x for p in esperado["pares"] for x in p["esperado"]]
    assert {x["veredicto"] for x in c} == {
        "no comparable",
        "sin cambio detectable",
        "aumentó",
        "disminuyó",
    }
    assert {x["motivo"] for x in c} == {
        "",
        "captura no válida",
        "métrica ausente",
        "valor no disponible",
        "unidades distintas",
        "encuadre distinto",
    }


@pytest.mark.parametrize("n", [200, 1000])
def test_la_tabla_de_remuestreos_reproduce_los_intervalos(n):
    tabla = json.loads((DATOS / "remuestreos.json").read_text(encoding="utf-8"))
    x = np.random.default_rng(1).normal(size=9)
    for k in range(2, 10):
        _, lo, hi = ic_bootstrap(list(x[:k]), np.mean, n_remuestreos=n)
        medias = [np.mean(x[sel]) for sel in tabla[str(k)][:n]]
        np.testing.assert_allclose([lo, hi], np.quantile(medias, [0.025, 0.975]), rtol=1e-12)


def test_version_congelada():
    """La versión del paquete, la del proyecto y la de los casos exportados son la misma."""
    proyecto = (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text(encoding="utf-8")
    assert f'\nversion = "{__version__}"\n' in proyecto
    for n in INDICE:
        v = casos.leer_gz(DATOS / f"{n}.json.gz")["esperado"]["paquete_version"]
        assert v == __version__, f"{n}: corre scripts/exportar_casos_kotlin.py"
