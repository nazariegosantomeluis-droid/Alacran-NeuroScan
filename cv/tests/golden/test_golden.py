"""Pruebas de referencia: un cambio de código no puede mover una métrica sin avisar.

Los clips son SINTÉTICOS (ver neuroscan_cv/golden.py). Si un cambio de definición es
intencional, se documenta en docs/metricas.md y se regenera con
``python scripts/generar_golden.py``.
"""

import json
import math
from pathlib import Path

import pytest

from neuroscan_cv.golden import CLIPS, procesar_golden

DATOS = Path(__file__).parent / "datos"
TOL_REL, TOL_ABS = 1e-6, 1e-9


@pytest.mark.parametrize("nombre", sorted(CLIPS))
def test_golden(nombre):
    esperado = json.loads((DATOS / f"{nombre}.json").read_text(encoding="utf-8"))
    obtenido = procesar_golden(DATOS / f"{nombre}.npz", nombre).model_dump(mode="json")
    assert obtenido["calidad"]["valida"] == esperado["calidad"]["valida"]
    e = {m["nombre"]: m for m in esperado["metricas"]}
    o = {m["nombre"]: m for m in obtenido["metricas"]}
    assert e.keys() == o.keys()
    for k in e:
        ve, vo = e[k]["valor"], o[k]["valor"]
        if ve is None:
            assert vo is None, k
            continue
        assert math.isclose(vo, ve, rel_tol=TOL_REL, abs_tol=TOL_ABS), f"{nombre}:{k} {vo} != {ve}"
        assert o[k]["unidad"] == e[k]["unidad"]
