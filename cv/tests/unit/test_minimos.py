import json
from pathlib import Path

import pytest

from neuroscan_cv import evaluate, minimos

RAIZ = Path(__file__).resolve().parents[3]


def _uno(resumen, exigencia):
    (r,) = minimos.revisar("x", resumen, [exigencia])
    return r.cumple


def test_revisar_minimos_y_maximos():
    res = {"a": {"b": 0.9}, "n": 3}
    assert _uno(res, {"ruta": ["a", "b"], "min": 0.9})
    assert not _uno(res, {"ruta": ["a", "b"], "min": 0.91})
    assert _uno(res, {"ruta": ["n"], "max": 3}) and not _uno(res, {"ruta": ["n"], "max": 2})


@pytest.mark.parametrize("valor", [None, float("nan"), float("inf"), "0.99"])
def test_un_valor_ausente_o_no_finito_falla(valor):
    assert not _uno({"a": valor}, {"ruta": ["a"], "min": 0.0})
    assert not _uno({}, {"ruta": ["a", "b"], "max": 1.0})


def test_solo_acepta_las_fallas_conocidas():
    e = {"ruta": ["no_cumplen"], "solo": ["x", "y"]}
    assert _uno({"no_cumplen": ["x"]}, e) and _uno({"no_cumplen": []}, e)
    assert not _uno({"no_cumplen": ["x", "nueva"]}, e)
    assert not _uno({}, e)


def test_exigencia_sin_limite_o_archivo_vacio_es_error(tmp_path):
    with pytest.raises(ValueError, match="no tiene límite"):
        minimos.revisar("x", {"a": 1}, [{"ruta": ["a"], "minimo": 1}])
    ruta = tmp_path / "m.json"
    ruta.write_text(json.dumps({"evaluaciones": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="no exige nada"):
        minimos.main(["--archivo", str(ruta)])


@pytest.mark.parametrize(("limite", "codigo"), [(0.0, 0), (1.01, 1)])
def test_el_comando_devuelve_1_si_algo_falla(tmp_path, limite, codigo):
    ruta, salida = tmp_path / "m.json", tmp_path / "resumen.md"
    ev = {"dataset": "avatar-sintetico", "fps": 60, "n": 4, "semilla": 0}
    ev["exigencias"] = [{"ruta": ["sensibilidad_intrusiones"], "min": limite}]
    ruta.write_text(json.dumps({"evaluaciones": [ev]}), encoding="utf-8")
    assert minimos.main(["--archivo", str(ruta), "--resumen", str(salida)]) == codigo
    texto = salida.read_text(encoding="utf-8")
    assert "SINTÉTICOS" in texto and ("**FALLA**" in texto) == bool(codigo)


def test_copia_del_modelo_para_kotlin_al_dia():
    copia = RAIZ / "android/cv-core/src/test/resources" / evaluate.RUTA_MODELO_CALIDAD.name
    assert json.loads(copia.read_text(encoding="utf-8")) == json.loads(
        evaluate.RUTA_MODELO_CALIDAD.read_text(encoding="utf-8")
    ), "Corre scripts/exportar_paridad_kotlin.py"
