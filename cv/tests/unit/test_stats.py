import numpy as np
import pytest

from neuroscan_cv.schema import Calidad, Metrica, Resultado
from neuroscan_cv.stats import bootstrap, compare, mdc

# Datos de ejemplo de Shrout y Fleiss (1979), 6 sujetos x 4 jueces.
SF = np.array(
    [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]], float
)


def test_cci_shrout_fleiss():
    assert mdc.cci(SF, "1,1") == pytest.approx(0.17, abs=0.005)
    assert mdc.cci(SF, "2,1") == pytest.approx(0.29, abs=0.005)
    assert mdc.cci(SF, "3,1") == pytest.approx(0.71, abs=0.005)


def test_sem_y_cmd():
    assert mdc.sem(2.0, 0.75) == pytest.approx(1.0)
    assert mdc.cmd95(1.0) == pytest.approx(1.96 * np.sqrt(2))
    r = mdc.repetibilidad(SF)
    assert r.cmd95 == pytest.approx(1.96 * np.sqrt(2) * np.std(SF, ddof=1) * np.sqrt(1 - r.cci))


def test_cmd_json(tmp_path):
    r = mdc.repetibilidad(SF)
    mdc.guardar_cmd({"tasa_intrusiones": r}, tmp_path / "cmd.json", "v-sintetica")
    assert mdc.cargar_cmd(tmp_path / "cmd.json") == {"tasa_intrusiones": pytest.approx(r.cmd95)}


def test_cci_errores():
    with pytest.raises(ValueError):
        mdc.cci(np.array([[1.0, np.nan], [2.0, 3.0]]))
    with pytest.raises(ValueError):
        mdc.cci(SF, "4,1")


def test_ventanas():
    w = bootstrap.ventanas(np.arange(0, 95, 0.5), 10.0)
    assert len(w) == 9  # la última (90-94.5 s) cubre 4.5 s < 5 s y se descarta
    assert all(len(x) == 20 for x in w)


def test_bootstrap_reproducible_y_cubre_la_media(rng):
    datos = list(rng.normal(5, 1, 30))
    est = lambda b: float(np.mean(b))  # noqa: E731
    v1 = bootstrap.ic_bootstrap(datos, est, semilla=7)
    v2 = bootstrap.ic_bootstrap(datos, est, semilla=7)
    assert v1 == v2
    assert v1[1] < 5 < v1[2] and v1[1] < v1[0] < v1[2]
    assert np.isnan(bootstrap.ic_bootstrap([1.0], est)[1])


def _res(valida, valor, unidad="eventos/s"):
    return Resultado(
        paquete_version="t",
        captura_id="c",
        duracion_s=90,
        fps_medido=30,
        calidad=Calidad(valida=valida),
        # una captura no válida no trae métricas (regla del esquema)
        metricas=(
            [Metrica(nombre="tasa_intrusiones", modulo="ocular", valor=valor, unidad=unidad)]
            if valida
            else []
        ),
    )


def test_comparar_tres_casos():
    cmd = {"tasa_intrusiones": 0.2}
    assert (
        compare.comparar(_res(True, 0.5), _res(True, 0.55), cmd)[0].veredicto
        == "sin cambio detectable"
    )
    c = compare.comparar(_res(True, 0.5), _res(True, 0.9), cmd)[0]
    assert c.veredicto == "aumentó" and c.diferencia == pytest.approx(0.4)
    assert compare.comparar(_res(True, 0.5), _res(True, 0.1), cmd)[0].veredicto == "disminuyó"
    assert compare.comparar(_res(False, 0.5), _res(True, 0.9), cmd)[0].veredicto == "no comparable"
    assert compare.comparar(_res(True, 0.5), _res(True, None), cmd)[0].veredicto == "no comparable"
    assert (
        compare.comparar(_res(True, 0.5), _res(True, 0.9, "°"), cmd)[0].veredicto == "no comparable"
    )
