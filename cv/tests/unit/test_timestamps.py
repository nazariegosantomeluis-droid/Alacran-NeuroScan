import numpy as np
import pandas as pd
import pytest

from neuroscan_cv.io import timestamps


def test_validar_rechaza_no_crecientes():
    with pytest.raises(ValueError):
        timestamps.validar_tiempos(np.array([0.0, 0.1, 0.1]))
    with pytest.raises(ValueError):
        timestamps.validar_tiempos(np.array([0.0, np.nan]))
    with pytest.raises(ValueError):
        timestamps.validar_tiempos(np.array([0.0]))


def test_cuadros_perdidos_detecta_huecos():
    t = np.arange(10) / 30.0
    t = np.delete(t, [4, 5])  # se perdieron 2 cuadros seguidos
    perd = timestamps.cuadros_perdidos(t, 30.0)
    assert perd.sum() == 2
    assert perd[4] == 2


def test_resumir_sin_perdidos():
    r = timestamps.resumir(np.arange(300) / 30.0, 30.0)
    assert r.cuadros_perdidos == 0
    assert r.fps_medido == pytest.approx(30.0)
    assert r.duracion_s == pytest.approx(299 / 30)


def test_csv_tiempos(tmp_path):
    ruta = tmp_path / "t.csv"
    pd.DataFrame({"t_ms": [1000.0, 1033.3, 1066.7]}).to_csv(ruta, index=False)
    t = timestamps.cargar_csv_tiempos(ruta)
    assert t[0] == 0.0
    assert t[-1] == pytest.approx(0.0667)
    with pytest.raises(ValueError):
        timestamps.cargar_csv_tiempos(ruta, columna="otra")
