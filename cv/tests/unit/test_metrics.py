import numpy as np
import pytest

from neuroscan_cv.ocular import metrics


def test_dispersion_ocho_direcciones_cerca_de_1():
    ang = np.radians(np.arange(0, 360, 45))
    assert metrics.dispersion_direccional(ang, axial=True) == pytest.approx(1.0, abs=1e-12)
    assert metrics.dispersion_direccional(ang, axial=False) == pytest.approx(1.0, abs=1e-12)


def test_dispersion_una_direccion_es_0():
    assert metrics.dispersion_direccional(np.full(10, 0.3)) == pytest.approx(0.0, abs=1e-12)


def test_ida_y_vuelta_axial_vs_vectorial():
    ang = np.array([0.0, np.pi] * 5)
    assert metrics.dispersion_direccional(ang, axial=True) == pytest.approx(0.0, abs=1e-12)
    assert metrics.dispersion_direccional(ang, axial=False) == pytest.approx(1.0, abs=1e-12)


def test_dispersion_pocos_eventos_nan():
    assert np.isnan(metrics.dispersion_direccional(np.array([0.1, 0.2])))


def test_bcea_analitico_y_cobertura(rng):
    sx, sy = 0.5, 0.2
    x, y = rng.normal(0, sx, 200_000), rng.normal(0, sy, 200_000)
    b = metrics.bcea(x, y)
    assert b == pytest.approx(2 * metrics.K_68 * np.pi * sx * sy, rel=0.01)
    # ~68.2 % de los puntos cae dentro de la elipse de Mahalanobis correspondiente
    d2 = (x / sx) ** 2 + (y / sy) ** 2
    assert np.mean(d2 <= 2 * metrics.K_68) == pytest.approx(0.682, abs=0.005)


def test_bcea_con_correlacion(rng):
    x = rng.normal(0, 1, 100_000)
    y = 0.8 * x + rng.normal(0, 0.6, 100_000)
    sx, sy = np.std(x, ddof=1), np.std(y, ddof=1)
    rho = np.corrcoef(x, y)[0, 1]
    assert metrics.bcea(x, y) == pytest.approx(
        2 * metrics.K_68 * np.pi * sx * sy * np.sqrt(1 - rho**2)
    )


def test_rmse_y_ganancia():
    fs = 60.0
    t = np.arange(1200) / fs
    obj = 10 * np.sin(2 * np.pi * 0.3 * t)
    ojo = 0.8 * obj
    z = np.zeros_like(t)
    assert metrics.ganancia_persecucion(ojo, z, obj, z, fs, []) == pytest.approx(0.8, abs=1e-3)
    assert metrics.error_seguimiento_rmse(obj + 1.0, z, obj, z) == pytest.approx(1.0)


def test_tasa_y_amplitud():
    assert metrics.tasa_por_segundo(6, 3.0) == 2.0
    assert np.isnan(metrics.tasa_por_segundo(1, 0.0))
    assert np.isnan(metrics.amplitud_mediana([]))
