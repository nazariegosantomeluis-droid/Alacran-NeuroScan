import numpy as np
import pytest
from scipy.signal import find_peaks

from neuroscan_cv.motor import picos


@pytest.mark.parametrize("semilla", range(40))
def test_igual_a_scipy_con_ruido(semilla):
    rng = np.random.default_rng(semilla)
    n = int(rng.integers(30, 600))
    t = np.arange(n) / 30.0
    x = 0.5 + 0.4 * np.cos(2 * np.pi * rng.uniform(0.5, 4) * t) + rng.normal(0, 0.08, n)
    prom = float(rng.uniform(0.02, 0.6))
    dist = float(rng.integers(1, 12))
    esperado, _ = find_peaks(x, prominence=prom, distance=dist)
    assert np.array_equal(picos.picos(x, prom, dist), esperado)
    esperado_min, _ = find_peaks(-x, prominence=prom, distance=dist)
    assert np.array_equal(picos.minimos(x, prom, dist), esperado_min)


@pytest.mark.parametrize("semilla", range(20))
def test_mesetas_igual_a_scipy(semilla):
    rng = np.random.default_rng(100 + semilla)
    x = rng.integers(0, 6, int(rng.integers(20, 200))).astype(float)
    for prom in (0.5, 1.0, 2.0):
        esperado, _ = find_peaks(x, prominence=prom)
        assert np.array_equal(picos.picos(x, prom), esperado)
    assert np.array_equal(picos.maximos_locales(x), find_peaks(x)[0])


def test_casos_triviales():
    assert picos.picos(np.array([1.0, 2.0])).size == 0
    assert picos.picos(np.zeros(50), 0.1, 3).size == 0
    assert np.array_equal(picos.picos(np.array([0.0, 1, 0, 2, 0]), 0.5, 1), [1, 3])


def test_rechaza_nan():
    with pytest.raises(ValueError):
        picos.picos(np.array([0.0, np.nan, 1.0]))
