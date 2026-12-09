import numpy as np
import pytest

from neuroscan_cv.ocular import filters


def test_interpola_solo_huecos_cortos():
    t = np.arange(30) / 30
    x = t * 2.0
    x[5:7] = np.nan  # 2 cuadros: hueco de 100 ms entre válidos -> se interpola
    x[15:22] = np.nan  # largo -> queda NaN
    y = filters.interpolar_huecos(t, x, max_hueco_s=0.1)
    np.testing.assert_allclose(y[5:7], t[5:7] * 2.0)
    assert np.isnan(y[15:22]).all()


def test_no_interpola_extremos():
    t = np.arange(10) / 30
    x = np.ones(10)
    x[:2] = np.nan
    assert np.isnan(filters.interpolar_huecos(t, x)[:2]).all()


def test_remuestreo_lineal_exacto_y_nan():
    t = np.array([0.0, 0.03, 0.07, 0.1, 0.13, 0.17, 0.2])
    x = 3 * t + 1
    tg, xg = filters.remuestrear(t, x, 50.0)
    np.testing.assert_allclose(xg, 3 * tg + 1)
    x[3] = np.nan
    tg, xg = filters.remuestrear(t, x, 50.0)
    malos = (tg > 0.07) & (tg < 0.13)
    assert np.isnan(xg[malos]).all()
    assert np.isfinite(xg[~malos]).all()


@pytest.mark.parametrize("fs", [30.0, 60.0, 120.0])
def test_derivada_de_recta_y_parabola(fs):
    t = np.arange(200) / fs
    np.testing.assert_allclose(filters.savgol(4 * t - 1, fs, deriv=1), 4.0, atol=1e-9)
    v = filters.savgol(t**2, fs, ventana_s=0.1, deriv=1)
    np.testing.assert_allclose(v[5:-5], 2 * t[5:-5], atol=1e-9)


def test_savgol_respeta_nan_y_tramos_cortos():
    x = np.arange(20, dtype=float)
    x[10] = np.nan
    s = filters.savgol(x, 30.0, deriv=1)
    assert np.isnan(s[10])
    assert np.isfinite(s[:10]).all()


def test_ventana_impar():
    assert filters.ventana_impar(30, 0.05, 2) == 3
    assert filters.ventana_impar(60, 0.1, 2) == 7
    assert filters.ventana_impar(120, 0.05, 2) % 2 == 1


def test_coeficientes_exportados_reproducen_scipy():
    c = filters.coeficientes_savgol(60.0, 0.1, 2)
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(size=100))
    n = c["ventana_muestras"]
    h = n // 2
    d_ref = filters.savgol(x, 60.0, 0.1, 2, deriv=1)
    d_man = np.array([np.dot(c["derivada"], x[i - h : i + h + 1]) for i in range(h, 100 - h)])
    np.testing.assert_allclose(d_man, d_ref[h : 100 - h], atol=1e-9)
