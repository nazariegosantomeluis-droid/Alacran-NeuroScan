import numpy as np
import pytest

from neuroscan_cv.landmarks.tabla import TablaPuntos
from neuroscan_cv.motor import activity, tapping


def _manos(apertura: np.ndarray, fs: float = 30.0, ranura: int = 0) -> TablaPuntos:
    n = len(apertura)
    p = np.full((n, 2, 21, 3), np.nan)
    p[:, ranura, :, :] = 0.0
    p[:, ranura, 0, :2] = [100, 300]  # muñeca
    p[:, ranura, 9, :2] = [100, 200]  # base del dedo medio: escala 100 px
    p[:, ranura, 4, :2] = [100, 100]  # pulgar
    p[:, ranura, 8, 0] = 100 + 100 * apertura  # índice
    p[:, ranura, 8, 1] = 100
    pres = np.zeros((n, 2), bool)
    pres[:, ranura] = True
    return TablaPuntos("manos", np.arange(n) / fs, p, pres, 640, 480)


def test_cuenta_toques_y_frecuencia():
    fs = 30.0
    t = np.arange(int(10 * fs)) / fs
    ap = 0.5 + 0.5 * np.cos(2 * np.pi * 2.0 * t)  # 2 toques/s, mínimos en 0
    r = tapping.analizar(_manos(ap, fs))
    assert r.n_toques in (19, 20)
    assert r.frecuencia_hz == pytest.approx(2.0, abs=0.15)
    assert r.intervalo_medio_s == pytest.approx(0.5, abs=0.02)
    assert r.cv_intervalo < 0.05


def test_decremento_de_amplitud():
    fs = 60.0
    t = np.arange(int(10 * fs)) / fs
    env = np.linspace(1.0, 0.5, len(t))
    ap = env * (0.5 + 0.5 * np.cos(2 * np.pi * 2 * t))
    r = tapping.analizar(_manos(ap, fs))
    assert r.decremento_amplitud == pytest.approx(-0.5, abs=0.1)


def test_elige_la_mano_que_toca():
    fs = 30.0
    t = np.arange(300) / fs
    m = _manos(0.5 + 0.5 * np.cos(2 * np.pi * 2 * t), fs, ranura=1)
    assert tapping.ranura_mas_activa(m) == 1


def test_senal_plana_sin_toques():
    assert tapping.analizar(_manos(np.full(300, 0.4))).n_toques == 0


def _cuerpo(vel_muneca_px_s: float, fs=30.0, n=300) -> TablaPuntos:
    p = np.zeros((n, 1, 33, 3))
    p[:, 0, 11, :2] = [200, 200]
    p[:, 0, 12, :2] = [300, 200]  # hombros a 100 px
    t = np.arange(n) / fs
    for k in activity.PUNTOS_ACTIVIDAD:
        p[:, 0, k, :2] = [250, 300]
    p[:, 0, 15, 0] = 250 + vel_muneca_px_s * t
    p[:, 0, 16, 0] = 250 + vel_muneca_px_s * t
    p[:, 0, 13, 0] = 250 + vel_muneca_px_s * t
    p[:, 0, 14, 0] = 250 + vel_muneca_px_s * t
    p[:, 0, 0, 0] = 250 + vel_muneca_px_s * t
    return TablaPuntos("cuerpo", t, p, np.ones((n, 1), bool), 640, 480)


def test_actividad():
    quieto = activity.analizar(_cuerpo(0.0))
    assert quieto.indice_actividad == 0.0 and quieto.porcentaje_en_movimiento == 0.0
    mov = activity.analizar(_cuerpo(200.0))  # 5 de 9 puntos a 2 anchos de hombro/s
    assert mov.indice_actividad == pytest.approx(2.0)
    assert mov.porcentaje_en_movimiento == pytest.approx(100.0)
