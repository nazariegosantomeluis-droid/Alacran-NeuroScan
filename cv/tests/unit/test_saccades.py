import numpy as np
import pytest

from neuroscan_cv.data import sintetico
from neuroscan_cv.ocular import saccades as sc


def test_sigma_mediana():
    v = np.array([-1.0, 1.0, -1.0, 1.0, 100.0])
    # mediana(v²)=1, mediana(v)=1 -> 0 -> cae al estimador de media
    assert sc.sigma_mediana(v) == pytest.approx(np.sqrt(np.mean(v**2) - np.mean(v) ** 2))
    u = np.array([-3.0, -1.0, 0.0, 2.0, 5.0])  # mediana(u²)=4, mediana(u)=0
    assert sc.sigma_mediana(u) == pytest.approx(2.0)


def _paso(fs, amp, ang_deg, ruido, rng, dur=3.0):
    t = np.arange(int(dur * fs)) / fs
    tt = np.arange(int(dur * 1000)) / 1000
    d = sintetico.duracion_sacada_s(amp)
    p = sintetico._perfil((tt - 1.5) / d)
    x = amp * np.cos(np.radians(ang_deg)) * p
    y = amp * np.sin(np.radians(ang_deg)) * p
    idx = np.round(t * 1000).astype(int)
    return t, x[idx] + rng.normal(0, ruido, len(t)), y[idx] + rng.normal(0, ruido, len(t))


@pytest.mark.parametrize("fs", [30.0, 60.0, 120.0])
@pytest.mark.parametrize("ang", [0.0, 90.0, 225.0])
def test_detecta_un_paso_con_amplitud_y_direccion(fs, ang, rng):
    t, x, y = _paso(fs, 6.0, ang, 0.1, rng)
    s = sc.detectar_sacadas(t, x, y, fs, amp_min=1.0)
    assert len(s) == 1
    assert s[0].amplitud == pytest.approx(6.0, abs=0.6)
    dif = np.degrees(np.angle(np.exp(1j * (s[0].direccion - np.radians(ang)))))
    assert abs(dif) < 8
    assert 1.45 <= s[0].t_inicio <= 1.6


def test_ruido_puro_casi_sin_sacadas(rng):
    fs = 60.0
    t = np.arange(int(60 * fs)) / fs
    x, y = rng.normal(0, 0.3, len(t)), rng.normal(0, 0.3, len(t))
    s = sc.detectar_sacadas(t, x, y, fs, amp_min=1.0)
    assert len(s) / 60.0 < 0.1  # menos de 1 falso positivo cada 10 s


def test_piso_de_velocidad(rng):
    t, x, y = _paso(60.0, 3.0, 0.0, 0.05, rng)
    assert len(sc.detectar_sacadas(t, x, y, 60.0, vel_min=1e6)) == 0


def _sac(t0, dx, dy, dur=0.03):
    return sc.Sacada(0, 1, t0, t0 + dur, dx, dy, 100.0)


def test_swj_definicion_nguyen():
    ida, vuelta = _sac(1.0, 2.0, 0.0), _sac(1.25, -2.1, 0.2)
    assert len(sc.emparejar_swj([ida, vuelta])) == 1
    # intervalo demasiado corto
    assert not sc.emparejar_swj([ida, _sac(1.04, -2.0, 0.0)])
    # misma dirección
    assert not sc.emparejar_swj([ida, _sac(1.25, 2.0, 0.0)])
    # amplitudes muy distintas (|2-4|/4 = 0.5 > 0.25)
    assert not sc.emparejar_swj([ida, _sac(1.25, -4.0, 0.0)])
    # amplitud fuera de 1-8 °
    assert not sc.emparejar_swj([_sac(1.0, 0.5, 0), _sac(1.3, -0.5, 0)])


def test_oscilaciones_alternantes():
    sacs = [_sac(1.0, 3, 0, 0.02), _sac(1.06, -3, 0, 0.02), _sac(1.12, 3, 0, 0.02), _sac(3.0, 3, 0)]
    osc = sc.oscilaciones_sacadicas(sacs)
    assert len(osc) == 1 and osc[0].n == 3 and osc[0].horizontal
    multi = [_sac(1.0, 3, 0, 0.02), _sac(1.06, -2, -2, 0.02), _sac(1.12, 0, 3, 0.02)]
    o2 = sc.oscilaciones_sacadicas(multi)
    assert len(o2) == 1 and not o2[0].horizontal


def test_intrusiones_en_fijacion_y_persecucion():
    fs = 60.0
    n = 600
    t = np.arange(n) / fs
    ox = np.zeros(n)
    oy = np.zeros(n)
    x = np.zeros(n)
    y = np.zeros(n)
    x[100:] = 2.0  # sacada que aleja de un estímulo quieto
    s1 = sc.Sacada(99, 100, t[99], t[100], 2.0, 0.0, 100)
    assert sc.clasificar_intrusiones([s1], x, y, ox, oy, fs) == [True]
    # persecución: el estímulo se mueve y el ojo se atrasa; la sacada de alcance no es intrusión
    ox2 = 10 * t
    x2 = np.where(t < 3, ox2 - 2.0, ox2)
    i = int(3 * fs)
    s2 = sc.Sacada(i - 1, i, t[i - 1], t[i], 2.0, 0.0, 100)
    assert sc.clasificar_intrusiones([s2], x2, y, ox2, oy, fs) == [False]
    # en persecución, una sacada que aleja del estímulo sí es intrusión
    x3 = np.where(t < 3, ox2, ox2 + 3.0)
    s3 = sc.Sacada(i - 1, i, t[i - 1], t[i], 3.0, 0.0, 100)
    assert sc.clasificar_intrusiones([s3], x3, y, ox2, oy, fs) == [True]
    # sin estímulo todo es intrusión
    assert sc.clasificar_intrusiones([s1, s2], x, y, None, None) == [True, True]


def test_fases_rapidas_de_nistagmo():
    fs = 60.0
    clip = sintetico.generar("nistagmo", 0, 20, fps=fs, ruido_deg=0.2, amplitud_deg=6)
    s = sc.detectar_sacadas(clip.t_s, clip.medido_x, clip.medido_y, fs, amp_min=1.0)
    marcas = sc.fases_rapidas_nistagmo(s, clip.t_s, clip.medido_x, clip.medido_y, fs)
    assert np.mean(marcas) > 0.8
    fij = sintetico.generar("swj", 0, 20, fps=fs, ruido_deg=0.2, amplitud_deg=4)
    s2 = sc.detectar_sacadas(fij.t_s, fij.medido_x, fij.medido_y, fs, amp_min=1.0)
    m2 = sc.fases_rapidas_nistagmo(s2, fij.t_s, fij.medido_x, fij.medido_y, fs)
    assert np.mean(m2) < 0.2
