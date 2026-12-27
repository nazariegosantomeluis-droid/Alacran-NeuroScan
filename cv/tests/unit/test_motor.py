import numpy as np
import pytest

from neuroscan_cv.data import sintetico_motor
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


# ---------------------------------------------------------------------------
# Actividad: visibilidad, suavizado, mínimo de puntos
# ---------------------------------------------------------------------------
def _cuerpo_ruidoso(sigma_px=1.0, fs=30.0, n=900, vel_px_s=0.0, vis=None, seed=0):
    """Persona con hombros a 100 px; ``sigma_px`` es el temblor del detector."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    base = np.zeros((33, 2))
    base[11], base[12] = [200, 200], [300, 200]
    for k in activity.PUNTOS_ACTIVIDAD:
        base[k] = [250, 300]
    p = np.zeros((n, 1, 33, 3))
    p[:, 0, :, :2] = base[None] + rng.normal(0, sigma_px, (n, 33, 2))
    for k in (0, 13, 14, 15, 16):
        p[:, 0, k, 0] += vel_px_s * t
    return TablaPuntos("cuerpo", t, p, np.ones((n, 1), bool), 640, 480, visibilidad=vis)


def test_actividad_persona_quieta_con_temblor_no_cuenta_como_movimiento():
    """Regresión: con 1 px de temblor, sin suavizar daba ~50 % "en movimiento"."""
    t = _cuerpo_ruidoso(sigma_px=1.0)
    crudo = activity.analizar(t, ventana_s=0.0)  # comportamiento anterior
    assert crudo.porcentaje_en_movimiento > 30.0  # el defecto que se corrige
    r = activity.analizar(t)
    assert r.estado == "ok"
    assert r.porcentaje_en_movimiento < 5.0
    assert r.indice_actividad < 0.25


def test_actividad_suavizado_conserva_el_movimiento_real():
    # 5 de 9 puntos a 1 ancho de hombro/s: el índice sigue siendo claramente de movimiento
    r = activity.analizar(_cuerpo_ruidoso(sigma_px=1.0, vel_px_s=100.0))
    assert r.indice_actividad > 0.7
    assert r.porcentaje_en_movimiento > 80.0


def test_actividad_ignora_puntos_no_visibles():
    """Rodillas, tobillos y una muñeca fuera de cuadro: MediaPipe los devuelve igual."""
    n = 900
    invisibles = [15, 25, 26, 27, 28]
    vis = np.ones((n, 1, 33))
    vis[:, 0, invisibles] = 0.05
    t = _cuerpo_ruidoso(sigma_px=1.0, vis=vis)
    basura = np.random.default_rng(1).uniform(0, 640, (n, len(invisibles), 2))
    t.puntos[:, 0, invisibles, :2] = basura  # puntos inventados que saltan de un cuadro a otro
    sin_filtro = activity.analizar(
        TablaPuntos("cuerpo", t.t_s, t.puntos, t.presente, 640, 480)  # sin visibilidad
    )
    con_filtro = activity.analizar(t)
    assert sin_filtro.indice_actividad > 5.0  # la mediana se contamina con los puntos falsos
    assert con_filtro.indice_actividad < 0.25
    assert con_filtro.n_puntos_medio == pytest.approx(4.0)  # nariz y 3 puntos visibles


def test_actividad_pose_perdida_sin_hombros():
    n = 300
    vis = np.ones((n, 1, 33))
    vis[:, 0, 11] = 0.0  # hombro izquierdo nunca visible: no hay escala
    r = activity.analizar(_cuerpo_ruidoso(vis=vis, n=n))
    assert r.estado == "pose_perdida"
    assert np.isnan(r.indice_actividad) and np.isnan(r.porcentaje_en_movimiento)


def test_actividad_pose_perdida_con_pocos_cuadros_validos():
    n = 300
    vis = np.ones((n, 1, 33))
    vis[: int(0.6 * n)] = 0.0  # 60 % de los cuadros sin ningún punto visible
    r = activity.analizar(_cuerpo_ruidoso(vis=vis, n=n))
    assert r.estado == "pose_perdida"
    assert r.pct_cuadros_validos == pytest.approx(40.0, abs=1.0)


def test_actividad_exige_minimo_de_puntos():
    n = 300
    vis = np.zeros((n, 1, 33))
    vis[:, 0, [11, 12, 0, 15]] = 1.0  # hombros + 2 puntos de actividad (< 3)
    assert activity.analizar(_cuerpo_ruidoso(vis=vis, n=n)).estado == "pose_perdida"
    vis[:, 0, 16] = 1.0  # con 3 puntos de actividad ya alcanza
    assert activity.analizar(_cuerpo_ruidoso(vis=vis, n=n)).estado == "ok"


# ---------------------------------------------------------------------------
# Toques: bloque del estímulo y estados
# ---------------------------------------------------------------------------
def test_toques_solo_dentro_del_bloque():
    fs = 30.0
    t = np.arange(int(20 * fs)) / fs
    ap = np.full(len(t), 0.5)
    ap[t >= 10] = 0.5 + 0.5 * np.cos(2 * np.pi * 2.0 * (t[t >= 10] - 10))  # toca solo en 10-20 s
    manos = _manos(ap, fs)
    todo = tapping.analizar(manos)
    segunda_mitad = tapping.analizar(manos, mascara=t >= 10)
    primera_mitad = tapping.analizar(manos, mascara=t < 10)
    assert segunda_mitad.n_toques in (19, 20)
    assert segunda_mitad.frecuencia_hz == pytest.approx(2.0, abs=0.15)
    assert primera_mitad.estado == "sin_toques" and primera_mitad.n_toques == 0
    # sin máscara la frecuencia se diluye con los 10 s en que no tocó
    assert todo.frecuencia_hz < segunda_mitad.frecuencia_hz - 0.5


def test_toques_usa_el_tramo_mas_largo_del_bloque():
    fs = 30.0
    t = np.arange(int(30 * fs)) / fs
    ap = 0.5 + 0.5 * np.cos(2 * np.pi * 2.0 * t)
    mascara = ((t >= 2) & (t < 4)) | ((t >= 10) & (t < 25))  # tramos de 2 s y de 15 s
    r = tapping.analizar(_manos(ap, fs), mascara=mascara)
    assert 28 <= r.n_toques <= 31  # 15 s a 2 toques/s


def test_mano_perdida_no_es_cero_toques():
    fs = 30.0
    t = np.arange(int(10 * fs)) / fs
    ap = 0.5 + 0.5 * np.cos(2 * np.pi * 2.0 * t)
    ap[: int(0.6 * len(t))] = np.nan  # la mano se ve en solo 40 % de los cuadros
    r = tapping.analizar(_manos(ap, fs))
    assert r.estado == "mano_perdida"
    assert r.pct_con_mano == pytest.approx(40.0, abs=1.0)
    plana = tapping.analizar(_manos(np.full(300, 0.4)))
    assert plana.estado == "sin_toques" and plana.n_toques == 0


def test_mascara_vacia_es_mano_perdida():
    manos = _manos(np.full(300, 0.4))
    assert tapping.analizar(manos, mascara=np.zeros(300, bool)).estado == "mano_perdida"


def test_deteccion_falsa_breve_no_oculta_a_la_mano_que_toca():
    """Regresión: 8 cuadros falsos muy variables en la otra ranura daban ``mano_perdida``."""
    t = np.arange(300) / 30.0
    manos = _manos(0.5 + 0.5 * np.cos(2 * np.pi * 2.0 * t))
    manos.puntos[:8, 1] = manos.puntos[:8, 0]
    manos.puntos[:4, 1, 8, 0] = 600
    manos.presente[:8, 1] = True
    assert tapping.ranura_mas_activa(manos) == 0
    for mascara in (None, np.ones(300, bool)):
        r = tapping.analizar(manos, mascara=mascara)
        assert r.estado == "ok" and r.n_toques in (19, 20)


@pytest.mark.parametrize("fps", [30.0, 60.0])
def test_mano_quieta_con_temblor_no_cuenta_toques(fps):
    """El umbral relativo solo convertía el temblor del detector en decenas de toques."""
    for semilla in range(10):
        c = sintetico_motor.generar_toques(semilla, fps=fps, quieta=True, ruido_px=1.0)
        r = tapping.analizar(c.manos)
        assert (r.estado, r.n_toques) == ("sin_toques", 0)
        # el defecto original, para que se vea qué corrige el mínimo
        assert tapping.analizar(c.manos, apertura_min=0.0).n_toques > 30


def test_apertura_minima_separa_toques_pequenos():
    t = np.arange(0, 10, 1 / 60)
    onda = 0.5 - 0.5 * np.cos(2 * np.pi * 2.0 * t)
    assert tapping.analizar_senal(t, 0.3 + 0.25 * onda).n_toques in (19, 20)
    # límite aceptado: toques reales de menos de 0.2 largos de palma no se cuentan
    assert tapping.analizar_senal(t, 0.3 + 0.15 * onda).estado == "sin_toques"
