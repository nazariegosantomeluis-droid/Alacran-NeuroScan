import numpy as np
import pytest

from neuroscan_cv.data import sintetico
from neuroscan_cv.ocular import geometry


def _clip(x_deg=0.0, y_deg=0.0, n=60, guinada=0.0):
    t = np.arange(n) / 60
    z = np.zeros(n)
    return sintetico.ClipSintetico(
        tipo="t",
        semilla=0,
        fps=60,
        t_s=t,
        ojo_x=z + x_deg,
        ojo_y=z + y_deg,
        medido_x=z + x_deg,
        medido_y=z + y_deg,
        estimulo_x=z,
        estimulo_y=z,
        cabeza_guinada=z + guinada,
    )


def test_iris_centrado_da_cero():
    pos = geometry.posicion_relativa(sintetico.a_tabla_cara(_clip()))
    np.testing.assert_allclose(pos.h, 0, atol=1e-12)
    np.testing.assert_allclose(pos.v, 0, atol=1e-12)


@pytest.mark.parametrize("ang", [-15.0, -5.0, 5.0, 20.0])
def test_horizontal_valor_exacto(ang):
    pos = geometry.posicion_relativa(sintetico.a_tabla_cara(_clip(x_deg=ang)))
    esperado = sintetico.GANANCIA_IRIS * np.sin(np.radians(ang))
    np.testing.assert_allclose(pos.h_der, esperado, atol=1e-12)
    np.testing.assert_allclose(pos.h_izq, esperado, atol=1e-12)


def test_vertical_positivo_hacia_arriba():
    pos = geometry.posicion_relativa(sintetico.a_tabla_cara(_clip(y_deg=10)))
    assert np.all(pos.v > 0)


def test_espejo_invierte_horizontal():
    tabla = sintetico.a_tabla_cara(_clip(x_deg=10))
    a = geometry.posicion_relativa(tabla).h
    b = geometry.posicion_relativa(tabla, espejo=True).h
    np.testing.assert_allclose(a, -b, atol=1e-12)


def test_asignacion_de_iris_no_depende_del_indice():
    tabla = sintetico.a_tabla_cara(_clip(x_deg=10))
    a = geometry.posicion_relativa(tabla).h
    p = tabla.puntos.copy()
    p[:, 0, [468, 473]] = p[:, 0, [473, 468]]  # intercambio los índices de iris
    tabla.puntos = p
    b = geometry.posicion_relativa(tabla).h
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_traslacion_de_cabeza_no_cambia_posicion():
    tabla = sintetico.a_tabla_cara(_clip(x_deg=7))
    a = geometry.posicion_relativa(tabla).h
    tabla.puntos[..., :2] += [37.0, -12.0]
    np.testing.assert_allclose(geometry.posicion_relativa(tabla).h, a, atol=1e-12)


def test_parpadeos():
    ap = np.full(50, 0.3)
    ap[20:23] = 0.05
    m = geometry.parpadeos(ap, margen=2)
    assert m[18:25].all() and not m[:17].any() and not m[26:].any()


def test_ojos_cerrados_toda_la_captura_cuentan_como_cerrados():
    ruido = np.random.default_rng(0).normal(0, 0.005, 300)
    assert geometry.parpadeos(0.04 + ruido, margen=0).all()
    # cerrados el 70 % del tiempo: el 30 % abierto se conserva
    ap = np.where(np.arange(300) < 210, 0.04, 0.3) + ruido
    np.testing.assert_array_equal(geometry.parpadeos(ap, margen=0), np.arange(300) < 210)
    assert geometry.parpadeos(np.full(5, np.nan), margen=0).all()


def test_ojos_pequenos_no_se_toman_por_cerrados():
    assert not geometry.parpadeos(np.full(50, 0.15), margen=0).any()


def test_pose_cabeza_recupera_guinada_con_escala():
    g = np.radians(np.array([-20.0, 0.0, 12.0]))
    m = np.tile(np.eye(4), (3, 1, 1))
    m[:, 0, 0] = np.cos(g)
    m[:, 0, 2] = np.sin(g)
    m[:, 2, 0] = -np.sin(g)
    m[:, 2, 2] = np.cos(g)
    m[:, :3, :3] *= 3.0  # escala que MediaPipe puede incluir
    guinada, cabeceo, alabeo = geometry.pose_cabeza(m)
    np.testing.assert_allclose(guinada, [-20, 0, 12], atol=1e-9)
    np.testing.assert_allclose(cabeceo, 0, atol=1e-9)
    np.testing.assert_allclose(alabeo, 0, atol=1e-9)


def test_compensacion_quita_el_giro_de_cabeza():
    n = 600
    t = np.arange(n) / 60
    guinada = 8 * np.sin(2 * np.pi * 0.3 * t)
    clip = _clip(x_deg=0.0, n=n)
    clip.cabeza_guinada = guinada
    tabla = sintetico.a_tabla_cara(clip)
    h = geometry.posicion_relativa(tabla).h
    assert np.std(h) > 0.01  # sin compensar, la cabeza mueve el iris
    g, c, _ = geometry.pose_cabeza(tabla.matriz)
    comp = geometry.ajustar_compensacion(h, g, c, np.ones(n, bool))
    h2 = comp.aplicar(h, g, c)
    assert np.std(h2) < 0.05 * np.std(h)
    assert comp.coef_cabeceo == 0.0  # el cabeceo no varió: no se inventa coeficiente
