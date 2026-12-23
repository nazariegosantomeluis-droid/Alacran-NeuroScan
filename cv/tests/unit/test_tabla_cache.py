import numpy as np
import pytest

from neuroscan_cv.landmarks import cache
from neuroscan_cv.landmarks.tabla import TablaPuntos


def _tabla(rng):
    n, k = 12, 478
    p = rng.normal(size=(n, 1, k, 3))
    p[3] = np.nan
    pres = np.ones((n, 1), bool)
    pres[3] = False
    return TablaPuntos(
        modelo="cara",
        t_s=np.arange(n) / 30,
        puntos=p,
        presente=pres,
        ancho=640,
        alto=480,
        blendshapes=rng.random((n, 52)),
        nombres_blendshapes=[f"b{i}" for i in range(52)],
        matriz=rng.normal(size=(n, 4, 4)),
        version_modelo="abc123",
    )


def test_parquet_ida_y_vuelta(tmp_path, rng):
    t = _tabla(rng)
    ruta = cache.ruta_cache(tmp_path, "f" * 64, "cara", t.version_modelo)
    cache.guardar(t, ruta)
    u = cache.cargar(ruta)
    np.testing.assert_array_equal(u.t_s, t.t_s)
    np.testing.assert_array_equal(u.puntos, t.puntos)  # NaN en el mismo lugar
    np.testing.assert_array_equal(u.presente, t.presente)
    np.testing.assert_array_equal(u.blendshapes, t.blendshapes)
    np.testing.assert_array_equal(u.matriz, t.matriz)
    assert u.nombres_blendshapes == t.nombres_blendshapes
    assert (u.ancho, u.alto, u.version_modelo) == (640, 480, "abc123")
    assert not ruta.with_suffix(".tmp").exists()


def test_nombre_cache_incluye_hashes(tmp_path):
    r = cache.ruta_cache(tmp_path, "a" * 64, "manos", "b" * 64)
    assert "aaaaaaaaaaaaaaaa" in r.name and "manos" in r.name and "bbbbbbbbbbbb" in r.name


def test_blend_por_nombre(rng):
    t = _tabla(rng)
    np.testing.assert_array_equal(t.blend("b5"), t.blendshapes[:, 5])


def _con_visibilidad(rng):
    t = _tabla(rng)
    n, s, k = t.puntos.shape[:3]
    vis = rng.random((n, s, k))
    vis[3] = np.nan  # cuadro sin detección
    t.visibilidad = vis
    return t


def test_parquet_ida_y_vuelta_con_visibilidad(tmp_path, rng):
    t = _con_visibilidad(rng)
    ruta = cache.ruta_cache(tmp_path, "e" * 64, "cuerpo", t.version_modelo)
    cache.guardar(t, ruta)
    u = cache.cargar(ruta)
    assert u.visibilidad is not None
    np.testing.assert_array_equal(u.visibilidad, t.visibilidad)  # NaN en el mismo lugar


def test_cache_sin_visibilidad_sigue_cargando(tmp_path, rng):
    """Las cachés de antes de esta versión no tienen visibilidad: deben cargar con None."""
    t = _tabla(rng)
    assert t.visibilidad is None
    ruta = cache.ruta_cache(tmp_path, "d" * 64, "cara", t.version_modelo)
    cache.guardar(t, ruta)
    assert cache.cargar(ruta).visibilidad is None


def test_visibilidad_con_forma_incorrecta_falla(rng):
    t = _tabla(rng)
    with pytest.raises(ValueError, match="visibilidad"):
        TablaPuntos(
            modelo="cara",
            t_s=t.t_s,
            puntos=t.puntos,
            presente=t.presente,
            ancho=640,
            alto=480,
            visibilidad=np.zeros((3, 1, 478)),
        )


def test_puntos_visibles_usa_umbral_y_presencia():
    p = np.zeros((2, 1, 3, 3))
    pres = np.ones((2, 1), bool)
    vis = np.array([[[0.9, 0.2, 0.6]], [[0.9, 0.9, np.nan]]])
    t = TablaPuntos("cuerpo", np.array([0.0, 0.1]), p, pres, 640, 480, visibilidad=vis)
    esperado = np.array([[[True, False, True]], [[True, True, False]]])
    np.testing.assert_array_equal(t.puntos_visibles(0.5), esperado)
    # sin visibilidad solo cuenta la detección
    t2 = TablaPuntos("manos", np.array([0.0, 0.1]), p, pres, 640, 480)
    assert t2.puntos_visibles().all()
    # un cuadro no detectado nunca es visible
    pres2 = np.array([[True], [False]])
    t3 = TablaPuntos("manos", np.array([0.0, 0.1]), p, pres2, 640, 480)
    assert not t3.puntos_visibles()[1].any()
