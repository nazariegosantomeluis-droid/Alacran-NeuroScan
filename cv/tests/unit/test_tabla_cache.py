import numpy as np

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
