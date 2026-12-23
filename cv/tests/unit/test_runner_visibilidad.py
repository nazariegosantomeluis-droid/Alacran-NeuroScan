"""La visibilidad de MediaPipe Pose llega a la tabla (detector simulado, sin mediapipe)."""

from types import SimpleNamespace

import numpy as np

from neuroscan_cv.io.video import Cuadro
from neuroscan_cv.landmarks import mediapipe_runner as runner


class _Detector:
    """Devuelve una pose por cuadro, según la lista ``poses`` (None = sin detección)."""

    def __init__(self, poses):
        self._poses = iter(poses)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def detect_for_video(self, img, t_ms):
        pose = next(self._poses)
        return SimpleNamespace(pose_landmarks=[pose] if pose is not None else [])


def _pose(visibilidades):
    return [SimpleNamespace(x=0.5, y=0.25, z=0.1, visibility=v) for v in visibilidades]


def _correr(monkeypatch, poses):
    fake_mp = SimpleNamespace(
        Image=lambda **kw: kw,
        ImageFormat=SimpleNamespace(SRGB="srgb"),
    )
    monkeypatch.setattr(runner, "_mp", lambda: fake_mp)
    monkeypatch.setattr(runner, "_crear", lambda modelo, ruta: _Detector(poses))
    cuadros = [Cuadro(i, i / 30.0, np.zeros((480, 640, 3), np.uint8)) for i in range(len(poses))]
    return runner.extraer("cuerpo", cuadros)


def test_visibilidad_de_pose_llega_a_la_tabla(monkeypatch):
    vis0 = np.linspace(0.0, 1.0, 33)
    vis2 = [None] * 33  # MediaPipe puede no dar visibilidad: se guarda NaN, no 0
    t = _correr(monkeypatch, [_pose(vis0), None, _pose(vis2)])
    assert t.visibilidad is not None and t.visibilidad.shape == (3, 1, 33)
    np.testing.assert_allclose(t.visibilidad[0, 0], vis0)
    assert np.isnan(t.visibilidad[1]).all()  # cuadro sin detección
    assert np.isnan(t.visibilidad[2]).all()  # visibilidad ausente
    # coordenadas en píxeles (x·ancho, y·alto)
    assert t.puntos[0, 0, 5, 0] == 0.5 * 640 and t.puntos[0, 0, 5, 1] == 0.25 * 480
    # puntos_visibles respeta el umbral y los cuadros sin detección
    vis = t.puntos_visibles(0.5)[:, 0, :]
    np.testing.assert_array_equal(vis[0], vis0 >= 0.5)
    assert not vis[1].any() and not vis[2].any()
