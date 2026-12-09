import numpy as np
import pytest

from neuroscan_cv.landmarks.tabla import TablaPuntos
from neuroscan_cv.orofacial import blendshapes as bs


def _cara(nombres, valores, fs=30.0):
    n = len(next(iter(valores.values())))
    B = np.zeros((n, len(nombres)))
    for j, nombre in enumerate(nombres):
        if nombre in valores:
            B[:, j] = valores[nombre]
    return TablaPuntos(
        "cara",
        np.arange(n) / fs,
        np.zeros((n, 1, 478, 3)),
        np.ones((n, 1), bool),
        640,
        480,
        blendshapes=B,
        nombres_blendshapes=list(nombres),
    )


def test_asimetria_y_cierres():
    fs = 30.0
    t = np.arange(int(60 * fs)) / fs
    nombres = list(bs.BOCA) + ["mouthSmileLeft", "mouthSmileRight"]
    jaw = 0.3 + 0.3 * np.sin(2 * np.pi * 0.5 * t)  # 30 picos por minuto
    c = _cara(
        nombres,
        {
            "jawOpen": jaw,
            "mouthSmileLeft": np.full(len(t), 0.4),
            "mouthSmileRight": np.full(len(t), 0.2),
        },
    )
    r = bs.analizar(c)
    assert r.indice_asimetria == pytest.approx(0.2 / 0.6)
    assert r.cierres_por_minuto == pytest.approx(30, abs=1.5)
    assert r.indice_actividad_boca > 0


def test_faltan_blendshapes():
    with pytest.raises(KeyError):
        bs.analizar(_cara(["otro"], {"otro": np.zeros(10)}))
