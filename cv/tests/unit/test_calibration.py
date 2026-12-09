import numpy as np
import pytest

from neuroscan_cv.ocular import calibration


def test_recupera_afin_exacta(rng):
    h, v = rng.uniform(-0.2, 0.2, 200), rng.uniform(-0.2, 0.2, 200)
    A = np.array([[70.0, 3.0, 0.5], [-2.0, 65.0, -1.0]])
    x, y = (np.column_stack([h, v, np.ones(200)]) @ A.T).T
    cal = calibration.ajustar(h, v, x, y)
    np.testing.assert_allclose(cal.matriz, A, atol=1e-9)
    assert cal.rmse_deg < 1e-9 and cal.r2_x == pytest.approx(1.0)
    xs, _ = cal.aplicar(h, v)
    np.testing.assert_allclose(xs, x, atol=1e-9)


def test_errores_claros(rng):
    h = rng.uniform(-0.2, 0.2, 100)
    with pytest.raises(ValueError, match="ambos ejes"):
        calibration.ajustar(h, np.zeros(100), h * 70, np.zeros(100))
    with pytest.raises(ValueError, match="pocas"):
        calibration.ajustar(h[:5], h[:5], h[:5], h[:5])
