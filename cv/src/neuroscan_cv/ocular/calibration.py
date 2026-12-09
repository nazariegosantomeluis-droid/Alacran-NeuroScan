"""Calibración en modo guiado: de posición relativa del iris a grados aproximados.

Regresión afín 2D por mínimos cuadrados: [x_deg, y_deg] = A @ [h, v, 1]. Se ajusta con
las muestras de fijación y persecución en las que se conoce la posición del estímulo.
Precisión esperable con cámara web + MediaPipe: ~1.1-1.3 ° en interacción con pantalla
(Chhimpa et al. 2024, IEEE Access, 5 puntos de calibración y regresión), por eso las
salidas se llaman "grados aproximados". En modo pasivo no hay calibración y las
métricas se reportan en fracciones del ancho del ojo.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Calibracion:
    matriz: np.ndarray  # (2, 3)
    r2_x: float
    r2_y: float
    rmse_deg: float
    n_muestras: int

    def aplicar(self, h: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = np.column_stack([h, v, np.ones_like(h)])
        out = X @ self.matriz.T
        return out[:, 0], out[:, 1]

    def a_dict(self) -> dict:
        return {
            "matriz": self.matriz.tolist(),
            "r2_x": self.r2_x,
            "r2_y": self.r2_y,
            "rmse_deg": self.rmse_deg,
            "n_muestras": self.n_muestras,
        }


def _r2(y: np.ndarray, yhat: np.ndarray) -> float:
    ss = float(np.sum((y - y.mean()) ** 2))
    return float("nan") if ss == 0 else 1.0 - float(np.sum((y - yhat) ** 2)) / ss


def ajustar(
    h: np.ndarray,
    v: np.ndarray,
    objetivo_x_deg: np.ndarray,
    objetivo_y_deg: np.ndarray,
    mascara: np.ndarray | None = None,
    min_muestras: int = 30,
) -> Calibracion:
    ok = np.isfinite(h) & np.isfinite(v) & np.isfinite(objetivo_x_deg) & np.isfinite(objetivo_y_deg)
    if mascara is not None:
        ok &= mascara
    if ok.sum() < min_muestras:
        raise ValueError(f"Muy pocas muestras para calibrar ({ok.sum()} < {min_muestras}).")
    X = np.column_stack([h[ok], v[ok], np.ones(ok.sum())])
    Y = np.column_stack([objetivo_x_deg[ok], objetivo_y_deg[ok]])
    if np.linalg.matrix_rank(X) < 3:
        raise ValueError("El estímulo no se movió en ambos ejes: no se puede calibrar en 2D.")
    B, *_ = np.linalg.lstsq(X, Y, rcond=None)
    pred = X @ B
    err = np.linalg.norm(pred - Y, axis=1)
    return Calibracion(
        matriz=B.T.copy(),
        r2_x=_r2(Y[:, 0], pred[:, 0]),
        r2_y=_r2(Y[:, 1], pred[:, 1]),
        rmse_deg=float(np.sqrt(np.mean(err**2))),
        n_muestras=int(ok.sum()),
    )
