"""Repetibilidad (CCI), error estándar de medición (SEM) y cambio mínimo detectable (CMD).

Fórmulas (Shrout y Fleiss 1979, Psychol Bull 86(2):420-28; Weir 2005, J Strength Cond
Res 19(1):231-40, doi:10.1519/15184.1; Koo y Li 2016, J Chiropr Med 15(2):155-63,
doi:10.1016/j.jcm.2016.02.012):

  CCI(2,1) acuerdo absoluto = (MSR - MSE) / (MSR + (k-1)·MSE + k·(MSC - MSE)/n)
  CCI(3,1) consistencia     = (MSR - MSE) / (MSR + (k-1)·MSE)
  SEM   = DE · sqrt(1 - CCI)
  CMD95 = 1.96 · sqrt(2) · SEM

La guía técnica propone CCI(2,1) de acuerdo absoluto (incluye error sistemático entre
sesiones, más conservador); el plan menciona CCI(3,1). Ambos están implementados; por
defecto se usa (2,1). Interpretación de Koo y Li: < 0.5 pobre, 0.5-0.75 moderada,
0.75-0.9 buena, > 0.9 excelente.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Repetibilidad:
    cci: float
    forma: str
    sem: float
    cmd95: float
    de: float
    n_sujetos: int
    k_sesiones: int


def _cuadrados_medios(Y: np.ndarray) -> tuple[float, float, float]:
    n, k = Y.shape
    gm = Y.mean()
    ss_filas = k * np.sum((Y.mean(axis=1) - gm) ** 2)
    ss_cols = n * np.sum((Y.mean(axis=0) - gm) ** 2)
    ss_total = np.sum((Y - gm) ** 2)
    ss_err = ss_total - ss_filas - ss_cols
    msr = ss_filas / (n - 1)
    msc = ss_cols / (k - 1)
    mse = ss_err / ((n - 1) * (k - 1))
    return float(msr), float(msc), float(mse)


def cci(Y: np.ndarray, forma: str = "2,1") -> float:
    """CCI de una matriz sujetos × sesiones (sin faltantes)."""
    Y = np.asarray(Y, dtype=float)
    if Y.ndim != 2 or Y.shape[0] < 2 or Y.shape[1] < 2:
        raise ValueError("Se necesita una matriz de al menos 2 sujetos × 2 sesiones.")
    if not np.all(np.isfinite(Y)):
        raise ValueError("La matriz tiene faltantes; quita esos sujetos antes.")
    n, k = Y.shape
    msr, msc, mse = _cuadrados_medios(Y)
    if forma == "2,1":
        return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    if forma == "3,1":
        return (msr - mse) / (msr + (k - 1) * mse)
    if forma == "1,1":
        msw = (np.sum((Y - Y.mean(axis=1, keepdims=True)) ** 2)) / (n * (k - 1))
        return (msr - msw) / (msr + (k - 1) * msw)
    raise ValueError("forma debe ser '1,1', '2,1' o '3,1'")


def sem(de: float, cci_valor: float) -> float:
    return float(de * np.sqrt(max(1.0 - cci_valor, 0.0)))


def cmd95(sem_valor: float) -> float:
    return float(1.96 * np.sqrt(2.0) * sem_valor)


def repetibilidad(Y: np.ndarray, forma: str = "2,1") -> Repetibilidad:
    Y = np.asarray(Y, dtype=float)
    c = cci(Y, forma)
    de = float(np.std(Y, ddof=1))  # DE de todas las mediciones (Weir 2005)
    s = sem(de, c)
    return Repetibilidad(c, forma, s, cmd95(s), de, Y.shape[0], Y.shape[1])


def guardar_cmd(tabla: dict[str, Repetibilidad], ruta: str | Path, version_datos: str) -> None:
    datos = {
        "version_datos": version_datos,
        "metricas": {k: asdict(v) for k, v in tabla.items()},
    }
    Path(ruta).write_text(json.dumps(datos, indent=2, ensure_ascii=False), encoding="utf-8")


def cargar_cmd(ruta: str | Path) -> dict[str, float]:
    d = json.loads(Path(ruta).read_text(encoding="utf-8"))
    return {k: float(v["cmd95"]) for k, v in d["metricas"].items()}
