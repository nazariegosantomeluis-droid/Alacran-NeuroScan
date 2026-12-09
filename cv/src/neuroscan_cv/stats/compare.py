"""Comparación de dos capturas del mismo paciente contra el cambio mínimo detectable."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from neuroscan_cv.schema import Resultado

Veredicto = Literal["no comparable", "sin cambio detectable", "aumentó", "disminuyó"]


@dataclass(frozen=True)
class Comparacion:
    metrica: str
    veredicto: Veredicto
    diferencia: float | None
    cmd: float | None
    motivo: str = ""


def comparar(
    captura_a: Resultado, captura_b: Resultado, cmd: dict[str, float]
) -> list[Comparacion]:
    """Compara B contra A (B - A) en cada métrica que tiene CMD.

    - Si alguna captura no es válida: "no comparable".
    - Si falta la métrica o el valor no es finito: "no comparable".
    - Si |B - A| < CMD: "sin cambio detectable".
    - Si no: "aumentó" o "disminuyó", con la magnitud.
    """
    out: list[Comparacion] = []
    for nombre, umbral in cmd.items():
        if not (captura_a.calidad.valida and captura_b.calidad.valida):
            out.append(Comparacion(nombre, "no comparable", None, umbral, "captura no válida"))
            continue
        try:
            va = captura_a.metrica(nombre).valor
            vb = captura_b.metrica(nombre).valor
        except KeyError:
            out.append(Comparacion(nombre, "no comparable", None, umbral, "métrica ausente"))
            continue
        if va is None or vb is None or not (np.isfinite(va) and np.isfinite(vb)):
            out.append(Comparacion(nombre, "no comparable", None, umbral, "valor no disponible"))
            continue
        if captura_a.metrica(nombre).unidad != captura_b.metrica(nombre).unidad:
            out.append(Comparacion(nombre, "no comparable", None, umbral, "unidades distintas"))
            continue
        d = float(vb - va)
        if abs(d) < umbral:
            out.append(Comparacion(nombre, "sin cambio detectable", d, umbral))
        else:
            out.append(Comparacion(nombre, "aumentó" if d > 0 else "disminuyó", d, umbral))
    return out
