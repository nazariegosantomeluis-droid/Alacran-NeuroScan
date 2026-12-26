"""Comparación de dos capturas del mismo paciente contra el cambio mínimo detectable."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from neuroscan_cv.schema import Metrica, Resultado

Veredicto = Literal["no comparable", "sin cambio detectable", "aumentó", "disminuyó"]

# Métricas que dependen de qué puntos del cuerpo deja ver el encuadre (decisión 0002).
METRICAS_CON_ENCUADRE = frozenset({"indice_actividad", "porcentaje_en_movimiento"})
# PROPUESTA sin calibrar: se tolera como máximo el equivalente a un punto de diferencia.
DIFERENCIA_ENCUADRE_MAX = 1.0


@dataclass(frozen=True)
class Comparacion:
    metrica: str
    veredicto: Veredicto
    diferencia: float | None
    cmd: float | None
    motivo: str = ""


def diferencia_encuadre(a: dict[str, float], b: dict[str, float]) -> float:
    """Cuántos puntos cambian entre dos capturas: suma de |fracción visible A - B|.

    Compara punto por punto y no solo el total: ver brazos o ver piernas puede dar el
    mismo número de puntos y no mide lo mismo. Un punto que falta en un lado cuenta como 0.
    """
    return float(sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in sorted(a.keys() | b.keys())))


def _motivo_encuadre(a: Metrica, b: Metrica) -> str:
    """Por qué el encuadre impide comparar, o "" si es parecido."""
    if a.nombre not in METRICAS_CON_ENCUADRE:
        return ""
    if a.cobertura_puntos is None or b.cobertura_puntos is None:
        return "encuadre desconocido"  # resultado anterior al esquema 0.3.0
    if diferencia_encuadre(a.cobertura_puntos, b.cobertura_puntos) > DIFERENCIA_ENCUADRE_MAX:
        return "encuadre distinto"
    return ""


def comparar(
    captura_a: Resultado, captura_b: Resultado, cmd: dict[str, float]
) -> list[Comparacion]:
    """Compara B contra A (B - A) en cada métrica que tiene CMD.

    - Si alguna captura no es válida: "no comparable".
    - Si falta la métrica o el valor no es finito: "no comparable".
    - Si es de actividad y el encuadre cambió más de ``DIFERENCIA_ENCUADRE_MAX`` puntos, o no
      se conoce: "no comparable".
    - Si |B - A| < CMD: "sin cambio detectable".
    - Si no: "aumentó" o "disminuyó", con la magnitud.
    """
    out: list[Comparacion] = []
    for nombre, umbral in cmd.items():
        if not (captura_a.calidad.valida and captura_b.calidad.valida):
            out.append(Comparacion(nombre, "no comparable", None, umbral, "captura no válida"))
            continue
        try:
            ma, mb = captura_a.metrica(nombre), captura_b.metrica(nombre)
        except KeyError:
            out.append(Comparacion(nombre, "no comparable", None, umbral, "métrica ausente"))
            continue
        va, vb = ma.valor, mb.valor
        if va is None or vb is None or not (np.isfinite(va) and np.isfinite(vb)):
            out.append(Comparacion(nombre, "no comparable", None, umbral, "valor no disponible"))
            continue
        if ma.unidad != mb.unidad:
            out.append(Comparacion(nombre, "no comparable", None, umbral, "unidades distintas"))
            continue
        motivo = _motivo_encuadre(ma, mb)
        if motivo:
            out.append(Comparacion(nombre, "no comparable", None, umbral, motivo))
            continue
        d = float(vb - va)
        if abs(d) < umbral:
            out.append(Comparacion(nombre, "sin cambio detectable", d, umbral))
        else:
            out.append(Comparacion(nombre, "aumentó" if d > 0 else "disminuyó", d, umbral))
    return out
