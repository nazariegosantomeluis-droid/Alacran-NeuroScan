"""Corre todas las evaluaciones sintéticas y falla si alguna cifra empeora.

    python -m neuroscan_cv.minimos [--archivo evaluacion_minimos.json]

Es la red de seguridad de CI: los límites están un poco por debajo de lo que el motor logra
hoy con datos SINTÉTICOS. NO son metas de desempeño ni dicen nada sobre personas; pasar esta
revisión solo significa "no empeoró". Cambiar un límite debe ser una decisión explícita.

Devuelve 0 si todo se cumple y 1 si algo falla. Un valor ausente o no finito también falla.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from neuroscan_cv import evaluate

# src/neuroscan_cv/ -> cv/
ARCHIVO = Path(__file__).resolve().parents[2] / "evaluacion_minimos.json"
TIPOS = ("min", "max", "solo")


@dataclass(frozen=True)
class Revision:
    evaluacion: str
    cifra: str
    valor: Any
    limite: str
    cumple: bool


def leer_ruta(resumen: dict, ruta: list[str]) -> Any:
    """Valor en ``resumen[ruta[0]][ruta[1]]...``; ``None`` si no existe."""
    v: Any = resumen
    for k in ruta:
        if not isinstance(v, dict) or k not in v:
            return None
        v = v[k]
    return v


def revisar(nombre: str, resumen: dict, exigencias: list[dict]) -> list[Revision]:
    out = []
    for e in exigencias:
        valor = leer_ruta(resumen, e["ruta"])
        cifra = " / ".join(e["ruta"])
        tipos = [t for t in TIPOS if t in e]
        if not tipos:
            raise ValueError(f"{nombre}: '{cifra}' no tiene límite ({', '.join(TIPOS)})")
        for tipo in tipos:
            limite = e[tipo]
            if tipo == "solo":  # lista de fallas conocidas: no se aceptan nuevas
                nuevas = None if valor is None else sorted(set(valor) - set(limite))
                texto = "ninguna falla nueva"
                out.append(Revision(nombre, cifra, nuevas, texto, nuevas == []))
                continue
            ok = isinstance(valor, int | float) and math.isfinite(valor)
            if ok:
                ok = valor >= limite if tipo == "min" else valor <= limite
            signo = "≥" if tipo == "min" else "≤"
            out.append(Revision(nombre, cifra, valor, f"{signo} {limite:g}", ok))
    return out


def _evaluar(ev: dict) -> dict:
    n, fps, semilla = int(ev["n"]), float(ev.get("fps", 60)), int(ev["semilla"])
    if ev["dataset"] == "avatar-sintetico":
        return evaluate.evaluar_avatar_sintetico(n, fps, semilla, 0.3)[1]
    if ev["dataset"] == "motor-sintetico":
        return evaluate.evaluar_motor_sintetico(n, fps, semilla)[1]
    if ev["dataset"] == "calidad-sintetico":
        return evaluate.evaluar_calidad_sintetico(semilla, n)[1]
    raise ValueError(f"Evaluación desconocida: {ev['dataset']}")


def _nombre(ev: dict) -> str:
    return ev["dataset"] + (f" a {ev['fps']:g} c/s" if "fps" in ev else "")


def tabla(revisiones: list[Revision]) -> str:
    def texto(v: Any) -> str:
        if isinstance(v, list):
            return ", ".join(v) or "—"
        return "sin valor" if v is None else f"{v:.3f}"

    filas = ["| Evaluación | Cifra | Valor | Límite | |", "|---|---|---:|---:|---|"]
    filas += [
        f"| {r.evaluacion} | {r.cifra} | {texto(r.valor)} | {r.limite} | "
        f"{'bien' if r.cumple else '**FALLA**'} |"
        for r in revisiones
    ]
    return "\n".join(filas)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m neuroscan_cv.minimos")
    p.add_argument("--archivo", default=str(ARCHIVO))
    p.add_argument("--resumen", default=None, help="Archivo al que se agrega la tabla (Markdown)")
    a = p.parse_args(argv)
    evaluaciones = json.loads(Path(a.archivo).read_text(encoding="utf-8"))["evaluaciones"]
    if not evaluaciones or not all(ev["exigencias"] for ev in evaluaciones):
        raise ValueError(f"{a.archivo} no exige nada: la revisión pasaría siempre")
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as ex:
        resumenes = list(ex.map(_evaluar, evaluaciones))
    revisiones = [
        r
        for ev, res in zip(evaluaciones, resumenes, strict=True)
        for r in revisar(_nombre(ev), res, ev["exigencias"])
    ]
    fallas = [r for r in revisiones if not r.cumple]
    texto = (
        f"## Evaluación automática: {len(revisiones) - len(fallas)} de {len(revisiones)} "
        f"revisiones bien\n\n{evaluate.AVISO_SINTETICO}\n\n{tabla(revisiones)}\n"
    )
    print(texto)
    if a.resumen:
        with Path(a.resumen).open("a", encoding="utf-8") as f:
            f.write(texto)
    return 1 if fallas else 0


if __name__ == "__main__":
    raise SystemExit(main())
