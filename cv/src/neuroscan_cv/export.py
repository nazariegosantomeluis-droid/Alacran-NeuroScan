"""Exporta artefactos para Android: coeficientes de Savitzky-Golay y modelo de calidad.

    python -m neuroscan_cv.export savgol --fs 30 60 --salida models/
    python -m neuroscan_cv.export calidad-sintetico --salida models/

El modelo de calidad exportado desde datos sintéticos lleva "SINTETICO" en el nombre y
en el campo ``datos``: sirve para probar el puerto a Kotlin, no para usarse en campo.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from neuroscan_cv.ocular.filters import coeficientes_savgol


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m neuroscan_cv.export")
    sub = p.add_subparsers(dest="que", required=True)
    s1 = sub.add_parser("savgol")
    s1.add_argument("--fs", type=float, nargs="+", default=[30.0, 60.0])
    s1.add_argument("--ventana", type=float, nargs="+", default=[0.05, 0.1])
    s1.add_argument("--salida", default="models")
    s2 = sub.add_parser("calidad-sintetico")
    s2.add_argument("--salida", default="models")
    a = p.parse_args(argv)
    out = Path(a.salida)
    out.mkdir(parents=True, exist_ok=True)
    if a.que == "savgol":
        datos = [coeficientes_savgol(fs, v) | {"ventana_s": v} for fs in a.fs for v in a.ventana]
        ruta = out / "savgol.json"
        ruta.write_text(json.dumps(datos, indent=2), encoding="utf-8")
    else:
        from neuroscan_cv.evaluate import evaluar_calidad_sintetico

        _, _, modelo = evaluar_calidad_sintetico(0)
        ruta = out / "calidad_SINTETICO.json"
        modelo.guardar(ruta)
    print(f"Escrito {ruta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
