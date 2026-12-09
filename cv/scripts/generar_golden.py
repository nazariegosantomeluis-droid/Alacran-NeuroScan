"""Genera las pruebas de referencia SINTÉTICAS en tests/golden/.

    python scripts/generar_golden.py

Guarda, por clip, la señal de entrada (npz) y el JSON esperado. La prueba
tests/golden/test_golden.py reconstruye la tabla de puntos desde el npz (sin depender
del generador aleatorio) y exige que cada métrica coincida dentro de la tolerancia.
Cuando lleguen los clips del avatar, se agregan aquí con el mismo formato.
Regenerar SOLO cuando un cambio de definición sea intencional y esté documentado.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from neuroscan_cv.data import sintetico
from neuroscan_cv.golden import CLIPS, procesar_golden

DESTINO = Path(__file__).resolve().parents[1] / "tests" / "golden" / "datos"


def main() -> None:
    DESTINO.mkdir(parents=True, exist_ok=True)
    for nombre, kw in CLIPS.items():
        clip, est = sintetico.protocolo_guiado(**kw)
        np.savez_compressed(
            DESTINO / f"{nombre}.npz",
            t_s=clip.t_s,
            medido_x=clip.medido_x,
            medido_y=clip.medido_y,
            cabeza_guinada=clip.cabeza_guinada,
            estimulo_x=clip.estimulo_x,
            estimulo_y=clip.estimulo_y,
            bloque=est["bloque"].to_numpy().astype(str),
        )
        res = procesar_golden(DESTINO / f"{nombre}.npz", nombre)
        (DESTINO / f"{nombre}.json").write_text(
            json.dumps(res.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("escrito", nombre)


if __name__ == "__main__":
    main()
