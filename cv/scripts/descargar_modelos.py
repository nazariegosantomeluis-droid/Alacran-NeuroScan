"""Descarga los modelos .task de MediaPipe a cv/models/ y verifica su SHA-256.

    python scripts/descargar_modelos.py

Las URL son las del catálogo oficial de modelos de MediaPipe Tasks. Si Google publica
una versión nueva, NO se cambia aquí sin actualizar models/VERSIONS.md y volver a
correr las pruebas de referencia.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

BASE = "https://storage.googleapis.com/mediapipe-models/"
MODELOS = {
    "face_landmarker.task": (
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    ),
    "hand_landmarker.task": (
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    ),
    "pose_landmarker_full.task": (
        "pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
        "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1",
    ),
}


def sha256(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def main() -> int:
    destino = Path(__file__).resolve().parents[1] / "models"
    destino.mkdir(exist_ok=True)
    error = False
    for nombre, (ruta, esperado) in MODELOS.items():
        archivo = destino / nombre
        if not archivo.exists():
            print(f"Descargando {nombre}...")
            urllib.request.urlretrieve(BASE + ruta, archivo)
        h = sha256(archivo)
        ok = h == esperado
        error |= not ok
        print(f"{nombre}: {'OK' if ok else 'HASH DISTINTO ' + h}")
    return 1 if error else 0


if __name__ == "__main__":
    sys.exit(main())
