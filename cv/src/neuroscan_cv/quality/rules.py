"""Línea base de control de calidad por reglas con umbrales fijos.

TODOS los umbrales son PROPUESTAS de partida (la guía técnica fija 90 % de cuadros con
rostro); se recalibran con capturas reales y degradadas. Cada regla tiene un mensaje
en lenguaje claro para la app.

Los umbrales viven en ``cv/models/calidad_reglas.json``, que comparten Python y Kotlin.
``REGLAS_RESPALDO`` es la misma tabla para cuando el paquete se instala sin ``models/``;
una prueba obliga a que ambas sean idénticas.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from neuroscan_cv.schema import Calidad


@dataclass(frozen=True)
class Regla:
    caracteristica: str
    minimo: float | None
    maximo: float | None
    mensaje: str
    codigo: str = ""


# src/neuroscan_cv/quality/ -> cv/models
RUTA_REGLAS = Path(__file__).resolve().parents[3] / "models" / "calidad_reglas.json"

REGLAS_RESPALDO: tuple[Regla, ...] = (
    Regla("pct_rostro", 90.0, None, "Rostro fuera de cuadro o no detectado", "FACE_LOST"),
    Regla("brillo_ojos", 40.0, None, "Poca luz", "LOW_LIGHT"),
    Regla("brillo_ojos", None, 235.0, "Demasiada luz o contraluz", "HIGH_LIGHT"),
    Regla("contraste_ojos", 8.0, None, "Poco contraste en los ojos", "LOW_CONTRAST"),
    Regla("nitidez_ojos", 250.0, None, "Imagen borrosa", "BLUR"),
    Regla("distancia_ojos_px", 60.0, None, "Rostro muy lejos de la cámara", "FACE_FAR"),
    Regla("giro_cabeza_abs_deg", None, 20.0, "Cabeza girada", "HEAD_TURNED"),
    Regla("pct_ojos_abiertos", 80.0, None, "Ojos cerrados demasiado tiempo", "EYES_CLOSED"),
    Regla("razon_fps", 0.8, None, "La cámara grabó menos cuadros de los esperados", "LOW_FPS"),
    Regla("fraccion_perdidos", None, 0.05, "Se perdieron cuadros", "DROPPED_FRAMES"),
    Regla("temblor_camara", None, 0.02, "La cámara se movió", "CAMERA_MOTION"),
)


def cargar_reglas(ruta: str | Path = RUTA_REGLAS) -> tuple[Regla, ...]:
    """Lee las reglas del JSON compartido; si el archivo no existe usa ``REGLAS_RESPALDO``.

    Un archivo presente pero dañado sí es un error: usar el respaldo en silencio
    escondería que Python y Android están aplicando umbrales distintos.
    """
    ruta = Path(ruta)
    if not ruta.exists():
        return REGLAS_RESPALDO
    try:
        filas = json.loads(ruta.read_text(encoding="utf-8"))["reglas"]
        reglas = tuple(
            Regla(
                caracteristica=str(f["caracteristica"]),
                minimo=None if f["minimo"] is None else float(f["minimo"]),
                maximo=None if f["maximo"] is None else float(f["maximo"]),
                mensaje=str(f["mensaje"]),
                codigo=str(f["codigo"]),
            )
            for f in filas
        )
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"Reglas de calidad mal formadas en {ruta}: {e!r}") from e
    if not reglas:
        raise ValueError(f"Reglas de calidad vacías en {ruta}")
    return reglas


REGLAS: tuple[Regla, ...] = cargar_reglas()


def evaluar(caracteristicas: dict[str, float], reglas: tuple[Regla, ...] = REGLAS) -> Calidad:
    motivos: list[str] = []
    codigos: list[str] = []
    for r in reglas:
        v = caracteristicas.get(r.caracteristica, float("nan"))
        if not np.isfinite(v):
            continue  # una característica ausente no invalida por sí sola
        if (r.minimo is not None and v < r.minimo) or (r.maximo is not None and v > r.maximo):
            if r.mensaje not in motivos:
                motivos.append(r.mensaje)
                codigos.append(r.codigo)
    if not np.isfinite(caracteristicas.get("pct_rostro", float("nan"))):
        motivos.append("No se pudo evaluar el rostro")
        codigos.append("FACE_NOT_EVALUATED")
    limpias = {k: float(v) for k, v in caracteristicas.items() if np.isfinite(v)}
    return Calidad(
        valida=not motivos,
        motivos=motivos,
        codigos=codigos,
        caracteristicas=limpias,
        metodo="reglas",
    )
