"""Comando principal: video de 90 s -> JSON de resultado.

    python -m neuroscan_cv.run video.mp4 [--tiempos tiempos.csv] [--estimulo estimulo.csv]
        [--fps-esperado 30] [--salida resultado.json] [--cache .cache]
        [--manos] [--cuerpo] [--modelo-calidad models/calidad.json] [--espejo]

CSV de tiempos (de la app): columna ``t_ms`` (una fila por cuadro, misma base de
tiempo que el estímulo). CSV de estímulo (modo guiado): columnas ``t_ms``, ``x_deg``,
``y_deg``, ``bloque`` (fijacion | persecucion_h | persecucion_v | toques | ...).
Sin ``--tiempos``, el estímulo se interpreta con t_ms relativo al primer cuadro.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from neuroscan_cv.io import timestamps, video
from neuroscan_cv.landmarks import cache
from neuroscan_cv.landmarks.mediapipe_runner import extraer, ruta_modelo, version_modelo
from neuroscan_cv.landmarks.tabla import TablaPuntos
from neuroscan_cv.pipeline import Config, procesar
from neuroscan_cv.quality.features import ANCHO_NITIDEZ_PX, caracteristicas_cuadro
from neuroscan_cv.quality.model import ModeloCalidad


def _tabla(
    modelo: str,
    ruta_video: Path,
    tiempos: np.ndarray | None,
    dir_cache: Path,
    hash_video: str,
    recolectar: list | None = None,
) -> tuple[TablaPuntos, bool]:
    ver = version_modelo(ruta_modelo(modelo))
    rc = cache.ruta_cache(dir_cache, hash_video, modelo, ver)
    # El nombre lleva el ancho de la nitidez para no reutilizar valores de otra definición.
    extra = rc.with_suffix(f".calidad_n{ANCHO_NITIDEZ_PX}.npy")
    if rc.exists() and (recolectar is None or extra.exists()):
        tabla_cache = cache.cargar(rc)
        # Una caché de cuerpo anterior a la visibilidad no sirve: se vuelve a extraer.
        if modelo != "cuerpo" or tabla_cache.visibilidad is not None:
            if recolectar is not None:
                recolectar.extend(np.load(extra).tolist())
            return tabla_cache, True
    filas: list = []

    def cb(rgb: np.ndarray, pts: np.ndarray | None) -> None:
        filas.append(caracteristicas_cuadro(rgb, pts))

    tabla = extraer(
        modelo,
        video.leer_cuadros(ruta_video, tiempos),
        por_cuadro=cb if recolectar is not None else None,
    )
    cache.guardar(tabla, rc)
    if recolectar is not None:
        np.save(extra, np.asarray(filas, dtype=float))
        recolectar.extend(filas)
    return tabla, False


def cargar_estimulo(ruta: Path, t0_ms: float) -> pd.DataFrame:
    e = pd.read_csv(ruta)
    faltan = {"t_ms", "x_deg", "y_deg", "bloque"} - set(e.columns)
    if faltan:
        raise ValueError(f"Al CSV de estímulo le faltan columnas: {sorted(faltan)}")
    e = e.assign(t_s=(e["t_ms"] - t0_ms) / 1000.0)
    return e[["t_s", "x_deg", "y_deg", "bloque"]]


def ejecutar(args: argparse.Namespace) -> dict:
    ruta = Path(args.video)
    if not ruta.exists():
        raise FileNotFoundError(ruta)
    tiempos = None
    t0_ms = 0.0
    if args.tiempos:
        crudo = pd.read_csv(args.tiempos)["t_ms"].to_numpy(dtype=float)
        t0_ms = float(crudo[0])
        tiempos = timestamps.validar_tiempos((crudo - t0_ms) / 1000.0)
    dir_cache = Path(args.cache)
    h = video.hash_archivo(ruta)
    por_cuadro: list = []
    cara, en_cache = _tabla("cara", ruta, tiempos, dir_cache, h, recolectar=por_cuadro)
    manos = _tabla("manos", ruta, tiempos, dir_cache, h)[0] if args.manos else None
    cuerpo = _tabla("cuerpo", ruta, tiempos, dir_cache, h)[0] if args.cuerpo else None
    estimulo = cargar_estimulo(Path(args.estimulo), t0_ms) if args.estimulo else None
    modelo = ModeloCalidad.cargar(args.modelo_calidad) if args.modelo_calidad else None
    info = video.info(ruta)
    fps_esp = args.fps_esperado or (info.fps_declarado if info.fps_declarado > 0 else None)
    res = procesar(
        captura_id=args.captura_id or ruta.stem,
        cara=cara,
        estimulo=estimulo,
        manos=manos,
        cuerpo=cuerpo,
        fps_esperado=fps_esp,
        por_cuadro=np.asarray(por_cuadro, dtype=float) if por_cuadro else None,
        modelo_calidad=modelo,
        cfg=Config(espejo=args.espejo),
    )
    salida = res.model_dump(mode="json")
    Path(args.salida).write_text(json.dumps(salida, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Resultado escrito en {args.salida} "
        f"(caché de puntos {'reutilizada' if en_cache else 'creada'})."
    )
    return salida


def construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m neuroscan_cv.run",
        description="Alacrán NeuroScan: procesa un video y escribe el JSON de métricas. "
        "Seguimiento longitudinal; no diagnostica ni clasifica gravedad.",
    )
    p.add_argument("video", help="Ruta del video (MP4)")
    p.add_argument("--tiempos", help="CSV de la app con la columna t_ms por cuadro")
    p.add_argument("--estimulo", help="CSV del estímulo: t_ms, x_deg, y_deg, bloque")
    p.add_argument("--fps-esperado", type=float, default=None)
    p.add_argument("--salida", default="resultado.json")
    p.add_argument("--cache", default=".cache/puntos")
    p.add_argument("--captura-id", default=None)
    p.add_argument("--manos", action="store_true", help="Correr Hand Landmarker (toques)")
    p.add_argument("--cuerpo", action="store_true", help="Correr Pose Landmarker (actividad)")
    p.add_argument(
        "--modelo-calidad",
        default=None,
        help="JSON del modelo de calidad; la captura debe pasar las reglas y también el modelo",
    )
    p.add_argument("--espejo", action="store_true", help="La imagen viene espejada")
    return p


def main(argv: list[str] | None = None) -> int:
    args = construir_parser().parse_args(argv)
    try:
        ejecutar(args)
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
