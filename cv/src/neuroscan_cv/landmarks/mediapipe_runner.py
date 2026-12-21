"""Ejecuta los modelos de MediaPipe Tasks (cara, manos, cuerpo) en modo VIDEO.

Referencias:
- Guía oficial de Face Landmarker para Python (opciones, ``detect_for_video`` con
  marca de tiempo en ms): https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python
- Ablavatski et al. 2020, "Real-time Pupil Tracking from Monocular Video for Digital
  Puppetry", arXiv:2006.11341 (5 puntos de iris por ojo; error 7.16 % de la distancia
  entre ojos en ~4 000 imágenes).
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from neuroscan_cv.io.video import Cuadro
from neuroscan_cv.landmarks.tabla import TablaPuntos

N_PUNTOS = {"cara": 478, "manos": 21, "cuerpo": 33}
RANURAS = {"cara": 1, "manos": 2, "cuerpo": 1}
ARCHIVOS = {
    "cara": "face_landmarker.task",
    "manos": "hand_landmarker.task",
    "cuerpo": "pose_landmarker_full.task",
}


def dir_modelos() -> Path:
    env = os.environ.get("NEUROSCAN_MODELOS")
    if env:
        return Path(env)
    # src/neuroscan_cv/landmarks/ -> cv/models
    return Path(__file__).resolve().parents[3] / "models"


def ruta_modelo(modelo: str) -> Path:
    ruta = dir_modelos() / ARCHIVOS[modelo]
    if not ruta.exists():
        raise FileNotFoundError(
            f"Falta {ruta}. Descárgalo con: python scripts/descargar_modelos.py"
        )
    return ruta


def version_modelo(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def _mp():
    try:
        import mediapipe as mp
    except ImportError as e:  # pragma: no cover
        raise ImportError("Instala el extra de video: pip install -e '.[video]'") from e
    return mp


def _crear(modelo: str, ruta: Path):
    mp = _mp()
    v = mp.tasks.vision
    base = mp.tasks.BaseOptions(model_asset_path=str(ruta))
    modo = v.RunningMode.VIDEO
    if modelo == "cara":
        opt = v.FaceLandmarkerOptions(
            base_options=base,
            running_mode=modo,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        return v.FaceLandmarker.create_from_options(opt)
    if modelo == "manos":
        opt = v.HandLandmarkerOptions(base_options=base, running_mode=modo, num_hands=2)
        return v.HandLandmarker.create_from_options(opt)
    if modelo == "cuerpo":
        opt = v.PoseLandmarkerOptions(base_options=base, running_mode=modo, num_poses=1)
        return v.PoseLandmarker.create_from_options(opt)
    raise ValueError(modelo)


def extraer(
    modelo: str,
    cuadros: Iterable[Cuadro],
    por_cuadro: Callable[[np.ndarray, np.ndarray | None], None] | None = None,
) -> TablaPuntos:
    """Corre el modelo indicado sobre todos los cuadros y devuelve la tabla en píxeles.

    ``por_cuadro(rgb, puntos)`` se llama en cada cuadro con los puntos de la ranura 0
    (o None si no hubo detección); sirve para calcular las características de calidad
    de imagen sin leer el video dos veces.
    """
    if modelo not in N_PUNTOS:
        raise ValueError(f"modelo debe ser uno de {list(N_PUNTOS)}")
    mp = _mp()
    ruta = ruta_modelo(modelo)
    k, s = N_PUNTOS[modelo], RANURAS[modelo]
    tiempos: list[float] = []
    filas: list[np.ndarray] = []
    pres: list[np.ndarray] = []
    blends: list[np.ndarray] = []
    mats: list[np.ndarray] = []
    visib: list[np.ndarray] = []
    nombres: list[str] = []
    ancho = alto = 0
    ultimo_ms = -1
    with _crear(modelo, ruta) as det:
        for c in cuadros:
            alto, ancho = c.rgb.shape[:2]
            # detect_for_video exige ms enteros estrictamente crecientes
            t_ms = max(int(round(c.t_s * 1000)), ultimo_ms + 1)
            ultimo_ms = t_ms
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(c.rgb))
            r = det.detect_for_video(img, t_ms)
            p = np.full((s, k, 3), np.nan)
            pr = np.zeros(s, dtype=bool)
            escala = np.array([ancho, alto, ancho], dtype=float)
            if modelo == "cara":
                b = np.full(52, np.nan)
                m = np.full((4, 4), np.nan)
                if r.face_landmarks:
                    p[0] = np.array([[q.x, q.y, q.z] for q in r.face_landmarks[0]]) * escala
                    pr[0] = True
                    if r.face_blendshapes:
                        cats = r.face_blendshapes[0]
                        if not nombres:
                            nombres = [cc.category_name for cc in cats]
                        b = np.array([cc.score for cc in cats], dtype=float)
                    if r.facial_transformation_matrixes:
                        m = np.asarray(r.facial_transformation_matrixes[0], dtype=float)
                blends.append(b)
                mats.append(m)
            elif modelo == "manos":
                manos = [np.array([[q.x, q.y, q.z] for q in h]) * escala for h in r.hand_landmarks]
                # ranura 0 = mano más a la izquierda de la imagen (no se usa "handedness",
                # que MediaPipe calcula suponiendo imagen en espejo)
                manos.sort(key=lambda a: float(np.nanmean(a[:, 0])))
                for i, h in enumerate(manos[:2]):
                    p[i] = h
                    pr[i] = True
            else:
                v = np.full((s, k), np.nan)
                if r.pose_landmarks:
                    p[0] = np.array([[q.x, q.y, q.z] for q in r.pose_landmarks[0]]) * escala
                    pr[0] = True
                    # visibilidad: probabilidad de que el punto esté dentro del cuadro y no tapado
                    v[0] = [
                        np.nan if q.visibility is None else q.visibility
                        for q in r.pose_landmarks[0]
                    ]
                visib.append(v)
            if por_cuadro is not None:
                por_cuadro(c.rgb, p[0] if pr[0] else None)
            tiempos.append(c.t_s)
            filas.append(p)
            pres.append(pr)
    if not tiempos:
        raise ValueError("El video no tiene cuadros legibles.")
    blend_arr = None
    if modelo == "cara":
        blend_arr = np.vstack(blends)
        if not nombres:
            nombres = [f"bs{j}" for j in range(52)]
    return TablaPuntos(
        modelo=modelo,
        t_s=np.asarray(tiempos),
        puntos=np.stack(filas),
        presente=np.stack(pres),
        ancho=ancho,
        alto=alto,
        blendshapes=blend_arr,
        nombres_blendshapes=nombres,
        matriz=np.stack(mats) if modelo == "cara" else None,
        version_modelo=version_modelo(ruta),
        visibilidad=np.stack(visib) if modelo == "cuerpo" else None,
    )
