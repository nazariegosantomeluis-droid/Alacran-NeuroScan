"""Índices orofaciales EXPLORATORIOS a partir de los 52 blendshapes de MediaPipe.

Nombres verificados con face_landmarker.task (float16/1): ``jawOpen``, ``mouthClose``,
``mouthPucker``, ``mouthFunnel`` y pares ``...Left``/``...Right``.

- Índice de actividad de boca: suma de varianzas de los coeficientes de boca y
  mandíbula en ventanas de 10 s, promediada entre ventanas.
- Frecuencia de cierres: picos de ``jawOpen`` por minuto (prominencia mínima 0.1).
- Índice de asimetría: media de |L - R| / (L + R) en los pares de boca, solo en
  cuadros con actividad (L + R > 0.05).

Ninguno está validado: su repetibilidad se mide en voluntarios y, si el CCI sale bajo,
se reporta como límite y no se usa. El clasificador de saliva visible queda solo
documentado (necesita datos clínicos).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from neuroscan_cv.landmarks.tabla import TablaPuntos

BOCA = ("jawOpen", "mouthClose", "mouthPucker", "mouthFunnel")
PARES = (
    ("mouthSmileLeft", "mouthSmileRight"),
    ("mouthFrownLeft", "mouthFrownRight"),
    ("mouthStretchLeft", "mouthStretchRight"),
    ("mouthPressLeft", "mouthPressRight"),
    ("mouthLowerDownLeft", "mouthLowerDownRight"),
    ("mouthUpperUpLeft", "mouthUpperUpRight"),
)


@dataclass(frozen=True)
class ResultadoOrofacial:
    indice_actividad_boca: float
    cierres_por_minuto: float
    indice_asimetria: float


def analizar(cara: TablaPuntos, ventana_s: float = 10.0) -> ResultadoOrofacial:
    nombres = set(cara.nombres_blendshapes)
    faltan = [n for n in BOCA if n not in nombres]
    if faltan:
        raise KeyError(f"Faltan blendshapes: {faltan}")
    t = cara.t_s
    X = np.column_stack([cara.blend(n) for n in BOCA])
    # actividad por ventanas de 10 s
    bordes = np.arange(t[0], t[-1] + 1e-9, ventana_s)
    vars_: list[float] = []
    for a in bordes:
        m = (t >= a) & (t < a + ventana_s)
        sub = X[m]
        sub = sub[np.all(np.isfinite(sub), axis=1)]
        if len(sub) >= 10:
            vars_.append(float(np.sum(np.var(sub, axis=0, ddof=1))))
    actividad = float(np.mean(vars_)) if vars_ else float("nan")
    jaw = cara.blend("jawOpen")
    ok = np.isfinite(jaw)
    dur_min = (t[-1] - t[0]) / 60.0
    cierres = float("nan")
    if ok.sum() > 10 and dur_min > 0:
        relleno = np.where(ok, jaw, np.nanmedian(jaw))
        picos, _ = find_peaks(relleno, prominence=0.1)
        cierres = float(len(picos) / dur_min)
    asims = []
    for izq, der in PARES:
        if izq in nombres and der in nombres:
            L, R = cara.blend(izq), cara.blend(der)
            s = L + R
            m = np.isfinite(s) & (s > 0.05)
            if m.any():
                asims.append(np.abs(L[m] - R[m]) / s[m])
    asimetria = float(np.mean(np.concatenate(asims))) if asims else float("nan")
    return ResultadoOrofacial(actividad, cierres, asimetria)
