"""Toque de dedos (pulgar-índice) con MediaPipe Hand Landmarker.

Señal: distancia punta del pulgar (4) a punta del índice (8) dividida entre la
distancia muñeca (0) a base del dedo medio (9), para que no dependa de la distancia a
la cámara. Cada toque es un mínimo local de esa señal (``motor.picos.minimos``, equivalente a
``scipy.signal.find_peaks`` sobre la señal invertida, pero portable a Kotlin).

Antecedente: Kasemsap et al. 2025, PLoS One 20(8):e0330373,
doi:10.1371/journal.pone.0330373 — toque de dedos grabado con teléfono y analizado con
MediaPipe Hands, con número de toques, amplitud y decremento de amplitud. Revisión:
Amprimo et al. 2024, Artif Intell Med 154:102914, doi:10.1016/j.artmed.2024.102914.
En Alacrán NeuroScan estas salidas NO son un puntaje clínico: se comparan contra la
misma persona en otra captura.

Estados del resultado (``ResultadoToques.estado``):

- ``"ok"``: se detectaron toques.
- ``"sin_toques"``: la mano se vio bien pero no hubo toques (0 es un resultado real).
- ``"mano_perdida"``: la mano se detectó en menos de ``pct_validos_min`` % de los cuadros
  (o menos de 1 s útil). NO es "0 toques": no se sabe cuántos hubo.

Si el estímulo trae un bloque ``toques``, solo se analiza ese bloque (el tramo contiguo
más largo); si no hay estímulo, se analiza toda la captura.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from neuroscan_cv.landmarks.tabla import TablaPuntos
from neuroscan_cv.motor.picos import minimos as _minimos
from neuroscan_cv.ocular.filters import interpolar_huecos, remuestrear, segmentos_validos

# Propuesta de partida: % mínimo de cuadros del bloque con la mano detectada.
PCT_MANO_MIN = 70.0
# PROPUESTA sin calibrar: apertura mínima de un toque, en largos de palma (puntos 0-9).
# Sin este piso, el temblor del detector en una mano quieta se contaba como toques.
APERTURA_TOQUE_MIN = 0.2


@dataclass(frozen=True)
class ResultadoToques:
    n_toques: int
    frecuencia_hz: float
    intervalo_medio_s: float
    cv_intervalo: float
    amplitud_media: float
    decremento_amplitud: float  # cambio relativo de la recta ajustada, del primer al último toque
    t_toques: np.ndarray
    amplitudes: np.ndarray
    estado: str = "ok"  # "ok" | "sin_toques" | "mano_perdida"
    pct_con_mano: float = float("nan")  # % de cuadros del bloque con apertura medida


def senal_apertura(manos: TablaPuntos, ranura: int = 0) -> np.ndarray:
    p = manos.puntos[:, ranura, :, :2]
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.linalg.norm(p[:, 4] - p[:, 8], axis=1)
        escala = np.linalg.norm(p[:, 0] - p[:, 9], axis=1)
        return d / escala


def ranura_mas_activa(manos: TablaPuntos, pct_validos_min: float = PCT_MANO_MIN) -> int:
    """La mano con más variación de apertura es la que está tocando.

    Primero se comparan solo las manos vistas en al menos ``pct_validos_min`` % de los
    cuadros: una detección falsa de pocos cuadros puede variar mucho y ocultar a la mano
    que sí se ve. Si ninguna llega al mínimo, se toma la que más se vio.
    """
    aperturas = [senal_apertura(manos, r) for r in range(manos.puntos.shape[1])]
    pct = [float(100 * np.mean(np.isfinite(a))) if a.size else 0.0 for a in aperturas]
    if max(pct) == 0 or max(pct) < pct_validos_min:
        return int(np.argmax(pct))
    var = [
        float(np.nanvar(a)) if p > 0 and p >= pct_validos_min else -1.0
        for a, p in zip(aperturas, pct, strict=True)
    ]
    return int(np.argmax(var))


def analizar_senal(
    t_s: np.ndarray,
    apertura: np.ndarray,
    fs: float = 60.0,
    frecuencia_max_hz: float = 8.0,
    prominencia_rel: float = 0.3,
    pct_validos_min: float = PCT_MANO_MIN,
    apertura_min: float = APERTURA_TOQUE_MIN,
) -> ResultadoToques:
    """Detecta toques en una señal de apertura normalizada.

    ``prominencia_rel``: prominencia mínima de cada mínimo, como fracción del rango
    intercuartílico 5-95 % de la señal (propuesta, robusta a valores atípicos).
    ``apertura_min``: prominencia mínima absoluta; se exige la mayor de las dos.
    ``frecuencia_max_hz``: separación mínima entre toques (1/f).
    """
    nan = float("nan")
    pct = float(100 * np.mean(np.isfinite(apertura))) if len(apertura) else 0.0

    def vacio(estado: str) -> ResultadoToques:
        # n_toques = 0 solo es un resultado real si estado == "sin_toques"
        return ResultadoToques(0, 0.0, nan, nan, nan, nan, np.array([]), np.array([]), estado, pct)

    if len(apertura) < 2 or pct < pct_validos_min:
        return vacio("mano_perdida")
    a = interpolar_huecos(t_s, apertura, 0.1)
    tg, ag = remuestrear(t_s, a, fs)
    ok = np.isfinite(ag)
    if ok.sum() < fs:  # menos de 1 s útil
        return vacio("mano_perdida")
    rango = np.nanpercentile(ag, 95) - np.nanpercentile(ag, 5)
    if not np.isfinite(rango) or rango <= 0:
        return vacio("sin_toques")
    relleno = np.where(ok, ag, np.nanmedian(ag))
    minimos = _minimos(
        relleno,
        prominencia_min=max(prominencia_rel * rango, apertura_min),
        distancia=max(int(fs / frecuencia_max_hz), 1),
    )
    minimos = minimos[ok[minimos]]
    if minimos.size == 0:
        return vacio("sin_toques")
    t_toques = tg[minimos]
    # amplitud de cada ciclo: máximo entre este toque y el siguiente menos el mínimo
    amps = []
    for i, m in enumerate(minimos):
        fin = minimos[i + 1] if i + 1 < len(minimos) else len(ag)
        tramo = ag[m:fin]
        amps.append(np.nanmax(tramo) - ag[m] if np.isfinite(tramo).any() else np.nan)
    amps_arr = np.asarray(amps, dtype=float)
    intervalos = np.diff(t_toques)
    dur = float(tg[ok][-1] - tg[ok][0])
    decremento = float("nan")
    va = np.isfinite(amps_arr)
    if va.sum() >= 3:
        pend, inter = np.polyfit(t_toques[va], amps_arr[va], 1)
        a0 = inter + pend * t_toques[va][0]
        a1 = inter + pend * t_toques[va][-1]
        decremento = float((a1 - a0) / a0) if a0 > 0 else float("nan")
    return ResultadoToques(
        n_toques=len(minimos),
        frecuencia_hz=float(len(minimos) / dur) if dur > 0 else float("nan"),
        intervalo_medio_s=float(np.mean(intervalos)) if intervalos.size else float("nan"),
        cv_intervalo=float(np.std(intervalos, ddof=1) / np.mean(intervalos))
        if intervalos.size >= 2
        else float("nan"),
        amplitud_media=float(np.nanmean(amps_arr)),
        decremento_amplitud=decremento,
        t_toques=t_toques,
        amplitudes=amps_arr,
        estado="ok",
        pct_con_mano=pct,
    )


def tramo_mas_largo(mascara: np.ndarray) -> tuple[int, int] | None:
    """[inicio, fin) del tramo contiguo más largo donde ``mascara`` es True."""
    tramos = segmentos_validos(mascara)
    return max(tramos, key=lambda ab: ab[1] - ab[0]) if tramos else None


def analizar(
    manos: TablaPuntos, ranura: int | None = None, mascara: np.ndarray | None = None, **kw
) -> ResultadoToques:
    """Analiza los toques de una tabla de manos.

    ``mascara``: (N,) bool con los cuadros del bloque ``toques``. Si se da, solo se usa su
    tramo contiguo más largo; si no hay ningún cuadro, el estado es ``mano_perdida``.
    """
    a, b = 0, manos.n
    if mascara is not None:
        tramo = tramo_mas_largo(np.asarray(mascara, dtype=bool))
        if tramo is None:
            return analizar_senal(manos.t_s[:0], np.array([]), **kw)
        a, b = tramo
    bloque = replace(
        manos, t_s=manos.t_s[a:b], puntos=manos.puntos[a:b], presente=manos.presente[a:b]
    )
    if ranura is None:
        ranura = ranura_mas_activa(bloque, kw.get("pct_validos_min", PCT_MANO_MIN))
    return analizar_senal(bloque.t_s, senal_apertura(bloque, ranura), **kw)
