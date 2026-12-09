"""Detección de sacadas, intrusiones sacádicas, square-wave jerks, oscilaciones y nistagmo.

Métodos y fuentes:
- Umbral de velocidad adaptativo (Engbert y Kliegl 2003, Vision Res 43:1035-45,
  doi:10.1016/S0042-6989(03)00084-1): sigma = sqrt(mediana(v²) - mediana(v)²) por eje,
  umbral eta = lambda·sigma, criterio elíptico (vx/eta_x)² + (vy/eta_y)² > 1.
  Valores por defecto de la literatura: lambda = 6, duración mínima 12 ms, separación
  mínima 12 ms (implementación de referencia en el paquete R ``saccadr``).
- Piso fijo de velocidad opcional (punto de partida de la guía técnica: 30 °/s).
- Square-wave jerks: definición operativa basada en datos de Nguyen et al. 2026,
  Eur J Neurol 33(10):e70790, doi:10.1111/ene.70790: amplitud 1-8 °, intervalo entre
  las dos sacadas 20-600 ms, direcciones opuestas dentro de ±45 ° y similitud de
  amplitud ≤ 0.25. El artículo no da la fórmula de similitud en el texto principal; aquí
  se usa |A1 - A2| / max(A1, A2) (SUPUESTO a confirmar con su Tabla S2).
- Opsoclono y flutter: sacadas consecutivas, sin intervalo entre ellas, que oscilan
  alrededor de la fijación; flutter solo horizontal, opsoclono multiplanar (Grossman
  et al. 2023, Curr Opin Ophthalmol). Lemos y Eggenberger 2013 (Curr Opin Neurol) para
  la clasificación general de intrusiones.

Limitación honesta: a 30 cuadros/s una sacada de 20-60 ms ocupa 1-2 cuadros, así que
la velocidad pico y la duración quedan subestimadas y las sacadas pequeñas pueden
perderse. Recomendamos grabar a 60 cuadros/s o más; ver docs/metricas.md.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from neuroscan_cv.ocular.filters import savgol, segmentos_validos


@dataclass(frozen=True)
class Sacada:
    inicio: int  # índice de la primera muestra sobre el umbral
    fin: int  # índice de la última muestra sobre el umbral (inclusive)
    t_inicio: float
    t_fin: float
    dx: float
    dy: float
    vel_pico: float

    @property
    def amplitud(self) -> float:
        return float(np.hypot(self.dx, self.dy))

    @property
    def direccion(self) -> float:
        """Ángulo en radianes (0 = derecha de la imagen, pi/2 = arriba)."""
        return float(np.arctan2(self.dy, self.dx))

    def a_dict(self) -> dict:
        d = asdict(self)
        d.update(amplitud=self.amplitud, direccion=self.direccion)
        return d


def sigma_mediana(v: np.ndarray) -> float:
    """Desviación de la velocidad con estimador de mediana (Engbert y Kliegl 2003)."""
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan")
    s2 = float(np.median(v**2) - np.median(v) ** 2)
    if s2 <= np.finfo(float).eps:  # mismo respaldo que saccadr: estimador de media
        s2 = float(np.mean(v**2) - np.mean(v) ** 2)
    return float(np.sqrt(max(s2, 0.0)))


def velocidades(
    x: np.ndarray, y: np.ndarray, fs: float, ventana_s: float = 0.05
) -> tuple[np.ndarray, np.ndarray]:
    return savgol(x, fs, ventana_s, 2, deriv=1), savgol(y, fs, ventana_s, 2, deriv=1)


def detectar_sacadas(
    t_s: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    fs: float,
    lam: float = 6.0,
    vel_min: float = 0.0,
    dur_min_s: float = 0.012,
    sep_min_s: float = 0.012,
    amp_min: float = 0.0,
    ventana_s: float = 0.05,
) -> list[Sacada]:
    """Sacadas en una señal muestreada a frecuencia fija ``fs`` (NaN = no válido).

    ``x`` y ``y`` pueden estar en grados (tras calibrar) o en unidades relativas.
    ``vel_min`` es un piso absoluto en las mismas unidades por segundo (0 = sin piso).
    La amplitud se mide entre la muestra anterior al inicio y la posterior al fin, para
    no perder desplazamiento cuando la sacada dura 1-2 cuadros.
    """
    t_s = np.asarray(t_s, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    vx, vy = velocidades(x, y, fs, ventana_s)
    sx, sy = sigma_mediana(vx), sigma_mediana(vy)
    if not (np.isfinite(sx) and np.isfinite(sy)):
        return []
    piso = 1e-9
    ex, ey = max(lam * sx, piso), max(lam * sy, piso)
    with np.errstate(invalid="ignore"):
        sobre = (vx / ex) ** 2 + (vy / ey) ** 2 > 1.0
        if vel_min > 0:
            sobre &= np.hypot(vx, vy) >= vel_min
    sobre &= np.isfinite(vx) & np.isfinite(vy)

    corridas = segmentos_validos(sobre)
    # unir corridas separadas por menos de sep_min_s (mismo movimiento partido por ruido)
    sep_min = max(int(np.ceil(sep_min_s * fs)) - 1, 0)
    unidas: list[list[int]] = []
    for a, b in corridas:
        if unidas and a - unidas[-1][1] <= sep_min and _mismo_sentido(vx, vy, unidas[-1], (a, b)):
            unidas[-1][1] = b
        else:
            unidas.append([a, b])

    dur_min = max(int(np.ceil(dur_min_s * fs - 1e-9)), 1)
    xs = savgol(x, fs, ventana_s, 2)
    ys = savgol(y, fs, ventana_s, 2)
    n = len(x)
    out: list[Sacada] = []
    for a, b in unidas:
        if b - a < dur_min:
            continue
        i0, i1 = max(a - 1, 0), min(b, n - 1)
        if not all(np.isfinite(v) for v in (xs[i0], xs[i1], ys[i0], ys[i1])):
            continue
        dx, dy = float(xs[i1] - xs[i0]), float(ys[i1] - ys[i0])
        if np.hypot(dx, dy) < amp_min:
            continue
        out.append(
            Sacada(
                inicio=a,
                fin=b - 1,
                t_inicio=float(t_s[a]),
                t_fin=float(t_s[b - 1]),
                dx=dx,
                dy=dy,
                vel_pico=float(np.nanmax(np.hypot(vx[a:b], vy[a:b]))),
            )
        )
    return out


def _mismo_sentido(vx: np.ndarray, vy: np.ndarray, r1, r2) -> bool:
    a = np.array([np.nansum(vx[r1[0] : r1[1]]), np.nansum(vy[r1[0] : r1[1]])])
    b = np.array([np.nansum(vx[r2[0] : r2[1]]), np.nansum(vy[r2[0] : r2[1]])])
    return float(a @ b) > 0


# ----------------------------------------------------------------------------- intrusiones
def clasificar_intrusiones(
    sacadas: list[Sacada],
    x: np.ndarray,
    y: np.ndarray,
    objetivo_x: np.ndarray | None,
    objetivo_y: np.ndarray | None,
    fs: float | None = None,
    reduccion_min: float = 0.5,
    vel_estatico: float = 0.5,
) -> list[bool]:
    """Marca como intrusión cada sacada que el estímulo no pidió.

    Regla operativa (propuesta, sigue el plan: "toda sacada que el estímulo no pedía"):
    - Estímulo quieto (fijación) o sin estímulo (modo pasivo): el estímulo no pide
      ninguna sacada, así que TODA sacada detectada es intrusión (incluidos los dos
      componentes de un square-wave jerk y las fases rápidas de un nistagmo).
    - Estímulo en movimiento o que salta: la sacada es "pedida o correctiva" si reduce
      el error de posición respecto al estímulo en al menos ``reduccion_min`` veces su
      amplitud (sacada al nuevo punto, sacada de alcance en la persecución); si no, es
      intrusión.
    El estímulo se considera quieto si se mueve a menos de ``vel_estatico`` unidades/s
    en la sacada y no saltó en los 0.5 s previos.
    """
    if objetivo_x is None or objetivo_y is None:
        return [True] * len(sacadas)
    if fs is None:
        raise ValueError("Con estímulo se necesita fs para saber si estaba quieto.")
    n = len(x)
    vobj = np.hypot(np.gradient(objetivo_x), np.gradient(objetivo_y)) * fs
    previo = max(int(round(0.5 * fs)), 1)
    marcas = []
    for s in sacadas:
        i0, i1 = max(s.inicio - 1, 0), min(s.fin + 1, n - 1)
        ventana = vobj[max(i0 - previo, 0) : i1 + 1]
        if np.all(np.isfinite(ventana)) and np.all(ventana < vel_estatico):
            marcas.append(True)
            continue
        e0 = np.hypot(x[i0] - objetivo_x[i0], y[i0] - objetivo_y[i0])
        e1 = np.hypot(x[i1] - objetivo_x[i1], y[i1] - objetivo_y[i1])
        if not (np.isfinite(e0) and np.isfinite(e1)):
            marcas.append(False)
            continue
        marcas.append(not (e0 - e1 >= reduccion_min * s.amplitud))
    return marcas


@dataclass(frozen=True)
class SquareWaveJerk:
    ida: Sacada
    regreso: Sacada

    @property
    def intervalo_s(self) -> float:
        return self.regreso.t_inicio - self.ida.t_fin


def emparejar_swj(
    sacadas: list[Sacada],
    amp_min: float = 1.0,
    amp_max: float = 8.0,
    intervalo_min_s: float = 0.020,
    intervalo_max_s: float = 0.600,
    tolerancia_opuesta_grados: float = 45.0,
    similitud_max: float = 0.25,
) -> list[SquareWaveJerk]:
    """Pares de sacadas consecutivas que cumplen la definición de Nguyen et al. 2026.

    Las amplitudes están en grados: usar solo con señal calibrada.
    """
    out: list[SquareWaveJerk] = []
    i = 0
    while i < len(sacadas) - 1:
        a, b = sacadas[i], sacadas[i + 1]
        ok = amp_min <= a.amplitud <= amp_max and amp_min <= b.amplitud <= amp_max
        intervalo = b.t_inicio - a.t_fin
        ok &= intervalo_min_s <= intervalo <= intervalo_max_s
        diff = np.degrees(np.abs(np.angle(np.exp(1j * (b.direccion - a.direccion - np.pi)))))
        ok &= diff <= tolerancia_opuesta_grados
        ok &= abs(a.amplitud - b.amplitud) / max(a.amplitud, b.amplitud) <= similitud_max
        if ok:
            out.append(SquareWaveJerk(a, b))
            i += 2
        else:
            i += 1
    return out


@dataclass(frozen=True)
class Oscilacion:
    sacadas: tuple[Sacada, ...]
    horizontal: bool  # True = patrón tipo flutter; False = multiplanar (tipo opsoclono)

    @property
    def n(self) -> int:
        return len(self.sacadas)


def oscilaciones_sacadicas(
    sacadas: list[Sacada],
    min_sacadas: int = 3,
    intervalo_max_s: float = 0.05,
    coseno_max: float = -0.3,
    fraccion_horizontal: float = 0.8,
) -> list[Oscilacion]:
    """Rachas de sacadas espalda con espalda que cambian de sentido (EXPLORATORIO).

    El opsoclono y el flutter no tienen intervalo entre sacadas; con cámara de 30-60
    cuadros/s eso se aproxima con ``intervalo_max_s`` (≈ 1-3 cuadros). Una racha es
    "horizontal" si al menos ``fraccion_horizontal`` del desplazamiento total es
    horizontal. Umbrales propuestos, a calibrar con el avatar y el fantoma.
    """
    out: list[Oscilacion] = []
    racha: list[Sacada] = []

    def cerrar() -> None:
        if len(racha) >= min_sacadas:
            hx = sum(abs(s.dx) for s in racha)
            hy = sum(abs(s.dy) for s in racha)
            out.append(Oscilacion(tuple(racha), hx / max(hx + hy, 1e-12) >= fraccion_horizontal))

    for s in sacadas:
        if racha:
            p = racha[-1]
            cos = (p.dx * s.dx + p.dy * s.dy) / max(p.amplitud * s.amplitud, 1e-12)
            if s.t_inicio - p.t_fin <= intervalo_max_s and cos <= coseno_max:
                racha.append(s)
                continue
            cerrar()
        racha = [s]
    cerrar()
    return out


def fases_rapidas_nistagmo(
    sacadas: list[Sacada],
    t_s: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    fs: float,
    ventana_lenta_s: float = 0.5,
    vel_lenta_min: float = 1.5,
    coseno_max: float = -0.5,
) -> list[bool]:
    """Marca sacadas que se comportan como fase rápida de un nistagmo en resorte (EXPLORATORIO).

    Criterio propuesto: en los ``ventana_lenta_s`` previos (sin otras sacadas) hay una
    deriva lenta, estimada como pendiente de una recta por mínimos cuadrados, de al menos
    ``vel_lenta_min`` unidades/s y en sentido opuesto a la sacada (coseno ≤
    ``coseno_max``). La pendiente es mucho menos sensible al ruido que la diferencia de
    extremos: con ruido de 0.3 ° a 60 cuadros/s y 0.5 s, su desviación es ≈ 0.4 °/s, así
    que 1.5 °/s queda a más de 3 desviaciones. Usar solo en bloques de fijación: en
    persecución la deriva es el seguimiento mismo.
    """
    sac = np.zeros(len(x), dtype=bool)
    for s in sacadas:
        sac[s.inicio : s.fin + 1] = True
    n_lenta = max(int(round(ventana_lenta_s * fs)), 3)
    out = []
    for s in sacadas:
        a = s.inicio - 1  # última muestra antes de la sacada (excluida del ajuste)
        b = a - n_lenta
        if b < 0 or sac[b:a].any():
            out.append(False)
            continue
        tt, xx, yy = t_s[b:a], x[b:a], y[b:a]
        ok = np.isfinite(xx) & np.isfinite(yy)
        if ok.sum() < 3:
            out.append(False)
            continue
        vxl = float(np.polyfit(tt[ok], xx[ok], 1)[0])
        vyl = float(np.polyfit(tt[ok], yy[ok], 1)[0])
        vel = float(np.hypot(vxl, vyl))
        if vel < vel_lenta_min:
            out.append(False)
            continue
        cos = (vxl * s.dx + vyl * s.dy) / max(vel * s.amplitud, 1e-12)
        out.append(bool(cos <= coseno_max))
    return out
