"""Evaluación reproducible: un comando escribe CSV por captura, resumen JSON y figuras.

    python -m neuroscan_cv.evaluate --dataset avatar-sintetico [--n 40] [--fps 60]
    python -m neuroscan_cv.evaluate --dataset calidad-sintetico
    python -m neuroscan_cv.evaluate --dataset motor-sintetico [--n 40] [--fps 60]
    python -m neuroscan_cv.evaluate --dataset avatar --catalogo data/catalogo.parquet

Los conjuntos "-sintetico" usan datos generados por el código (etiquetados como
SINTÉTICOS en cada archivo de salida). Los conjuntos reales (avatar, fantoma,
voluntarios, calidad) leen el catálogo; si todavía no existe, el comando lo dice y
termina sin inventar resultados.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from neuroscan_cv import __version__
from neuroscan_cv.data import sintetico, sintetico_capturas, sintetico_motor
from neuroscan_cv.motor import activity, tapping
from neuroscan_cv.ocular.metrics import dispersion_direccional
from neuroscan_cv.pipeline import Config, senal_ocular
from neuroscan_cv.quality.features import NOMBRES
from neuroscan_cv.quality.model import ModeloCalidad, auc_lightgbm_cv, entrenar
from neuroscan_cv.quality.rules import evaluar as evaluar_reglas

# src/neuroscan_cv/ -> cv/models
RUTA_MODELO_CALIDAD = Path(__file__).resolve().parents[2] / "models" / "calidad_SINTETICO.json"
AVISO_SINTETICO = "DATOS SINTÉTICOS: estas cifras prueban el código, no el desempeño real."


def _commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "sin-git"


def emparejar_eventos(det: list, ver: list, tolerancia_s: float = 0.1) -> tuple[int, int, int]:
    """(VP, FP, FN) por intervalos.

    Un evento verdadero cuenta como detectado si alguna detección empieza dentro de
    [t_inicio - tol, t_fin + tol]; una detección es verdadero positivo si cae dentro
    de algún evento verdadero (así una ráfaga partida en varias detecciones no se
    castiga dos veces).
    """
    t_det = np.array([d.t_inicio for d in det])
    vp = sum(
        1
        for e in ver
        if t_det.size
        and np.any((t_det >= e.t_inicio - tolerancia_s) & (t_det <= e.t_fin + tolerancia_s))
    )
    fp = sum(
        1
        for t in t_det
        if not any(e.t_inicio - tolerancia_s <= t <= e.t_fin + tolerancia_s for e in ver)
    )
    return int(vp), int(fp), int(len(ver) - vp)


def verdad_resoluble(eventos, fps: float) -> list:
    """Funde intrusiones verdaderas que empiezan a menos de 2 cuadros del fin de la anterior.

    Una cámara a ``fps`` no puede separar sacadas espalda con espalda; esta versión de la
    verdad cuenta lo que el muestreo sí permite ver.
    """
    out: list = []
    for e in sorted(eventos, key=lambda e: e.t_inicio):
        if out and e.t_inicio - out[-1].t_fin < 2.0 / fps:
            u = out[-1]
            out[-1] = sintetico.EventoVerdad(u.t_inicio, e.t_fin, u.dx + e.dx, u.dy + e.dy, True)
        else:
            out.append(e)
    return out


def evaluar_avatar_sintetico(
    n: int, fps: float, semilla: int, ruido: float
) -> tuple[pd.DataFrame, dict]:
    patrones = ["fijacion", "swj", "opsoclono", "nistagmo"]
    filas = []
    errores_amp = []
    rng = np.random.default_rng(semilla)
    for i in range(n):
        patron = patrones[i % len(patrones)]
        amp = float(rng.uniform(3, 8))
        clip, est = sintetico.protocolo_guiado(
            patron,
            semilla=semilla + i,
            fps=fps,
            ruido_deg=ruido,
            amplitud_deg=amp,
            mov_cabeza_deg=float(rng.uniform(0, 5)),
        )
        s = senal_ocular(sintetico.a_tabla_cara(clip), est, Config())
        det = [sc for sc, k in zip(s.sacadas, s.intrusion, strict=True) if k]
        t_det = np.array([sc.t_inicio for sc in det])
        ver = clip.intrusiones
        vp, fp, fn = emparejar_eventos(det, ver)
        ver_r = verdad_resoluble(ver, fps)
        vp_r, fp_r, fn_r = emparejar_eventos(det, ver_r)
        # error de amplitud en eventos emparejados
        for e in ver:
            if t_det.size:
                j = int(np.argmin(np.abs(t_det - e.t_inicio)))
                if abs(t_det[j] - e.t_inicio) <= 0.1:
                    errores_amp.append(abs(det[j].amplitud - e.amplitud))
        filas.append(
            {
                "clip": i,
                "patron": patron,
                "amplitud_deg": amp,
                "vp": vp,
                "fp": fp,
                "fn": fn,
                "vp_resoluble": vp_r,
                "fp_resoluble": fp_r,
                "fn_resoluble": fn_r,
                "dispersion_axial": dispersion_direccional(
                    np.array([d.direccion for d in det]), axial=True
                ),
                "rmse_calibracion": s.calibracion.rmse_deg if s.calibracion else np.nan,
                "sintetico": True,
            }
        )
    df = pd.DataFrame(filas)
    VP, FP, FN = df.vp.sum(), df.fp.sum(), df.fn.sum()

    def sens_prec(d: pd.DataFrame, suf: str = "") -> dict:
        vp_, fp_, fn_ = d[f"vp{suf}"].sum(), d[f"fp{suf}"].sum(), d[f"fn{suf}"].sum()
        return {
            "sensibilidad": float(vp_ / (vp_ + fn_)) if vp_ + fn_ else None,
            "precision": float(vp_ / (vp_ + fp_)) if vp_ + fp_ else None,
            "falsos_positivos": int(fp_),
        }

    por_patron = {
        pt: {"verdad_completa": sens_prec(g), "verdad_resoluble": sens_prec(g, "_resoluble")}
        for pt, g in df.groupby("patron")
    }
    disp = df.groupby("patron")["dispersion_axial"].median().to_dict()
    from sklearn.metrics import roc_auc_score

    sub = df[df.patron.isin(["opsoclono", "nistagmo"])].dropna(subset=["dispersion_axial"])
    auc = (
        float(roc_auc_score(sub.patron == "opsoclono", sub.dispersion_axial))
        if sub.patron.nunique() == 2
        else float("nan")
    )
    resumen = {
        "aviso": AVISO_SINTETICO,
        "n_clips": n,
        "fps": fps,
        "ruido_deg": ruido,
        "sensibilidad_intrusiones": float(VP / (VP + FN)) if VP + FN else float("nan"),
        "precision_intrusiones": float(VP / (VP + FP)) if VP + FP else float("nan"),
        "global_verdad_resoluble": sens_prec(df, "_resoluble"),
        "por_patron": por_patron,
        "error_amplitud_mediano_deg": float(np.median(errores_amp))
        if errores_amp
        else float("nan"),
        "dispersion_mediana_por_patron": {k: float(v) for k, v in disp.items()},
        "auc_opsoclono_vs_nistagmo": auc,
        "metas_propuestas": {
            "error_amplitud_mediano_deg": "< 1",
            "sensibilidad_y_precision": ">= 0.85",
        },
        "nota": (
            "Los opsoclonos sintéticos tienen sacadas espalda con espalda separadas 5 ms; a "
            f"{fps:g} cuadros/s se funden en una sola, por eso la sensibilidad cuenta eventos "
            "que la cámara no puede separar. Es un límite físico del muestreo, no del código."
        ),
    }
    return df, resumen


# Nitidez de la foto pública de prueba a 164 px entre ojos: más que cualquier captura simulada.
NITIDEZ_FOTO = 1232.0
DEFECTOS_DE_IMAGEN = ("oscuro", "contraluz", "desenfoque", "movimiento")


def entrenar_calidad_sintetico(
    semilla: int, n_personas: int = 40
) -> tuple[pd.DataFrame, ModeloCalidad]:
    """Entrena con capturas simuladas cuyas características mide el código de la app."""
    df = sintetico_capturas.generar(n_personas=n_personas, semilla=semilla)
    modelo = entrenar(
        df[list(NOMBRES)].to_numpy(float),
        df.valida.to_numpy(int),
        df.persona.to_numpy(),
        list(NOMBRES),
        semilla=semilla,
        datos="sintetico",
    )
    return df, modelo


def _tasas(acepta: np.ndarray, valida: np.ndarray) -> dict[str, float | None]:
    return {
        "rechaza_malas": float((~acepta[~valida]).mean()) if (~valida).any() else None,
        "rechaza_buenas": float((~acepta[valida]).mean()) if valida.any() else None,
    }


def _diferencia_con_incluido(p: np.ndarray, X: np.ndarray) -> float | None:
    """Mayor diferencia de probabilidad entre el modelo recién entrenado y el de ``models/``.

    Con la semilla y el tamaño por defecto debe ser casi 0. Si no, alguien cambió las
    características o el entrenamiento y no volvió a exportar el modelo.
    """
    if not RUTA_MODELO_CALIDAD.exists():
        return None
    return float(
        np.max(np.abs(ModeloCalidad.cargar(RUTA_MODELO_CALIDAD).probabilidad_valida(X) - p))
    )


def evaluar_calidad_sintetico(
    semilla: int, n_personas: int = 40
) -> tuple[pd.DataFrame, dict, ModeloCalidad]:
    """Entrena y prueba con personas simuladas que no participaron en el entrenamiento."""
    ent, modelo = entrenar_calidad_sintetico(semilla, n_personas)
    X = ent[list(NOMBRES)].to_numpy(float)
    y = ent.valida.to_numpy(int)
    df = sintetico_capturas.generar(n_personas=max(n_personas * 3 // 4, 3), semilla=semilla + 1)
    Xp, valida = df[list(NOMBRES)].to_numpy(float), df.valida.to_numpy(bool)

    def acepta_modelo(A: np.ndarray) -> np.ndarray:
        return modelo.probabilidad_valida(A) >= modelo.umbral

    def acepta_reglas(d: pd.DataFrame) -> np.ndarray:
        return np.array([evaluar_reglas(f).valida for f in d[list(NOMBRES)].to_dict("records")])

    p = modelo.probabilidad_valida(Xp)
    decide = {"modelo": acepta_modelo(Xp), "reglas": acepta_reglas(df)}
    decide["modelo_y_reglas"] = decide["modelo"] & decide["reglas"]
    df = df.assign(p_valida=p, predicha_valida=decide["modelo"], reglas_valida=decide["reglas"])
    piel = np.digitize(df.piel_luma, np.quantile(df.piel_luma, [1 / 3, 2 / 3]))
    nitida = Xp.copy()
    nitida[:, NOMBRES.index("nitidez_ojos")] = NITIDEZ_FOTO
    por_defecto = {}
    for k in sintetico_capturas.DEGRADACIONES:
        solo = (df.motivo == k).to_numpy()
        if not solo.any():
            continue
        por_defecto[k] = {"n": int(solo.sum())} | {
            f"rechaza_{q}": float((~a[solo]).mean()) for q, a in decide.items()
        }
        if k not in DEFECTOS_DE_IMAGEN:
            por_defecto[k]["rechaza_modelo_con_imagen_muy_nitida"] = float(
                (~acepta_modelo(nitida[solo])).mean()
            )
    sin_entrenar = {}
    for k in sintetico_capturas.SIN_ENTRENAR:
        d = sintetico_capturas.generar(
            max(n_personas // 4, 2), 4, 1.0, semilla=semilla + 2, solo_defecto=k
        )
        sin_entrenar[k] = {
            "n": len(d),
            "rechaza_modelo": float((~acepta_modelo(d[list(NOMBRES)].to_numpy(float))).mean()),
            "rechaza_reglas": float((~acepta_reglas(d)).mean()),
        }
    resumen = {
        "aviso": AVISO_SINTETICO,
        "logistica": modelo.metricas_cv,
        "umbral": modelo.umbral,
        "prueba_personas_nuevas": {
            "n": len(df),
            "n_personas": int(df.persona.nunique()),
            "auc_roc": float(roc_auc_score(valida, p)),
            **{q: _tasas(a, valida) for q, a in decide.items()},
        },
        "por_defecto": por_defecto,
        "rechazo_de_buenas_por_tono_de_piel": {
            nombre: {
                q: _tasas(a[piel == i], valida[piel == i])["rechaza_buenas"]
                for q, a in decide.items()
            }
            for i, nombre in enumerate(("oscura", "media", "clara"))
        },
        "defectos_sin_entrenar": sin_entrenar,
        "diferencia_con_modelo_incluido": _diferencia_con_incluido(p, Xp),
    }
    try:
        auc_lgb = auc_lightgbm_cv(X, y, ent.persona.to_numpy(), semilla=semilla)
        resumen["lightgbm_auc_oof"] = auc_lgb
        resumen["eleccion"] = (
            "logistica" if modelo.metricas_cv["auc_roc_oof"] >= auc_lgb - 0.02 else "lightgbm"
        )
    except ImportError:
        resumen["lightgbm_auc_oof"] = None
        resumen["eleccion"] = "logistica"
    return df, resumen, modelo


# Escenarios de la evaluación motora: qué cambia respecto al caso base de cada generador.
ESCENARIOS_TOQUES: dict[str, dict] = {
    "base (3 toques/s)": {},
    "lento (1 toque/s)": {"frecuencia_hz": 1.0},
    "rápido (6 toques/s)": {"frecuencia_hz": 6.0},
    "ruido 3 px": {"ruido_px": 3.0},
    "10 % de cuadros perdidos": {"perdidos": 0.1},
    "30 % de cuadros perdidos": {"perdidos": 0.3},
    "amplitud cae 50 %": {"decremento": -0.5},
    "amplitud cae 80 %": {"decremento": -0.8},
    "mano fuera 10 %": {"fuera": 0.1},
    "mano fuera 25 %": {"fuera": 0.25},
    "mano fuera 50 %": {"fuera": 0.5},
    "mano quieta": {"quieta": True},
    "mano quieta, ruido 3 px": {"quieta": True, "ruido_px": 3.0},
}
ESCENARIOS_ACTIVIDAD: dict[str, dict] = {
    "quieto": {},
    "quieto, ruido 3 px": {"ruido_px": 3.0},
    "lento (0.3)": {"velocidad": 0.3},
    "moderado (1.0)": {"velocidad": 1.0},
    "rápido (2.0)": {"velocidad": 2.0},
    "activo 30 % del tiempo": {"velocidad": 1.0, "fraccion_activa": 0.3},
    "cuerpo completo": {"velocidad": 1.0, "piernas": True},
    "20 % de cuadros perdidos": {"velocidad": 1.0, "perdidos": 0.2},
    "sin hombros": {"velocidad": 1.0, "hombros_visibles": 0.0},
}
# Metas PROPUESTAS, fijadas antes de tener datos reales.
METAS_MOTOR = {
    "estado_correcto": 1.0,
    "capturas_con_error_de_1_toque_o_menos": 0.9,
    "error_decremento_mediano": 0.1,
    "error_indice_mediano": 0.15,
    "error_porcentaje_mediano": 10.0,
}


def emparejar_toques(
    det: np.ndarray, ver: np.ndarray, tolerancia_s: float = 0.1
) -> tuple[int, int, int]:
    """(VP, FP, FN) uno a uno y en orden: un toque verdadero acepta una sola detección."""
    i = j = vp = 0
    while i < len(det) and j < len(ver):
        if abs(det[i] - ver[j]) <= tolerancia_s:
            vp, i, j = vp + 1, i + 1, j + 1
        elif det[i] < ver[j]:
            i += 1
        else:
            j += 1
    return vp, len(det) - vp, len(ver) - vp


def _mediana(x: pd.Series) -> float | None:
    x = x.dropna()
    return float(x.median()) if len(x) else None


def evaluar_motor_sintetico(n: int, fps: float, semilla: int) -> tuple[pd.DataFrame, dict]:
    """Toques y actividad contra una verdad conocida; ``n`` capturas por escenario."""
    filas: list[dict] = []
    for nombre, kw in ESCENARIOS_TOQUES.items():
        for i in range(n):
            c = sintetico_motor.generar_toques(semilla + i, fps=fps, **kw)
            r = tapping.analizar(c.manos)
            perdida = r.estado == "mano_perdida"
            vp, fp, fn = emparejar_toques(r.t_toques, c.t_toques)
            hay = len(c.t_toques) > 1 and not perdida
            filas.append(
                {
                    "tarea": "toques",
                    "escenario": nombre,
                    "captura": i,
                    "estado_real": c.estado,
                    "estado": r.estado,
                    "toques_reales": len(c.t_toques),
                    "toques": np.nan if perdida else r.n_toques,
                    "error_toques": np.nan if perdida else r.n_toques - len(c.t_toques),
                    "vp": np.nan if perdida else vp,
                    "fp": np.nan if perdida else fp,
                    "fn": np.nan if perdida else fn,
                    "error_frecuencia_hz": r.frecuencia_hz - 1 / np.mean(np.diff(c.t_toques))
                    if hay
                    else np.nan,
                    "error_decremento": r.decremento_amplitud - c.decremento if hay else np.nan,
                    "sintetico": True,
                }
            )
    for nombre, kw in ESCENARIOS_ACTIVIDAD.items():
        for i in range(n):
            ca = sintetico_motor.generar_actividad(semilla + i, fps=fps, **kw)
            ra = activity.analizar(ca.cuerpo)
            filas.append(
                {
                    "tarea": "actividad",
                    "escenario": nombre,
                    "captura": i,
                    "estado_real": ca.estado,
                    "estado": ra.estado,
                    "error_indice": ra.indice_actividad - ca.indice,
                    "error_porcentaje": ra.porcentaje_en_movimiento - ca.porcentaje,
                    "sintetico": True,
                }
            )
    df = pd.DataFrame(filas)

    toques: dict[str, dict] = {}
    for nombre, g in df[df.tarea == "toques"].groupby("escenario", sort=False):
        con_valor = g.dropna(subset=["error_toques"])
        a_un_toque = con_valor.error_toques.abs() <= 1
        n_vp, n_fp, n_fn = (float(con_valor[c].sum()) for c in ("vp", "fp", "fn"))
        d: dict = {
            "estado_correcto": float((g.estado == g.estado_real).mean()),
            "error_toques_mediano": _mediana(g.error_toques),
            "capturas_con_error_de_1_toque_o_menos": float(a_un_toque.mean())
            if len(con_valor)
            else None,
            "sensibilidad": n_vp / (n_vp + n_fn) if n_vp + n_fn else None,
            "precision": n_vp / (n_vp + n_fp) if n_vp + n_fp else None,
            "error_frecuencia_hz_mediano": _mediana(g.error_frecuencia_hz),
            "error_decremento_mediano": _mediana(g.error_decremento),
        }
        exacto = d["capturas_con_error_de_1_toque_o_menos"]
        dec = d["error_decremento_mediano"]
        d["cumple_meta"] = bool(
            d["estado_correcto"] >= METAS_MOTOR["estado_correcto"]
            and (exacto is None or exacto >= METAS_MOTOR["capturas_con_error_de_1_toque_o_menos"])
            and (dec is None or abs(dec) <= METAS_MOTOR["error_decremento_mediano"])
        )
        toques[str(nombre)] = d
    actividad: dict[str, dict] = {}
    for nombre, g in df[df.tarea == "actividad"].groupby("escenario", sort=False):
        ei, ep = _mediana(g.error_indice), _mediana(g.error_porcentaje)
        estado_ok = float((g.estado == g.estado_real).mean())
        actividad[str(nombre)] = {
            "estado_correcto": estado_ok,
            "error_indice_mediano": ei,
            "error_porcentaje_mediano": ep,
            "cumple_meta": bool(
                estado_ok >= METAS_MOTOR["estado_correcto"]
                and (ei is None or abs(ei) <= METAS_MOTOR["error_indice_mediano"])
                and (ep is None or abs(ep) <= METAS_MOTOR["error_porcentaje_mediano"])
            ),
        }
    resumen = {
        "aviso": AVISO_SINTETICO,
        "capturas_por_escenario": n,
        "fps": fps,
        "metas_propuestas": METAS_MOTOR,
        "toques": toques,
        "actividad": actividad,
        "no_cumplen": [
            f"{tarea}: {k}"
            for tarea, dd in (("toques", toques), ("actividad", actividad))
            for k, v in dd.items()
            if not v["cumple_meta"]
        ],
    }
    return df, resumen


def _figura_motor(df: pd.DataFrame, carpeta: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    d = df[(df.tarea == "toques")].dropna(subset=["error_toques"])
    esc = list(d.escenario.unique())
    fig, ax = plt.subplots(figsize=(7, 4))
    for y, e in enumerate(esc):
        err = d[d.escenario == e].error_toques
        ax.plot(err, np.full(len(err), y), "o", ms=4, alpha=0.4, color="tab:blue")
    ax.set_yticks(range(len(esc)), esc)
    ax.axvline(0, lw=0.8, ls="--")
    ax.invert_yaxis()
    ax.set_xlabel("Toques contados - toques reales")
    ax.set_title("Error de conteo por escenario (SINTÉTICO)")
    fig.tight_layout()
    fig.savefig(carpeta / "error_toques.png", dpi=120)
    plt.close(fig)


def _figura_calidad(df: pd.DataFrame, carpeta: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import roc_curve
    except ImportError:
        return
    fpr, tpr, _ = roc_curve(~df.valida, 1 - df.p_valida)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot(fpr, tpr)
    ax.plot([0, 1], [0, 1], ls="--", lw=0.8)
    ax.set_xlabel("Buenas rechazadas")
    ax.set_ylabel("Malas rechazadas")
    ax.set_title("ROC calidad (SINTÉTICO)")
    fig.tight_layout()
    fig.savefig(carpeta / "roc_calidad.png", dpi=120)
    plt.close(fig)


def _figura_dispersion(df: pd.DataFrame, carpeta: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(5, 3.5))
    pats = list(df.patron.unique())
    ax.boxplot([df[df.patron == p].dispersion_axial.dropna() for p in pats], tick_labels=pats)
    ax.set_ylabel("Dispersión direccional (axial)")
    ax.set_title("Dispersión por patrón (SINTÉTICO)")
    fig.tight_layout()
    fig.savefig(carpeta / "dispersion_por_patron.png", dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m neuroscan_cv.evaluate")
    p.add_argument(
        "--dataset",
        required=True,
        choices=[
            "avatar-sintetico",
            "calidad-sintetico",
            "motor-sintetico",
            "avatar",
            "fantoma",
            "voluntarios",
            "calidad",
        ],
    )
    p.add_argument("--catalogo", default="data/catalogo.parquet")
    p.add_argument(
        "--n",
        type=int,
        default=40,
        help="Clips (avatar), capturas por escenario (motor) o personas (calidad)",
    )
    p.add_argument("--fps", type=float, default=60.0)
    p.add_argument("--ruido", type=float, default=0.3, help="Grados; solo avatar-sintetico")
    p.add_argument("--semilla", type=int, default=0)
    p.add_argument("--salida", default="runs")
    a = p.parse_args(argv)

    if a.dataset in ("avatar", "fantoma", "voluntarios", "calidad"):
        if not Path(a.catalogo).exists():
            print(
                f"Todavía no hay datos reales: falta {a.catalogo}. Para probar el código usa "
                "--dataset avatar-sintetico, calidad-sintetico o motor-sintetico.",
                file=sys.stderr,
            )
            return 3
        print(
            "El catálogo existe, pero la evaluación de datos reales se conecta cuando lleguen "
            "los primeros clips y su CSV de verdad (ver docs/evaluacion.md).",
            file=sys.stderr,
        )
        return 4

    carpeta = Path(a.salida) / f"{dt.datetime.now():%Y-%m-%d_%H%M%S}-{a.dataset}"
    carpeta.mkdir(parents=True, exist_ok=True)
    config = {"argumentos": vars(a), "commit": _commit(), "version": __version__}
    if a.dataset == "avatar-sintetico":
        df, resumen = evaluar_avatar_sintetico(a.n, a.fps, a.semilla, a.ruido)
        _figura_dispersion(df, carpeta)
    elif a.dataset == "motor-sintetico":
        df, resumen = evaluar_motor_sintetico(a.n, a.fps, a.semilla)
        _figura_motor(df, carpeta)
    else:
        df, resumen, modelo = evaluar_calidad_sintetico(a.semilla, a.n)
        modelo.guardar(carpeta / "modelo_calidad_SINTETICO.json")
        _figura_calidad(df, carpeta)
    df.to_csv(carpeta / "por_captura.csv", index=False)
    (carpeta / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    (carpeta / "resumen.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(resumen, indent=2, ensure_ascii=False))
    print(f"Resultados en {carpeta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
