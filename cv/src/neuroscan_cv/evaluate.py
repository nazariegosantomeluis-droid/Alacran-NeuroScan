"""Evaluación reproducible: un comando escribe CSV por captura, resumen JSON y figuras.

    python -m neuroscan_cv.evaluate --dataset avatar-sintetico [--n 40] [--fps 60]
    python -m neuroscan_cv.evaluate --dataset calidad-sintetico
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

from neuroscan_cv import __version__
from neuroscan_cv.data import sintetico, sintetico_calidad
from neuroscan_cv.ocular.metrics import dispersion_direccional
from neuroscan_cv.pipeline import Config, senal_ocular
from neuroscan_cv.quality.features import NOMBRES
from neuroscan_cv.quality.model import ModeloCalidad, auc_lightgbm_cv, entrenar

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


def evaluar_calidad_sintetico(semilla: int) -> tuple[pd.DataFrame, dict, ModeloCalidad]:
    df = sintetico_calidad.generar(semilla=semilla)
    X = df[list(NOMBRES)].to_numpy(float)
    y = df.valida.to_numpy(int)
    modelo = entrenar(
        X, y, df.persona.to_numpy(), list(NOMBRES), semilla=semilla, datos="sintetico"
    )
    p = modelo.probabilidad_valida(X)
    df = df.assign(p_valida=p, predicha_valida=p >= modelo.umbral)
    resumen = {"aviso": AVISO_SINTETICO, "logistica": modelo.metricas_cv, "umbral": modelo.umbral}
    try:
        auc_lgb = auc_lightgbm_cv(X, y, df.persona.to_numpy(), semilla=semilla)
        resumen["lightgbm_auc_oof"] = auc_lgb
        resumen["eleccion"] = (
            "logistica" if modelo.metricas_cv["auc_roc_oof"] >= auc_lgb - 0.02 else "lightgbm"
        )
    except ImportError:
        resumen["lightgbm_auc_oof"] = None
        resumen["eleccion"] = "logistica"
    return df, resumen, modelo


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
            "avatar",
            "fantoma",
            "voluntarios",
            "calidad",
        ],
    )
    p.add_argument("--catalogo", default="data/catalogo.parquet")
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--fps", type=float, default=60.0)
    p.add_argument("--ruido", type=float, default=0.3)
    p.add_argument("--semilla", type=int, default=0)
    p.add_argument("--salida", default="runs")
    a = p.parse_args(argv)

    if a.dataset in ("avatar", "fantoma", "voluntarios", "calidad"):
        if not Path(a.catalogo).exists():
            print(
                f"Todavía no hay datos reales: falta {a.catalogo}. Para probar el código usa "
                "--dataset avatar-sintetico o calidad-sintetico.",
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
    else:
        df, resumen, modelo = evaluar_calidad_sintetico(a.semilla)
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
