"""Modelo de calidad de captura: regresión logística calibrada (y LightGBM para comparar).

Diseño (plan técnico, paso 5A):
- Validación cruzada agrupada por persona (``GroupKFold``): ninguna persona aparece a
  la vez en entrenamiento y prueba.
- Calibración sigmoide de Platt sobre las predicciones fuera de pliegue (equivale a
  ``CalibratedClassifierCV(method="sigmoid", ensemble=False)``), hecha a mano para que
  el modelo final sea solo: media, escala, coeficientes, intercepto, A y B de Platt y
  umbral. Eso se exporta a JSON y se porta a Kotlin en minutos.
- Umbral: el menor que rechaza al menos 90 % de las capturas malas; se reporta qué
  fracción de buenas rechaza (meta: ≤ 10 %).
- Motivos: contribución de cada variable (coeficiente × valor estandarizado); las
  que más empujan hacia "no válida" se traducen a mensajes.

Platt JC. Probabilistic outputs for support vector machines... Advances in Large Margin
Classifiers, 1999.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

MENSAJES = {
    "brillo_ojos": "Poca luz o demasiada luz",
    "contraste_ojos": "Poco contraste en los ojos",
    "nitidez_ojos": "Imagen borrosa",
    "pct_rostro": "Rostro fuera de cuadro o no detectado",
    "distancia_ojos_px": "Rostro muy lejos de la cámara",
    "giro_cabeza_abs_deg": "Cabeza girada",
    "pct_ojos_abiertos": "Ojos cerrados demasiado tiempo",
    "razon_fps": "La cámara grabó menos cuadros de los esperados",
    "fraccion_perdidos": "Se perdieron cuadros",
    "temblor_camara": "La cámara se movió",
}


CODIGOS = {
    "brillo_ojos": "LOW_LIGHT",  # si el valor está sobre la media se informa HIGH_LIGHT
    "contraste_ojos": "LOW_CONTRAST",
    "nitidez_ojos": "BLUR",
    "pct_rostro": "FACE_LOST",
    "distancia_ojos_px": "FACE_FAR",
    "giro_cabeza_abs_deg": "HEAD_TURNED",
    "pct_ojos_abiertos": "EYES_CLOSED",
    "razon_fps": "LOW_FPS",
    "fraccion_perdidos": "DROPPED_FRAMES",
    "temblor_camara": "CAMERA_MOTION",
}


def _sigmoide(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def ajustar_platt(decision: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Ajusta p = sigmoide(A·d + B) por máxima verosimilitud (regresión logística 1D).

    Usa los objetivos suavizados de Platt (N+ + 1)/(N+ + 2) y 1/(N- + 2) para no
    sobreajustar.
    """
    y = np.asarray(y, dtype=int)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    t = np.where(y == 1, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))
    a, b = 1.0, 0.0
    for _ in range(100):  # Newton-Raphson
        p = _sigmoide(a * decision + b)
        g = np.array([np.sum((p - t) * decision), np.sum(p - t)])
        w = p * (1 - p) + 1e-12
        H = np.array(
            [[np.sum(w * decision**2), np.sum(w * decision)], [np.sum(w * decision), np.sum(w)]]
        )
        H += 1e-9 * np.eye(2)
        paso = np.linalg.solve(H, g)
        a, b = a - paso[0], b - paso[1]
        if np.max(np.abs(paso)) < 1e-10:
            break
    return float(a), float(b)


def elegir_umbral(p_valida: np.ndarray, y_valida: np.ndarray, rechazo_malas_min: float = 0.9):
    """Menor umbral t (se rechaza si p < t) que rechaza ≥ ``rechazo_malas_min`` de las malas."""
    p = np.asarray(p_valida, dtype=float)
    y = np.asarray(y_valida, dtype=int)
    malas, buenas = p[y == 0], p[y == 1]
    if malas.size == 0:
        raise ValueError("Se necesitan capturas malas para elegir el umbral.")
    candidatos = np.unique(np.concatenate([p, [1.0 + 1e-9]]))
    for t in candidatos:
        tasa_malas = float(np.mean(malas < t))
        if tasa_malas >= rechazo_malas_min:
            tasa_buenas = float(np.mean(buenas < t)) if buenas.size else 0.0
            return float(t), tasa_malas, tasa_buenas
    return float(candidatos[-1]), 1.0, float(np.mean(buenas < candidatos[-1]))


@dataclass
class ModeloCalidad:
    variables: list[str]
    media: np.ndarray
    escala: np.ndarray
    coef: np.ndarray
    intercepto: float
    platt_a: float
    platt_b: float
    umbral: float
    metricas_cv: dict = field(default_factory=dict)
    version: str = "0.1.0"
    datos: str = "desconocido"

    # --- inferencia ---------------------------------------------------------
    def _z(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        X = np.where(np.isfinite(X), X, self.media)  # faltante = valor medio (neutral)
        return (X - self.media) / self.escala

    def decision(self, X: np.ndarray) -> np.ndarray:
        return self._z(X) @ self.coef + self.intercepto

    def probabilidad_valida(self, X: np.ndarray) -> np.ndarray:
        return _sigmoide(self.platt_a * self.decision(X) + self.platt_b)

    def motivos_y_codigos(self, x: np.ndarray, max_motivos: int = 2) -> list[tuple[str, str]]:
        """Pares (mensaje, código) de las variables que más empujan hacia "no válida"."""
        x = np.asarray(x, dtype=float)
        contrib = self._z(np.atleast_2d(x))[0] * self.coef
        orden = np.argsort(contrib)
        out: list[tuple[str, str]] = []
        for i in orden[:max_motivos]:
            if contrib[i] < 0:
                var = self.variables[i]
                msg = MENSAJES.get(var, var)
                if any(m == msg for m, _ in out):
                    continue
                codigo = CODIGOS.get(var, var.upper())
                if var == "brillo_ojos" and np.isfinite(x[i]) and x[i] > self.media[i]:
                    codigo = "HIGH_LIGHT"
                out.append((msg, codigo))
        return out

    def motivos(self, x: np.ndarray, max_motivos: int = 2) -> list[str]:
        return [m for m, _ in self.motivos_y_codigos(x, max_motivos)]

    # --- persistencia -------------------------------------------------------
    def a_dict(self) -> dict:
        return {
            "tipo": "logistica_platt",
            "version": self.version,
            "datos": self.datos,
            "variables": self.variables,
            "media": self.media.tolist(),
            "escala": self.escala.tolist(),
            "coef": self.coef.tolist(),
            "intercepto": self.intercepto,
            "platt_a": self.platt_a,
            "platt_b": self.platt_b,
            "umbral": self.umbral,
            "metricas_cv": self.metricas_cv,
        }

    def guardar(self, ruta: str | Path) -> None:
        Path(ruta).write_text(
            json.dumps(self.a_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def cargar(cls, ruta: str | Path) -> ModeloCalidad:
        d = json.loads(Path(ruta).read_text(encoding="utf-8"))
        return cls(
            variables=d["variables"],
            media=np.array(d["media"]),
            escala=np.array(d["escala"]),
            coef=np.array(d["coef"]),
            intercepto=float(d["intercepto"]),
            platt_a=float(d["platt_a"]),
            platt_b=float(d["platt_b"]),
            umbral=float(d["umbral"]),
            metricas_cv=d.get("metricas_cv", {}),
            version=d.get("version", "0.1.0"),
            datos=d.get("datos", "desconocido"),
        )


def _logistica(C: float, semilla: int) -> LogisticRegression:
    """Regresión logística L2. scikit-learn 1.10 cambió ``C`` por ``alpha = 1/C``."""
    import inspect

    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return LogisticRegression(alpha=1.0 / C, max_iter=2000, random_state=semilla)
    return LogisticRegression(C=C, max_iter=2000, random_state=semilla)


def entrenar(
    X: np.ndarray,
    y_valida: np.ndarray,
    grupos: np.ndarray,
    variables: list[str],
    n_pliegues: int = 5,
    C: float = 1.0,
    semilla: int = 0,
    rechazo_malas_min: float = 0.9,
    datos: str = "desconocido",
) -> ModeloCalidad:
    """Entrena con validación cruzada por persona y devuelve el modelo final calibrado."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y_valida, dtype=int)
    grupos = np.asarray(grupos)
    media = np.nanmean(X, axis=0)
    X = np.where(np.isfinite(X), X, media)
    n_pl = min(n_pliegues, len(np.unique(grupos)))
    if n_pl < 2:
        raise ValueError("Se necesitan al menos 2 personas/grupos distintos.")
    oof = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=n_pl).split(X, y, grupos):
        mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        m = _logistica(C, semilla).fit((X[tr] - mu) / sd, y[tr])
        oof[te] = m.decision_function((X[te] - mu) / sd)
    a, b = ajustar_platt(oof, y)
    p_oof = _sigmoide(a * oof + b)
    umbral, rech_malas, rech_buenas = elegir_umbral(p_oof, y, rechazo_malas_min)
    escala = X.std(axis=0)
    escala = np.where(escala > 0, escala, 1.0)
    media_f = X.mean(axis=0)
    final = _logistica(C, semilla).fit((X - media_f) / escala, y)
    metricas = {
        "auc_roc_oof": float(roc_auc_score(y, p_oof)) if len(np.unique(y)) == 2 else float("nan"),
        "sensibilidad_malas": rech_malas,
        "rechazo_buenas": rech_buenas,
        "cumple_meta": bool(rech_malas >= rechazo_malas_min and rech_buenas <= 0.10),
        "n": len(y),
        "n_grupos": len(np.unique(grupos)),
        "pliegues": n_pl,
    }
    return ModeloCalidad(
        variables=list(variables),
        media=media_f,
        escala=escala,
        coef=final.coef_[0].copy(),
        intercepto=float(final.intercept_[0]),
        platt_a=a,
        platt_b=b,
        umbral=umbral,
        metricas_cv=metricas,
        datos=datos,
    )


def auc_lightgbm_cv(
    X: np.ndarray, y_valida: np.ndarray, grupos: np.ndarray, n_pliegues: int = 5, semilla: int = 0
) -> float:
    """AUC fuera de pliegue de LightGBM poco profundo (3 niveles, 100 árboles) para comparar.

    Regla del plan: si la logística queda a menos de 2 puntos de AUC, se usa la logística.
    """
    try:
        import lightgbm as lgb
    except ImportError as e:  # pragma: no cover
        raise ImportError("Instala el extra ml: pip install -e '.[ml]'") from e
    X = np.asarray(X, dtype=float)
    y = np.asarray(y_valida, dtype=int)
    oof = np.full(len(y), np.nan)
    n_pl = min(n_pliegues, len(np.unique(grupos)))
    for tr, te in GroupKFold(n_splits=n_pl).split(X, y, grupos):
        m = lgb.LGBMClassifier(
            n_estimators=100,
            max_depth=3,
            num_leaves=7,
            learning_rate=0.1,
            random_state=semilla,
            verbose=-1,
        )
        m.fit(X[tr], y[tr])
        oof[te] = np.asarray(m.predict_proba(X[te]))[:, 1]
    return float(roc_auc_score(y, oof))
