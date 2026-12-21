"""Tabla de puntos por cuadro, común a cara, manos y cuerpo.

Las coordenadas se guardan YA EN PÍXELES: MediaPipe entrega x, y normalizadas de 0 a 1
(x por ancho, y por alto) y z en una escala parecida a x; multiplicar por el ancho y
alto reales evita que la relación de aspecto deforme distancias y ángulos.

Convención de lados: se usa la imagen tal como la entrega el sensor (sin espejo). El
"ojo derecho" es el ojo derecho DEL PACIENTE, que aparece a la izquierda de la imagen
cuando la cámara frontal no espeja. Ver ``docs/metricas.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class TablaPuntos:
    """Puntos de un modelo de MediaPipe a lo largo de un video.

    Atributos:
        modelo: "cara", "manos" o "cuerpo".
        t_s: (N,) tiempo real de cada cuadro en segundos.
        puntos: (N, S, K, 3) en píxeles; S = ranuras (1 cara, 2 manos, 1 cuerpo).
            NaN donde no hubo detección.
        presente: (N, S) bool.
        ancho, alto: tamaño del cuadro en píxeles.
        blendshapes: (N, 52) coeficientes de expresión (solo cara) o None.
        nombres_blendshapes: nombres en el orden de MediaPipe (``jawOpen``...).
        matriz: (N, 4, 4) matriz de transformación facial (solo cara) o None.
        version_modelo: hash o versión del archivo .task usado.
        visibilidad: (N, S, K) en [0, 1] o None. Solo el modelo de cuerpo la entrega: es la
            probabilidad de que el punto esté dentro del cuadro y no tapado. NaN donde no
            hubo detección. Las cachés anteriores a esta versión la traen en None.
    """

    modelo: str
    t_s: np.ndarray
    puntos: np.ndarray
    presente: np.ndarray
    ancho: int
    alto: int
    blendshapes: np.ndarray | None = None
    nombres_blendshapes: list[str] = field(default_factory=list)
    matriz: np.ndarray | None = None
    version_modelo: str = "desconocida"
    visibilidad: np.ndarray | None = None

    def __post_init__(self) -> None:
        n = self.t_s.shape[0]
        if self.puntos.ndim != 4 or self.puntos.shape[0] != n or self.puntos.shape[3] != 3:
            raise ValueError(f"puntos debe ser (N,S,K,3) con N={n}; llegó {self.puntos.shape}")
        if self.presente.shape != self.puntos.shape[:2]:
            raise ValueError("presente debe ser (N,S)")
        if self.blendshapes is not None and self.blendshapes.shape[0] != n:
            raise ValueError("blendshapes debe tener N filas")
        if self.matriz is not None and self.matriz.shape != (n, 4, 4):
            raise ValueError("matriz debe ser (N,4,4)")
        if self.visibilidad is not None and self.visibilidad.shape != self.puntos.shape[:3]:
            raise ValueError(
                f"visibilidad debe ser (N,S,K)={self.puntos.shape[:3]}; "
                f"llegó {self.visibilidad.shape}"
            )

    @property
    def n(self) -> int:
        return int(self.t_s.shape[0])

    def punto(self, k: int, ranura: int = 0) -> np.ndarray:
        """(N, 3) coordenadas del punto k en la ranura indicada."""
        return self.puntos[:, ranura, k, :]

    def puntos_visibles(self, umbral: float = 0.5) -> np.ndarray:
        """(N, S, K) bool: el punto se detectó, es finito y, si hay visibilidad, ≥ ``umbral``.

        Sin visibilidad (cara, manos, cachés viejas) solo cuenta que haya detección: el
        llamador decide si eso le alcanza.
        """
        ok = self.presente[:, :, None] & np.isfinite(self.puntos[..., :2]).all(axis=3)
        if self.visibilidad is not None:
            with np.errstate(invalid="ignore"):
                ok = ok & (self.visibilidad >= umbral)
        return ok

    def blend(self, nombre: str) -> np.ndarray:
        if self.blendshapes is None:
            raise ValueError("Esta tabla no tiene blendshapes.")
        try:
            j = self.nombres_blendshapes.index(nombre)
        except ValueError as e:
            raise KeyError(f"No existe el blendshape '{nombre}'") from e
        return self.blendshapes[:, j]

    # --- Parquet -------------------------------------------------------------
    def a_dataframe(self) -> pd.DataFrame:
        _, s, k, _ = self.puntos.shape
        cols: dict[str, np.ndarray] = {"t_s": self.t_s}
        for si in range(s):
            cols[f"presente_{si}"] = self.presente[:, si]
            for ki in range(k):
                for ci, eje in enumerate("xyz"):
                    cols[f"p{si}_{ki}_{eje}"] = self.puntos[:, si, ki, ci]
        if self.visibilidad is not None:
            for si in range(s):
                for ki in range(k):
                    cols[f"v{si}_{ki}"] = self.visibilidad[:, si, ki]
        if self.blendshapes is not None:
            for j, nombre in enumerate(self.nombres_blendshapes):
                cols[f"bs_{nombre}"] = self.blendshapes[:, j]
        if self.matriz is not None:
            for a in range(4):
                for b in range(4):
                    cols[f"m_{a}{b}"] = self.matriz[:, a, b]
        df = pd.DataFrame(cols)
        df.attrs.update(
            {
                "modelo": self.modelo,
                "ancho": str(self.ancho),
                "alto": str(self.alto),
                "ranuras": str(s),
                "puntos": str(k),
                "version_modelo": self.version_modelo,
                "visibilidad": "1" if self.visibilidad is not None else "0",
            }
        )
        return df

    @classmethod
    def desde_dataframe(cls, df: pd.DataFrame, meta: dict[str, str]) -> TablaPuntos:
        s, k = int(meta["ranuras"]), int(meta["puntos"])
        n = len(df)
        puntos = np.empty((n, s, k, 3))
        presente = np.empty((n, s), dtype=bool)
        for si in range(s):
            presente[:, si] = df[f"presente_{si}"].to_numpy(dtype=bool)
            for ki in range(k):
                for ci, eje in enumerate("xyz"):
                    puntos[:, si, ki, ci] = df[f"p{si}_{ki}_{eje}"].to_numpy(dtype=float)
        visibilidad = None
        if meta.get("visibilidad") == "1" and "v0_0" in df.columns:
            visibilidad = np.empty((n, s, k))
            for si in range(s):
                for ki in range(k):
                    visibilidad[:, si, ki] = df[f"v{si}_{ki}"].to_numpy(dtype=float)
        nombres = [c[3:] for c in df.columns if c.startswith("bs_")]
        blend = df[[f"bs_{x}" for x in nombres]].to_numpy(dtype=float) if nombres else None
        matriz = None
        if "m_00" in df.columns:
            matriz = np.stack(
                [[df[f"m_{a}{b}"].to_numpy(dtype=float) for b in range(4)] for a in range(4)]
            ).transpose(2, 0, 1)
        return cls(
            modelo=meta["modelo"],
            t_s=df["t_s"].to_numpy(dtype=float),
            puntos=puntos,
            presente=presente,
            ancho=int(meta["ancho"]),
            alto=int(meta["alto"]),
            blendshapes=blend,
            nombres_blendshapes=nombres,
            matriz=matriz,
            version_modelo=meta.get("version_modelo", "desconocida"),
            visibilidad=visibilidad,
        )
