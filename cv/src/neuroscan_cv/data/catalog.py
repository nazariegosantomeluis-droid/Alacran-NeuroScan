"""Catálogo de capturas en Parquet: una fila por captura.

Columnas: id, fuente (avatar | fantoma | voluntarios | calidad | sintetico), grupo
(persona o trayectoria; se usa para particionar), telefono, luz, fecha, ruta_video,
ruta_verdad, etiqueta_valida, motivo, particion. Los videos de personas nunca entran a
Git: el catálogo guarda rutas a la carpeta de datos versionada con DVC.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict

Fuente = Literal["avatar", "fantoma", "voluntarios", "calidad", "sintetico"]
COLUMNAS = [
    "id",
    "fuente",
    "grupo",
    "telefono",
    "luz",
    "fecha",
    "ruta_video",
    "ruta_verdad",
    "etiqueta_valida",
    "motivo",
    "particion",
]


class FilaCatalogo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    fuente: Fuente
    grupo: str
    telefono: str | None = None
    luz: str | None = None
    fecha: str | None = None
    ruta_video: str | None = None
    ruta_verdad: str | None = None
    etiqueta_valida: bool | None = None
    motivo: str | None = None
    particion: int | None = None


def construir(filas: list[FilaCatalogo]) -> pd.DataFrame:
    df = pd.DataFrame([f.model_dump() for f in filas], columns=COLUMNAS)
    if df["id"].duplicated().any():
        dup = df.loc[df["id"].duplicated(), "id"].tolist()
        raise ValueError(f"IDs repetidos en el catálogo: {dup}")
    return df


def guardar(df: pd.DataFrame, ruta: str | Path) -> None:
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(ruta, index=False)


def cargar(ruta: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(ruta)
    faltan = [c for c in COLUMNAS if c not in df.columns]
    if faltan:
        raise ValueError(f"Al catálogo le faltan columnas: {faltan}")
    for _, fila in df.iterrows():  # valida tipos y valores de cada fila
        FilaCatalogo.model_validate({k: (None if pd.isna(v) else v) for k, v in fila.items()})
    return df
