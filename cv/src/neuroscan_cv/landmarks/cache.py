"""Caché en Parquet: un archivo por video y modelo, con el hash de ambos en el nombre.

MediaPipe corre una sola vez por video; métricas, ML y evaluación leen la caché.
"""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from neuroscan_cv.landmarks.tabla import TablaPuntos

_META_KEY = b"neuroscan_meta"


def ruta_cache(dir_cache: str | Path, hash_video: str, modelo: str, version_modelo: str) -> Path:
    return Path(dir_cache) / f"{hash_video[:16]}_{modelo}_{version_modelo[:12]}.parquet"


def guardar(tabla: TablaPuntos, ruta: str | Path) -> Path:
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    df = tabla.a_dataframe()
    meta = {k: str(v) for k, v in df.attrs.items()}
    df.attrs = {}
    t = pa.Table.from_pandas(df, preserve_index=False)
    t = t.replace_schema_metadata({**(t.schema.metadata or {}), _META_KEY: json.dumps(meta)})
    tmp = ruta.with_suffix(".tmp")
    pq.write_table(t, tmp, compression="zstd")
    tmp.replace(ruta)  # escritura atómica: nunca queda una caché a medias
    return ruta


def cargar(ruta: str | Path) -> TablaPuntos:
    t = pq.read_table(ruta)
    meta = json.loads((t.schema.metadata or {})[_META_KEY])
    return TablaPuntos.desde_dataframe(t.to_pandas(), meta)
