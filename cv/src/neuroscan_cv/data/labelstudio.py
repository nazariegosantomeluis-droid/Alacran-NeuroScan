"""Importa etiquetas de Label Studio (exportación JSON) y mide la concordancia.

Se espera una tarea por captura con ``data.id`` (o ``data.captura_id``) y una
anotación por etiquetador con un control de opciones ("valida" / "no_valida").
Concordancia entre dos etiquetadores: kappa de Cohen (``sklearn.metrics.cohen_kappa_score``).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score


def leer(ruta: str | Path) -> pd.DataFrame:
    """Tabla larga: captura_id, etiquetador, etiqueta."""
    tareas = json.loads(Path(ruta).read_text(encoding="utf-8"))
    filas = []
    for tarea in tareas:
        datos = tarea.get("data", {})
        cid = datos.get("captura_id", datos.get("id", tarea.get("id")))
        for an in tarea.get("annotations", []):
            if an.get("was_cancelled"):
                continue
            quien = an.get("completed_by")
            if isinstance(quien, dict):
                quien = quien.get("email") or quien.get("id")
            etiqueta = None
            for r in an.get("result", []):
                opciones = r.get("value", {}).get("choices")
                if opciones:
                    etiqueta = opciones[0]
                    break
            if etiqueta is not None:
                filas.append(
                    {"captura_id": str(cid), "etiquetador": str(quien), "etiqueta": etiqueta}
                )
    return pd.DataFrame(filas, columns=["captura_id", "etiquetador", "etiqueta"])


def kappa(df: pd.DataFrame, etiquetador_a: str, etiquetador_b: str) -> tuple[float, int]:
    """(kappa de Cohen, número de capturas etiquetadas por ambos)."""
    a = df[df.etiquetador == etiquetador_a].set_index("captura_id")["etiqueta"]
    b = df[df.etiquetador == etiquetador_b].set_index("captura_id")["etiqueta"]
    comunes = a.index.intersection(b.index)
    if len(comunes) < 2:
        raise ValueError("Se necesitan al menos 2 capturas etiquetadas por ambos.")
    return float(cohen_kappa_score(a[comunes], b[comunes])), len(comunes)
