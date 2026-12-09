"""Particiones por persona o trayectoria (nunca por video), fijas con semilla."""

from __future__ import annotations

import numpy as np
import pandas as pd


def asignar_pliegues(
    grupos: pd.Series | np.ndarray, n_pliegues: int = 5, semilla: int = 0
) -> np.ndarray:
    """Pliegue (0..n-1) de cada fila; todas las filas de un mismo grupo caen juntas.

    Los grupos se barajan con la semilla y se reparten de forma balanceada por número
    de filas (el grupo más grande va al pliegue con menos filas).
    """
    g = pd.Series(np.asarray(grupos)).astype(str)
    unicos = g.unique()
    if len(unicos) < n_pliegues:
        raise ValueError(f"Hay {len(unicos)} grupos; se necesitan al menos {n_pliegues}.")
    rng = np.random.default_rng(semilla)
    unicos = unicos[rng.permutation(len(unicos))]
    tam = g.value_counts()
    orden = sorted(unicos, key=lambda u: -tam[u])  # estable: empata con el orden barajado
    carga = np.zeros(n_pliegues)
    pliegue_de: dict[str, int] = {}
    for u in orden:
        p = int(np.argmin(carga))
        pliegue_de[u] = p
        carga[p] += tam[u]
    return g.map(pliegue_de).to_numpy(dtype=int)


def verificar_sin_fugas(grupos: np.ndarray, pliegues: np.ndarray) -> None:
    """Falla si algún grupo aparece en más de un pliegue."""
    df = pd.DataFrame({"g": np.asarray(grupos).astype(str), "p": pliegues})
    n = df.groupby("g")["p"].nunique()
    malos = n[n > 1].index.tolist()
    if malos:
        raise AssertionError(f"Grupos repartidos en varios pliegues: {malos}")
