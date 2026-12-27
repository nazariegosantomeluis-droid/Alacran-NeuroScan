"""Tabla SINTÉTICA de características de calidad para pruebas rápidas del código.

Ya NO entrena el modelo incluido: desde diciembre de 2026 ese modelo usa las capturas
simuladas de ``sintetico_capturas``, cuyas características mide el código de la app.

NO son datos reales: las distribuciones son supuestas (capturas buenas alrededor de
valores típicos; cada captura mala degrada 1 o 2 características). Sirven para probar
que el código de entrenamiento, calibración, umbral y exportación funciona de punta a
punta. Las cifras que salgan de aquí no son desempeño del modelo.

La nitidez supuesta sigue la escala medida al simular ojos y una foto pública con la
definición a 64 px de ancho: nítidas ~660-3300, borrosas (sigma ≥ 2 % de la distancia
entre ojos) ~35-225.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from neuroscan_cv.quality.features import NOMBRES

BUENA: dict[str, tuple[float, float]] = {
    "brillo_ojos": (120, 25),
    "contraste_ojos": (35, 8),
    "nitidez_ojos": (1500, 400),
    "pct_rostro": (98.5, 1.0),
    "distancia_ojos_px": (160, 30),
    "giro_cabeza_abs_deg": (5, 3),
    "pct_ojos_abiertos": (95, 3),
    "razon_fps": (0.99, 0.01),
    "fraccion_perdidos": (0.005, 0.004),
    "temblor_camara": (0.004, 0.002),
}
DEGRADACIONES: dict[str, dict[str, tuple[float, float]]] = {
    "oscuro": {"brillo_ojos": (25, 8), "contraste_ojos": (8, 3), "nitidez_ojos": (80, 30)},
    "contraluz": {"brillo_ojos": (35, 10), "contraste_ojos": (10, 4)},
    "borroso": {"nitidez_ojos": (130, 50)},
    "fuera_de_cuadro": {"pct_rostro": (60, 15)},
    "lejos": {"distancia_ojos_px": (45, 8)},
    "cabeza_girada": {"giro_cabeza_abs_deg": (30, 6)},
    "ojos_cerrados": {"pct_ojos_abiertos": (55, 12)},
    "fps_bajo": {"razon_fps": (0.6, 0.08), "fraccion_perdidos": (0.12, 0.04)},
    "temblor": {"temblor_camara": (0.04, 0.01)},
}
LIMITES: dict[str, tuple[float, float]] = {
    "pct_rostro": (0, 100),
    "pct_ojos_abiertos": (0, 100),
    "razon_fps": (0, 1.05),
    "fraccion_perdidos": (0, 1),
    "brillo_ojos": (0, 255),
}


def generar(
    n_personas: int = 30,
    capturas_por_persona: int = 6,
    fraccion_malas: float = 0.4,
    semilla: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    filas = []
    tipos = list(DEGRADACIONES)
    for p in range(n_personas):
        # cada persona tiene su propio nivel de base (efecto de grupo)
        sesgo = {k: rng.normal(0, s * 0.3) for k, (_, s) in BUENA.items()}
        for c in range(capturas_por_persona):
            fila: dict[str, Any] = {k: rng.normal(m, s) + sesgo[k] for k, (m, s) in BUENA.items()}
            mala = rng.random() < fraccion_malas
            motivo = ""
            if mala:
                for tipo in rng.choice(tipos, size=int(rng.integers(1, 3)), replace=False):
                    for k, (m, s) in DEGRADACIONES[tipo].items():
                        fila[k] = rng.normal(m, s)
                    motivo = tipo if not motivo else f"{motivo}+{tipo}"
            for k, (lo, hi) in LIMITES.items():
                fila[k] = float(np.clip(fila[k], lo, hi))
            for k in (
                "nitidez_ojos",
                "distancia_ojos_px",
                "giro_cabeza_abs_deg",
                "temblor_camara",
                "contraste_ojos",
            ):
                fila[k] = abs(fila[k])
            fila.update(
                persona=f"S{p:03d}",
                captura=f"S{p:03d}_C{c}",
                valida=not mala,
                motivo=motivo,
                sintetico=True,
            )
            filas.append(fila)
    df = pd.DataFrame(filas)
    return df[["persona", "captura", *NOMBRES, "valida", "motivo", "sintetico"]]
