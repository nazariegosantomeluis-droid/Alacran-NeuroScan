"""Exporta casos completos (tablas -> Resultado) para probar el puerto a Kotlin.

    python scripts/exportar_casos_kotlin.py

Escribe en android/cv-core/src/test/resources/casos/. Todo es SINTÉTICO. Se corre solo cuando
cambia una definición a propósito; ``tests/golden/test_casos.py`` avisa si hace falta.
"""

from __future__ import annotations

import json
from pathlib import Path

from neuroscan_cv import casos
from neuroscan_cv.quality.model import ModeloCalidad
from neuroscan_cv.schema import Resultado

RAIZ = Path(__file__).resolve().parents[2]
DESTINO = RAIZ / "android" / "cv-core" / "src" / "test" / "resources" / "casos"
MODELO = RAIZ / "cv" / "models" / "calidad_SINTETICO.json"


def main() -> None:
    DESTINO.mkdir(parents=True, exist_ok=True)
    modelo = ModeloCalidad.cargar(MODELO)
    resultados = {}
    for construir in casos.CASOS:
        d = casos.caso_a_dict(construir(), modelo)
        ruta = DESTINO / f"{d['nombre']}.json.gz"
        casos.guardar_gz(ruta, d)
        resultados[d["nombre"]] = Resultado.model_validate(d["esperado"])
        print("escrito", ruta.name, ruta.stat().st_size // 1024, "kB")
    for nombre, contenido in (
        ("comparaciones.json", casos.comparaciones(resultados)),
        ("remuestreos.json", casos.remuestreos()),
        ("indice.json", list(resultados)),
    ):
        texto = json.dumps(contenido, ensure_ascii=False, separators=(",", ":"))
        (DESTINO / nombre).write_text(texto + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
