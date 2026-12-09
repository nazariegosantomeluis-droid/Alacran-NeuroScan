# backend

**Responsable (propuesta):** Back end y datos

Herramientas fuera del teléfono para manejar los datos del estudio. No hay servidor en producción: la app es offline.

## Qué va aquí

- `esquemas/`: JSON Schema del resultado (`resultado_v1.json`, generado desde `cv/src/neuroscan_cv/schema.py`) y del catálogo de capturas.
- `scripts/`: anonimizar exportaciones, armar `catalogo.csv` para `cv/` (`neuroscan_cv.data.catalog`), verificar hashes.
- `README` de flujo de datos: teléfono → exportación → disco cifrado del equipo. Los datos reales **nunca** van al repositorio.

> Estructura propuesta: ajústenla si el trabajo lo pide, avisando al equipo.
