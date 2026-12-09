# neuroscan_cv

Referencia en Python del módulo de visión computacional de **Alacrán NeuroScan**: recibe un
video de 90 s del teléfono y devuelve un JSON con métricas oculares, motoras, orofaciales y
de calidad, cada una con su intervalo de confianza. Sirve para **seguimiento longitudinal
dentro del mismo paciente**. No diagnostica ni clasifica la gravedad.

> Estado: código completo y probado con **datos sintéticos**. Todavía no hay clips del
> avatar, del fantoma ni de voluntarios; ninguna cifra de este repositorio es desempeño real.

## Instalación (Python 3.11 o más nuevo)

```bash
cd cv
uv venv -p 3.11 && source .venv/bin/activate     # o: python -m venv .venv
uv pip install -e ".[video,ml,dev,plots]"         # o: pip install -e ".[video,ml,dev,plots]"
python scripts/descargar_modelos.py               # verifica los .task de MediaPipe (SHA-256)
```

En Linux sin escritorio, MediaPipe necesita `libegl1` y `libgles2` (`apt install libegl1 libgles2`).

## Uso

```bash
# Video -> JSON (modo guiado: con CSV de tiempos y de estímulo)
python -m neuroscan_cv.run captura.mp4 --tiempos tiempos.csv --estimulo estimulo.csv \
    --fps-esperado 30 --manos --salida resultado.json

# Modo pasivo (sin estímulo): métricas en fracciones del ancho del ojo
python -m neuroscan_cv.run captura.mp4 --cuerpo

# Evaluación reproducible (escribe runs/<fecha>-<dataset>/)
python -m neuroscan_cv.evaluate --dataset avatar-sintetico
python -m neuroscan_cv.evaluate --dataset calidad-sintetico

# Artefactos para Android
python -m neuroscan_cv.export savgol --fs 30 60
python -m neuroscan_cv.export calidad-sintetico
```

## Pruebas

```bash
pytest            # unitarias, de referencia (golden) y de integración con MediaPipe real
ruff check src tests scripts && ruff format --check src tests scripts
mypy
```

## Estructura

```
src/neuroscan_cv/
  io/          video.py (OpenCV, tiempo real por cuadro), timestamps.py (cuadros perdidos)
  landmarks/   mediapipe_runner.py (cara 478 / manos 21 / cuerpo 33), tabla.py, cache.py (Parquet)
  ocular/      geometry.py, filters.py, calibration.py, saccades.py, metrics.py
  motor/       tapping.py, activity.py
  orofacial/   blendshapes.py (exploratorio)
  quality/     features.py, rules.py, model.py, augment.py
  stats/       bootstrap.py, mdc.py, compare.py
  data/        catalog.py, splits.py, avatar.py, labelstudio.py, sintetico.py, sintetico_calidad.py
  pipeline.py  tablas de puntos -> Resultado (lo que se porta a Kotlin)
  schema.py    contrato de salida (Pydantic)
  run.py · evaluate.py · export.py · golden.py
tests/unit · tests/golden · tests/integration
models/        .task de MediaPipe con hash, savgol.json, calidad_SINTETICO.json
scripts/       descargar_modelos.py, generar_golden.py
```

Especificación de cada métrica, umbrales y fuentes: [`../docs/metricas.md`](../docs/metricas.md).
