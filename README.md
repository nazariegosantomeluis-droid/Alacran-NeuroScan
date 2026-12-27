# Alacran-NeuroScan

Alacrán NeuroScan es un examen neurodigital offline de 90 segundos, hecho con un teléfono o tableta, que convierte los signos neurotóxicos visibles de la picadura de alacrán Centruroides en una tendencia objetiva dentro del mismo paciente. **No diagnostica ni clasifica la gravedad**: compara al paciente consigo mismo a lo largo del tiempo.

> Estado (2026-12-27): **Fase 2 completa** (motor de referencia en Python, versión 0.3.0), probada con **datos sintéticos**. Ninguna cifra de este repositorio es desempeño en personas y los umbrales son propuestas sin calibrar. Sigue la Fase 3: portar a Kotlin lo que falta del motor ([`docs/android.md`](docs/android.md)) y la app todavía no existe. Cambios por versión: [`cv/CHANGELOG.md`](cv/CHANGELOG.md).

## Estructura (propuesta)

Cada rol trabaja en su carpeta; el detalle completo está en [`docs/estructura.md`](docs/estructura.md) y las reglas en [`CONTRIBUTING.md`](CONTRIBUTING.md).

| Carpeta | Responsable (propuesta) | Qué contiene |
|---|---|---|
| `cv/` | Líder/IA | Motor de referencia en Python: video → MediaPipe → control de calidad → métricas (las oculares, con intervalo de confianza) |
| `android/cv-core/` | Líder/IA | La parte ya portada a Kotlin (sacadas, métricas oculares, modelo de calidad), con prueba de paridad contra Python |
| `android/app/` | Front end | La aplicación Android |
| `android/almacenamiento/` | Back end y datos | Guardado local cifrado y exportación |
| `estimulos/` | Líder/IA con Diseño UX/UI | Protocolo del examen de 90 s compartido por app y análisis |
| `backend/` | Back end y datos | Esquemas de datos y scripts de anonimización y catálogo |
| `hardware/` | Hardware | Soporte del teléfono, iluminación, lista de materiales |
| `fantoma/` | Fantoma ocular | CAD, firmware y trayectorias de referencia del ojo artificial |
| `estadistica/` | Bioestadística | Plan de análisis, tamaño de muestra, análisis |
| `docs/` | Todos | Métricas, evaluación, arquitectura, clínico, diseño, competencia, decisiones |

## Inicio rápido

```bash
cd cv
uv venv -p 3.11 && source .venv/bin/activate
uv pip install -e ".[video,ml,dev,plots]"
python scripts/descargar_modelos.py
pytest

cd ../android
./gradlew test    # necesita JDK 21
```

En Windows (PowerShell):

```powershell
cd cv
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[video,ml,dev,plots]"
python scripts/descargar_modelos.py
pytest

cd ..\android
.\gradlew.bat test
```

En Linux sin escritorio, MediaPipe necesita además `libegl1` y `libgles2`. Los comandos de uso están en [`cv/README.md`](cv/README.md).

## Datos

Los videos y datos de participantes **nunca** se suben al repositorio (`data/` está en `.gitignore`).
