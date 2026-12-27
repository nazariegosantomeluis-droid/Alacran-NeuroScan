# Estructura del repositorio (propuesta)

Esta es una **propuesta** de organización para que cada rol trabaje en su carpeta sin pisar
el trabajo de los demás. Ajústenla si el trabajo lo pide, registrando el cambio en
`docs/decisiones/`. Las carpetas vacías llevan un `.gitkeep` porque Git no guarda carpetas vacías.

```
alacran-neuroscan/
├── .github/
│   ├── ISSUE_TEMPLATE/
│   │   ├── error.md
│   │   └── tarea.md
│   ├── workflows/
│   │   └── ci.yml
│   ├── CODEOWNERS
│   └── pull_request_template.md
├── android/
│   ├── almacenamiento/
│   │   └── README.md
│   ├── app/
│   │   └── README.md
│   ├── cv-core/
│   │   ├── src/
│   │   │   └── … (código Kotlin y pruebas de paridad)
│   │   └── build.gradle.kts
│   ├── gradle/
│   │   └── wrapper/
│   │       ├── gradle-wrapper.jar
│   │       └── gradle-wrapper.properties
│   ├── .gitignore
│   ├── gradlew
│   ├── gradlew.bat
│   └── settings.gradle.kts
├── backend/
│   ├── esquemas/
│   ├── scripts/
│   └── README.md
├── cv/
│   ├── models/
│   │   └── … (modelos MediaPipe y parámetros exportados)
│   ├── notebooks/
│   │   └── README.md
│   ├── scripts/
│   │   ├── descargar_modelos.py
│   │   ├── exportar_casos_kotlin.py
│   │   ├── exportar_paridad_kotlin.py
│   │   └── generar_golden.py
│   ├── src/
│   │   └── neuroscan_cv/
│   │       └── … (código del motor)
│   ├── tests/
│   │   ├── golden/
│   │   │   └── … (pruebas de referencia)
│   │   ├── integration/
│   │   │   └── test_mediapipe_cli.py
│   │   ├── unit/
│   │   │   └── … (pruebas unitarias)
│   │   └── conftest.py
│   ├── CHANGELOG.md
│   ├── README.md
│   ├── evaluacion_minimos.json
│   └── pyproject.toml
├── docs/
│   ├── clinico/
│   │   ├── comite_etica/
│   │   ├── consentimiento/
│   │   └── README.md
│   ├── competencia/
│   │   ├── brief/
│   │   ├── figuras/
│   │   ├── pitch/
│   │   └── README.md
│   ├── decisiones/
│   │   ├── 0001-plantilla.md
│   │   ├── 0002-pose-puntos-visibles.md
│   │   └── README.md
│   ├── diseno/
│   │   ├── usabilidad/
│   │   └── README.md
│   ├── README.md
│   ├── android.md
│   ├── arquitectura.md
│   ├── estructura.md
│   ├── evaluacion.md
│   ├── metricas.md
│   └── referencias.md
├── estadistica/
│   ├── analisis/
│   ├── reportes/
│   ├── tamano_muestra/
│   └── README.md
├── estimulos/
│   └── README.md
├── fantoma/
│   ├── cad/
│   ├── firmware/
│   ├── trayectorias/
│   └── README.md
├── hardware/
│   ├── iluminacion/
│   ├── pruebas/
│   ├── soporte/
│   └── README.md
├── .gitignore
├── .pre-commit-config.yaml
├── CONTRIBUTING.md
└── README.md
```

## Qué es cada carpeta y quién la usa

| Carpeta | Responsable (propuesta) | Qué va dentro | Estado hoy |
|---|---|---|---|
| `cv/` | Líder/IA | Motor de referencia en Python: lee el video, corre MediaPipe y calcula métricas oculares, motoras, orofaciales y de calidad (las oculares, con intervalo de confianza). | Código (0.3.0) y 267 pruebas |
| `android/cv-core/` | Líder/IA | La parte ya portada a Kotlin para el teléfono; una prueba de paridad obliga a que dé lo mismo que Python. | Código y 13 pruebas |
| `android/app/` | Front end | La app: pantallas, cámara, reproducción del examen. | Vacía, con README |
| `android/almacenamiento/` | Back end y datos | Guardado local cifrado en el teléfono y exportación anónima. | Vacía, con README |
| `estimulos/` | Líder/IA con Diseño UX/UI | Protocolo del examen de 90 s en JSON: lo dibuja la app y lo usa `cv/` para medir errores. Es el contrato entre los dos. | Vacía, con README |
| `backend/` | Back end y datos | Esquemas JSON del resultado y del catálogo de capturas; scripts de anonimización y catálogo. No hay servidor: la app es offline. | Vacía, con README |
| `hardware/` | Hardware | Soporte del teléfono (CAD y STL), iluminación, lista de materiales y pruebas. | Vacía, con README |
| `fantoma/` | Fantoma ocular | Piezas, firmware y trayectorias programadas del ojo artificial, que son la verdad para validar `cv/`. | Vacía, con README |
| `estadistica/` | Bioestadística | Plan de análisis, tamaño de muestra, scripts de análisis y reportes. Reutiliza `cv/.../stats/` (ICC, SEM, CMD95). | Vacía, con README |
| `docs/clinico/` | Investigación clínica | Protocolo del estudio, consentimientos, comité de ética, signos neurológicos. | Vacía, con README |
| `docs/diseno/` | Diseño UX/UI | Flujos de pantallas, guía visual, enlaces a prototipos, usabilidad. | Vacía, con README |
| `docs/competencia/` | Pitch e impacto | Brief, pitch, impacto y figuras para Johns Hopkins. | Vacía, con README |
| `docs/decisiones/` | Todo el equipo | Una decisión por archivo, con plantilla. | Plantilla y 0002 (aceptada) |
| `docs/*.md` | Líder/IA y Back end | Métricas, evaluación, Android, referencias, arquitectura. | Escritos |
| `.github/` | Líder | CI (pruebas automáticas en cada PR), plantillas de PR e issues, `CODEOWNERS` (quién revisa cada carpeta). | Escrito |

## Cómo se conectan

Ver `docs/arquitectura.md`. En corto: la app muestra `estimulos/`, graba, MediaPipe saca
puntos de la cara y manos, `cv-core` calcula las métricas, `almacenamiento` guarda y exporta,
y `estadistica` analiza las exportaciones. `fantoma` y `hardware` dan las condiciones y la
verdad de referencia para validar.

## Al crear el repositorio en GitHub

1. Suban el contenido del .zip tal cual (incluye `.github/` y `.gitignore`, que son archivos ocultos).
2. En `.github/CODEOWNERS` cambien cada rol (`@front-end`, etc.) por el usuario de GitHub de la persona.
3. En Settings → Branches, protejan `main`: exigir pull request y que pase CI.
4. Datos de personas y videos nunca van al repositorio.
