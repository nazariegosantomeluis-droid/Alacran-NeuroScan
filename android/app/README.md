# android/app

**Responsable (propuesta):** Front end

La aplicación Android (Kotlin, Jetpack Compose). Se agrega a `android/settings.gradle.kts` con `include(":app")` cuando tenga su `build.gradle.kts`.

## Qué va aquí

- `src/main/kotlin/org/alacran/neuroscan/ui/`: pantallas (inicio, paciente, examen, resultado, historial).
- `src/main/kotlin/org/alacran/neuroscan/camara/`: CameraX, 60 cuadros/s si el equipo lo permite.
- `src/main/kotlin/org/alacran/neuroscan/examen/`: reproduce `estimulos/protocolo_v1.json` y graba tiempos.
- `src/main/res/`: textos en español, iconos, colores (de Diseño UX/UI).
- Mensajes de la app: el motor entrega códigos estables (`calidad.codigos`, por ejemplo `LOW_LIGHT`; y
  `motivo_sin_valor`: `HAND_LOST`, `POSE_LOST`) que la app traduce a texto. La lista está en `docs/metricas.md`, sección 8.
- Una captura no válida no trae métricas: se pide repetirla. Una métrica sin valor no se muestra como 0.
- El encuadre debe ser el mismo entre capturas de un paciente; si cambia, la actividad sale "no comparable".
- Sin permiso de internet en el manifiesto: la app es offline.

> Estructura propuesta: ajústenla si el trabajo lo pide, avisando al equipo.
