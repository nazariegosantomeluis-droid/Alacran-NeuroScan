# estimulos

**Responsable (propuesta):** Líder/IA con Diseño UX/UI

Contrato compartido del examen de 90 s: qué se muestra en pantalla, cuándo y dónde. Lo leen la app (para dibujar) y `cv/` (para calcular errores contra el estímulo). Un solo archivo de verdad evita que app y análisis se desincronicen.

## Qué va aquí

- `protocolo_v1.json`: bloques del examen (fijación, seguimiento, sacadas guiadas, tapping), duración y posición del estímulo en grados.
- `esquema_protocolo.json`: JSON Schema que valida el archivo anterior.
- Cada cambio de protocolo es una versión nueva (`protocolo_v2.json`), nunca se edita una versión ya usada con personas.

> Estructura propuesta: ajústenla si el trabajo lo pide, avisando al equipo.
