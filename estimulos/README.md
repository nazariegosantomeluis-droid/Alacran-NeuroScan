# estimulos

**Responsable (propuesta):** Líder/IA con Diseño UX/UI

Contrato compartido del examen de 90 s: qué se muestra en pantalla, cuándo y dónde. Lo leen la app (para dibujar) y `cv/` (para calcular errores contra el estímulo). Un solo archivo de verdad evita que app y análisis se desincronicen.

## Qué va aquí

- `protocolo_v1.json`: bloques del examen (fijación, seguimiento, sacadas guiadas, toques), duración y posición del estímulo en grados.
- Nombres de bloque que `cv/` reconoce hoy: `fijacion`, `persecucion_h`, `persecucion_v` y `toques`. Deben escribirse
  igual: con otro nombre, ese tramo no entra en las métricas de fijación o seguimiento, y sin `toques` los
  toques se buscan en toda la captura. Las sacadas guiadas todavía no tienen un bloque propio en `cv/`.
- Mientras no exista el JSON, `cv/` lee el estímulo de un CSV con columnas `t_ms, x_deg, y_deg, bloque`.
- `esquema_protocolo.json`: JSON Schema que valida el archivo anterior.
- Cada cambio de protocolo es una versión nueva (`protocolo_v2.json`), nunca se edita una versión ya usada con personas.

> Estructura propuesta: ajústenla si el trabajo lo pide, avisando al equipo.
