# 0002 Qué puntos de pose usa el índice de actividad (modo pasivo)

- Fecha: 2026-12-23 (propuesta el 2026-12-21)
- Quién decide: Luis (líder de IA)
- Estado: aceptada

## Contexto

La guía técnica define el índice de actividad como la mediana de la velocidad de muñecas,
codos, rodillas, tobillos y nariz, dividida entre el ancho de hombros. El soporte fija el
teléfono a 30-50 cm del rostro, así que probablemente solo se ven cara, hombros y, a veces,
brazos: rodillas y tobillos casi seguro quedan fuera del cuadro.

MediaPipe Pose devuelve siempre los 33 puntos. Los que no se ven se estiman igual, con
baja `visibility`, y saltan de un cuadro a otro. Sin filtrar, esos puntos inventados suman
velocidad falsa a la mediana (prueba `test_actividad_ignora_puntos_no_visibles`).

## Opciones consideradas

1. **Subconjunto visible (elegida).** Se usan los puntos con `visibilidad ≥ 0.5` en
   cada cuadro; el cuadro vale si hay al menos 3 con velocidad; si faltan los hombros o
   menos del 70 % de los cuadros valen, la captura de actividad es `pose_perdida`.
   Mantiene la definición de la guía y se adapta a lo que el encuadre deje ver.
2. **Conjunto fijo de torso superior** (nariz, codos, muñecas, hombros). El índice siempre
   mide lo mismo entre capturas del mismo paciente, que es lo que importa para comparar
   en el tiempo. Cambia la definición de la métrica.
3. **Cambiar el encuadre** del modo pasivo (teléfono más lejos) para ver el cuerpo entero.
   Choca con la distancia de captura del módulo ocular (iris con suficientes píxeles).

## Decisión

Se adopta la **opción 1**: el índice usa los puntos visibles de cada cuadro. Mantiene la
definición de la guía y no descarta capturas en las que falte algún punto. Todavía no hay
videos con el soporte real que justifiquen cambiar la definición de la métrica.

La opción 2 no se descarta. Se revisa esta decisión cuando haya videos reales con el soporte:
si el promedio de puntos visibles es de 5 o menos (nariz, codos y muñecas, es decir, casi
nunca hay piernas), se pasa a la opción 2. La opción 3 se descarta porque afecta la captura
ocular.

## Consecuencias

- **Riesgo aceptado:** si en una captura se ven las piernas y en la siguiente no, el índice no
  es comparable entre ambas. Por eso cada una de esas métricas lleva
  `cobertura_puntos` (fracción de cuadros en que se vio cada punto) y `comparar()` responde
  "no comparable" si el encuadre cambió más del equivalente a 1 punto, o si no se conoce
  (agregado el 2026-12-26; la tolerancia de 1 punto es una propuesta sin calibrar).
- Front end y Hardware deben mantener el mismo encuadre entre capturas de un paciente.
- Kotlin debe portar la opción 1 tal como está en `motor/activity.py`.
- Si se pasa a la opción 2, sube la versión del paquete (`paquete_version`) y hay que actualizar
  `PUNTOS_ACTIVIDAD`, `docs/metricas.md` y las pruebas. Los valores de antes y después no serían
  comparables.
- Los umbrales (0.5 de visibilidad, 3 puntos, 70 % de cuadros) son propuestas sin calibrar. Las
  cifras de actividad con datos sintéticos no son desempeño en personas.
