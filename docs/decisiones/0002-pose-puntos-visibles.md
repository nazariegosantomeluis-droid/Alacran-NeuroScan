# 0002 Qué puntos de pose usa el índice de actividad (modo pasivo)

- Fecha: 2026-12-21
- Quién decide: Luis (líder de IA), con Front end y Hardware por el encuadre
- Estado: propuesta

## Contexto

La guía técnica define el índice de actividad como la mediana de la velocidad de muñecas,
codos, rodillas, tobillos y nariz, dividida entre el ancho de hombros. El soporte fija el
teléfono a 30-50 cm del rostro, así que probablemente solo se ven cara, hombros y, a veces,
brazos: rodillas y tobillos casi seguro quedan fuera del cuadro.

MediaPipe Pose devuelve siempre los 33 puntos. Los que no se ven se estiman igual, con
baja `visibility`, y saltan de un cuadro a otro. Sin filtrar, esos puntos inventados suman
velocidad falsa a la mediana (prueba `test_actividad_ignora_puntos_no_visibles`).

## Opciones consideradas

1. **Subconjunto visible (implementado).** Se usan los puntos con `visibilidad ≥ 0.5` en
   cada cuadro; el cuadro vale si hay al menos 3 con velocidad; si faltan los hombros o
   menos del 70 % de los cuadros valen, la captura de actividad es `pose_perdida`.
   Mantiene la definición de la guía y se adapta a lo que el encuadre deje ver.
2. **Conjunto fijo de torso superior** (nariz, codos, muñecas, hombros). El índice siempre
   mide lo mismo entre capturas del mismo paciente, que es lo que importa para comparar
   en el tiempo. Cambia la definición de la métrica.
3. **Cambiar el encuadre** del modo pasivo (teléfono más lejos) para ver el cuerpo entero.
   Choca con la distancia de captura del módulo ocular (iris con suficientes píxeles).

## Decisión

Pendiente. Mientras tanto queda la opción 1. Riesgo de la opción 1: si en una captura se
ven las piernas y en la siguiente no, el índice no es comparable entre ambas. Se propone
medir con videos reales del soporte cuántos puntos se ven en promedio (`n_puntos_medio` en
`ResultadoActividad`) y, si casi nunca hay piernas, pasar a la opción 2.

## Consecuencias

Con la opción 2, `algorithm_version` sube y hay que actualizar `PUNTOS_ACTIVIDAD`, esta
especificación y los golden de Kotlin. Las cifras de actividad con datos sintéticos no
son desempeño en personas.
