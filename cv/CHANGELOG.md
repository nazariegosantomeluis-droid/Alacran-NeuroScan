# Cambios de `neuroscan_cv`

Las cifras de evaluación son de datos SINTÉTICOS. Ningún umbral está validado con personas.

## 0.3.0 (2026-12-27) — Fase 2, versión de referencia para Kotlin

**Cambian resultados**

- Actividad: `comparar()` responde "no comparable" si el encuadre cambió más de 1 punto o no se conoce
  (`Metrica.cobertura_puntos`, campo nuevo).
- Toques: la apertura debe ser de al menos 0.2 largos de palma. Una mano quieta ya no cuenta toques
  falsos; los toques reales menores de 0.2 tampoco se cuentan.
- Ojos: una apertura menor de 0.12 cuenta como cerrado, también si los ojos están cerrados toda la
  captura.
- Calidad: el mínimo de nitidez baja de 250 a 130.
- Calidad: con modelo, la captura debe pasar las reglas **y** el modelo
  (`calidad.metodo = "reglas_y_modelo"`). Antes decidía solo el modelo.
- Modelo de calidad 0.2.1: entrenado con rostros dibujados y medidos por el código de la app, con topes
  por variable.

**Nuevo**

- `evaluate --dataset motor-sintetico`: toques y actividad contra una verdad conocida.
- `minimos`: 34 límites que CI revisa en cada cambio.
- 10 casos completos y tabla de remuestreos para el puerto a Kotlin (`docs/android.md`).

`esquema_version` es 0.3.0.

## 0.2.0 (2026-12-23) — Fase 1

- Una captura no válida no produce métricas; `Calidad.codigos` y `Metrica.motivo_sin_valor`.
- Toques solo en el bloque `toques`; actividad solo con puntos visibles; nitidez a 64 px de ancho.
