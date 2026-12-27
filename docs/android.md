# Paso a Android

El motor de referencia está en Python (`cv/`). La app Android reimplementa en Kotlin solo
lo que corre en el teléfono después de MediaPipe, y una prueba de paridad obliga a que dé
los mismos números que Python.

## Qué hay hoy (`android/cv-core`)

Módulo Kotlin/JVM puro (sin dependencias de Android), para poder probarlo en cualquier PC:

| Archivo            | Equivale en Python                     |
|--------------------|----------------------------------------|
| `Numerico.kt`      | medianas, percentiles, utilidades      |
| `SavitzkyGolay.kt` | `ocular/filters.py` (modo `interp` por tramos válidos) |
| `Sacadas.kt`       | `ocular/saccades.py` (Engbert–Kliegl, intrusiones, SWJ) |
| `Metricas.kt`      | `ocular/metrics.py` (tasa, dispersión axial, BCEA) |
| `ModeloCalidad.kt` | `quality/model.py` (logística + Platt con topes por variable, lee el JSON exportado) |
| `Comparar.kt`      | `stats/compare.py` (cambio vs CMD95)   |

Pruebas: `BasicoTest` (casos a mano), `CasosTest` (ver abajo) y `ParidadTest` (5 clips de referencia exportados desde
Python en `src/test/resources/paridad/`). La paridad exige los mismos índices de sacadas y
métricas iguales con tolerancia relativa de 1e-7 o menor.

```bash
cd android
./gradlew test          # necesita JDK 21; Gradle 8.14.3 se descarga solo
```

Para regenerar los archivos de paridad después de cambiar Python:

```bash
cd cv
python scripts/exportar_paridad_kotlin.py
```

## Casos completos para la Fase 3

`src/test/resources/casos/` tiene 10 capturas SINTÉTICAS de principio a fin: lo que recibe
`pipeline.procesar` (`entrada`) y el `Resultado` que debe salir (`esperado`). Son el examen que Kotlin
debe pasar cuando se porte el motor. Hoy `CasosTest` solo las lee y comprueba el modelo de calidad.

| Caso | Qué prueba |
|------|------------|
| c01 | Todo junto a 60 c/s: estímulo, toques, cuerpo, boca, cabeza en movimiento y modelo de calidad |
| c02 | Opsoclono con parpadeos, un hueco corto (se interpola) y uno largo (no) |
| c03 | Sin estímulo: métricas en anchos de ojo |
| c04 | Imagen espejada, cuadros perdidos y tiempos irregulares |
| c05 | Mano perdida (`HAND_LOST`) y cuerpo completo |
| c06 | Mano quieta (0 toques) y hombros no visibles (`POSE_LOST`) |
| c07 | Oscura y borrosa: no válida, sin métricas |
| c08 | Pasa las reglas y solo la rechaza el modelo |
| c09 | Nunca hubo rostro |
| c10 | Ojos cerrados el 75 % del tiempo (`EYES_CLOSED`) |

- **Formato:** JSON en gzip. Las listas van por cuadro y `null` significa "sin dato". `presente`, `puntos` y
  `visibilidad` tienen una lista por ranura (mano o persona) y la clave es el índice del punto en MediaPipe.
  Solo vienen los puntos que el motor usa, en px. `rotacion` es la matriz 3x3 por filas. `config` trae los
  parámetros (200 remuestreos en vez de 1000).
- **Qué comparar:** textos, códigos, conteos y orden iguales; números con tolerancia relativa de 1e-6
  (absoluta 1e-9). `paquete_version` no se compara.
- **Intervalos de confianza:** dependen del generador aleatorio de NumPy. En vez de imitarlo, Kotlin toma las
  ventanas de `remuestreos.json`: para k ventanas, las primeras `n_bootstrap` filas de la clave `k`, con
  índices desde 0. Los percentiles se interpolan linealmente, como `np.quantile`.
- **`comparaciones.json`:** pares de casos con el veredicto de `comparar()`. Sus CMD son inventados.
- Para regenerarlos después de cambiar una definición: `python scripts/exportar_casos_kotlin.py` (desde `cv/`).

## Versión congelada

La Fase 3 porta **`neuroscan_cv` 0.3.0**. Desde aquí, Python solo cambia definiciones, umbrales o esquema si
hay un error, y el mismo cambio debe:

1. subir la versión en `cv/pyproject.toml` y `cv/src/neuroscan_cv/__init__.py`, y anotarlo en `cv/CHANGELOG.md`;
2. actualizar `docs/metricas.md`;
3. regenerar los golden, la paridad y los casos completos;
4. avisar a quien esté portando.

Si alguien cambia un número sin querer, fallan los golden, los casos completos o `minimos`.

## Qué falta (propuesta de orden)

0. **Portar a `cv-core` lo que falta del motor** (lista al final de este documento) hasta que los 10 casos
   completos den lo mismo que Python.
1. **App Android** (módulo `app`): CameraX a 60 cuadros/s cuando el equipo lo permita,
   MediaPipe Tasks para Android (`com.google.mediapipe:tasks-vision`) en modo VIDEO con los
   mismos `.task` y hashes de `cv/models/VERSIONS.md`.
2. Conectar `cv-core` a la salida de MediaPipe: mismos índices de puntos que
   `neuroscan_cv.landmarks`.
3. Prueba instrumentada: correr un video de referencia en el teléfono y comparar contra
   el resultado de Python del mismo video (tolerancia a definir, porque MediaPipe en GPU
   puede diferir un poco del de escritorio).
4. Medir tiempo y batería en 2–3 teléfonos de gama baja reales.
5. Todo offline: ningún permiso de red en el manifiesto.

## Reglas para no romper la paridad

- Cualquier cambio de umbral o fórmula se hace primero en Python, se vuelven a generar los
  golden y la paridad, y luego se copia a Kotlin.
- Los parámetros viven en JSON exportado (`savgol.json`, `calidad_SINTETICO.json`,
  `calidad_reglas.json`); el
  código Kotlin no debe tener números mágicos propios.
- El modelo de calidad incluido es **SINTÉTICO**: hay que reemplazarlo por uno entrenado con
  capturas reales antes de cualquier piloto.

## Cambios de las Fases 1 y 2 que hay que portar a Kotlin

Python es la referencia; estos cambios de comportamiento todavía **no** están en `cv-core`:

- `Calidad.codigos` (uno por motivo, mismo orden) y las reglas de `quality/rules.py` con su código.
  Las 11 reglas se leen de `cv/models/calidad_reglas.json` (`minimo`/`maximo` nulos = sin límite); la copia
  para pruebas está en `src/test/resources/paridad/` y la escribe `scripts/exportar_paridad_kotlin.py`.
  Kotlin debe evaluarlas en el orden del archivo, porque fija el orden de `motivos` y `codigos`.
- Con modelo, la captura es válida solo si pasa las reglas **y** el modelo; los motivos del modelo se usan solo
  si las reglas pasaron (`evaluar_calidad` en `pipeline.py`). `ModeloCalidad.esValida` por sí solo no alcanza.
- Ojo cerrado: apertura menor que 0.5 × la mediana **o** menor que 0.12 (`parpadeos` en `ocular/geometry.py`).
- Detector de picos propio (`motor/picos.py`): mismas reglas que `find_peaks` (meseta al punto medio,
  separación por altura, prominencia). Es lo que usa el conteo de toques.
- Actividad: puntos con visibilidad ≥ 0.5, suavizado Savitzky-Golay (ventana 0.2 s) y mínimo de 3 puntos.
- Toques: solo el bloque `toques` y estados `ok` / `sin_toques` / `mano_perdida`. La mano se elige entre
  las vistas en al menos 70 % de los cuadros. Prominencia mínima: la mayor entre 0.3 × rango 5-95 % y 0.2.
- `procesar()` no calcula métricas si la captura no es válida.
- `Metrica.cobertura_puntos` en las métricas de actividad, y `comparar()` con el encuadre: `Comparar.kt` hoy no
  recibe la cobertura ni las unidades, así que **no debe usarse para actividad** hasta portarlo.
- Brillo, contraste y nitidez de la zona de ojos (`quality/features.py`): luma BT.601 (en Android, el plano Y)
  y laplaciano de 4 vecinos con el píxel de la orilla repetido, sin SciPy. La nitidez se mide tras llevar
  el recorte a 64 px de ancho por promedio de área (`reducir_a_ancho`).
