# Especificación de métricas — Alacrán NeuroScan (propuesta v0.3.0)

Todo lo de este documento es una **propuesta**: cada umbral es un punto de partida que se
recalibra con el avatar, el fantoma y los voluntarios. Las métricas sirven para
**seguimiento longitudinal dentro del mismo paciente**; ninguna diagnostica ni clasifica
la gravedad. Las fuentes completas, con DOI, están en [`referencias.md`](referencias.md).

Cada métrica tiene: definición, fórmula, unidad, filtros, umbrales, fuente y la prueba
que la valida (en `cv/tests/`).

## 0. Convenciones

| Tema | Decisión | Dónde |
|---|---|---|
| Coordenadas | MediaPipe da x, y normalizadas (0-1). Se pasan a **píxeles** (x·ancho, y·alto, z·ancho) antes de medir. | `landmarks/tabla.py` |
| Espejo | Se trabaja sobre la imagen **sin espejo**. "Ojo derecho" = ojo derecho del paciente (a la izquierda de la imagen). Si la app guarda la imagen espejada se usa `--espejo`. | `ocular/geometry.py` |
| Signos | `h` > 0: iris hacia la derecha de la imagen. `v` > 0: iris hacia **arriba**. Dirección de una sacada: 0 = derecha de la imagen, π/2 = arriba. | `ocular/geometry.py` |
| Tiempo | Siempre la marca de tiempo real de cada cuadro (CSV de la app o `CAP_PROP_POS_MSEC`), nunca el número de cuadro. | `io/` |
| Unidades | Con calibración (modo guiado): grados aproximados (°). Sin calibración (modo pasivo): **fracciones del ancho del ojo**. Dos capturas con unidades distintas son "no comparables". | `pipeline.py`, `stats/compare.py` |
| Incertidumbre | IC 95 % por bootstrap de bloques de 10 s, 1 000 remuestreos, semilla 0. | `stats/bootstrap.py` |

## 1. Del video a la señal ocular

| Paso | Definición | Parámetros por defecto | Prueba |
|---|---|---|---|
| Puntos | Face Landmarker (478 puntos, 52 blendshapes, matriz 4×4) en modo VIDEO. | `face_landmarker.task` float16/1 | `tests/integration` |
| Índices | Iris 468 y 473 (centro); esquinas 33-133 y 362-263; párpados 159/145 y 386/374. **Verificado con el modelo real**: 468 queda entre 33 y 133. Igual, cada iris se asigna al ojo más cercano. | | `test_geometry.py::test_asignacion_de_iris_no_depende_del_indice` |
| Posición relativa | Proyección del centro del iris sobre el eje esquina-esquina, dividida entre el ancho del ojo. Promedio de ambos ojos. | | `test_geometry.py::test_horizontal_valor_exacto` |
| Parpadeo | Apertura (distancia entre párpados / ancho del ojo) < 0.5 × mediana de la captura **o** < 0.12 (mínimo absoluto, propuesto sin calibrar); se excluyen ±2 cuadros. | `fraccion=0.5`, `APERTURA_OJO_MIN=0.12`, `margen=2` | `test_parpadeos`, `test_ojos_cerrados_toda_la_captura_cuentan_como_cerrados` |
| Cabeza | Guiñada y cabeceo de la matriz (columnas normalizadas, Z-Y-X). Regresión `señal ~ a + b·guiñada + c·cabeceo` en los primeros 5 s de fijación; si la cabeza casi no se movió (DE < 0.5°), ese coeficiente es 0. | `compensacion_s=5` | `test_compensacion_quita_el_giro_de_cabeza` |
| Huecos | Interpolación lineal de huecos ≤ 100 ms; los más largos quedan como NaN. | `max_hueco_s=0.1` | `test_interpola_solo_huecos_cortos` |
| Remuestreo | Frecuencia fija = fps mediano redondeado; un hueco no se rellena. | | `test_remuestreo_lineal_exacto_y_nan` |
| Savitzky-Golay | Orden 2, ventana 50 ms para detectar sacadas (a 30 cuadros/s son 3 muestras: la derivada es la diferencia central) y 100 ms para la ganancia. | | `test_filters.py` |
| Calibración | Regresión afín 2D `[x°, y°] = A·[h, v, 1]` con las muestras de fijación y persecución. Precisión esperable con cámara + MediaPipe: ~1.1-1.3° (Chhimpa 2024). | ≥ 30 muestras | `test_calibration.py` |

## 2. Sacadas

**Definición.** Muestras cuya velocidad cae fuera de la elipse
`(vx/ηx)² + (vy/ηy)² > 1`, con `η = λ·σ` y `σ = sqrt(mediana(v²) − mediana(v)²)` por eje
(Engbert y Kliegl 2003). Se agrupan en corridas; se unen corridas separadas por menos de
12 ms si van en el mismo sentido; se descartan las de menos de 12 ms.

| Parámetro | Valor | Fuente |
|---|---|---|
| λ | 6 | Engbert y Kliegl 2003; valor por defecto de `saccadr` |
| Duración mínima / separación mínima | 12 ms / 12 ms | ídem |
| Piso de velocidad (solo con calibración) | 30 °/s | guía técnica del equipo (punto de partida) |
| Amplitud mínima | 1° (sin calibración: 0.4·sin 1° anchos de ojo) | coherente con la definición de SWJ de Nguyen 2026 |
| Amplitud | desplazamiento entre la muestra anterior al inicio y la posterior al fin (posición suavizada) | para no perder desplazamiento a 30 cuadros/s |

**Límite físico.** Una sacada de 20-60 ms ocupa 1-2 cuadros a 30 cuadros/s: la velocidad
pico y la duración quedan subestimadas y dos sacadas espalda con espalda se funden en una.
**Recomendación: grabar a 60 cuadros/s.** Ver `docs/evaluacion.md`.

Prueba: `test_saccades.py::test_detecta_un_paso_con_amplitud_y_direccion` (30, 60 y 120
cuadros/s; amplitud ±0.6°, dirección ±8°) y `test_ruido_puro_casi_sin_sacadas`.

## 3. Intrusiones sacádicas

**Definición operativa (plan: "toda sacada que el estímulo no pedía").**
- Estímulo quieto (fijación) o sin estímulo (modo pasivo): **toda** sacada es intrusión,
  incluidas las dos sacadas de un square-wave jerk y las fases rápidas de un nistagmo.
- Estímulo en movimiento o que salta: la sacada es pedida/correctiva si reduce el error
  respecto al estímulo en ≥ 0.5 × su amplitud (sacada al nuevo punto, sacada de alcance
  en persecución); si no, es intrusión.
- El estímulo está "quieto" si se mueve a < 0.5 °/s en la sacada y en los 0.5 s previos.

Prueba: `test_intrusiones_en_fijacion_y_persecucion`.

| Métrica | Fórmula | Unidad |
|---|---|---|
| `tasa_intrusiones` | intrusiones en bloques de fijación y persecución / tiempo válido de esos bloques | eventos/s |
| `amplitud_mediana_intrusiones` | mediana de amplitudes | ° o ancho de ojo |
| `tasa_square_wave_jerks` | pares que cumplen Nguyen et al. 2026: amplitud 1-8°, intervalo 20-600 ms, direcciones opuestas ±45°, similitud de amplitud ≤ 0.25 (solo con calibración) | eventos/min |

**Supuesto a confirmar:** el artículo de Nguyen 2026 no da en el texto principal la
fórmula de "similitud de amplitud" (está en su Tabla S2). Aquí se usa
`|A1 − A2| / max(A1, A2)`.

## 4. Dispersión direccional (métrica central)

**Definición.** `1 − R`, con `R` la longitud del vector medio de las direcciones de las
intrusiones (estadística circular, Berens 2009). Vale 0 si todas van en la misma
dirección y se acerca a 1 si van en todas direcciones. Con menos de 3 intrusiones: NaN.

**Cambio propuesto respecto a la guía: versión AXIAL** (ángulos duplicados antes de
promediar). Motivo: en la versión vectorial, una ida y vuelta en la misma línea (un
square-wave jerk horizontal o un flutter) se anula y da ~1, como si fuera un opsoclono.
En la axial da ~0 y solo los movimientos en varias direcciones la suben. Se reportan las
dos (`dispersion_direccional` axial y `dispersion_direccional_vectorial`, exploratoria);
**Luis decide cuál queda como principal.**

| Patrón sintético (60 cuadros/s) | Axial (mediana) |
|---|---|
| Nistagmo horizontal | 0.07 |
| Square-wave jerks horizontales | 0.12 |
| Opsoclono multidireccional | 0.85 |

Pruebas: `test_dispersion_ocho_direcciones_cerca_de_1`, `test_ida_y_vuelta_axial_vs_vectorial`,
`test_opsoclono_mas_disperso_que_nistagmo`.

## 5. Otras métricas oculares

| Métrica | Fórmula | Unidad | Prueba |
|---|---|---|---|
| `bcea_68` | `2·k·π·σx·σy·√(1−ρ²)`, `k = −ln(1−0.682) ≈ 1.146`, en fijación, sin sacadas ni parpadeos | °² | `test_bcea_analitico_y_cobertura` (68.2 % de los puntos dentro) |
| `error_seguimiento_rmse` | `√mean((x−xe)² + (y−ye)²)` en fijación y persecución | ° | `test_rmse_y_ganancia` |
| `ganancia_persecucion` | `Σ v_ojo·v_est / Σ |v_est|²` en persecución, sin sacadas (±1 cuadro), con `|v_est| ≥ 1 °/s` | adimensional | `test_rmse_y_ganancia` (ojo a 0.8× → 0.8) |
| `oscilaciones_sacadicas` (exploratoria) | rachas de ≥ 3 sacadas con intervalo ≤ 50 ms y cambio de sentido (coseno ≤ −0.3); "horizontal" si ≥ 80 % del desplazamiento es horizontal | eventos/min | `test_oscilaciones_alternantes` |
| `fases_rapidas_nistagmo` (exploratoria) | sacadas en fijación precedidas por 0.5 s de deriva lenta (pendiente por mínimos cuadrados ≥ 1.5 °/s) en sentido opuesto (coseno ≤ −0.5) | eventos/min | `test_fases_rapidas_de_nistagmo` |

## 6. Motor

Cambios desde la versión 0.2: visibilidad de puntos, suavizado antes
de derivar, bloque `toques` del estímulo y estados explícitos. Los valores de umbral son
**propuestas** a calibrar con voluntarios.

| Métrica | Definición | Prueba |
|---|---|---|
| `toques_numero`, `toques_frecuencia`, `toques_intervalo_medio`, `toques_cv_intervalo` | Señal = distancia pulgar (4)-índice (8) / muñeca (0)-base del medio (9). Toque = mínimo local (`motor/picos.py`, equivalente a `find_peaks`) con prominencia ≥ 0.3 × rango 5-95 % **y** ≥ 0.2 largos de palma (propuesta sin calibrar), y separación ≥ 1/8 s. Se usa la mano con más variación entre las vistas en ≥ 70 % de los cuadros. | `test_cuenta_toques_y_frecuencia`, `test_mano_quieta_con_temblor_no_cuenta_toques` |
| `toques_decremento_amplitud` | Recta por mínimos cuadrados de la amplitud de cada ciclo; cambio relativo del primer al último toque. | `test_decremento_de_amplitud` (−50 %) |
| `indice_actividad` | Mediana en el tiempo de la mediana, entre los puntos **visibles**, de la velocidad / ancho de hombros (11-12). Puntos: nariz, codos, muñecas, rodillas, tobillos. | `test_actividad_*` |
| `porcentaje_en_movimiento` | % de cuadros con velocidad > 0.5 anchos de hombro/s (umbral propuesto). | `test_actividad_*` |

**Toques: bloque y estados.** Si el estímulo trae un bloque `toques`, solo se analiza ese
bloque (el tramo contiguo más largo). Sin estímulo, o con estímulo sin ese bloque, se
analiza toda la captura y la nota de la métrica lo avisa. Estados:

| Estado | Significa | Valor de `toques_numero` |
|---|---|---|
| `ok` | Se detectaron toques | el conteo |
| `sin_toques` | La mano se vio bien y no hubo toques de al menos 0.2 largos de palma | `0` (resultado real) |
| `mano_perdida` | Mano detectada en < 70 % de los cuadros del bloque, o < 1 s útil | `null`, con `motivo_sin_valor = "HAND_LOST"` |

**Actividad: filtros.** (1) Solo cuentan los puntos con `visibilidad ≥ 0.5` (MediaPipe
devuelve siempre los 33 puntos, aunque no se vean). (2) Cada coordenada se suaviza con
Savitzky-Golay (orden 2, ventana 0.2 s) por tramos visibles antes de derivar. Medido con
datos SINTÉTICOS: una persona quieta con 1 px de temblor del detector daba 51 % "en
movimiento" sin suavizar y 0 % suavizada; el movimiento real se conserva. (3) Un cuadro
cuenta solo con al menos 3 puntos con velocidad; si faltan los hombros o menos del 70 %
de los cuadros son válidos, `estado = "pose_perdida"` y las dos métricas son `null` con
`motivo_sin_valor = "POSE_LOST"`. La nota de
ambas métricas dice cuántos puntos se vieron en promedio: dos capturas con encuadres distintos no
son comparables. Por qué se usan solo los visibles y cuándo se revisa:
[`decisiones/0002-pose-puntos-visibles.md`](decisiones/0002-pose-puntos-visibles.md).

## 7. Orofacial (exploratorio)

Con blendshapes de MediaPipe (`jawOpen`, `mouthClose`, `mouthPucker`, `mouthFunnel` y pares
izquierda/derecha; nombres verificados con el modelo real). `actividad_boca` = suma de
varianzas en ventanas de 10 s; `cierres_mandibula` = picos de `jawOpen` (prominencia 0.1)
por minuto; `asimetria_boca` = media de `|L−R|/(L+R)` cuando `L+R > 0.05`. Si su CCI en
voluntarios sale bajo, se reporta como límite y no entra al brief. El clasificador de
saliva visible queda solo documentado (necesita datos clínicos). Prueba: `test_orofacial.py`.

## 8. Calidad de captura

Características por captura: brillo, contraste y nitidez (varianza del laplaciano) en la
zona de los ojos; % de cuadros con rostro; distancia entre ojos (px); giro de cabeza; % de
ojos abiertos; fps real/esperado; fracción de cuadros perdidos; temblor de cámara
(movimiento de puntos rígidos / distancia entre ojos, por cuadro).

**Nitidez (cambio de definición, diciembre de 2026).** El recorte de los ojos se lleva a 64 px de
ancho por promedio de área, conservando la proporción, y sobre él se calcula la varianza del
laplaciano de 4 vecinos. Antes se usaba el recorte original, y la misma cara daba valores muy
distintos según su distancia a la cámara. Medido con 12 pares de ojos **SINTÉTICOS** y una foto
pública de ejemplo de MediaPipe (60-320 px entre ojos, tres niveles de ruido, luz normal):

| | Recorte original | A 64 px |
|---|---|---|
| Máximo/mínimo entre distancias, sintético / foto | 4.3 / 3.4 | 2.0 / 1.6 |
| Nitidez mínima de una imagen nítida | 245 | 657 |
| Nitidez máxima con desenfoque ≥ 2 % de la distancia entre ojos | 415 | 225 |

El umbral pasó de 15 a 250 y el 2026-12-27 a **130**, porque 250 rechazaba más de la mitad de las
capturas simuladas buenas de personas de piel oscura (`evaluacion.md`). **No está validado con
capturas reales.** Límites: la nitidez baja con poca luz (con la mitad de luz la foto llegó a 165) y
un desenfoque de 1 % o menos puede pasar, igual que uno mayor si hay mucho ruido de sensor (hasta 225
en la tabla). Los valores de nitidez anteriores
y nuevos no son comparables; la caché por cuadro usa otro nombre para no mezclarlos.

Reglas de línea base (propuestas; la de 90 % de rostro viene de la guía). Los valores viven en
`cv/models/calidad_reglas.json`, compartido por Python y Kotlin:

| Característica | Umbral | Mensaje | Código |
|---|---|---|---|
| % rostro | ≥ 90 | Rostro fuera de cuadro o no detectado | `FACE_LOST` |
| brillo ojos (0-255) | 40-235 | Poca luz / Demasiada luz o contraluz | `LOW_LIGHT` / `HIGH_LIGHT` |
| contraste ojos | ≥ 8 | Poco contraste en los ojos | `LOW_CONTRAST` |
| nitidez ojos (recorte a 64 px de ancho) | ≥ 130 (provisional) | Imagen borrosa | `BLUR` |
| distancia entre ojos | ≥ 60 px | Rostro muy lejos de la cámara | `FACE_FAR` |
| giro de cabeza | ≤ 20° | Cabeza girada | `HEAD_TURNED` |
| % ojos abiertos | ≥ 80 | Ojos cerrados demasiado tiempo | `EYES_CLOSED` |
| fps real/esperado | ≥ 0.8 | La cámara grabó menos cuadros de los esperados | `LOW_FPS` |
| cuadros perdidos | ≤ 5 % | Se perdieron cuadros | `DROPPED_FRAMES` |
| temblor de cámara | ≤ 0.02 | La cámara se movió | `CAMERA_MOTION` |

**Regla: capturas no válidas no producen métricas.** Si `calidad.valida` es falso, `procesar()` no calcula nada y `metricas` va vacío (ni oculares, ni orofaciales, ni motoras); el esquema `Resultado` rechaza una captura no válida que traiga métricas. Así la app nunca muestra un número calculado con una mala captura, y `comparar()` solo ve números de capturas buenas. Para explorar capturas malas en investigación se usan `senal_ocular()` y `evaluate.py`, que no pasan por este filtro.

`Calidad.codigos` lleva un código estable por motivo, en el mismo orden que `motivos`: la app traduce los códigos (por ejemplo al inglés) y `motivos` queda como texto de respaldo en español. Otros códigos: `FACE_NOT_EVALUATED` (no se pudo evaluar el rostro) y `LOW_QUALITY` (el modelo rechazó sin una causa dominante). Los códigos de métricas motoras sin valor (`HAND_LOST`, `POSE_LOST`) van en `Metrica.motivo_sin_valor`.

Modelo aprendido: regresión logística estandarizada, validación cruzada por persona
(`GroupKFold`), calibración de Platt sobre predicciones fuera de pliegue, umbral = el
menor que rechaza ≥ 90 % de las malas (meta: ≤ 10 % de buenas rechazadas). LightGBM
(3 niveles, 100 árboles) solo para comparar: si la logística queda a menos de 2 puntos de
AUC, se queda la logística porque se porta a Kotlin con un JSON. Antes de estandarizar, cada
variable se recorta (`limite_inf`, `limite_sup`) en el valor que supera el 75 % de las capturas
buenas: pasar de "suficiente" no compensa otro defecto. El brillo no lleva tope porque es malo por
poco y por mucho.

**Reglas y modelo.** Si se da un modelo, la captura es válida solo si pasa las reglas **y** el modelo
(`metodo = "reglas_y_modelo"`). Los motivos son los de las reglas; los del modelo se usan solo si las
reglas pasaron, sin culpar a la luz, que las reglas ya revisaron. Sin modelo deciden las reglas. Pruebas: `test_quality.py`; resultados y límites en `evaluacion.md`.

## 9. Incertidumbre y cambio en el tiempo

- IC 95 %: bootstrap de bloques no solapados de 10 s (la última ventana entra si cubre ≥ 5 s).
- CCI: (2,1) acuerdo absoluto por defecto (guía); (3,1) y (1,1) disponibles. Verificado
  con los datos de Shrout y Fleiss 1979: 0.17 / 0.29 / 0.71.
- `SEM = DE·√(1−CCI)`; `CMD95 = 1.96·√2·SEM` (Weir 2005). Se guardan en `models/cmd.json`.
- **Encuadre (solo actividad).** `Metrica.cobertura_puntos` guarda, por punto, la fracción de los
  cuadros usados en que se vio; la suma es el número medio de puntos. La diferencia entre dos
  capturas es `Σ |fracción_A − fracción_B|`. Si pasa de 1.0 (el equivalente a un punto, propuesta
  sin calibrar) el motivo es "encuadre distinto"; si alguna no trae el dato (esquema anterior a
  0.3.0), "encuadre desconocido". Se compara punto por punto porque ver brazos o ver piernas puede
  dar el mismo total. Pruebas: `test_actividad_no_se_compara_si_cambia_el_encuadre`,
  `test_mismo_movimiento_con_otro_encuadre_no_es_comparable`.
- `comparar(a, b, cmd)`: "no comparable" si alguna captura no es válida, falta el valor, cambia el encuadre o
  cambian las unidades; "sin cambio detectable" si `|b−a| < CMD`; si no, "aumentó" o
  "disminuyó" con la magnitud. Pruebas: `test_stats.py`, `test_dos_capturas_identicas_con_ruido_sin_cambio`.

## 10. Decisiones abiertas para Luis

1. Dispersión direccional principal: axial (propuesta) o vectorial (guía).
2. CCI para el CMD: (2,1) acuerdo absoluto (por defecto) o (3,1) (plan).
3. Grabar a 60 cuadros/s en vez de 30 (ver `evaluacion.md`).
4. Confirmar la fórmula de similitud de amplitud de los SWJ con la Tabla S2 de Nguyen 2026.
5. Formato de los CSV de estímulo (`t_ms, x_deg, y_deg, bloque`) y de verdad del avatar
   (`t_s, ojo_x_deg, ojo_y_deg, estimulo_x_deg, estimulo_y_deg, evento`).
6. El esquema de salida usa nombres en español (`Resultado`, `Metrica`, `Calidad`); el
   ejemplo de la guía usa claves en inglés. Fijar uno con Back end y datos.
