# Evaluación del módulo ocular, del motor y del control de calidad

> **DATOS SINTÉTICOS.** Todas las cifras de este documento salen de señales generadas por
> código (`neuroscan_cv.data.sintetico`, `sintetico_capturas`,
> `sintetico_motor`). Prueban que el código hace
> lo que la especificación dice; **no** son desempeño en personas, fantoma ni pacientes.
> No deben aparecer en la propuesta como resultados clínicos.

Fecha de corrida: 2026-12-09 (módulo ocular; repetida el 2026-12-27 con la versión 0.3.0 y las mismas cifras). Semilla 0, ruido de mirada 0.3°, 40 clips por corrida
(10 por patrón: fijación, nistagmo, opsoclono, SWJ).

## Cómo reproducir

```bash
cd cv
python -m neuroscan_cv.evaluate --dataset avatar-sintetico --n 40 --fps 60 --salida runs
python -m neuroscan_cv.evaluate --dataset avatar-sintetico --n 40 --fps 30 --salida runs
python -m neuroscan_cv.evaluate --dataset calidad-sintetico --salida runs
python -m neuroscan_cv.evaluate --dataset motor-sintetico --n 40 --fps 60 --salida runs
python -m neuroscan_cv.evaluate --dataset motor-sintetico --n 40 --fps 30 --salida runs
```

Cada corrida escribe `config.json`, `resumen.json`, `por_captura.csv` y una figura en
`runs/<fecha>-<dataset>/`. Los datasets reales (`avatar`, `fantoma`, `voluntarios`,
`calidad`) devuelven código 3 hasta que exista su catálogo en `data/`.

## Revisión automática en GitHub

En cada cambio, el trabajo `evaluacion` de CI corre `python -m neuroscan_cv.minimos`: las evaluaciones
de ojos y motor a 60 y 30 cuadros/s y la de calidad, con semilla 0. Si una cifra pasa su límite en
`cv/evaluacion_minimos.json`, el cambio sale en rojo y la tabla aparece en el resumen de la corrida.

- Los límites están un poco por debajo de lo que el motor logra hoy. **No son metas ni dicen nada
  sobre personas:** pasar solo significa "no empeoró". A 30 cuadros/s, por ejemplo, el límite de
  sensibilidad es 0.76 aunque la meta sea 0.85.
- Las 5 fallas conocidas del módulo motor están en una lista; una falla nueva se rechaza.
- También avisa si alguien cambia las características de calidad y no vuelve a exportar el modelo.
- Si un cambio mejora el motor, conviene subir el límite en el mismo cambio. Bajarlo es una decisión
  que se explica en el commit.

## Detección de intrusiones sacádicas

Emparejamiento por intervalos (una detección cuenta si se traslapa con un evento verdadero).
"Verdad resoluble" quita los eventos que la cámara no puede separar (sacadas espalda con
espalda a menos de un cuadro).

| Métrica (meta propuesta)            | 60 cuadros/s | 30 cuadros/s |
|-------------------------------------|-------------:|-------------:|
| Sensibilidad (≥ 0.85)               | 0.962        | 0.802        |
| Precisión (≥ 0.85)                  | 0.939        | 0.842        |
| Error mediano de amplitud (< 1°)    | 0.56°        | 0.65°        |
| AUC dispersión opsoclono vs nistagmo| 1.00         | 1.00         |

Por patrón (verdad completa, sensibilidad / precisión / falsos positivos):

| Patrón     | 60 cuadros/s          | 30 cuadros/s          |
|------------|-----------------------|-----------------------|
| Nistagmo   | 0.968 / 0.928 / 21    | 0.896 / 0.851 / 44    |
| Opsoclono  | 0.944 / 0.980 / 12    | 0.680 / 0.929 / 33    |
| SWJ        | 1.000 / 0.938 / 17    | 1.000 / 0.851 / 45    |
| Fijación   | — / — / 23 FP         | — / — / 55 FP         |

Dispersión direccional axial (mediana por patrón; 0 = una sola dirección, 1 = todas):

| Patrón    | 60 cuadros/s | 30 cuadros/s |
|-----------|-------------:|-------------:|
| Fijación  | 0.52         | 0.73         |
| Nistagmo  | 0.07         | 0.23         |
| Opsoclono | 0.85         | 0.73         |
| SWJ       | 0.12         | 0.25         |

### Lectura

- A 60 cuadros/s se cumplen las metas propuestas; a 30 cuadros/s no (sensibilidad del
  opsoclono 0.68). **Recomendación técnica: grabar a 60 cuadros/s** en los teléfonos que lo
  permitan y marcar las capturas a 30 como de menor resolución temporal.
- En fijación la dispersión es alta porque se calcula sobre pocos falsos positivos con
  direcciones al azar; la métrica solo debe leerse cuando hay un número mínimo de
  intrusiones (ver `docs/metricas.md`, sección de decisiones abiertas).
- AUC = 1.0 es esperable en datos sintéticos con patrones limpios; en datos reales será menor.

## Módulo motor: toques y actividad

Corrida del 2026-12-26, semilla 0, 40 capturas por escenario. La mano mide 100 px y el ancho de
hombros 120 px; el temblor del detector es de 1 px salvo que se diga otra cosa. Movimientos, ruido
y pérdidas son **supuestos**. Metas propuestas: estado correcto en todas las capturas; error de 1
toque o menos en ≥ 90 %; error mediano del decremento ≤ 0.10, del índice ≤ 0.15 anchos de hombro/s
y del porcentaje ≤ 10 puntos.

**Toques** (error mediano = contados − reales; entre 42 y 44 toques reales en el caso base)

| Escenario | Error 60 c/s | Error 30 c/s | Capturas con error ≤ 1 (60 / 30) | ¿Cumple? |
|---|---:|---:|---:|---|
| 3 toques/s, 1 toque/s, 6 toques/s | 0 | 0 | 100 % / 100 % | Sí |
| Ruido de 3 px | 0 | 0 | 100 % / 100 % | Sí |
| 10 % de cuadros perdidos | 0 | 0 | 100 % / 100 % | Sí |
| 30 % de cuadros perdidos | 0 | 0 | 100 % / 98 % | Sí |
| La amplitud cae 50 % | 0 | 0 | 100 % / 100 % | Sí |
| La amplitud cae 80 % | −3 | −4 | 0 % / 0 % | **No** |
| Mano fuera de cuadro 10 % | −3 | −3 | 0 % / 0 % | **No** |
| Mano fuera de cuadro 25 % | −8 | −9 | 0 % / 0 % | **No** |
| Mano fuera de cuadro 50 % | — | — | sin valor, `HAND_LOST` | Sí |
| Mano quieta (0 toques reales) | 0 | 0 | 100 % / 100 % | Sí |
| Mano quieta, ruido de 3 px | +14 | +6 | 0 % / 0 % | **No** |

**Actividad** (error mediano a 60 / 30 cuadros/s)

| Escenario | Índice | % en movimiento | ¿Cumple? |
|---|---:|---:|---|
| Quieto | +0.12 / +0.12 | 0 / 0 | Sí |
| Quieto, ruido de 3 px | +0.35 / +0.37 | +10 / +14 | **No** |
| Movimiento a 0.3, 1.0 y 2.0 anchos/s | ≤ 0.02 | entre −6 y 0 | Sí |
| Activo 30 % del tiempo | +0.14 / +0.15 | −1 / −2 | Sí |
| Cuerpo completo visible | 0.00 / 0.00 | −4 / −6 | Sí |
| 20 % de cuadros perdidos | +0.09 / +0.02 | −8 / −7 | Sí |
| Sin hombros | — | sin valor, `POSE_LOST` | Sí |

Lo que enseña:

- **Una mano quieta ya no produce toques falsos con ruido normal.** Antes la prominencia mínima era
  solo relativa a la propia señal y el temblor se contaba como toques (+86.5 y +69.5). Desde el
  2026-12-26 se exige también una apertura de 0.2 largos de palma, **propuesta sin calibrar**. Con
  2 px de ruido aún aparecen 1 o 2 toques falsos en algunas capturas, y con 3 px quedan de 4 a 19.
  A cambio, los toques reales de menos de 0.2 no se cuentan.
- **Un decremento muy fuerte se subestima.** Si la amplitud cae 80 %, los últimos toques quedan
  bajo el 30 % del rango y no se cuentan.
- **Los toques con la mano fuera de cuadro no se cuentan** y la frecuencia baja, porque la duración
  sí incluye el hueco. Con más de 30 % fuera ya no se da valor.
- **`toques_frecuencia` es toques / tiempo entre el primer y el último cuadro con mano**, no la inversa del intervalo medio:
  incluye las pausas del principio y del final (−0.16 Hz en el caso base de 3 toques/s).
- **El índice nunca llega a 0 con una persona quieta:** el temblor del detector deja un piso cercano
  a 0.12 con 1 px y 0.36 con 3 px.

## Control de calidad de la captura

Corrida del 2026-12-27. No hay videos, así que las capturas se **simulan**
(`data/sintetico_capturas.py`): se dibuja el rostro de cada "persona", se degrada la imagen y las
diez características **las mide el código de la app**. Antes se inventaba el valor de cada una. La
nitidez de los dibujos limpios (mediana 1089 a 164 px entre ojos) se parece a la de la foto pública
de prueba (1232). Entrenamiento: 40 personas, 480 capturas. Prueba: 30 personas distintas, 360
capturas.

| | Rechaza malas | Rechaza buenas |
|---|---:|---:|
| Modelo incluido (semilla 0) | 88.9 % | 0.6 % |
| Mismo procedimiento con otra semilla (3) | 93.2 % | 0 % |
| Solo reglas (semilla 0 / 3) | 97.9 % / 96.9 % | 2.9 % / 0.5 % |
| Modelo y reglas (semilla 0 / 3) | 97.9 % / 98.8 % | 2.9 % / 0.5 % |

AUC fuera de pliegue 0.999 (LightGBM: 0.991), umbral 0.078; se queda la logística. En validación
cruzada rechaza 90.3 % de malas y 0.4 % de buenas: **la meta se cumple en datos simulados**, donde
los defectos leves y fuertes están separados a propósito. En capturas reales será más difícil.

**Topes.** Con características medidas, la logística sin topes rechazaba 0 % de las cabezas giradas,
rostros ausentes u ojos cerrados si la imagen era tan nítida como la foto pública, porque la nitidez
compensaba todo. Ahora cada variable se recorta en un valor de captura buena (`limite_inf` y
`limite_sup` en el JSON). Con esa misma nitidez rechaza: cabeza girada 100 %, rostro ausente 100 %,
fps bajo 100 %, temblor 87 %, cuadros perdidos 80 %, ojos cerrados 67 %.

En la prueba de punta a punta con la foto pública, el modelo ya rechaza la versión desenfocada
(nitidez ~35), que el anterior aceptaba.

Límites que quedan:

- **El mínimo de nitidez bajó de 250 a 130** (decisión del 2026-12-27, sin calibrar). Con 250 las
  reglas rechazaban 25 % de las capturas buenas (semilla 0) y sobre todo a la piel oscura: 55 % en
  el tercio más oscuro, 16 % en el medio y 4 % en el más claro, porque la nitidez baja con la luz
  que refleja el rostro. Con 130 son 9 %, 0 % y 0 %. **A cambio** las reglas dejan pasar parte del
  contraluz (detectan 78 % y 67 % según la semilla; antes 100 %) y del desenfoque por movimiento
  (89 % y 75 %).
- **El modelo solo no basta, por eso se exige junto con las reglas.** Con todo lo demás perfecto acepta hasta 28 % de cuadros perdidos, 27°
  de giro o un rostro a cualquier distancia, y no detecta por sí mismo la falta o el exceso de luz
  si la imagen es nítida. Las reglas sí cubren esos casos.
- **Reflejo en los lentes: nadie lo detecta** (modelo 0 %, reglas 0 %). Ninguna de las diez
  características lo mide.
- **Ojos cerrados toda la captura:** desde el 2026-12-27 las reglas rechazan el 100 % (antes 22 %) y el modelo también, porque
  `parpadeos` exige además una apertura de 0.12, **propuesta sin calibrar**. En la simulación los
  ojos cerrados miden 0.03-0.05 y los abiertos 0.28-0.43; falta medirlo en personas, sobre todo con
  ojos pequeños o párpados caídos.
- Los puntos faciales salen de la geometría dibujada, no de MediaPipe.

## Lo que falta para una evaluación real

1. Fantoma ocular con movimientos programados (verdad exacta de amplitud y tiempo).
2. Voluntarios sanos con protocolo guiado, dos sesiones, para ICC, SEM y CMD95.
3. Capturas reales etiquetadas buena/mala para el modelo de calidad.
4. Comparar contra un rastreador ocular de referencia si se consigue uno.
