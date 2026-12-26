# Evaluación del módulo ocular, del motor y del control de calidad

> **DATOS SINTÉTICOS.** Todas las cifras de este documento salen de señales generadas por
> código (`neuroscan_cv.data.sintetico`, `sintetico_calidad`,
> `sintetico_motor`). Prueban que el código hace
> lo que la especificación dice; **no** son desempeño en personas, fantoma ni pacientes.
> No deben aparecer en la propuesta como resultados clínicos.

Fecha de corrida: 2026-12-09. Semilla 0, ruido de mirada 0.3°, 40 clips por corrida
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

Validación cruzada agrupada por persona (GroupKFold, 5 pliegues, 180 capturas, 30 personas
sintéticas).

| Modelo     | AUC fuera de pliegue | Sensibilidad a malas | Rechazo de buenas |
|------------|---------------------:|---------------------:|------------------:|
| Logística + Platt | 0.957         | 0.901                | 0.119             |
| LightGBM   | 0.847                | —                    | —                 |

Umbral elegido: 0.720 (primer umbral que rechaza ≥ 90 % de capturas malas). Se eligió la
logística. **La meta de rechazar ≤ 10 % de capturas buenas no se cumple (12 %)**: hay que
reentrenar con capturas reales etiquetadas antes de fijar el umbral.

Reentrenado en diciembre de 2026 por el cambio de definición de la nitidez (ver `metricas.md`,
sección 8). Con la escala anterior, una imagen con nitidez realista compensaba cualquier otro
defecto. **Límite que queda:** al ser una suma lineal, una nitidez muy alta (~3300) todavía puede
compensar defectos moderados, como poca luz o rostro lejano; las reglas no tienen ese problema.
También pasa al revés: en la prueba de punta a punta con la foto pública desenfocada (nitidez ~35), el
modelo la aceptó porque lo demás era perfecto, y las reglas la rechazaron con `BLUR`. Antes de usar
un modelo en campo hay que decidir si se exige pasar también las reglas.

## Lo que falta para una evaluación real

1. Fantoma ocular con movimientos programados (verdad exacta de amplitud y tiempo).
2. Voluntarios sanos con protocolo guiado, dos sesiones, para ICC, SEM y CMD95.
3. Capturas reales etiquetadas buena/mala para el modelo de calidad.
4. Comparar contra un rastreador ocular de referencia si se consigue uno.
