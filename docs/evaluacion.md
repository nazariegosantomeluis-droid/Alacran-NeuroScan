# Evaluación del módulo ocular y del control de calidad

> **DATOS SINTÉTICOS.** Todas las cifras de este documento salen de señales generadas por
> código (`neuroscan_cv.data.sintetico`, `sintetico_calidad`). Prueban que el código hace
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
