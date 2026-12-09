"""Puntos de MediaPipe (cara 478, manos 21, cuerpo 33) y su caché en Parquet."""

# Índices de la malla facial de 478 puntos de MediaPipe usados en el módulo ocular.
# Verificados con face_landmarker.task (float16/1): 468 queda entre 33 y 133, y 473
# entre 362 y 263. Aun así, geometry.py asigna cada iris al ojo más cercano.
OJO_DER_EXT, OJO_DER_INT = 33, 133  # ojo derecho del paciente (izquierda de la imagen)
OJO_IZQ_INT, OJO_IZQ_EXT = 362, 263
PARPADO_DER_SUP, PARPADO_DER_INF = 159, 145
PARPADO_IZQ_SUP, PARPADO_IZQ_INF = 386, 374
IRIS_A = (468, 469, 470, 471, 472)  # centro + 4 puntos del borde
IRIS_B = (473, 474, 475, 476, 477)
# Puntos rígidos para medir temblor de cámara (puente nasal, frente, mentón)
PUNTOS_ESTABLES = (6, 168, 197, 10, 152)
