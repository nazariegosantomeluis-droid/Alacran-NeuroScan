# Versiones de modelos

| Archivo | Origen | Versión | SHA-256 |
|---|---|---|---|
| `face_landmarker.task` | MediaPipe Tasks, `face_landmarker/float16/1` | 1 | `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` |
| `hand_landmarker.task` | MediaPipe Tasks, `hand_landmarker/float16/1` | 1 | `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1` |
| `pose_landmarker_full.task` | MediaPipe Tasks, `pose_landmarker_full/float16/1` | 1 | `5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1` |
| `savgol.json` | `python -m neuroscan_cv.export savgol` | 0.1.0 | se regenera con el comando |
| `calidad_SINTETICO.json` | `python -m neuroscan_cv.export calidad-sintetico` | 0.2.1 | **entrenado con capturas SIMULADAS, sin validar con personas**; 0.2.0 agrega topes por variable; 0.2.1 reentrena con el mínimo de apertura de ojos (0.12) |
| `calidad_reglas.json` | editado a mano; lo lee `quality/rules.py` | 0.2.0 | umbrales **propuestos, sin calibrar**; `test_quality.py` fija sus valores |

Descargados el 2026-12-09 de `https://storage.googleapis.com/mediapipe-models/`.
Probados con `mediapipe` 1.3.0 (Python). Antes de distribuir la app, revisar la licencia en la ficha (model card) de cada modelo de MediaPipe.
Verificación: `python scripts/descargar_modelos.py` compara el hash de cada archivo.
