# Arquitectura (propuesta)

```
Teléfono (offline)
  app/ (Front end) ── muestra estimulos/protocolo_v1.json y graba video + tiempos
     │
     ▼
  MediaPipe Tasks (cara, manos, cuerpo)  ── modelos de cv/models/
     │
     ▼
  cv-core/ (Líder/IA) ── sacadas, intrusiones, dispersión, calidad, comparación con CMD95
     │
     ▼
  almacenamiento/ (Back end y datos) ── resultados JSON cifrados, exportación anónima
     │
     ▼ (exportación manual, para el estudio)
Disco cifrado del equipo ── backend/scripts ── estadistica/ (Bioestadística)
```

`cv/` en Python es la referencia: cualquier cambio de método se hace ahí primero y se
copia a `cv-core/` con la prueba de paridad.
