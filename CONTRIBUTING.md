# Cómo trabajamos en este repositorio (propuesta)

1. **Nunca suban datos de personas ni videos.** Van en el disco cifrado del equipo; `.gitignore` bloquea las carpetas `data/` y `datos/` de la raíz.
2. Cada quien trabaja en su carpeta (ver `README.md` y `.github/CODEOWNERS`).
3. Ramas: `rol/tema-corto`, por ejemplo `front/pantalla-inicio` o `fantoma/firmware-servos`.
4. Nada se sube directo a `main`: se abre un pull request y lo revisa el responsable de la carpeta.
5. El PR debe pasar CI (pruebas de Python y Kotlin).
6. Decisiones importantes: un archivo en `docs/decisiones/`.
7. Cifras sintéticas siempre etiquetadas como **SINTÉTICO**.
