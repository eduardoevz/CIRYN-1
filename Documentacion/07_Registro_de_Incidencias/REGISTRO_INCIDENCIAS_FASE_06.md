# REGISTRO DE INCIDENCIAS — FASE 06 (PRETRAINING `CIRYN-1-Small`)
## Documento Obligatorio — `Documentacion/07_Registro_de_Incidencias/` (Regla 15)

---

### `INC-011` — Corrupción de comandos en lanzadores `.bat` por finales LF y caracteres UTF-8 multibyte
- **Fecha:** 2026-11-28
- **Contexto:** Pruebas en vivo bajo Windows `cmd.exe` de los nuevos lanzadores `control_entrenamiento\*.bat`.
- **Gravedad:** Media (bloqueaba la ejecución limpia de los encabezados `setlocal`, `chcp` y `title` al hacer doble clic).
- **Causa raíz:** Los archivos `.bat` se generaron inicialmente con finales de línea Unix `LF` y un carácter UTF-8 multibyte (`—`) en `title`; el intérprete `cmd.exe` de Windows requiere finales `CRLF` y comandos batch en ASCII puro cuando se combina con `chcp 65001`.
- **Solución aplicada:** Se reescribieron los 3 archivos `.bat` en ASCII puro con finales `CRLF` (`\r\n`), delegando toda la salida UTF-8 en español a Python (`PYTHONIOENCODING=utf-8`), y se añadió `.gitattributes` con `*.bat text eol=crlf` para protegerlos permanentemente en Git.
- **Archivos afectados:** `control_entrenamiento/INICIAR_ENTRENAMIENTO_FASE06.bat`, `DETENER_ENTRENAMIENTO_FASE06.bat`, `VER_PROGRESO_FASE06.bat`, `.gitattributes`.
- **Pruebas posteriores:** Ejecución en vivo en `cmd.exe` de los 3 `.bat` con código de salida `0` y cero advertencias; posteriormente usados con éxito en **12 sesiones reales** (`11` reanudaciones y `5` paradas limpias por `STOP_REQUESTED.flag`).
- **Estado:** **Resuelta y verificada.**

---

### `INC-012` — `FileNotFoundError (WinError 2)` al invocar `gdrive` desde `subprocess.run` en Windows
- **Fecha:** 2026-11-30
- **Contexto:** Respaldo automatizado de hitos `50M / 100M / 150M / 212M` y `CIRYN-1-small-v0.5.0-pretrain` a Google Drive al cierre de la Fase 06.
- **Gravedad:** Baja-Media (fallaba el subcomando `backup-milestone` en Python puro en Windows, aunque `gdrive` funcionaba directo en PowerShell).
- **Causa raíz:** En Windows, el CLI `gdrive` se expone como script wrapper `.cmd` (`gdrive.cmd`), y `CreateProcess` (usado por `subprocess.run(..., shell=False)`) solo resuelve ejecutables `.exe` cuando no se pasa la ruta resuelta del `.cmd`.
- **Solución aplicada:** Se añadió `_gdrive_executable()` usando `shutil.which("gdrive") or shutil.which("gdrive.cmd") or "gdrive"` tanto en `scripts/phase06_control.py` como en el script de exportación/respaldo.
- **Archivos afectados:** `scripts/phase06_control.py`.
- **Pruebas posteriores:** Respaldo completo ejecutado y verificado remotamente en Google Drive (`CIRYN-1-Backups/03_Checkpoints_Pretraining/EXP-06-PRETRAIN-SMALL-001/`, ID `1ZlzGuu3so9ZDB-1tigrFrH9u-eWUcNPC`) junto con `ruff` y `mypy` limpios.
- **Estado:** **Resuelta y verificada.**

---

### Nota de estabilidad del pretraining (`EXP-06-PRETRAIN-SMALL-001`)
Durante las **12 sesiones** y **`6,470` pasos (`212,008,960` tokens, `31.59 h` de cómputo neto)** de `EXP-06-PRETRAIN-SMALL-001`, se registraron **0 caídas**, **0 pérdidas NaN/Inf**, **0 corrupciones de checkpoint**, **0 excesos de RAM** (pico histórico `1,106.77 MB` vs límite `3,072 MB`) y **34/34 evaluaciones estrictamente monótonas**.
