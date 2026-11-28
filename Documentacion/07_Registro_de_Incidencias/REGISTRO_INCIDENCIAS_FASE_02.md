# REGISTRO DE INCIDENCIAS — FASE 02
## CIRYN-1 — `Documentacion/07_Registro_de_Incidencias/`

Registro obligatorio conforme a la **Regla 15** y la **Regla 1** (nunca omitir un problema aunque haya sido resuelto).

---

## INC-006: Advertencias masivas en stderr de `fast-langdetect` por fragmentos de 1,000 caracteres durante el streaming
- **Fecha:** 2026-11-28
- **Descripción:** Durante la recolección de 13,835 documentos en `EXP-02-20261128-001`, `fast-langdetect 0.3.2` imprimió miles de líneas de advertencia (`Text may be too long. Consider passing only a single sentence for accurate prediction.`) acumulando ~1.46 MB en stderr.
- **Contexto:** Ejecución de `scripts/train_tokenizer.py` sobre documentos largos de FineWeb y Wikipedia.
- **Gravedad:** Baja (no afectó la precisión del filtrado ni la integridad de los datos: `131` documentos fuera de idioma fueron rechazados correctamente y el entrenamiento finalizó con código `0`, pero genera ruido excesivo en logs para la Fase 03).
- **Causa identificada:** `_detect_lang_code()` en `src/ciryn/tokenizer/sample.py` pasaba un fragmento de hasta `1,000` caracteres (`text[:1000]`), superando el umbral interno de advertencia de longitud de `fast-langdetect 0.3.2`.
- **Solución aplicada:** Se redujo la ventana del fragmento de detección en `_detect_lang_code()` de `1,000` a `300` caracteres (`text[:300]`) y se aplicará la misma ventana corta en el módulo `ciryn.data.language` de la Fase 03.
- **Estado:** Resuelta en código (2026-11-28).
- **Archivos afectados:** `src/ciryn/tokenizer/sample.py`.
- **Pruebas posteriores:** `uv run pytest -v` (`20 passed`), `uv run ruff check` y `uv run mypy src` en verde tras el ajuste.

---

## INC-007: Regla `*token*.json` en `.gitignore` bloqueó inadvertidamente el versionado de `tokenizer.json` y `tokenizer_meta.json`
- **Fecha:** 2026-11-28
- **Descripción:** Al ejecutar el commit `34f9044` de artefactos congelados en `artifacts/tokenizer/ciryn_tok_v1/`, la regla de seguridad `*token*.json` de `.gitignore` coincidió con `tokenizer.json` y `tokenizer_meta.json`, impidiendo su inclusión en el commit.
- **Contexto:** Revisión de la salida de `git commit` conforme a la Regla 2 y Regla 19.
- **Gravedad:** Media (hubiera dejado incompleto el artefacto congelado en GitHub, rompiendo reproducibilidad de clones limpios).
- **Causa identificada:** Patrón amplio `*token*.json` pensado para tokens de autenticación/secretos en `.gitignore`.
- **Solución aplicada:** Se mantuvo `*token*.json` activo para secretos y se añadieron excepciones explícitas acotadas únicamente a `!artifacts/tokenizer/**/tokenizer.json` y `!artifacts/tokenizer/**/tokenizer_meta.json`, más prueba de regresión en `tests/test_environment.py` verificando que `auth_token.json` sigue bloqueado.
- **Estado:** Resuelta y verificada (2026-11-28).
- **Archivos afectados:** `.gitignore`, `tests/test_environment.py`, `artifacts/tokenizer/ciryn_tok_v1/tokenizer.json`, `artifacts/tokenizer/ciryn_tok_v1/tokenizer_meta.json`.
- **Pruebas posteriores:** `uv run pytest -v`, `git check-ignore`, `git push` y verificación remota en GitHub.
