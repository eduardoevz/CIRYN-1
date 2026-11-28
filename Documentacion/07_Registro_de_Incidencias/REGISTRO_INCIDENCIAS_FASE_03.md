# REGISTRO DE INCIDENCIAS — FASE 03
## CIRYN-1 — `Documentacion/07_Registro_de_Incidencias/`

Registro obligatorio conforme a la **Regla 15** y la **Regla 1**.

---

## INC-008: Corrupción OCR severa detectada en `PleIAs/Spanish-PD-Books` durante la corrida piloto (`EXP-03-MINI-CHECK`)
- **Fecha:** 2026-11-28
- **Descripción:** Durante la corrida piloto `--mini-mb 6` (`EXP-03-MINI-CHECK`), la fuente candidata `PleIAs/Spanish-PD-Books` produjo `0` documentos útiles (`kept_docs = 0` de `1` libro de `1.02 MB`, `4` fragmentos rechazados por idioma). La inspección literal del shard crudo reveló corrupción OCR severa (`c/e /erJ /"q-¡co?7ej`, `ey aeezr eo/t Arrece efez/reres`).
- **Contexto:** Auditoría de calidad previa a la ingesta masiva (`EXP-03-MINI-CHECK`, Contingencia `R3.3`).
- **Gravedad:** Media-Alta (incorporar texto OCR corrupto degrada severamente un modelo pequeño de 10.62M parámetros).
- **Causa identificada:** Digitalizaciones OCR históricas sin post-corrección en los primeros volúmenes de `PleIAs/Spanish-PD-Books`.
- **Solución aplicada:**
  1. Se ejecutó la Contingencia `R3.3` documentada en el Plan de Fase 03: se excluyó `PleIAs/Spanish-PD-Books` de `configs/data/pretrain_v1.yaml` y se reasignaron sus `48 MB` limpios a las dos fuentes verificadas de alta calidad en español (`fineweb2_es`: `360 → 392 MB` y `wikipedia_es`: `155 → 171 MB`), manteniendo exacto el presupuesto `563 MB` ES (`55.0%` tokens) / `441 MB` EN (`45.0%` tokens).
  2. Se reforzó `src/ciryn/data/cleaning.py` con una regla adicional anti-OCR (`text.count("/") / non_ws <= 0.05`) para rechazar texto escaneado roto antes incluso de la detección de idioma.
- **Estado:** Resuelta y verificada antes de la corrida oficial `EXP-03-20261128-001`.
- **Archivos afectados:** `configs/data/pretrain_v1.yaml`, `src/ciryn/data/cleaning.py`, `tests/test_data_pipeline.py`, `Documentacion/03_Datasets/ESTRATEGIA_Y_INVENTARIO_DATOS.md`.
- **Pruebas posteriores:** `uv run pytest -v`, `uv run ruff check`, `uv run mypy src` y auditoría de `quality_samples.md` en `EXP-03-20261128-001`.

---

## INC-009: `JSONDecodeError` en empaquetado de buckets por separadores de línea Unicode (`\u2028`/`\u2029`) con `str.splitlines()`
- **Fecha:** 2026-11-28
- **Descripción:** Al finalizar la ingesta (`1,213 MB`) y el procesamiento/deduplicación (`1,004 MB` limpios) de `EXP-03-20261128-001`, el paso `pack_tokenized_dataset` falló en `pack.py:504` con `JSONDecodeError: Unterminated string`.
- **Contexto:** Lectura de archivos temporales de barajado JSONL escritos con `ensure_ascii=False`.
- **Gravedad:** Media (bloqueó el cierre de la etapa 3; etapas 1 y 2 permanecieron intactas y verificadas con SHA-256).
- **Causa identificada:** `str.splitlines()` en Python divide también por los caracteres Unicode `\u2028` (Line Separator), `\u2029` (Paragraph Separator) y `\x85`, partiendo registros JSONL reales que contenían dichos caracteres dentro de cadenas UTF-8.
- **Solución aplicada:**
  1. Se sustituyó `.read_text().splitlines()` por lectura explícita `open(..., encoding="utf-8", newline="\n")` en `src/ciryn/data/pack.py`.
  2. Se añadió normalización de `\u2028`, `\u2029` y `\x85` → `\n` en `src/ciryn/data/cleaning.py`.
  3. Se habilitó reutilización verificada por SHA-256 de `processed_manifest.json` para reanudar directamente desde la etapa 3 sin perder el trabajo ya validado.
  4. Se agregó prueba de regresión en `tests/test_data_pipeline.py`.
- **Estado:** Resuelta y verificada (2026-11-28).
- **Archivos afectados:** `src/ciryn/data/pack.py`, `src/ciryn/data/cleaning.py`, `scripts/build_dataset.py`, `tests/test_data_pipeline.py`.
- **Pruebas posteriores:** `uv run pytest -v`, `uv run ruff check`, `uv run mypy src` y reanudación exitosa de `EXP-03-20261128-001`.
