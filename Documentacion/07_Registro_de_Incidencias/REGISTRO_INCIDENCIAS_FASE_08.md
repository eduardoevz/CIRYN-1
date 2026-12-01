# REGISTRO DE INCIDENCIAS Y RESOLUCIONES — FASE 08 (SFT CONVERSACIONAL)
## `Documentacion/07_Registro_de_Incidencias/` — Regla 15

---

### `INC-013` — Desajuste de firma de `filter_and_mask_pii` en `scripts/prepare_sft_data.py` y 3 líneas >100 chars
- **Fecha:** 2026-11-30
- **Gravedad:** Baja (bloqueaba ejecución inicial antes de construir `sft_v1`)
- **Contexto:** Validación estática inicial tras implementar los scripts de Fase 08.
- **Causa:** `scripts/prepare_sft_data.py` invocaba `mask_and_filter_pii` cuando el contrato existente en `src/ciryn/data/pii.py` es `filter_and_mask_pii(text, max_matches=5) -> tuple[str | None, dict[str, int]]`; además 3 líneas excedían el límite `E501` (`100` chars).
- **Solución aplicada:** Se alineó `scripts/prepare_sft_data.py` a `filter_and_mask_pii` y se ajustaron las 3 líneas en `schema.py`, `sft_trainer.py` y `train_sft.py`.
- **Estado:** **Resuelta** (`ruff` y `mypy` 0 errores en 42 archivos).

---

### `INC-014` — Importación circular entre `ciryn.evaluation.perplexity` y `ciryn.training.sft_trainer`
- **Fecha:** 2026-11-30
- **Gravedad:** Media (impedía recolección de `tests/test_evaluation.py` en `pytest`)
- **Contexto:** `ciryn.evaluation.__init__` → `perplexity.py` → `ciryn.training.dataset` (dispara `ciryn.training.__init__`) → `sft_trainer.py` → `perplexity.py`.
- **Causa:** Importación a nivel de módulo de `evaluate_memmap_perplexity` dentro de `src/ciryn/training/sft_trainer.py`.
- **Solución aplicada:** Se movió la importación de `evaluate_memmap_perplexity` de forma diferida (lazy import) dentro del bloque condicional `if self.val_pretrain_es is not None` en `CIRYNSFTTrainer.evaluate_all()`.
- **Estado:** **Resuelta** (`63/63` pruebas `pytest` verdes).

---

### `INC-015` — Cierre `<|im_end|>` en `66.25%` (`< 90%`) bajo `max_new_tokens = 96` y dilución de `identity`/`language_switch` en `EXP-08-SFT-SMALL-001`
- **Fecha:** 2026-11-30
- **Gravedad:** Alta (activó el criterio pre-autorizado de contingencia `EXP-08-SFT-SMALL-002`)
- **Contexto:** Tras completar `EXP-08-SFT-SMALL-001` (`CIRYN-1-small-v0.6.0-sft`, `3` épocas), la evaluación `EXP-08-EVAL-CHAT-001` midió `im_end_closure_rate = 66.25%`, `identity keyword_hit = 0%` y `language_switch = 0%`.
- **Causa raíz verificada empíricamente:**
  1. El **`41.7%`** de las respuestas de entrenamiento en `sft_v1` excedían `96` tokens (`27/27` cierres omitidos fueron cortes exactamente en el token `96`; al diagnosticar con `max_new_tokens = 256`, el mismo `v0.6.0-sft` ya cerraba **`91.25%`**).
  2. Las muestras curadas de `identity` (`0.54%`/idioma) y `language_switch` (`0.34%`/idioma) quedaron diluidas frente a `11,409` conversaciones externas, y los ejemplos `language_switch` tenían el `system_prompt` en el idioma destino en lugar del idioma inicial del usuario.
- **Solución aplicada:** Se construyó el conjunto derivado auditable `sft_v1_stage2` (`EXP-08-SFT-DATA-002`, externos `<= 96` tokens supervisados + ponderación calibrada de curados de `train` con `system_prompt` en idioma de sesión para `language_switch`) y se ejecutó **`EXP-08-SFT-SMALL-002`** (`15%` de replay de pretraining, `lr = 4e-5 → 4e-6`), produciendo **`CIRYN-1-small-v0.6.1-sft`**: cierre `<|im_end|>` **`95.00%`** (`@96`), idioma **`90.00%`** (`language_switch 30%`), `keyword_hit` **`30.0%`** (3×) y mejor retención en `test_es`/`test_en` (`drift +0.2426` nats).
- **Estado:** **Resuelta** (verificada en `EXP-08-EVAL-CHAT-002`).

---

### `INC-016` — Coincidencia de prompt trivial (`"Hello"`) entre `train` y `val` al derivar `sft_v1_stage2`
- **Fecha:** 2026-11-30
- **Gravedad:** Baja (bloqueada preventivamente por aserción de integridad antes de entrenar)
- **Contexto:** `scripts/prepare_sft_stage2.py` falló su aserción `assert h not in heldout_hashes` sobre `ciryn_en_simple_qa_306` (`"Hello"`) y `155` prompts externos idénticos presentes en `val`/`test`.
- **Causa:** `prepare_sft_data.py` deduplicaba por par `(user, assistant)`, permitiendo respuestas distintas a un mismo saludo `"Hello"` en splits distintos.
- **Solución aplicada:** Se añadió filtrado explícito en `scripts/prepare_sft_stage2.py` descartando cualquier fila cuyo hash normalizado de mensajes de usuario exista en `val_es`, `val_en`, `test` o `CIRYN-Eval-Chat-v1` (`156` filas descartadas → `heldout_split_overlap_verified = 0`, `eval_chat_overlap_verified = 0`).
- **Estado:** **Resuelta**.

---

### `INC-017` — Campo `init_checkpoint` fijo en `_export_sft_release` (`scripts/train_sft.py`)
- **Fecha:** 2026-12-01
- **Gravedad:** Baja (metadato cosmético de linaje en `manifest.json`)
- **Contexto:** Al exportar `CIRYN-1-small-v0.6.1-sft` inicializado desde `CIRYN-1-small-v0.6.0-sft`, `manifest.json` registró correctamente `init_model_sha256 = ff43339c...` pero imprimió la cadena fija `"CIRYN-1-small-v0.5.0-alpha"` en `init_checkpoint`.
- **Solución aplicada:** Se corrigió `_export_sft_release()` en `scripts/train_sft.py` para recibir dinámicamente `init_checkpoint_name=init_dir.name`, y se actualizó `manifest.json` + `checksums.json` de `CIRYN-1-small-v0.6.1-sft` verificando integridad SHA-256 en los 3 releases (`v0.5.0-alpha`, `v0.6.0-sft`, `v0.6.1-sft`).
- **Estado:** **Resuelta**.
