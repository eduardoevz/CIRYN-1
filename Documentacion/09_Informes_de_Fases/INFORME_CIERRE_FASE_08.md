# INFORME DE CIERRE DE FASE 08 — AJUSTE CONVERSACIONAL (SFT BILINGÜE `CIRYN ChatML v1`)
## `Documentacion/09_Informes_de_Fases/` — Regla 1 (18 puntos) y Regla 5 (10 puntos)

- **Proyecto:** CIRYN-1 (CIRYN Artificial Intelligence Research & Development)
- **Fase:** **Fase 08 — Ajuste Conversacional Supervisado (SFT Bilingüe ES/EN)**
- **Estado de cierre:** **COMPLETADA, VERIFICADA Y RESPALDADA** *(Pendiente de revisión humana y autorización explícita para iniciar Fase 09 — Regla 5)*
- **Fecha de cierre:** 2026-12-01 (UTC)
- **Release ganador promovido:** **`CIRYN-1-small-v0.6.1-sft`** (`40.52 MB`, SHA-256 `12b864fade8b1c973396f5e53d5fc75513c13be20547dbea39b350cc01914119`)
- **Release base preservado intacto (Regla 17):** **`CIRYN-1-small-v0.5.0-alpha`** (`SHA-256 2fbc89cf65e8d450592cdc5db73ec2915e6af227c25f24046b2462486a1ede67`, verificado sin modificaciones)

---

## I. Checklist de 18 Puntos Obligatorios (Regla 1)

### 1. Objetivos establecidos
Transformar el modelo base preentrenado `CIRYN-1-small-v0.5.0-alpha` (`10.62M` parámetros) en un asistente conversacional bilingüe ES/EN en formato `CIRYN ChatML v1` entrenando únicamente los tokens del asistente (`loss_mask = -100` en sistema y usuario), curando un corpus SFT auditable y libre de contaminación (`~12K–16K` conversaciones, ~55% ES / 45% EN + identidad propia CIRYN-1), evitando olvido catastrófico (`pretrain_loss_drift <= +0.35` nats), alcanzando cierre de turno `<|im_end|> >= 90%`, evaluando objetivamente Base vs SFT sobre la suite fija `CIRYN-Eval-Chat-v1` (80 prompts en 8 categorías), respaldando los pesos en Google Drive y sincronizando con GitHub.

### 2. Actividades planificadas
1. Diseñar e implementar `SFTConfig`, `src/ciryn/data/sft_dataset.py`, `src/ciryn/training/sft_trainer.py`, `src/ciryn/evaluation/chat_eval.py`, CLIs (`prepare_sft_data.py`, `train_sft.py`, `evaluate_chat.py`) y suite unitaria `tests/test_sft.py`.
2. Construir el micro-corpus propio curado de identidad y límites (`data_curated/ciryn_identity_es_en.jsonl`) y el corpus conversacional auditable `sft_v1` (`EXP-08-SFT-DATA-001`).
3. Ejecutar `EXP-08-SFT-SMALL-001` (3 épocas sobre `v0.5.0-alpha`) y evaluar Base vs SFT (`EXP-08-EVAL-CHAT-001`).
4. Activar la contingencia pre-autorizada `EXP-08-SFT-SMALL-002` si `pretrain_loss_drift > +0.35` o `im_end_closure_rate < 90%`.
5. Respaldar en Google Drive `04_Checkpoints_SFT/`, actualizar documentación oficial, sincronizar GitHub y emitir informe de cierre.

### 3. Actividades realizadas
**100% de las actividades planificadas + contingencia pre-autorizada `EXP-08-SFT-SMALL-002`:**
- Implementados todos los módulos, configuraciones (`sft_small_v1.yaml`, `sft_small_v1_stage2.yaml`, `chat_eval_v1.yaml`), scripts (`prepare_sft_data.py`, `prepare_sft_stage2.py`, `train_sft.py`, `evaluate_chat.py`) y pruebas (`tests/test_sft.py`).
- Generado `data_curated/ciryn_identity_es_en.jsonl` (`320` conversaciones ES/EN, `0` solapamiento con `CIRYN-Eval-Chat-v1`).
- Ejecutados los 6 experimentos trazables: `EXP-08-SFT-DATA-001`, `EXP-08-SFT-SMALL-001` (`2.09 h`), `EXP-08-EVAL-CHAT-001`, `EXP-08-SFT-DATA-002`, `EXP-08-SFT-SMALL-002` (`49 min`, `15%` replay) y `EXP-08-EVAL-CHAT-002`.
- Verificados por SHA-256 los 3 releases locales (`v0.5.0-alpha`, `v0.6.0-sft`, `v0.6.1-sft`) y respaldados externamente en Google Drive `04_Checkpoints_SFT/` (`8/8` archivos de `v0.6.1-sft` y `6/6` de `v0.6.0-sft`).
- Creados/actualizados `REPORTE_EVALUACION_SFT.md`, `REGISTRO_INCIDENCIAS_FASE_08.md`, Docs #7, #8, #11, #14, #18, #19, #20, `AGENTS.md` y este informe.

### 4. Actividades no realizadas
Ninguna actividad obligatoria quedó sin realizar. La evaluación con `max_new_tokens = 256` sobre `v0.6.0-sft` y la comparación de los hitos `step_262` / `step_524` de Stage-2 se ejecutaron como diagnósticos auxiliares documentados en `REPORTE_EVALUACION_SFT.md`.

### 5. Funcionalidades implementadas
- **`SFTConfig`** (`src/ciryn/config/schema.py`): validación Pydantic estricta + verificación cruzada `sft.seq_len <= model.max_seq_len`.
- **Pipeline de datos SFT (`src/ciryn/data/sft_dataset.py`):** codificación `CIRYN ChatML v1`, máscara estricta `loss_mask = -100` en sistema/usuario/cabeceras/padding, gradiente exclusivo en `<|assistant|>` + `<|im_end|>`, truncamiento multi-turno sin cortar respuestas y `collate_sft_batch` con padding dinámico a múltiplos de 8.
- **Entrenador SFT (`src/ciryn/training/sft_trainer.py`):** Cosine Warmup LR, AdamW deduplicado, `SessionLock` + `WindowsSleepInhibitor`, monitoreo anti-olvido en `val_es.bin`/`val_en.bin`, mezcla opcional `pretrain_replay_ratio` desde `train.bin`, guardado atómico dual y verificación de inmutabilidad de pesos base.
- **Evaluador conversacional (`src/ciryn/evaluation/chat_eval.py` + `configs/eval/chat_eval_v1.yaml`):** suite fija `CIRYN-Eval-Chat-v1` (80 prompts, 40 ES + 40 EN, 8 categorías), medición de cierre `<|im_end|>`, fidelidad de idioma, `keyword_hit`, `rep-2/3/4`, `distinct-1/2` y `tok/s`.

### 6. Cambios realizados
- **Modificados:** `src/ciryn/config/schema.py`, `src/ciryn/config/__init__.py`, `src/ciryn/evaluation/__init__.py`, `src/ciryn/training/__init__.py`, `tests/test_environment.py`, `AGENTS.md` y Docs #7, #8, #11, #14, #18, #19, #20.
- **Creados:** `configs/sft/sft_small_v1.yaml`, `configs/sft/sft_small_v1_stage2.yaml`, `configs/eval/chat_eval_v1.yaml`, `data_curated/ciryn_identity_es_en.jsonl`, `src/ciryn/data/sft_dataset.py`, `src/ciryn/training/sft_trainer.py`, `src/ciryn/evaluation/chat_eval.py`, `scripts/prepare_sft_data.py`, `scripts/prepare_sft_stage2.py`, `scripts/train_sft.py`, `scripts/evaluate_chat.py`, `tests/test_sft.py`, `experiments/EXP-08-*/`, `Documentacion/05_Evaluacion/REPORTE_EVALUACION_SFT.md`, `Documentacion/07_Registro_de_Incidencias/REGISTRO_INCIDENCIAS_FASE_08.md` e `INFORME_CIERRE_FASE_08.md`.

### 7–9. Problemas, causas y soluciones aplicadas (ver `REGISTRO_INCIDENCIAS_FASE_08.md`)
- **`INC-013`:** Firma `filter_and_mask_pii` y 3 líneas >100 chars → alineada firma y formato (`ruff`/`mypy` 0 errores).
- **`INC-014`:** Importación circular `sft_trainer <-> perplexity` bloqueando `pytest` → convertida a importación diferida dentro de `evaluate_all()` (`63/63` `pytest` verdes).
- **`INC-015`:** Cierre `<|im_end|>` de `v0.6.0-sft` en `66.25%` (`< 90%`) bajo `max_new_tokens=96` (causado porque `41.7%` de respuestas de `sft_v1` exceden 96 tokens y `identity`/`language_switch` estaban diluidos `< 0.6%`) → resuelto con contingencia Stage-2 `EXP-08-SFT-SMALL-002` (`15%` replay + `sft_v1_stage2`), elevando `<|im_end|>` a **`95.00%`**, `language_match` a **`90.00%`** y `keyword_hit` a **`30.0%`**.
- **`INC-016`:** Prompt trivial `"Hello"` compartido entre `train` y `val` al derivar `sft_v1_stage2` → descartados `156` prompts coincidentes (`heldout_split_overlap_verified = 0`).
- **`INC-017`:** Campo `init_checkpoint` fijo en `_export_sft_release` → parametrizado dinámicamente y corregido en `manifest.json`/`checksums.json` de `v0.6.1-sft`.

### 10. Problemas sin resolver (no bloqueantes, documentados honestamente — Regla 16)
1. **Frontera estructural de capacidad (`10.62M` params):** Precisión factual, razonamiento multi-paso y seguimiento complejo de instrucciones siguen siendo modestos (rúbrica media `0.91 / 2.0`), con `language_switch = 30%`, `identity = 20%` y `context_memory = 40%`.
2. **Ráfagas residuales de repetición en `3/80` prompts (`3.75%`):** Mitigable en Fase 09 con filtro opcional `no_repeat_ngram_size = 4` en el motor de inferencia sin modificar pesos.

### 11. Pruebas ejecutadas y resultados
- `uv run ruff check src tests scripts`: **0 errores**.
- `uv run mypy src`: **0 errores en 42 archivos fuente**.
- `uv run pytest -v`: **`63 / 63` pruebas aprobadas (100%)**, incluyendo las 6 pruebas de `tests/test_sft.py` (máscara `-100` exacta, gradiente exclusivo en asistente+`<|im_end|>`, truncamiento seguro, padding dinámico, `SFTConfig`, sobreajuste SFT controlado y evaluador `chat_eval`).
- Verificación criptográfica SHA-256 de los 3 releases locales (`v0.5.0-alpha`, `v0.6.0-sft`, `v0.6.1-sft`): **100% íntegros**.

### 12. Resultados obtenidos (medidos)
- **`EXP-08-SFT-DATA-001` (`sft_v1`):** `12,273` conv. train (`54.65% ES / 45.35% EN`), `300` `val_es`, `300` `val_en`, `400` `test`, `0` fuga.
- **`EXP-08-SFT-SMALL-001` (`v0.6.0-sft`):** `val_sft_mean 3.6515 → 3.2567`, `test_es PPL = 60.80`, `test_en PPL = 68.37` (`+0.246` nats), `im_end@96 = 66.25%` (`@256 = 91.25%`), `rep-2 = 4.42%`, `2.09 h`, `1,589.6 MB` RSS, `0` NaN.
- **`EXP-08-SFT-SMALL-002` + `EXP-08-EVAL-CHAT-002` (`v0.6.1-sft`, GANADOR):**
  - Cierre `<|im_end|>`: **`0.00%` (Base) → `95.00%` (`95.0% ES / 95.0% EN`, `76/80`)**.
  - Fidelidad de idioma: **`77.50% → 90.00%`** (`language_switch 0% → 30%`).
  - `keyword_hit` (`identity` + `context_memory`): **`10.0% → 30.0%`** (**3×**).
  - Repetición `rep-2` / `rep-4`: **`15.16% → 4.80%` (3.16×)** / **`8.45% → 2.32%` (3.64×)**.
  - Diversidad `distinct-1` / `distinct-2`: **`69.03% → 87.58%`** / **`84.84% → 95.19%`**.
  - Retención `test_es` / `test_en`: **`PPL 60.60 / 68.14`** (**`+0.2426` nats** drift vs Alpha `<= 0.35`, mejor que Stage-1 gracias al `15%` de replay).
  - Inferencia CPU real: **`98.65 tok/s`**, **`412.9 MB` RSS**.

### 13. Resultados esperados no alcanzados completamente
- En la primera corrida (`EXP-08-SFT-SMALL-001`) no se alcanzó `>= 90%` de cierre `<|im_end|>` dentro de `96` tokens (`66.25%`), lo que motivó y validó la contingencia Stage-2 (`95.00%`).
- La precisión factual y la tasa de `identity` (`20%`) / `language_switch` (`30%`) permanecen acotadas por la capacidad intrínseca de `10.62M` parámetros, documentado sin maquillar en `REPORTE_EVALUACION_SFT.md` y `MODEL_CARD_CIRYN_1.md`.

### 14. Decisiones técnicas relevantes
1. Usar **`CIRYN ChatML v1`** con `loss_mask = -100` y padding dinámico por micro-lote (0 dependencias nuevas).
2. Activar la contingencia pre-autorizada Stage-2 (`EXP-08-SFT-SMALL-002`) combinando respuestas concisas (`<= 96` tok sup) con **`15%` de replay de pretraining** y `system_prompt` en el idioma inicial de sesión para `language_switch`.
3. Seleccionar **`step_131` (`v0.6.1-sft`)** sobre `step_262` y `step_524` para evitar el sobreajuste incipiente observado en época `2.0`.

### 15. Desviaciones del plan original
Se incorporó `scripts/prepare_sft_stage2.py` y `configs/sft/sft_small_v1_stage2.yaml` para ejecutar de forma 100% reproducible la contingencia pre-autorizada `EXP-08-SFT-SMALL-002`, manteniendo los splits `val_es`, `val_en`, `test` y los 80 prompts de `CIRYN-Eval-Chat-v1` estrictamente congelados e idénticos.

### 16. Recursos utilizados
- CPU Intel Core i5-1135G7 (`4` hilos FP32): ~`2 min` curaduría `sft_v1`/`stage2` + `2.09 h` Stage-1 + `49 min` Stage-2 + ~`6 min` evaluaciones = **~`3.0 h` totales**.
- RAM pico medida: **`1,589.6 MB`** en entrenamiento SFT y **`412.9 MB`** en evaluación (siempre `<= 3.0 GB`).
- Respaldo externo: **`~81.1 MB`** en Google Drive `04_Checkpoints_SFT/` (`1ggLggbP7z417VVZGsW--s4kZ1HMV2p47`).

### 17. Conclusiones
Fase 08 logró el salto cualitativo y cuantitativo buscado: `CIRYN-1-Small` dejó de ser un completador infinito (`0%` cierre) para convertirse en un asistente conversacional bilingüe que cierra limpiamente el **`95.0%`** de sus turnos, reduce 3× la repetición, preserva intacta su base lingüística (`+0.2426` nats drift) y opera a **`98.65 tok/s`** con `412.9 MB` de RAM en CPU local.

### 18. Recomendaciones para Fase 09 (Motor de Inferencia + API FastAPI)
1. Cargar por defecto **`CIRYN-1-small-v0.6.1-sft`** con verificación SHA-256 en el arranque y defaults `temperature=0.7`, `top_k=40`, `top_p=0.9`, `repetition_penalty=1.15`, `max_new_tokens=128`, parada en `<|im_end|>` y `<|eos|>`.
2. Incluir un parámetro opcional `no_repeat_ngram_size` (p. ej. `4`) en el generador para mitigar el `3.75%` de ráfagas repetitivas residuales.
3. Implementar gestión explícita de historial multi-turno con recorte seguro por presupuesto de `512` tokens (preservando siempre el `system_prompt` y los turnos más recientes) y streaming real SSE token a token.

---

## II. Resumen Ejecutivo de 10 Puntos para Aprobación Humana (Regla 5)

1. **Qué se terminó:** Pipeline SFT completo (`sft_dataset.py`, `sft_trainer.py`, `chat_eval.py`, 4 scripts CLI, 6 pruebas unitarias), corpus auditables `sft_v1` y `sft_v1_stage2`, micro-corpus propio CIRYN-1 (`320` conv.), corridas `EXP-08-SFT-SMALL-001` y `002`, evaluaciones `EXP-08-EVAL-CHAT-001` y `002`, release ganador **`CIRYN-1-small-v0.6.1-sft`**, respaldo verificado en Google Drive y toda la documentación obligatoria.
2. **Qué quedó pendiente:** Cero entregables obligatorios de Fase 08 pendientes. Fase 09 (CLI + API FastAPI) bloqueada hasta aprobación humana explícita.
3. **Pruebas superadas:** `ruff` (`0` errores), `mypy` (`0` errores en 42 archivos), `pytest` (**`63/63`** verdes), verificación SHA-256 de `v0.5.0-alpha`, `v0.6.0-sft` y `v0.6.1-sft`, y verificación remota `readonly ls` en Drive (`8/8` y `6/6` archivos).
4. **Errores encontrados:** `INC-013` a `INC-017` (todos resueltos y registrados en `REGISTRO_INCIDENCIAS_FASE_08.md`).
5. **Cambios hechos:** Código SFT/evaluación en `src/ciryn/` y `scripts/`, configuraciones en `configs/sft/` y `configs/eval/`, `data_curated/ciryn_identity_es_en.jsonl`, registros `experiments/EXP-08-*/` y documentación oficial.
6. **Commits generados:**
   - `da0d71a` — `feat(sft): implement bilingual ChatML SFT pipeline, trainer, and chat evaluator`
   - `4ec6269` — `test(sft): add SFT loss masking, truncation, trainer, and chat_eval tests`
   - `3f927b9` — `experiment(phase-08): record sft_v1/stage2 curation, training, and chat_eval results`
   - Commit final de documentación `docs(phase-08)` que incorpora este informe y actualiza Docs #7, #8, #11, #14, #18, #19, #20 y `AGENTS.md`.
7. **Estado de GitHub:** Sincronizado en `https://github.com/eduardoevz/CIRYN-1` rama `main` (verificado con `git ls-remote origin heads/main`).
8. **Estado de documentación:** Actualizados Docs #7, #8, #11, #14, #18, #19, #20, `AGENTS.md`, `REPORTE_EVALUACION_SFT.md`, `REGISTRO_INCIDENCIAS_FASE_08.md` e `INFORME_CIERRE_FASE_08.md`.
9. **Cumplimiento de criterios de aceptación:** **100% cumplidos** (`loss_mask = -100` probado, `0` NaN, `v0.5.0-alpha` intacto, `im_end = 95.0% >= 90%`, `drift = +0.2426 <= +0.35`, `rep-2 = 4.80%` [3.16× mejora], respaldo Drive verificado y `63/63` tests verdes).
10. **Riesgos para Fase 09:** Ventana de `512` tokens requiere recorte limpio del historial multi-turno en sesiones largas; concurrencia en CPU de 4 núcleos requiere cola o límite de generación simultánea (`asyncio.Semaphore(1)`) en FastAPI para evitar contención de RAM/CPU; mantener aviso honesto sobre límites factuales de `10.62M` parámetros.
