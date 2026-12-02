# PLAN DE PRUEBAS — CIRYN-1
## Documento Obligatorio #14 — `Documentacion/05_Evaluacion/`

- **Versión:** `1.0.0-beta` *(Cerrado al completar Fase 11 — 2026-12-01)*
- **Gobernanza:** Regla 8 (Calidad del Código y Pruebas) y Regla 16 (Integridad de los Resultados)

---

## 1. Principios de verificación

1. Ninguna funcionalidad se considera terminada solo porque ejecuta sin lanzar excepciones; las pruebas deben verificar el **comportamiento matemático y funcional esperado**.
2. Toda fase cierra únicamente tras ejecutar la suite aplicable y registrar los resultados reales (evidencia antes de afirmaciones).
3. Si una prueba no puede ejecutarse en una fase, se documenta explícitamente la causa y su estado "no verificado".

---

## 2. Niveles y matriz de pruebas por fase

| Fase | Archivo(s) de prueba | Qué verifica | Comando | Estado actual |
| :-: | :--- | :--- | :--- | :--- |
| **01** | `tests/test_environment.py`, `tests/test_config.py` | Python 3.11, PyTorch CPU FP32, semillas deterministas, métricas `psutil`, `.gitignore` bloqueando secretos/datos/checkpoints, validación Pydantic de configs y conteo matemático exacto (`7,407,872` Micro y `10,621,184` Small). | `uv run pytest -v` | Implementado (Fase 01) |
| **02** | `tests/test_tokenizer.py` | `vocab_size == 16,384`, 0 `[UNK]`, round-trip lossless ES/EN (`áéíóúüñ¿¡`, 210 casos), integridad de 16 tokens especiales ChatML, `format_chat`, SHA-256 y contrato del artefacto congelado `CIRYN-Tok-v1`. | `uv run pytest -v` | **Implementado y aprobado (20/20)** |
| **03** | `tests/test_data_pipeline.py` | Normalización NFC + `\u2028`/`\u2029`, filtrado ES/EN, anti-OCR, deduplicación exacta y MinHash, filtro PII/Luhn, cero contaminación `train` vs `val/test`, rangos `uint16` y contrato real de `dataset_v1` (`>=220M` tokens). | `uv run pytest -v` | **Implementado y aprobado (29/29)** |
| **04** | `tests/test_model.py` | Dimensiones `(B, T, V)`, conteo exacto de parámetros en 4 perfiles (`Micro/Small/Plus/Exp`), **invarianza causal estricta (`0.0`)** MHA/GQA, paridad KV-cache (`atol=1e-5`, 1-tok y bloques), Weight Tying + `.safetensors` SHA-256, `ignore_index=-100`, gradientes finitos. | `uv run pytest -v` | **Implementado y aprobado (40/40)** |
| **05** | `tests/test_training.py`, `tests/test_config.py`, `tests/test_environment.py` | Curva exacta Cosine Warmup LR, agrupación `AdamW` (2D decay / 1D `RMSNorm` sin decay y deduplicación Weight Tying), overfit controlado (`< 0.25`), equivalencia `grad_accum` (`atol=1e-5`), **reanudación exacta bit-a-bit (`atol=1e-6`)**, detección de corrupción de 1 byte SHA-256 (`.safetensors` y `trainer_state.pt`), rotación `keep_last_k` protegiendo `best/` e hitos, y validación de `TrainConfig`. | `uv run pytest -v` | **Implementado y aprobado (49/49)** |
| **07** | `tests/test_evaluation.py`, `tests/test_config.py`, `tests/test_environment.py` | Cálculo matemático exacto de PPL sobre distribución uniforme ($\ln(V)$) y logits confiados, `rep-n`/`distinct-n` exactos, modo `eval()` determinista sin gradientes ni alteración de pesos, brecha bilingüe, `repetition_penalty`, muestreo determinista, paridad KV-cache en `generate_text` y validación de `EvalConfig`. | `uv run pytest -v` | **Implementado y aprobado (57/57)** |
| **08** | `tests/test_sft.py`, `tests/test_environment.py` | Enmascaramiento exacto `ignore_index=-100` en sistema/usuario/cabeceras, gradiente activo únicamente en `<|assistant|>` + `<|im_end|>`, truncamiento seguro multi-turno `<=512`, padding dinámico `collate_sft_batch`, esquema `SFTConfig`, sobreajuste SFT controlado con pérdida decreciente, replay opcional y verificador `evaluate_chat_suite`. | `uv run pytest -v` | **Implementado y aprobado (63/63)** |
| **09** | `tests/test_inference.py`, `tests/test_api.py` | Paridad exacta KV-cache (`atol=1e-5`), determinismo greedy y con semilla, CTRL `repetition_penalty` + `no_repeat_ngram_size=4`, parada `<|im_end|>`/`<|eos|>`/`length`/cancelación, streaming incremental UTF-8 multibyte ES sin `\ufffd`, recorte seguro `<= 512`, corrupción SHA-256 1 byte, endpoints FastAPI (`/health`, `/model/info`, `/v1/chat` JSON y SSE), rechazo `422`, protección concurrencia `429` y resistencia (`20` CI + `100` reales en `EXP-09-INFER-BENCH-001`). | `uv run pytest -v` | **Implementado y aprobado (77/77)** |
| **10** | `frontend/tests/cirynApi.test.ts`, `frontend/tests/storage.test.ts`, build + E2E | `node --test` (`6/6`: SSE UTF-8 partido, `429`/`503`/offline/`AbortController`, CRUD + recuperación JSON corrupto `localStorage`), `tsc --noEmit` (`0`), `npm run lint` (`0`), `npm run build` (`19.5 kB` / `122 kB` First Load JS) y E2E en vivo FastAPI + `next start` (`570.7 MB` RAM combinada). | `npm run test && npm run typecheck && npm run lint && npm run build` | **Implementado y aprobado (6/6 + E2E + 77/77 Py)** |
| **11** | `scripts/audit_beta_release.py`, `e2e_beta_verification.json`, regresión completa | Integridad SHA-256 local de todos los releases + tokenizador, escaneo de seguridad sobre `322` rutas históricas Git (`0` secretos/binarios), cobertura `20/20` docs, descarga física SHA-256 desde Google Drive (`3/3`), evaluación producción `80` prompts (`im_end 92.5%`, `rep-4 0.00%`, `123.0 tok/s`), CLI + API SSE + Web Studio E2E en vivo sirviendo `CIRYN-1-small-v1.0.0-beta` (`571.2 MB` RAM), sintaxis `start_ciryn.ps1`, `77/77` `pytest` + `6/6` frontend. | `uv run python scripts/audit_beta_release.py` + `uv run pytest -v` + `npm run build` | **Certificado `BETA_APPROVED` (4/4 §30.2)** |
| **12** | `tests/test_inference.py`, `tests/test_api.py`, `frontend/tests/*`, `EXP-12-DECODE-CALIB-001` | Matemática y salvaguardas de `apply_min_p_filter` (`min_p=0.0/0.2/1.0`, cero `NaN`), paridad exacta (`atol=1e-5`, `60/60`) e inmutabilidad (`20` turnos) del caché KV de `system_prompt`, validación `422` de `min_p` en FastAPI, migración transparente `localStorage` sin `min_p`, `next build` (`19.6 kB` / `122 kB`) y E2E en vivo (`576.8 MB` RAM combinada). | `uv run pytest -v` + `npm run test && npm run build` | **Implementado y aprobado (79/79 Py + 6/6 Front + E2E)** |
| **13** | `tests/test_training.py`, `tests/test_data_pipeline.py`, `EXP-13-ANNEAL-DATA/SMALL/EVAL-001` | Contrato `anneal_v1` (`shard_num>=2`, `>=30M` tokens, `0` solapamiento), carga inmutable `--init-from-release` con verificación SHA-256 y rechazo de corrupción de 1 byte, `eval_tokenized_dir` congelado, arranque aislado 1 paso (`val_es=3.8136`/`val_en=3.9904` idénticos a Alpha), corrida `1,220` pasos (`0` NaN, pico `1,022.6 MB` RSS), puerta comparativa `test_es`/`test_en` (`KEEP_V0_5_0_ALPHA`) y respaldo físico SHA-256 en Drive. | `uv run pytest -v` + `scripts/evaluate_anneal.py --backup-drive` | **Implementado y cerrado (81/81 Py + Puerta `KEEP_V0_5_0_ALPHA`)** |
| **14** | `tests/test_evaluation.py`, `tests/test_sft.py`, `EXP-14-SFT-DATA/V2/EVAL-SFT2-FINAL` | Contrato `CIRYN-Eval-Factual-RAG-v1` (40 prompts, `0` overlap con `chat_eval_v1` y `data_curated/`), precisión del detector `is_abstention_response` (`300/300` TP, `0/440` FP sin colisión reflexiva ES `"no se "`), `detect_false_refusals`, plantilla compartida `[Contexto local]` + enmascaramiento exacto `-100` en `sft_dataset.py`, Model Soup convexo con paridad de recarga y evaluación comparativa oficial `v1.0.0-beta` vs **`CIRYN-1-small-v0.8.3-sft2`** + respaldo físico SHA-256 en Drive. | `uv run pytest -v` + `scripts/evaluate_factual.py --backup-drive` | **Implementado y aprobado (84/84 Py + `v0.8.3-sft2` respaldado)** |

---

## 3. Controles obligatorios de calidad estática

Antes de cada commit y cierre de fase:
1. `uv run ruff check src tests scripts` (0 errores de estilo, imports o bugs estáticos).
2. `uv run mypy src` (tipado estricto con `disallow_untyped_defs = true`).
3. `uv run pytest -v` (100% pruebas verdes).
4. Revisión manual de `git status` y `git diff --staged` (cero secretos o archivos pesados).
