# REGISTRO DE VERSIONES, CAMBIOS Y POLÍTICA DE VERSIONADO — CIRYN-1
## Documento Obligatorio #20 — `Documentacion/10_Versiones_y_Cambios/`

---

## 1. Política de Versionado del Modelo (Regla 17)

El formato oficial de identificación de versiones de **CIRYN-1** es:

`CIRYN-1-<variante>-v<MAJOR>.<MINOR>.<PATCH>-<etapa>`

### 1.1. Variantes definidas
- `micro`: 7.41M parámetros ($L=4, d=256, T=256, V=16{,}384$) — desarrollo, pruebas de humo y depuración.
- `small`: 10.62M parámetros ($L=8, d=256, T=512, V=16{,}384$) — perfil objetivo en CPU local.
- `plus`: 18.88M parámetros ($L=8, d=384, n_{kv}=2, T=512, V=16{,}384$) — límite experimental CPU / GPU ligera.
- `exp`: 42.22M parámetros ($L=12, d=512, n_{kv}=2, T=1{,}024, V=16{,}384$) — escalamiento GPU futura.

### 1.2. Etapas y requisitos técnicos (Regla 17)
- `plan`: Documentación y especificaciones sin pesos entrenados.
- `dev`: Prototipos de código, pruebas de humo o checkpoints parciales sin evaluación completa.
- `exp`: Experimentos alternativos o ablaciones registradas bajo un `EXP-ID`.
- `alpha`: Modelo base entrenado desde cero que supera el 100% de los criterios Alpha (Sección 30.1 del Plan Maestro: ≥100M tokens, descenso verificado de PPL en `test_es` y `test_en`, `.safetensors` + SHA-256 + backup externo).
- `beta`: Sistema completo (pretraining + SFT + inferencia local + aplicación + 20 documentos + evaluación `CIRYN-Eval-Chat-v1`) que supera el 100% de los criterios Beta (Sección 30.2 del Plan Maestro).
- `stable`: Reservada únicamente si una versión futura supera criterios ampliados de producción definidos en un ADR posterior.

### 1.3. Reglas de trazabilidad inmutable
Toda versión publicada del modelo debe enlazar explícitamente a:
1. Commit Git del código.
2. Archivo de configuración exacto (`config.yaml`).
3. Versión y hash SHA-256 del tokenizador (`CIRYN-Tok-v1`).
4. Versión y manifiesto del dataset (`dataset_v1`, `sft_v1`).
5. `EXP-ID` de entrenamiento y `EXP-ID` de evaluación.
6. Hash SHA-256 del archivo `.safetensors` y ubicación de su copia de respaldo externa (Regla 18).
7. Nunca sobrescribir pesos de una versión anterior sin preservar su copia recuperable.

---

## 2. Historial de Cambios (Changelog)

### `[0.2-dev]` — 2026-12-19 (Fase 16: Estabilización Multi-OS y CI — rama `features`)
- **Añadido:** CI en Linux y Windows (`.github/workflows/ci.yml`), `metadata.json` con `git_dirty` en cada experimento y `--require-clean-git` en `scripts/train.py` para corridas oficiales.
- **Cambiado:** verificación SHA-256 tolerante a LF/CRLF en archivos de texto (`ADR-010`), escritura en LF, dependencias de datos opcionales y pruebas compatibles con Python `>= 3.11` y CUDA.
- **Seguridad:** `.gitignore` bloquea `kaggle.json`, tokens y cualquier `.env` que no sea plantilla.
- **Sin cambios:** pesos, tokenizador y releases anteriores.

### `[1.1.0-beta]` — 2026-12-01 (Fase 15: Mini-RAG Local SQLite FTS5/BM25 y Certificación `CIRYN-1-small-v1.1.0-beta`)
- **Estado:** **Puerta oficial de extensión CPU `v1.1.0-beta` (§30.3) CERTIFICADA (`V1_1_BETA_CERTIFIED`, con autorización humana explícita Opción A)**; release **`CIRYN-1-small-v1.1.0-beta`** promovido inmutablemente desde `CIRYN-1-small-v0.8.3-sft2` (`42,492,232` B, `SHA-256 451c91e4302b0ac9eb1c47346f7865a6380f513e899e60d174803571c1d646cd`, 6/6 releases previos intactos), activado por defecto en `configs/infer/default.yaml` (`rag_enabled_default: true`), respaldado físicamente con SHA-256 verificado en Google Drive (`05_Releases_Safetensors/CIRYN-1-small-v1.1.0-beta/`, `model ID: 1SvRLmM3kOKdoequH_tI0VKg15hHp0cd6`), verificado E2E en vivo (`587.05 MB` RAM combinada) y etiquetado con el tag anotado **`v1.1.0-beta`** en GitHub.
- **Añadido y certificado (`ADR-009`):**
  - Paquete 100 % local y offline `src/ciryn/rag/` (`normalizer.py`, `store.py`, `retriever.py`, `ingest.py`) sobre SQLite `3.45.1` FTS5 + `bm25(documents_fts, 4.0, 1.0)`, compuerta anti-ruido (omisión de saludos/chat casual/`language_switch`/memoria personal, cobertura real sobre `query_terms`, anclaje en título y consistencia de años de 4 dígitos), presupuesto `<= 140` tokens y CLI `uv run ciryn-rag-index` para `data/rag/user_docs/*.{md,txt}`.
  - Base local `data/rag/ciryn_kb_v1.sqlite` (`EXP-15-RAG-INDEX-001`, gitignored, `16.41 MB`, **`25,272` fichas**, SHA-256 `d2bca1ed...`): `12,500` Wikipedia ES + `12,500` Wikipedia EN (`CC BY-SA 4.0 / GFDL`) + `230` fichas declarativas ES/EN (`data_curated/ciryn_world_reference_es_en.jsonl`) + `42` fragmentos de documentación CIRYN-1; latencia `p50 = 1.60 ms`, **`p95 = 3.52 ms`**; manifiesto respaldado en Drive `02_Dataset_Manifests/` (`1AHscKQT...`).
  - Decodificación RAG fundamentada (`INC-022`): `penalize_prompt = False` automático ante `[Contexto local]` / `[Local context]` y prefijo BPE-exacto sin espacio final (`"Según el contexto:"` / `"Based on the context:"`) en `generator.py`, FastAPI (`app.py`, `event: sources` antes de `delta`, `GET /model/info` `rag`) y CLI (`cli.py`, `--rag`/`--no-rag`, `/rag on|off|status`).
  - **CIRYN-1 Studio (`frontend/`):** Toggle **Conocimiento local (RAG)** encendido por defecto, selector `Top-k` (`1 / 2 / 3`), indicador de estado `ciryn_kb_v1.sqlite` en Inspector, píldora `RAG ON/OFF` en el compositor y tarjeta colapsable `SourcesDisclosure` por turno (`6/6` tests, `0` `tsc`/`eslint`, `next build` `/` `23.2 kB` / `126 kB`).
  - Certificación oficial `EXP-15-EVAL-V1_1-FINAL` (`v1.0.0-beta` → `v1.1.0-beta` RAG ON): **precisión factual combinada `20.0 % → 85.0 %`** (`basic_world_facts = 80.0 %` [`100 %` ES / `60 %` EN], `extractive = 90.0 %`), `language_switch_strict = 100.0 %`, `im_end = 100.0 %`, `rep-4 = 0.00 %`, `false_ref = 8.0 %`, `test_es/en PPL = 56.11 / 63.75` (`drift = +0.1708 <= 0.35`), latencia `p95 = 6.24 ms`, `100/100` estabilidad (`117.94 tok/s`, TTFT `13.17 ms`), abstención sin RAG `0.0 % → 50.0 %` (documentada transparentemente por Regla 16), `0` secretos/binarios/`.sqlite` en `382` rutas Git, `20/20` docs y `91/91` `pytest` + `0` `ruff`/`mypy`.
  - Documentación cerrada: `REGISTRO_INCIDENCIAS_FASE_15.md` (`INC-022`), `INFORME_CIERRE_FASE_15.md`, actualización de `ADRS_EXTENSION_V1_1.md`, Docs #12, #13, #14, #16, #18 (`MODEL_CARD_CIRYN_1.md`), #19, #20, `AUDITORIA_FINAL_BETA.md` (§7 / §30.3), `README.md` y `AGENTS.md`.

### `[1.1.0-dev.14]` — 2026-12-01 (Fase 14: SFT v2 Extractivo, Abstención Honesta y `language_switch` — `CIRYN-1-small-v0.8.3-sft2`)
- **Estado:** Fase 14 completada, evaluada y respaldada (`84/84` `pytest`, `0` `ruff`/`mypy`, `3` corridas SFT v2 + Model Soup convexo en la misma trayectoria con `0` NaN, `v0.5.0-alpha` y `v1.0.0-beta` verificados intactos, **`CIRYN-1-small-v0.8.3-sft2`** respaldado con verificación física SHA-256 en Google Drive `04_Checkpoints_SFT/CIRYN-1-small-v0.8.3-sft2/`). Conforme a la autorización humana, `configs/infer/default.yaml` mantiene `CIRYN-1-small-v1.0.0-beta` como release activo por defecto hasta integrar el Mini-RAG local y certificar `v1.1.0-beta` en Fase 15.
- **Añadido y verificado (`ADR-008`):**
  - Contrato compartido `[Contexto local] ... [/Contexto local]` / `[Local context] ... [/Local context]` (`format_rag_context_prompt`) en `src/ciryn/inference/chat_manager.py` para Fase 14 y Fase 15.
  - Suite congelada `CIRYN-Eval-Factual-RAG-v1` (`configs/eval/factual_rag_eval_v1.yaml`, 40 prompts ES/EN en 4 categorías, `0` overlap) y evaluador `src/ciryn/evaluation/factual_eval.py` + `scripts/evaluate_factual.py` (incluyendo `is_abstention_response` sin colisiones reflexivas ES y `detect_false_refusals`).
  - Dos micro-corpora curados versionados en Git (`0` overlap): `data_curated/ciryn_abstention_es_en.jsonl` (`300` pares) y `data_curated/ciryn_basics_and_switch_es_en.jsonl` (`440` pares).
  - Pipeline `scripts/prepare_sft_v2.py` (migrado a 4 fuentes QA Parquet nativas licenciadas tras `INC-020`: `CarPeAs/squad-es-v2-1-filtrado`, `AdaMLLab/mlqa_repaired`, `google/xquad`, `rajpurkar/squad_v2` + `sft_v1_stage2` con filtrado automático de 12 solapamientos legacy; `EXP-14-SFT-DATA-001..003`).
  - Entrenamientos `EXP-14-SFT-V2-001..003` (`configs/sft/sft_small_v2{,_c2,_c3}.yaml`) y herramienta de interpolación reproducible `scripts/merge_sft2_soup.py` → release ganador **`CIRYN-1-small-v0.8.3-sft2`** (`42,492,232` B, `SHA-256 451c91e4...`, Drive `ID: 10eY8ejk0DMLjyYeQ4SrNhmU61mt4nDUd`).
  - Evaluación oficial `EXP-14-EVAL-SFT2-FINAL` (`v1.0.0-beta` → `v0.8.3-sft2`): **`extractive 20 % → 80 %`** (`100 %` ES, `4×`), **`language_switch_strict 10 % → 100 %`** (`10×`; chat `30 % → 90 %`), **`im_end 96.25 % → 100 %`**, **`rep-4 0.00 %`**, **`false_ref 8.0 %`** (`< 10 %`), **`test_es/en PPL 61.36/69.16 → 56.11/63.75`** (`drift +0.1708 <= 0.35`), **`abstention 0 % → 50 %`** (6/7 puertas superadas; 1 prompt bajo umbral nominal `60 %`, frontera de Pareto documentada con total transparencia para Fase 15).
  - Documentación cerrada: `REPORTE_EVALUACION_SFT_V2.md`, `REGISTRO_INCIDENCIAS_FASE_14.md` (`INC-020`, `INC-021`), actualización de Docs #7, #11, #14, #19, #20, `ADRS_EXTENSION_V1_1.md`, `AGENTS.md` e `INFORME_CIERRE_FASE_14.md`.

### `[1.1.0-dev.13]` — 2026-12-01 (Fase 13: Enfriamiento Educativo *Mid-Training Annealing* — Puerta `KEEP_V0_5_0_ALPHA`)
- **Estado:** Fase 13 completada y auditada (`81/81` `pytest`, `0` `ruff`/`mypy`, `3/3` sesiones `.bat` hasta `1,220/1,220` pasos = `39.98M` tokens en `6.40 h`, `0` NaN, pico `1,022.6 MB` RSS). **Puerta estricta de promoción `ADR-007` ejecutada con veredicto `KEEP_V0_5_0_ALPHA`**: `v0.5.0-alpha` y `v1.0.0-beta` preservados 100 % intactos sin regresiones, y `v0.7.0-anneal` archivado con respaldo físico SHA-256 verificado en Google Drive (`03_Checkpoints_Pretraining/EXP-13-ANNEAL-SMALL-001/`).
- **Añadido y verificado (`ADR-007`):**
  - Selección nativa de shards Parquet (`shard_num`, `shard_index`) y salto exacto `itertools.islice` en `src/ciryn/config/schema.py` y `src/ciryn/data/ingest.py` (resolución de `INC-019` ante truncamiento de `datasets==4.8.5` `skip(N)`).
  - Inicialización inmutable desde release `.safetensors` verificado por SHA-256 (`--init-from-release`) y directorio de validación congelado separado (`eval_tokenized_dir`) en `scripts/train.py`.
  - Corpus educativo fresco `anneal_v1` (`EXP-13-ANNEAL-DATA-001`, `configs/data/anneal_v1.yaml`, `scripts/build_anneal_dataset.py`): **`43,765,666` tokens** (`55.91% ES / 44.09% EN`), `0` duplicados exactos vs `dataset_v1`, `246` descartes por 13-gramas y **`0` solapamiento restante**.
  - Controlador y lanzadores `.bat` de 1 clic para sesiones seguras (`scripts/phase13_control.py`, `control_entrenamiento/*FASE13.bat`), config `configs/train/anneal_small_v1.yaml` y evaluador comparativo `scripts/evaluate_anneal.py`.
  - Evaluación oficial `EXP-13-ANNEAL-EVAL-001` (`512` bloques `test_es`/`test_en` + `20` prompts): `v0.5.0-alpha` (`47.43 / 53.58` PPL, `rep-2 7.64%`) superó a `v0.7.0-anneal` (`48.71 / 53.88` PPL, `rep-2 12.86%`, SHA-256 `50a329fd...`, Drive `ID: 15b-qvHYjITER7jt6tYUUqlxqw6YtJyjh`) por *re-heating* con `AdamW` frío + desplazamiento hacia plantillas de Wikipedia ES en `10.62M` parámetros → **`v0.5.0-alpha` mantenido como base de Fase 14**.
  - Documentación cerrada: `REGISTRO_INCIDENCIAS_FASE_13.md` (`INC-019`), actualización de `ADRS_EXTENSION_V1_1.md`, Docs #7, #14, #19, #20, `AGENTS.md` e `INFORME_CIERRE_FASE_13.md`.

### `[1.1.0-dev.12]` — 2026-12-01 (Fase 12: Optimización de Decodificación `min_p` y Caché KV de Sistema)
- **Estado:** Fase 12 completada y verificada (`79/79` `pytest`, `0` `ruff`/`mypy`, `6/6` frontend `node --test`, `0` `tsc`/`eslint`, `next build` `19.6 kB` / `122 kB`, E2E en vivo `576.83 MB` RAM combinada); pesos `CIRYN-1-small-v1.0.0-beta` preservados 100 % intactos.
- **Añadido y calibrado (`ADR-006`):**
  - Filtro probabilístico `apply_min_p_filter` en `src/ciryn/inference/sampling.py` (única fuente de verdad compartida entre CLI, API y evaluación) y soporte retrocompatible `min_p` en `GenerationParams`, `InferenceConfig`, `ciryn-chat` (`--min-p`, `/set min_p`), `POST /v1/chat` y `GET /model/info`.
  - Caché KV in-memory del prefijo `system_prompt` (`use_prefix_cache = true`, precalentamiento automático ES/EN en `lifespan` de FastAPI en `31.69 ms`, prefill único en frío con extracción causal): **`60/60` paridad exacta** y reducción de TTFT medio de **`-27.98 %`** (`18.24 → 13.14 ms`).
  - Calibración empírica `scripts/calibrate_decoding.py` (`EXP-12-DECODE-CALIB-001`): perfil ganador `minp_balanced_045` (`T=0.45, top_k=20, top_p=0.85, min_p=0.08`) adoptado en `configs/infer/default.yaml` y `frontend/src/lib/storage.ts` (`im_end 92.50% → 96.25%`, `language_match 88.75% → 90.00%`, `keyword_hit 30.0% → 40.0%`, `rep-4 = 0.00%`, anomalías en control `-75%`).
  - Control deslizante `Min-p` en `InspectorPanel.tsx` de **CIRYN-1 Studio** con migración transparente de preferencias previas en `localStorage`.
  - Actualización de `ADRS_EXTENSION_V1_1.md` (`ADR-006`–`ADR-009` aprobados), Docs #12, #13, #14, #19, #20, `AGENTS.md` e `INFORME_CIERRE_FASE_12.md`.

### `[1.1.0-plan]` — 2026-12-01 (Planificación Formal de Extensión CPU: Fases 12 a 15 — `CIRYN-1 v1.1.0-beta`)
- **Estado:** Planificación completada bajo Reglas 3, 5, 6 y 20 — **Pendiente de aprobación humana** (cero código modificado, cero descargas y cero entrenamientos ejecutados).
- **Añadido:**
  - `Fases de implementacion/00_Plan_Maestro/ANEXO_V1_1_MEJORAS_CPU.md`: Anexo formal al Plan Maestro con arquitectura de mejoras CPU sin GPU, diagrama Mermaid de dependencias y Puerta de Certificación `v1.1.0-beta` (§30.3, `5/5` criterios).
  - `Documentacion/08_Decisiones_Tecnicas/ADRS_EXTENSION_V1_1.md`: Propuestas `ADR-006` (`min_p` + caché KV de sistema), `ADR-007` (*Mid-Training Annealing* educativo `~40M` tok), `ADR-008` (`SFT v2` extractivo + abstención + `language_switch`) y `ADR-009` (Mini-RAG local SQLite FTS5/BM25 sin modelos externos).
  - Planes individuales de 18 apartados (Regla 3): `12_Optimizacion_Inferencia/PLAN_FASE_12_OPTIMIZACION_INFERENCIA.md`, `13_Annealing_Educativo/PLAN_FASE_13_ANNEALING_EDUCATIVO.md`, `14_SFT_v2_Extractivo_Abstencion/PLAN_FASE_14_SFT_V2.md` y `15_Mini_RAG_y_Beta_v1_1/PLAN_FASE_15_MINI_RAG_BETA_V1_1.md`.
  - Actualización de memoria viva en `AGENTS.md`.

### `[1.0.0-beta]` — 2026-12-01 (Fase 11: Integración Final, Auditoría Integral y Certificación `CIRYN-1 Beta`)
- **Estado:** **Puerta oficial `CIRYN-1 Beta` (§30.2) APROBADA (`4/4` criterios — `BETA_APPROVED`)**; release **`CIRYN-1-small-v1.0.0-beta`** promovido, verificado en vivo (CLI + FastAPI SSE + `CIRYN-1 Studio`), respaldado y comprobado por SHA-256 físico en Google Drive (`05_Releases_Safetensors/CIRYN-1-small-v1.0.0-beta/`), y etiquetado con el tag anotado **`v1.0.0-beta`** en GitHub.
- **Añadido y certificado:**
  - Script reproducible de auditoría integral `scripts/audit_beta_release.py` (`EXP-11-EVAL-BETA-FINAL`): `20/20` documentos obligatorios, `0` secretos y `0` artefactos prohibidos en `322` rutas históricas de Git, `3/3` descargas físicas SHA-256 desde Google Drive, y evaluación consolidada de producción (`no_repeat_ngram_size = 4`: **`im_end = 92.50%`**, **`rep-4 = 0.00%`** en las 8 categorías, `rep-2 = 2.96%`, `distinct-2 = 97.04%`, `123.02 tok/s`, `test_es/en PPL 60.60 / 68.14`, drift `+0.2426` nats).
  - Release inmutable **`CIRYN-1-small-v1.0.0-beta`** (`42,492,304` B, SHA-256 `4098affbec386f84f5b843f8561b480611e257a26da048666b71a2fb519d9869`, paridad tensorial exacta con `v0.6.1-sft`, preservando intactas todas las versiones previas `v0.5.0-pretrain`, `v0.5.0-alpha`, `v0.6.0-sft`, `v0.6.1-sft`), respaldado en Drive (`folder_id: 16m6R9kyfU9OUXQXLhOdwxFInqVNO6Etv`, `model.safetensors ID: 1vXvpeNtQ09na9WSKg6boCe_D7QWxtzKf`).
  - Lanzador de 1 comando para Windows PowerShell `scripts/start_ciryn.ps1` (levanta API + `CIRYN-1 Studio` y abre `http://127.0.0.1:3000`).
  - Configuración por defecto actualizada a `CIRYN-1-small-v1.0.0-beta` (`configs/base.yaml`, `configs/infer/default.yaml`, `src/ciryn/config/schema.py`, fallback UI en `frontend/`), validada con regresión completa (`77/77` `pytest`, `0` `ruff`/`mypy`, `6/6` frontend `node --test`, `0` `tsc`/`eslint`, `next build` y E2E Beta en vivo con `571.22 MB` RAM combinada).
  - Documentación final cerrada: `AUDITORIA_FINAL_BETA.md`, `MODEL_CARD_CIRYN_1.md` (#18 final `1.0.0-beta`), cierre de #1/#2/#3, #14, #15, #16, #17, #19, #20, `README.md`, `AGENTS.md` e `INFORME_CIERRE_FASE_11.md`.

### `[0.10.0-app]` — 2026-12-01 (Fase 10: Aplicación Conversacional Local — CIRYN-1 Studio Next.js)
- **Estado:** Fase 10 completada, compilada y verificada E2E en vivo (`npm run test` `6/6`, `tsc --noEmit` `0`, `npm run lint` `0`, `next build` `19.5 kB` / `122 kB` First Load JS, `77/77` Python `pytest`, RAM combinada FastAPI + `next start` = **`570.7 MB`**).
- **Añadido:**
  - Sistema de diseño semántico estilo Google Stitch `frontend/DESIGN.md` (*Architectural Dark Studio* `#0E1116` + acento único Teal `#2FB3A4` con conmutador a tema Claro `#F7F7F5`, `Geist` + `Geist Mono`, `@phosphor-icons/react`).
  - Aplicación aislada `frontend/` en Next.js `15.5` App Router + React `19` + TypeScript `strict: true` + Tailwind CSS v4: `src/lib/types.ts`, `src/lib/cirynApi.ts` (streaming SSE + `AbortController` + manejo tipado de `429`/`503`/offline), `src/lib/storage.ts` (`localStorage` versionado con CRUD, recuperación ante corrupción y exportación Markdown/JSON), y componentes `Sidebar.tsx`, `ChatWorkspace.tsx`, `InspectorPanel.tsx`, `CirynApp.tsx`.
  - Pruebas unitarias nativas `frontend/tests/cirynApi.test.ts` y `frontend/tests/storage.test.ts` (`6/6`), lanzador local unificado `scripts/start_ciryn_local.py`.
  - Corrección de `INC-018` en `src/ciryn/api/app.py` (`anyio.CancelScope(shield=True)` garantizando la liberación inmediata del candado CPU tras cancelar un stream SSE con `AbortController`).
  - Documento Obligatorio #13 (`ARQUITECTURA_APLICACION.md`), `REGISTRO_INCIDENCIAS_FASE_10.md`, actualización de #14, #16, `AGENTS.md` e `INFORME_CIERRE_FASE_10.md`.

### `[0.9.0-infer]` — 2026-12-01 (Fase 09: Motor de Inferencia Local, CLI `ciryn-chat` y API FastAPI SSE)
- **Estado:** Fase 09 completada y verificada (`77/77` tests `pytest`, `ruff` y `mypy` 0 errores en 50 archivos, `EXP-09-INFER-BENCH-001` con `100/100` generaciones sin fugas, verificación en vivo CLI + API en `127.0.0.1:8000`).
- **Añadido:**
  - Dependencias `api` (`fastapi==0.165.0`, `uvicorn==0.54.0`, `sse-starlette==3.7.1`, `httpx==0.29.0`) instaladas en `.venv`/`uv.lock` y entrypoints `ciryn-chat` y `ciryn-api` en `pyproject.toml`.
  - Esquema `InferenceConfig` en `src/ciryn/config/schema.py` y perfil oficial `configs/infer/default.yaml` (`CIRYN-1-small-v0.6.1-sft`, `no_repeat_ngram_size = 4`, `127.0.0.1:8000`, CORS para `localhost:3000`).
  - Motor agnóstico `src/ciryn/inference/` (`loader.py` zero-pickle SHA-256, `sampling.py` como única fuente de verdad compartida con `ciryn.evaluation`, `chat_manager.py` con recorte seguro `<= 512`, `generator.py` con `torch.inference_mode()`, KV-cache, decodificación incremental UTF-8 libre de `\ufffd` y cancelación cooperativa, y `cli.py` + `scripts/chat_cli.py`).
  - Servidor FastAPI local `src/ciryn/api/` (`schemas.py`, `app.py`, `server.py`, `scripts/run_api.py`): `GET /health`, `GET /model/info`, `POST /v1/chat` (JSON + SSE no bloqueante con `Cache-Control: no-cache`, `X-Accel-Buffering: no`, cancelación `is_disconnected()` y semáforo `asyncio.Lock` devolviendo `429` ante concurrencia).
  - Pruebas `tests/test_inference.py` y `tests/test_api.py`, benchmark `scripts/benchmark_inference.py` (`EXP-09-INFER-BENCH-001`: `165.9 tok/s` KV-cache `2.37×`, `100/100` sin fugas `-2.22 MB`, decisión empírica `KEEP_FP32` sobre INT8 dinámico), Documento Obligatorio #12 (`ARQUITECTURA_INFERENCIA.md`), actualización de #14, #16, #19, `AGENTS.md` e `INFORME_CIERRE_FASE_09.md`.

### `[0.6.1-sft]` — 2026-12-01 (Fase 08: Ajuste Conversacional Bilingüe SFT — `CIRYN-1-small-v0.6.1-sft`)
- **Estado:** Fase 08 completada y verificada (`63/63` tests `pytest`, `ruff` y `mypy` sin errores); ambos releases SFT (`v0.6.0-sft` y ganador `v0.6.1-sft`) respaldados y verificados en Google Drive (`04_Checkpoints_SFT/`); `v0.5.0-alpha` preservado bit-a-bit intacto (Regla 17).
- **Añadido:**
  - Esquema `SFTConfig` en `src/ciryn/config/schema.py`, perfiles congelados `configs/sft/sft_small_v1.yaml` y `configs/sft/sft_small_v1_stage2.yaml`, y suite fija `configs/eval/chat_eval_v1.yaml` (`CIRYN-Eval-Chat-v1`: 80 prompts ES/EN en 8 categorías).
  - Micro-corpus propio curado `data_curated/ciryn_identity_es_en.jsonl` (`320` conversaciones ES/EN con `0` solapamiento frente a `CIRYN-Eval-Chat-v1`).
  - Módulos `src/ciryn/data/sft_dataset.py` (`CIRYN ChatML v1`, `loss_mask = -100`, padding dinámico y truncamiento seguro), `src/ciryn/training/sft_trainer.py` (`CIRYNSFTTrainer` con monitoreo anti-olvido y replay opcional), `src/ciryn/evaluation/chat_eval.py`, scripts `scripts/prepare_sft_data.py`, `scripts/prepare_sft_stage2.py`, `scripts/train_sft.py`, `scripts/evaluate_chat.py` y pruebas `tests/test_sft.py`.
  - Curaduría auditable `EXP-08-SFT-DATA-001` (`sft_v1`: `12,273` conv. train, `54.65% ES / 45.35% EN`, `0` fuga) y `EXP-08-SFT-DATA-002` (`sft_v1_stage2`: `8,411` conv. concisas, `0` fuga con `val`/`test`/`chat_eval`).
  - Entrenamiento Stage-1 `EXP-08-SFT-SMALL-001` (`CIRYN-1-small-v0.6.0-sft`, `val_sft_mean 3.6515 → 3.2567`, `im_end@96 = 66.25%` / `@256 = 91.25%`) y contingencia pre-autorizada Stage-2 + `15%` replay `EXP-08-SFT-SMALL-002` → release ganador **`CIRYN-1-small-v0.6.1-sft`** (`40.52 MB`, SHA-256 `12b864fa...`, Drive `1Rinevwb8-RLVnObY8Wazo9GndmHOmOrZ`): **`95.0%` cierre `<|im_end|>`** (`95% ES / 95% EN`), **`90.0%` idioma** (`language_switch 0% → 30%`), **`30.0%` `keyword_hit` (3×)**, **`rep-2 = 4.80%` (3.16× menor)**, **`distinct-2 = 95.19%`**, **`98.65 tok/s`**, `412.9 MB` RSS y drift controlado **`+0.2426` nats** en `test_es`/`test_en`.
  - `REPORTE_EVALUACION_SFT.md`, `REGISTRO_INCIDENCIAS_FASE_08.md`, actualización de Docs #7, #8, #11, #14, #18, #19, `AGENTS.md` e `INFORME_CIERRE_FASE_08.md`.

### `[0.5.0-alpha]` — 2026-11-30 (Fase 07: Evaluación Formal del Modelo Base y Certificación `CIRYN-1 Alpha`)
- **Estado:** Puerta oficial **CIRYN-1 Alpha APROBADA (`4/4` criterios §30.1)** con dictamen **`GO` para Fase 08 (SFT)**; `57/57` tests `pytest`, `ruff` y `mypy` verdes; release **`CIRYN-1-small-v0.5.0-alpha`** respaldado en Google Drive (`05_Releases_Safetensors/`) y sincronizado en GitHub.
- **Añadido:**
  - Esquema `EvalConfig` en `src/ciryn/config/schema.py` y perfil `configs/eval/base_eval.yaml` (20 prompts bilingües fijos + parámetros técnicos).
  - Paquete modular `src/ciryn/evaluation/` (`perplexity.py`, `generation_metrics.py`, `tech_bench.py`), CLI `scripts/evaluate_base.py` y suite matemática `tests/test_evaluation.py`.
  - Evaluación oficial `EXP-07-EVAL-BASE-001` sobre `test_es.bin` y `test_en.bin` nunca vistos: progresión `0M → 50M → 100M → 150M → 212M` cerrando en **`test_es PPL = 47.43` (`362.8×`)**, **`test_en PPL = 53.58` (`322.4×`)**, ratio `0.8853`, `100%` fidelidad de idioma, `rep-2 = 3.10%` en muestreo controlado, **`143.8 tok/s`** con KV-cache (`2.69×`), **`448.8 MB` RSS** y **`100/100`** generaciones seguidas sin fugas.
  - Release certificado **`CIRYN-1-small-v0.5.0-alpha`** (`40.52 MB`, SHA-256 `2fbc89cf...`, gitignored + Google Drive `1h-aQ3MYiiknWcbo30LbC-bDzLBejZYNE`).
  - Documentos obligatorios #11 (`PROTOCOLO_EVALUACION.md`), #18 (`MODEL_CARD_CIRYN_1.md` borrador Alpha), `REPORTE_EVALUACION_BASE.md` (con las 20 muestras sin editar), actualización de #14, #19, `AGENTS.md` e `INFORME_CIERRE_FASE_07.md`.

### `[0.6.0-pretrain]` — 2026-11-30 (Fase 06: Pretraining Formal 212M Tokens — `CIRYN-1-small-v0.5.0-pretrain`)
- **Estado:** Pretraining completado al 100% (`6,470 / 6,470` pasos = **`212,008,960` tokens** Chinchilla $20N$), verificado por SHA-256 y carga limpia `eval()`, `51/51` tests `pytest` + `ruff` + `mypy` verdes, respaldado en Google Drive (`03_Checkpoints_Pretraining/EXP-06-PRETRAIN-SMALL-001/`) y sincronizado en GitHub.
- **Añadido:**
  - Configuración congelada `configs/train/pretrain_small_v1.yaml` (`CIRYN-1-Small`, `B=2, T=512, grad_accum=32`, hitos `[1526, 3052, 4578, 6470]`).
  - Control seguro de sesiones en Windows (`src/ciryn/training/session_control.py`, `scripts/phase06_control.py`, `.gitattributes` y lanzadores de 1 clic en `control_entrenamiento/`).
  - Modelo base preentrenado **`CIRYN-1-small-v0.5.0-pretrain`** (`checkpoints/releases/CIRYN-1-small-v0.5.0-pretrain/model.safetensors`, `40.5 MB`, SHA-256 `405bc775...`, gitignored + respaldado en Drive ID `18ecs5OvW1quC7exvHf8aXbu8u5lz52iS`): **`val_es = 3.8136` (PPL `45.32`)**, **`val_en = 3.9904` (PPL `54.08`)**, **`val_mean = 3.9020` (PPL `49.50`)** en **`31.59 h`** netas (12 sesiones, pico `1,106.8 MB` RSS, `0` NaN).
  - Registros `experiments/EXP-06-PRETRAIN-SMALL-001/`, `REGISTRO_INCIDENCIAS_FASE_06.md` (`INC-011`, `INC-012`) e `INFORME_CIERRE_FASE_06.md`.

### `[0.5.0-train]` — 2026-11-28 (Fase 05: Motor de Entrenamiento, Humo 5M y Calibración Real CPU)
- **Estado:** Implementado, verificado (`49/49` tests `pytest`, `ruff`, `mypy`), calibrado en bucle completo con `AdamW` (`EXP-05-BENCH-SMALL`), probado en entrenamiento real de `5.005M` tokens con reanudación en vivo (`EXP-05-HUMO-MICRO`), respaldo de verificación en Google Drive (`06_Experiment_Archives/EXP-05-HUMO-MICRO/`) y sincronizado en GitHub.
- **Añadido:**
  - Esquema `TrainConfig` + validación cruzada `seq_len <= model.max_seq_len` en `src/ciryn/config/schema.py`; perfiles `configs/train/smoke_micro.yaml` y `configs/train/bench_small.yaml`.
  - Motor modular `src/ciryn/training/` (`dataset.py`, `optim.py`, `checkpoint.py`, `tracker.py`, `trainer.py`) con `MemmapDataset uint16`, `AdamW` (decay 2D / sin decay 1D + deduplicación Weight Tying), Cosine Warmup LR, acumulación de gradientes, recorte L2, checkpointing atómico dual (`.safetensors` + `trainer_state.pt` con 4 estados RNG y SHA-256), rotación `keep_last_k`, parada segura `SIGINT` y límites térmicos por sesión.
  - CLIs `scripts/train.py`, `scripts/benchmark_training.py` y suite `tests/test_training.py` (overfit `<0.25`, equivalencia `grad_accum`, reanudación exacta bit-a-bit, detección de corrupción de 1 byte, rotación protegiendo `best/` e hitos).
  - Resultados registrados `experiments/EXP-05-BENCH-SMALL/` (`Small B=2 accum=32 th=4`: **`1,525.2 tok/s`**, `116.4 GF/s`, `977.3 MB` RSS; 212M tokens ≈ **`~40.5 h`**) y `experiments/EXP-05-HUMO-MICRO/` (`Micro` 5.005M tokens: `val_es 9.75 -> 5.79` [PPL `328.4`], `val_en 9.76 -> 6.06` [PPL `428.6`], `2,589.1 tok/s`, `915.2 MB` RSS).
  - Documentos obligatorios #8 (`ESPECIFICACION_ENTRENAMIENTO.md`), #9 (`DISENO_PIPELINE_ENTRENAMIENTO.md`), #10 (`ESTRATEGIA_EXPERIMENTACION.md`), #17 (`MANUAL_ENTRENAMIENTO.md`), actualización #4 (`ESTUDIO_DE_VIABILIDAD_Y_HARDWARE.md`), #14, #19 e `INFORME_CIERRE_FASE_05.md`.

### `[0.4.0-model]` — 2026-11-28 (Fase 04: Arquitectura del Modelo `CIRYNTransformer`)
- **Estado:** Implementado desde cero en PyTorch puro, verificado matemáticamente (`40/40` tests `pytest`, `ruff`, `mypy`), perfilado en CPU real (`EXP-04-20261128-001`) y sincronizado en GitHub.
- **Añadido:**
  - Perfiles GQA de escalamiento `configs/model/plus_19m.yaml` (`18,880,896` params) y `configs/model/exp_42m.yaml` (`42,217,984` params).
  - Paquete modular `src/ciryn/model/` (`norm.py`, `rope.py`, `attention.py`, `ffn.py`, `transformer.py`) con RoPE, Pre-RMSNorm, SwiGLU, SDPA nativo MHA/GQA + 3 regímenes causales KV-cache, Weight Tying, inicialización escalada y serialización atómica `.safetensors`.
  - Suite matemática `tests/test_model.py`, micro-benchmark `scripts/benchmark_model.py` (`Small B=2 th=4`: `1,979.5 tok/s`, `151.06 GF/s`, `744.9 MB` RSS) y Documento Obligatorio #5 (`ARQUITECTURA_MODELO_CIRYN_1.md`).

### `[0.3.0-data]` — 2026-11-28 (Fase 03: Pipeline Auditable de Datos `dataset_v1`)
- **Estado:** Construido, descontaminado, verificado (`29/29` tests `pytest`, `ruff`, `mypy`), manifiestos respaldados en Google Drive (`CIRYN-1-Backups/02_Dataset_Manifests/`) y sincronizado en GitHub.
- **Añadido:**
  - Configuración `configs/data/pretrain_v1.yaml` y esquemas `DataPipelineConfig`, `DataSourceConfig`, `DataQualityConfig` y `DataDedupConfig` en `ciryn.config`.
  - Paquete completo `src/ciryn/data/` (`ingest.py`, `cleaning.py`, `language.py`, `pii.py`, `dedup.py`, `pack.py`), CLI reproducible `scripts/build_dataset.py` y pruebas `tests/test_data_pipeline.py`.
  - Corpus binario `dataset_v1` en `data/tokenized/v1/*.bin` (`np.uint16`, gitignored): `250,530,899` tokens totales (`train`: `230,015,443` tokens en `54.86% ES / 45.14% EN`; `val_es`: `5.06M`, `test_es`: `5.28M`, `val_en`: `5.10M`, `test_en`: `5.08M`; `0` contaminación verificada; `1.44 GB` disco).
  - Registros `experiments/EXP-03-MINI-CHECK/` y `experiments/EXP-03-20261128-001/`, Documento Obligatorio #7 (`ESTRATEGIA_Y_INVENTARIO_DATOS.md`), `REGISTRO_INCIDENCIAS_FASE_03.md` (`INC-008`, `INC-009`) e `INFORME_CIERRE_FASE_03.md`.

### `[0.2.0-tok]` — 2026-11-28 (Fase 02: Tokenizador Propio `CIRYN-Tok-v1`)
- **Estado:** Entrenado desde cero, verificado (`20/20` tests `pytest`, `ruff`, `mypy`), respaldado en Google Drive (`CIRYN-1-Backups/01_Tokenizer/`) y sincronizado en GitHub.
- **Añadido:**
  - Configuración `configs/tokenizer/bpe_16k_es_en.yaml` y esquemas `TokenizerConfig`/`TokenizerSourceConfig` en `ciryn.config`.
  - Módulo completo `src/ciryn/tokenizer/` (`sample.py`, `trainer.py`, `wrapper.py`, `metrics.py`), script reproducible `scripts/train_tokenizer.py` y pruebas `tests/test_tokenizer.py`.
  - Artefacto congelado `artifacts/tokenizer/ciryn_tok_v1/` (`tokenizer.json` 490.9 KB, SHA-256 `7ae9dbf6...`, `vocab_size=16,384`, 16 tokens especiales ChatML `0..15`, fertilidad ES `1.5304` / EN `1.5983`, `0 UNK`, `100.0%` round-trip en 210 casos).
  - Registro `experiments/EXP-02-20261128-001/` incluyendo comparativa empírica contra Unigram 16K (confirmando `ADR-002`).
  - Documentos obligatorios #6 (`ESPECIFICACION_TOKENIZADOR.md`), #19 (`REGISTRO_EXPERIMENTOS.md`), `MANIFIESTO_MUESTRA_TOKENIZER_V1.md`, `REGISTRO_INCIDENCIAS_FASE_02.md` e `INFORME_CIERRE_FASE_02.md`.

### `[0.1.0-env]` — 2026-11-28 (Fase 01: Preparación del Entorno)
- **Estado:** Verificado localmente (`16/16` tests `pytest`, `ruff`, `mypy` y `scripts/check_env.py` en verde) y sincronizado en GitHub (`eduardoevz/CIRYN-1`).
- **Migración y Gobernanza:**
  - Proyecto migrado fuera de OneDrive hacia `C:\Projects\CIRYN-1` (19/19 archivos con paridad SHA-256 verificada; `INC-002` resuelta).
  - Repositorio Git inicializado en `main` y repositorio privado creado en GitHub (`https://github.com/eduardoevz/CIRYN-1`; `INC-003` resuelta).
  - Aprobación humana registrada en `ADRS_FASE_00.md` (perfiles `CIRYN-1-Small` 10.62M y `CIRYN-1-Micro` 7.41M, fuentes `CC BY-SA` aceptadas, respaldo externo en Google Drive `CIRYN-1-Backups`).
- **Añadido:**
  - `.gitignore` estricto (Regla 12), `.env.example`, `.python-version` (`3.11`), `README.md`, `pyproject.toml` y `uv.lock` con PyTorch CPU `2.9.1+cpu` (AVX-512 + Intel MKL-DNN v3.7.1).
  - Configuraciones YAML en `configs/base.yaml`, `configs/model/micro_7m.yaml` y `configs/model/small_10m.yaml`.
  - Módulos tipados `src/ciryn/config/` (`schema.py`, `loader.py`), `src/ciryn/utils/` (`logging.py`, `seed.py`, `hardware.py`) y subpaquetes base para Fases 02–09.
  - Diagnóstico ejecutable `scripts/check_env.py` y pruebas automatizadas `tests/test_environment.py` y `tests/test_config.py`.
  - Documentos obligatorios #14 (`PLAN_DE_PRUEBAS.md`), #15 (`GESTION_DE_RIESGOS.md`), #16 (`MANUAL_INSTALACION.md`) e `INFORME_CIERRE_FASE_01.md`.

### `[0.0.0-plan]` — 2026-11-28 (Fase 0: Investigación y Planificación)
- **Estado:** Pendiente de aprobación humana; repositorio Git aún no inicializado (ver `INC-003`).
- **Añadido:**
  - `Documentacion/00_Gobierno_del_Proyecto/REGLAMENTO_GENERAL_DE_DESARROLLO.md`: Reglamento General obligatorio (20 reglas).
  - `Documentacion/00_Gobierno_del_Proyecto/PROJECT_CHARTER_Y_VISION.md`: Project Charter, Visión y Requisitos RF/RNF (Docs #1, #2, #3).
  - `Documentacion/02_Investigacion/ESTUDIO_DE_VIABILIDAD_Y_HARDWARE.md`: Auditoría real de hardware y viabilidad en CPU (Doc #4).
  - `Documentacion/08_Decisiones_Tecnicas/ADRS_FASE_00.md`: Decisiones arquitectónicas iniciales (`ADR-001` a `ADR-005`).
  - `Documentacion/07_Registro_de_Incidencias/REGISTRO_INCIDENCIAS_FASE_00.md`: Incidencias y contradicciones detectadas (`INC-001` a `INC-005`).
  - `Fases de implementacion/00_Plan_Maestro/PLAN_MAESTRO_CIRYN_1.md`: Plan Maestro de Implementación de CIRYN-1 (31 secciones, 6 diagramas Mermaid).
  - `Fases de implementacion/01..11/`: Planes preliminares individuales para las Fases 01 a 11 (18 apartados obligatorios de Regla 3 cada uno).
  - `Documentacion/09_Informes_de_Fases/INFORME_CIERRE_FASE_00.md`: Informe de cierre de Fase 0 para revisión humana.
- **No modificado / No ejecutado (Regla 20):** Cero código fuente, cero instalaciones, cero descargas de datasets, cero entrenamientos, cero alteraciones destructivas.
