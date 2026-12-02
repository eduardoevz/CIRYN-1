# ARQUITECTURA DEL MOTOR DE INFERENCIA LOCAL Y API — CIRYN-1
## Documento Obligatorio #12 — `Documentacion/01_Arquitectura/`

- **Versión:** `1.1.0` *(Implementado en Fase 09; ampliado en Fase 12 con `min_p`, caché KV de `system_prompt` y calibración `EXP-12-DECODE-CALIB-001`)*
- **Fecha:** 2026-12-01
- **Gobernanza:** `ADR-001`, `ADR-003`, `ADR-004`, `ADR-006`, Regla 7, Regla 8, Regla 10, Regla 12, Regla 16 y Regla 17
- **Módulos:** `src/ciryn/inference/` (`loader.py`, `sampling.py`, `chat_manager.py`, `generator.py`, `cli.py`), `src/ciryn/api/` (`schemas.py`, `app.py`, `server.py`), `configs/infer/default.yaml`, `scripts/chat_cli.py`, `scripts/run_api.py`, `scripts/benchmark_inference.py`, `scripts/calibrate_decoding.py`
- **Release por defecto:** **`CIRYN-1-small-v1.0.0-beta`** (`40.52 MB`, SHA-256 `4098affbec386f84f5b843f8561b480611e257a26da048666b71a2fb519d9869`)

---

## 1. Principios Arquitectónicos y Separación de Capas (Regla 7)

El sistema de inferencia local de CIRYN-1 se estructura en tres capas estrictamente desacopladas:

```mermaid
flowchart LR
    CLI["CLI Interactiva<br/>ciryn-chat / scripts/chat_cli.py"] --> GEN
    WEB["Frontend Next.js (Fase 10)<br/>localhost:3000"] -->|HTTP/SSE| API["API FastAPI Local<br/>127.0.0.1:8000<br/>src/ciryn/api/"]
    API --> LOCK["asyncio.Lock (1 gen CPU)<br/>429 si ocupado + Cancel Event"]
    LOCK --> GEN["CIRYNGenerator<br/>torch.inference_mode()<br/>src/ciryn/inference/"]
    GEN --> CTX["ChatContextManager<br/>ChatML v1 <= 512 tok"]
    GEN --> SAMP["sampling.py<br/>CTRL + N-gram=4 + Top-k/p"]
    GEN --> LOAD["loader.py<br/>Zero-Pickle .safetensors<br/>+ SHA-256"]
```

1. **Aislamiento del motor (`src/ciryn/inference/`):** 100% agnóstico a FastAPI y CLI. Toda la lógica de decodificación (`sampling.py`) actúa además como única fuente de verdad compartida con `src/ciryn/evaluation/generation_metrics.py`.
2. **Seguridad zero-pickle y trazabilidad (`loader.py`):** Carga exclusivamente `model.safetensors` y `CIRYN-Tok-v1` validando todos los archivos listados en `checksums.json` por SHA-256 antes de instanciar el modelo en `eval()` con `requires_grad_(False)` (Regla 12 y Regla 17).
3. **Ejecución 100% local y offline:** Sin dependencias de APIs externas; el servidor vincula por defecto a `127.0.0.1:8000` (`workers = 1`) con CORS limitado a `http://localhost:3000` y `http://127.0.0.1:3000`.

---

## 2. Componentes Técnicos del Motor (`src/ciryn/inference/`)

### 2.1. Estrategias de Decodificación y Filtro Anti-Bucle (`sampling.py`)
- **`GenerationParams`:** valida rangos seguros (`max_new_tokens ∈ [1, 384]`, `temperature ∈ [0.0, 2.0]`, `top_k ∈ [0, 1000]`, `top_p ∈ (0.0, 1.0]`, `repetition_penalty ∈ [1.0, 2.0]`, `no_repeat_ngram_size ∈ [0, 8]`).
- **Penalización de repetición CTRL:** divide logits positivos y multiplica logits negativos por `repetition_penalty` sobre tokens vistos en el contexto.
- **Filtro `no_repeat_ngram_size = 4` (activado por defecto en `configs/infer/default.yaml`, desactivable con `0`):** enmascara con `-inf` cualquier token que repetiría un 4-grama ya emitido por el asistente (con salvaguarda numérica contra enmascaramiento total/NaN). En `EXP-09-INFER-BENCH-001` eliminó el bucle residual de `non_en_03` (`rep-4: 58.06% → 0.00%`, cierre limpio `im_end`) manteniendo inalteradas las respuestas normales.
- **Muestreo determinista:** `temperature == 0.0` usa `argmax` puro; `temperature > 0` combina escalado, `top_k` y `top_p` (nucleus preservando siempre el token más probable) mediante un `torch.Generator` local por petición.

### 2.2. Gestión de Contexto Multi-Turno `<= 512` Tokens (`chat_manager.py` — Mitiga R9.1)
1. Si la conversación no comienza con un mensaje `system`, `ChatContextManager` antepone el `system_prompt` oficial (`es` o `en`) alineado con el entrenamiento SFT de Fase 08.
2. Calcula el presupuesto exacto `prompt_budget = max_seq_len - desired_max_new`.
3. Si el historial formateado en `CIRYN ChatML v1` supera `prompt_budget`, descarta los pares `(user, assistant)` más antiguos conservando siempre `system` y el turno `user` actual.
4. Si incluso `system + último user` supera `max_seq_len - 16`, recorta únicamente el prefijo del mensaje `user` manteniendo intactas todas las etiquetas `<|im_start|>...<|im_end|><|im_start|><|assistant|>\n`.
5. Cada turno ejecuta un prefill limpio desde posición `0` (`pos_offset = 0`), eliminando cualquier riesgo de desincronización de ángulos RoPE.

### 2.3. Generador Autoregresivo con KV-Cache y Streaming UTF-8 Lossless (`generator.py`)
- Opera estrictamente dentro de **`torch.inference_mode()`**.
- **Prefill + paso incremental:** En el paso 0 procesa todo `prompt_ids` obteniendo `past_key_values` para las 8 capas; en los pasos `1..N-1` alimenta solo el último token `[1, 1]` reutilizando la caché.
- **Decodificación incremental segura (`_IncrementalUTF8Decoder`):** Dado que `CIRYN-Tok-v1` es Byte-Level BPE, un carácter acentuado en español (`áéíóúüñ¿¡`) puede dividirse entre dos tokens. El decodificador acumula IDs, retiene cualquier `\ufffd` incompleto al final hasta que llegue el siguiente token y emite deltas UTF-8 limpios garantizando `"".join(deltas) == reply` sin caracteres corruptos.
- **Condiciones de parada y cancelación:** Detiene limpiamente ante `<|im_end|>` (`finish_reason = "im_end"`), `<|eos|>` (`"eos"`), `max_new_tokens` (`"length"`) o `cancel_event.is_set()` (`"aborted"`).

---

## 3. Contrato Congelado de la API Local FastAPI (para Fase 10 — Next.js)

Servidor local en **`http://127.0.0.1:8000`** (`scripts/run_api.py` / `uv run ciryn-api`):

| Endpoint | Método | Códigos | Descripción y contrato |
| :--- | :---: | :---: | :--- |
| **`/health`** | `GET` | `200`, `503` | Estado de vida (`status`, `model_loaded`, `release_version`, `busy`, `ram_rss_mb`, `uptime_seconds`). Responde inmediato incluso durante generación activa. |
| **`/model/info`** | `GET` | `200`, `503` | Metadatos completos (`model_name`, `release_version`, `stage`, `parameters`, `max_seq_len`, `vocab_size`, `model_sha256`, `model_size_mb`, `tokenizer_version`, `tokenizer_sha256`, `device`, `dtype`, `num_threads`, `load_seconds`, `supported_languages`, `default_system_prompts`, `default_generation`, `disclaimer_es`, `disclaimer_en`). |
| **`/v1/chat`** | `POST` | `200`, `422`, `429`, `503` | Inferencia conversacional con `ChatRequest` (`messages`, `language`, `stream`, hiperparámetros opcionales). `stream=false` devuelve `ChatResponse` JSON; `stream=true` devuelve `text/event-stream` (`Cache-Control: no-cache`, `X-Accel-Buffering: no`). |

### Eventos SSE (`POST /v1/chat` con `"stream": true`)
1. **`event: delta`** — `{"index": 0, "token_id": 123, "text": "Hola"}` (emitido token a token desde hilo productor vía `asyncio.Queue` sin bloquear el *event loop* — mitiga **R9.2**).
2. **`event: done`** — `{"model_version": "CIRYN-1-small-v0.6.1-sft", "reply": "...", "finish_reason": "im_end", "usage": {...}, "timing": {"ttft_ms": ..., "elapsed_seconds": ..., "tokens_per_sec": ...}}`.
3. **`event: error`** — `{"error": "..."}` en caso de excepción inesperada del hilo productor.

### Protección de Concurrencia y Cancelación (R9.2 y R9.3)
- **Semáforo CPU (`asyncio.Lock`):** Si llega una segunda petición `POST /v1/chat` mientras hay una generación en curso, la API responde inmediatamente **`429 Too Many Requests`** con cabecera `Retry-After: 2`.
- **Cancelación cliente (`AbortController`):** El bucle SSE verifica `await request.is_disconnected()` cada `150 ms` y activa `cancel_event.set()`, deteniendo la generación CPU en el siguiente token (~`6–10 ms`) y liberando el candado en `finally`.

---

## 4. Benchmarks Reales Medidos en Hardware Objetivo (`EXP-09-INFER-BENCH-001`)

Hardware medido: Dell Inspiron 15 3520, **Intel Core i5-1135G7** (4C/8T, `4` hilos CPU FP32, `torch 2.9.1+cpu`, AVX-512), release **`CIRYN-1-small-v0.6.1-sft`** (`40.52 MB`):

| Métrica medida | Valor real (`EXP-09-INFER-BENCH-001`) | Estado / Umbral |
| :--- | :---: | :---: |
| **Carga fría `.safetensors` + verificación SHA-256** | **`0.363 s`** | Cumplido (`< 1 s`) |
| **TTFT (`32` / `128` / `256` tokens)** | **`12.39 ms` / `25.13 ms` / `41.49 ms`** | Cumplido (`< 100 ms`) |
| **Velocidad KV-cache vs sin cache (`64` tok)** | **`165.86 tok/s`** vs `69.91 tok/s` (**`2.37×`**) | Paridad exacta **`True`** |
| **Impacto `no_repeat_ngram_size = 4` (casos borde)** | `rep-4`: `0.1161 → 0.0000` (`non_en_03`: `58.1% → 0.0%`, cierra `im_end`) | Adoptado por defecto (`4`) |
| **Resistencia `100` generaciones consecutivas** | **`100/100` (`0` fallos)**, media **`231.2 ms`**, p95 **`386.3 ms`**, **`134.35 tok/s`** | Cumplido |
| **Memoria RAM RSS (100 generaciones / API viva)** | Pico **`408.62 MB`**, delta **`-2.22 MB`** (`0` fugas); API viva **`364.51 MB`** | Cumplido (`<< 3.0 GB`) |
| **Verificación en vivo CLI + API (`127.0.0.1:8000`)** | CLI ES/EN **`113.5–122.3 tok/s`** (`TTFT 19–21 ms`); API JSON **`108.3 tok/s`** + SSE `20` líneas | 100% operativo |

---

## 5. Evaluación Empírica de Cuantización Dinámica INT8 en CPU (`PLAN_FASE_09` §4)

| Régimen (`CIRYN-1-small-v0.6.1-sft`) | Velocidad (`tok/s`) | TTFT (`ms`) | `test_es` PPL (32 bl.) | Paridad greedy | Decisión (`>= +15%` y `<= 3%` PPL) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FP32 nativo (AVX-512 MKL)** | **`152.50`** | **`11.52`** | **`60.37`** | `100.0%` | **MANTENER FP32 (`KEEP_FP32`)** |
| INT8 dinámico (`torch.ao.quantization`, `nn.Linear`) | `80.35` (**`-47.31%`**) | `12.28` | `65.07` (**`+7.79%`**) | `18.18%` | **Descartado con evidencia empírica** |

**Análisis técnico:** En un modelo compacto (`d_model = 256`, `6.43M` pesos lineales fuera de embeddings), el sobrecoste por paso de cuantizar dinámicamente activaciones FP32→INT8 en `B=1` penaliza la latencia en casi la mitad respecto al kernel FP32 AVX-512 de Intel MKL-DNN, además de degradar la perplejidad en `+7.79%`. Por tanto, **FP32 nativo** es objetivamente superior en velocidad y fidelidad para `CIRYN-1-Small`.

---

## 6. Optimizaciones de Decodificación (`min_p`) y Caché KV de Sistema (Fase 12 — `ADR-006`)

1. **Filtro `apply_min_p_filter` (`sampling.py`):** Ejecutado inmediatamente después de `logits / temperature` y antes de `top_k`/`top_p`. Poda cualquier token con $p < \text{min\_p} \cdot p_{\max}$ garantizando siempre la supervivencia de `argmax` (`min_tokens_to_keep = 1`, cero `NaN` incluso en `min_p = 1.0`, identidad exacta con `min_p = 0.0`).
2. **Caché KV del prefijo `system_prompt` (`generator.py`):**
   - Almacena hasta 4 prefijos de sistema inmutables en RAM (~`0.65 MB` por idioma, `1.3 MB` para ES + EN) precalentados en `lifespan` de FastAPI (`31.69 ms` al arranque).
   - En frío realiza un único prefill completo y extrae por causalidad los primeros `N` tokens (`47` ES / `45` EN); en caliente procesa únicamente los tokens posteriores al `system_prompt` mediante el régimen multi-token de `CausalSelfAttention`.
   - Verificado en `EXP-12-DECODE-CALIB-001` (`60/60` turnos): **`exact_token_parity = true`**, TTFT medio **`18.24 ms → 13.14 ms` (`-27.98 %`)**, p95 **`22.45 ms → 16.02 ms`**.
3. **Calibración empírica `EXP-12-DECODE-CALIB-001` (perfil ganador `minp_balanced_045` adoptado en `configs/infer/default.yaml`):**
   - Parámetros por defecto actualizados: `temperature = 0.45`, `top_k = 20`, `top_p = 0.85`, **`min_p = 0.08`**, `repetition_penalty = 1.15`, `no_repeat_ngram_size = 4`, `use_prefix_cache = true`.
   - Mejoras medidas frente a `baseline_v1_0` (`T=0.70, k=40, p=0.90, min_p=0.00`) sobre `CIRYN-Eval-Chat-v1` (80) + 10 controles: `im_end` **`92.50% → 96.25%`**, `language_match` **`88.75% → 90.00%`**, `keyword_hit` **`30.00% → 40.00%`**, `rep-4 = 0.00%`, `TTFT 17.00 → 15.72 ms` y anomalías léxicas en control **`4 → 1` (`-75%`)**.

---

## 7. Motor Mini-RAG 100 % Local SQLite FTS5 / BM25 y Decodificación Fundamentada (Fase 15 — `ADR-009`)

Para superar el techo físico de memorización factual de `10.62M` parámetros **sin GPU, sin Internet en inferencia y sin modelos preentrenados de terceros**, `CIRYN-1-small-v1.1.0-beta` incorpora el paquete `src/ciryn/rag/`:

1. **Arquitectura de recuperación (`normalizer.py`, `store.py`, `retriever.py`, `ingest.py`):**
   - **Motor léxico:** `sqlite3` nativo de Python 3.11 (`SQLite 3.45.1`) con tabla virtual `FTS5` (`unicode61 remove_diacritics 2`) y ranking `bm25(documents_fts, 4.0, 1.0)` (título ponderado `4×`), multiplicado por la prioridad de fuente y bonificación de coincidencia exacta de título.
   - **Base local (`data/rag/ciryn_kb_v1.sqlite`, gitignored, `16.41 MB`, `25,272` fichas):**
     - `12,500` fichas de Wikipedia ES + `12,500` de Wikipedia EN (`wikimedia/wikipedia`, `CC BY-SA 4.0 / GFDL`, cobertura equilibrada A–Z por shards Parquet).
     - `230` fichas declarativas bilingües de referencia general e identidad CIRYN-1 (`data_curated/ciryn_world_reference_es_en.jsonl`).
     - `42` fragmentos de documentación oficial del proyecto + carpeta extensible local `data/rag/user_docs/*.{md,txt}` reindexable en `< 1 s` vía `uv run ciryn-rag-index`.
   - **Compuerta anti-ruido y seguridad:**
     - Omisión determinista (`should_skip_retrieval`) en saludos/chat casual, directivas `language_switch`, memoria personal y turnos que ya incluyen `[Contexto local]`.
     - Sanitización entre comillas dobles inmune a inyección FTS5/SQL, evaluación de cobertura real sobre todos los términos de la consulta (`true_cov`), requisito de anclaje en título para enciclopedia y validación de consistencia de años de 4 dígitos (`_YEAR_4D_RE`).
     - Presupuesto estricto **`<= 140` tokens** (`CIRYN-Tok-v1`) dentro de la ventana `T = 512`.
2. **Acoplamiento de decodificación fundamentada (`generator.py`, `INC-022`):**
   - Cuando el turno contiene `[Contexto local]` / `[Local context]` o `assistant_prefix`, `CIRYNGenerator` establece `penalize_prompt = False` (aplicando `repetition_penalty = 1.15` solo a los tokens ya generados, sin penalizar las entidades del pasaje recuperado) y utiliza el prefijo BPE-exacto sin espacio final (`"Según el contexto:"` / `"Based on the context:"`), preservando paridad exacta con `use_prefix_cache = true` y streaming SSE.
3. **Contrato API SSE y CLI:**
   - `POST /v1/chat` acepta `rag_enabled` (por defecto `true` si existe `ciryn_kb_v1.sqlite`) y `rag_top_k` (`1..5`); en streaming SSE emite `event: sources` (lista de fuentes + `retrieval_ms`) **antes** del primer `event: delta`.
   - `GET /model/info` expone metadatos en vivo (`rag.available`, `document_count`, `db_size_mb`, `enabled_default`).
   - `ciryn-chat` incorpora `--rag` / `--no-rag`, `--rag-top-k` y el comando interactivo `/rag on|off|status`.
4. **Métricas verificadas (`EXP-15-RAG-INDEX-001` y `EXP-15-EVAL-V1_1-FINAL`):**
   - Latencia FTS5: **`p50 = 1.60 ms`**, **`p95 = 3.52 ms`** (`6.24 ms` en suite de 40 prompts, `<< 15 ms`).
   - Precisión factual combinada con RAG ON: **`85.0 %`** (`basic_world_facts = 80.0 %`, **`100 %` en español**; `extractive = 90.0 %`) frente a `20.0 %` en `v1.0.0-beta`.
   - Resistencia `100/100` (`0` fallos): **`117.94 tok/s`** (máx `151.65 tok/s`), `TTFT = 13.17 ms`, `rss_delta = -15.24 MB`.
