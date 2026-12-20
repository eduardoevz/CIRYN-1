# MODEL CARD — CIRYN-1 (`CIRYN-1-small-v1.1.0-beta`)
## Documento Obligatorio #18 — `Documentacion/10_Versiones_y_Cambios/`

- **Versión del documento:** **`1.1.0-beta` (Versión Certificada con Mini-RAG Local — Cierre de Fase 15)**
- **Fecha:** 2026-12-01
- **Organización:** CIRYN Artificial Intelligence Research & Development
- **Gobernanza:** Regla 11, Regla 16, Regla 17 y Regla 18 · Dictámenes oficiales: Puerta Beta §30.2 **`BETA_APPROVED` (`4/4`)** + Puerta Extensión CPU §30.3 **`V1_1_BETA_CERTIFIED`**

---

## 1. Identificación del Modelo y Linaje Inmutable

| Campo | Valor verificado |
| :--- | :--- |
| **Nombre y versión oficial** | **`CIRYN-1-small-v1.1.0-beta`** *(Asistente conversacional bilingüe local ES/EN con lectura extractiva SFT v2 + Mini-RAG SQLite FTS5/BM25)* |
| **Etiqueta Git (GitHub)** | **`v1.1.0-beta`** *(preservando tag histórico `v1.0.0-beta`)* en `https://github.com/eduardoevz/CIRYN-1` |
| **Linaje completo (Regla 17)** | Pesos aleatorios (`seed=42`) → `v0.5.0-pretrain` (`405bc775...`, 212M tok) → `v0.5.0-alpha` (`2fbc89cf...`, Puerta Alpha `4/4`) → Rama Beta 1.0 (`v0.6.0-sft` → `v0.6.1-sft` → `v1.0.0-beta`, intactos) · Rama SFT v2 (`EXP-14-SFT-V2-002` `v0.8.1-sft2` + `EXP-14-SFT-V2-003` Stage-2 *polish* → Model Soup convexo $\alpha=0.70$ `CIRYN-1-small-v0.8.3-sft2`) → **`CIRYN-1-small-v1.1.0-beta`** *(paridad bit-a-bit de tensores con `v0.8.3-sft2`; 6/6 releases previos verificados intactos)* |
| **Tipo de modelo** | Transformer Decoder-only autoregresivo entrenado **100 % desde cero** + motor léxico local **SQLite FTS5/BM25** (cero pesos preentrenados, cero embeddings de terceros y cero APIs externas) |
| **Arquitectura** | `CIRYNTransformer` (PyTorch puro): `L = 8`, `d_model = 256`, `n_heads = 4`, `n_kv_heads = 4`, `d_ff = 704`, `T = 512`, `RoPE` ($\theta = 10{,}000$), `Pre-RMSNorm`, `SwiGLU`, `Weight Tying`, `bias = False` |
| **Parámetros exactos** | **`10,621,184`** únicos (`4,194,304` embeddings compartidos + `6,426,880` bloques/norm) |
| **Tokenizador y plantilla** | **`CIRYN-Tok-v1`** (`V = 16,384`, Byte-Level BPE, NFC, 0 `[UNK]`, SHA-256 `7ae9dbf6ac511e3b4a996cd05419a745a6873f77d6a3cf504deb95ba9c80ca29`) + **`CIRYN ChatML v1`** + contrato `[Contexto local] ... [/Contexto local]` |
| **Idiomas** | Bilingüe **Español (ES)** e **Inglés (EN)** |
| **Formato de pesos** | `.safetensors` FP32 (`40.52 MB`, `42,492,232` B, carga zero-pickle con verificación SHA-256) |
| **SHA-256 (`model.safetensors`)** | `451c91e4302b0ac9eb1c47346f7865a6380f513e899e60d174803571c1d646cd` |
| **Configuración de producción** | `configs/infer/default.yaml` (`T=0.45`, `top_k=20`, `top_p=0.85`, **`min_p=0.08`**, `repetition_penalty=1.15`, `no_repeat_ngram_size=4`, `use_prefix_cache=true`, **`rag_enabled_default=true`**, `rag_top_k=2`, `rag_max_context_tokens=140`, `FP32` AVX-512) |
| **Base de conocimiento local** | `data/rag/ciryn_kb_v1.sqlite` (gitignored, `16.41 MB`, **`25,272` fichas**, SHA-256 `d2bca1ed...`) + `data/rag/user_docs/` |
| **Respaldo externo (Regla 18)** | Google Drive `CIRYN-1-Backups/05_Releases_Safetensors/CIRYN-1-small-v1.1.0-beta/` (`folder_id: 1nz_-oM678t9ElQL9cT-LzOltY4YBerMw`, `model.safetensors ID: 1SvRLmM3kOKdoequH_tI0VKg15hHp0cd6`, SHA-256 verificado mediante descarga física `true`) |

---

## 2. Datos de Entrenamiento, Conocimiento Local y Atribución Legal (Regla 11)

1. **Tokenizador (`EXP-02-20261128-001`):** `60.03 MB` (`54.98% ES / 45.02% EN`) de `FineWeb-2`, `Wikipedia ES/EN` y `FineWeb-Edu` (`0` overlap). Fertilidad ES `1.5304` / EN `1.5983`, `210/210` round-trip lossless.
2. **Pretraining Base (`dataset_v1` / `EXP-06-PRETRAIN-SMALL-001`):** `212,008,960` tokens (`54.86% ES / 45.14% EN`, óptimo Chinchilla $20N$) en `31.59 h` netas (CPU i5-1135G7, `0` NaN). Fuentes auditadas: `HuggingFaceFW/fineweb-2` (`ODC-By 1.0`), `wikimedia/wikipedia` ES/EN (`CC BY-SA 4.0 / GFDL`), `HuggingFaceFW/fineweb-edu` (`ODC-By 1.0`) y `HuggingFaceTB/cosmopedia` (`Apache 2.0`).
3. **SFT v2 Extractivo, Abstención y `language_switch` (`EXP-14-SFT-V2-002/003` + Model Soup):**
   - Fuentes QA Parquet abiertas verificadas: `CarPeAs/squad-es-v2-1-filtrado` (`CC BY 4.0`), `AdaMLLab/mlqa_repaired` (`CC BY-SA 3.0`), `google/xquad` (`CC BY-SA 4.0`), `rajpurkar/squad_v2` (`CC BY-SA 4.0`), núcleo limpio de `sft_v1_stage2` (`OASST2` `Apache 2.0`, `Aya` `Apache 2.0`, `Dolly-15k` `CC BY-SA 3.0`), micro-corpora propios (`ciryn_identity_es_en.jsonl` `320`, `ciryn_abstention_es_en.jsonl` `300`, `ciryn_basics_and_switch_es_en.jsonl` `440`) y `20 %` de *replay* de `dataset_v1/train.bin` (`0` fuga verificada frente a todas las suites de evaluación).
4. **Índice Mini-RAG Local (`ciryn_kb_v1.sqlite` / `EXP-15-RAG-INDEX-001`):**
   - `12,500` fichas Wikipedia ES + `12,500` fichas Wikipedia EN (`wikimedia/wikipedia`, atribución explícita **`CC BY-SA 4.0 / GFDL`**) + `230` fichas declarativas bilingües (`data_curated/ciryn_world_reference_es_en.jsonl`, Dominio Público / CIRYN-1) + `42` fragmentos de documentación CIRYN-1 + carpeta local extensible `data/rag/user_docs/*.{md,txt}`.

---

## 3. Resultados Consolidados de Evaluación (`EXP-15-EVAL-V1_1-FINAL`)

| Dimensión | `v0.5.0-alpha` (`EXP-07` / `EXP-08`) | `v1.0.0-beta` (`EXP-15`, Fase 12 decod.) | **`v1.1.0-beta` RAG OFF** | **`v1.1.0-beta` RAG ON (Default)** |
| :--- | :---: | :---: | :---: | :---: |
| **Perplejidad `test_es` / `test_en` (no vistos)** | `47.43` / `53.58` *(`EXP-07`)* | `60.60` / `68.14` *(`+0.2426`, `EXP-11`)* | **`56.11` / `63.75`** (`+0.1708`) | **`56.11` / `63.75`** *(drift `+0.1708 <= 0.35`)* |
| **Precisión factual combinada (`20` prompts)** | — | `20.0 %` | `50.0 %` | **`85.0 %`** (`17/20`: **`100 %` ES**) |
| **Hechos básicos del mundo (`10` prompts)** | — | `40.0 %` | `10.0 %` | **`80.0 %`** (`100 %` ES / `60 %` EN) |
| **Lectura extractiva con contexto (`10` prompts)** | — | `0.0 %` | **`90.0 %`** | **`90.0 %`** (`100 %` ES / `80 %` EN) |
| **Cambio estricto de idioma (`10` prompts)** | — | `10.0 %` | **`100.0 %`** | **`100.0 %`** (`chat_sw: 90.0 %`) |
| **Cierre `<\|im_end\|>` (`CIRYN-Eval-Chat-v1`, 80)** | `0.00 %` *(`EXP-08`)* | `96.25 %` | **`100.0 %`** (`80/80`) | **`100.0 %`** (`80/80`) |
| **Fidelidad de idioma en chat (`80` prompts)** | `77.50 %` *(`EXP-08`)* | `92.50 %` | **`96.25 %`** (`77/80`) | **`96.25 %`** (`77/80`) |
| **Repetición `rep-2` / `rep-4` (`80` prompts)** | `15.16 %` / `8.45 %` *(`EXP-08`)* | `4.20 %` / `0.00 %` | **`2.05 %` / `0.00 %`** | **`2.05 %` / `0.00 %`** |
| **Falsos rechazos en chat normal (`50` prompts)** | — | `6.0 %` | **`8.0 %`** (`4/50`) | **`8.0 %`** (`4/50`; `2/80` disparos RAG) |
| **Abstención sin RAG (`10` prompts)** | — | `0.0 %` | **`50.0 %`** (`5/10`) | **`50.0 %`** (`0` inyecciones ruido) |
| **Latencia FTS5/BM25 (`p50` / `p95`)** | N/A | N/A | N/A | **`1.60 ms` / `3.52 ms`** *(`EXP-15-RAG-INDEX-001`)* · `6.24 ms` `p95` *(`eval`)* |
| **Velocidad CPU FP32 en chat (`80` prompts)** | `92.06 tok/s` *(`EXP-08`)* | `117.45 tok/s` *(`EXP-15`; `123.02` en `EXP-11`)* | `105.69 tok/s` | **`108.29 tok/s`** |
| **Velocidad CPU FP32 / TTFT (`100/100` resistencia)** | `125.01 tok/s` *(`EXP-07`; KV-cache `143.8`)* | `134.35 tok/s` *(`EXP-09`, `v0.6.1-sft`)* | — *(no ejecutado en RAG OFF)* | **`117.94 tok/s`** (`151.65` máx) / **`13.17 ms` TTFT** |
| **RAM combinada E2E (FastAPI + Web Studio)** | `448.8 MB` *(solo proceso Python, `EXP-07`)* | `571.22 MB` *(`EXP-11`)* | — | **`587.05 MB`** (`412.0 + 175.1 MB <= 700 MB`, `EXP-15`) |

> **Decisiones técnicas confirmadas:** Se mantiene **`FP32` puro** (`AVX-512 / MKL-DNN`, `EXP-09` `KEEP_FP32`), perfil de decodificación calibrado **`min_p = 0.08` + `T = 0.45`** con caché KV de `system_prompt` (`EXP-12`, TTFT `-28 %`) y decodificación RAG fundamentada (`penalize_prompt = False` + prefijo BPE-exacto, `INC-022`).

---

## 4. Interfaces Locales y Ejecución Reproducible (`100 %` Offline)

1. **Lanzador de 1 comando (Windows PowerShell):** `.\scripts\start_ciryn.ps1` *(o `uv run python scripts/start_ciryn_local.py`)* — inicia API FastAPI (`127.0.0.1:8000`) + aplicación web `CIRYN-1 Studio` (`http://127.0.0.1:3000`) con toggle **Conocimiento local (RAG)** encendido por defecto.
2. **CLI interactiva:** `uv run ciryn-chat --lang es` (comandos `/rag on|off|status`, `--no-rag`, `--once "..."`).
3. **Indexación instantánea de documentos propios (`< 1 s`):** colocar archivos `.md` / `.txt` en `data/rag/user_docs/` y ejecutar `uv run ciryn-rag-index`.
4. **API local FastAPI (SSE):** `uv run ciryn-api` (`GET /health`, `GET /model/info`, `POST /v1/chat` con `rag_enabled`, `rag_top_k` y evento SSE `event: sources`).

---

## 5. Uso Previsto, Limitaciones Reales y Seguridad (Regla 16)

### Uso previsto de `CIRYN-1-small-v1.1.0-beta`
- Demostración transparente, educativa y de investigación de un LLM bilingüe (`10.62M`) + Mini-RAG léxico construidos e integrados **100 % desde cero en CPU doméstica sin GPU ni modelos externos**.
- Asistente conversacional local privado (`100 %` offline) capaz de consultar su almanaque local de 25,272 fichas y documentos `.md`/`.txt` del usuario con citas explícitas verificables.

### Limitaciones explícitas y usos fuera de alcance
1. **Techo real de capacidad (`10.62M` parámetros):** Cuando el Mini-RAG está desactivado (`rag_enabled = false`) o la consulta queda fuera de `ciryn_kb_v1.sqlite`, la memoria paramétrica es limitada (`10 %` hechos abiertos sin RAG) y el razonamiento multi-paso o aritmética compleja son modestos.
2. **Abstención abierta parcial (`50.0 %` sin RAG):** Aunque mejora radicalmente frente a `v1.0.0-beta` (`0.0 %`), el modelo aún puede responder incorrectamente en ~50 % de las preguntas no respondibles o con pasajes distractores (frontera física de Pareto en `10.62M`). Con RAG ON, la compuerta BM25 evita inyectar pasajes de ruido (`0` inyecciones falsas en futuros/ficticios), pero **sigue prohibido utilizar CIRYN-1 para asesoramiento médico, legal, financiero o decisiones críticas**.
3. **Extracción más fuerte en español (`100 %`) que en inglés (`60–80 %`):** En fichas con múltiples oraciones en inglés, el modelo ocasionalmente copia la segunda oración descriptiva en lugar de la primera (p. ej. `Water (H2O)` en E2E).
4. **Ventana de contexto fija (`512` tokens totales):** El Mini-RAG presupuesta estrictamente `<= 140` tokens para proteger historial y respuesta; el gestor `ChatContextManager` recorta turnos antiguos preservando siempre el sistema y el último turno del usuario.
5. **Seguridad y despliegue:** Diseñado exclusivamente para ejecución local en `127.0.0.1` sin exposición pública a Internet; no incluye moderación externa ni filtro de seguridad de grado empresarial.
