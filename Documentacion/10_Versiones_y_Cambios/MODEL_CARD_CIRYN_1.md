# MODEL CARD — CIRYN-1 (`CIRYN-1-small-v1.0.0-beta`)
## Documento Obligatorio #18 — `Documentacion/10_Versiones_y_Cambios/`

- **Versión del documento:** **`1.0.0-beta` (Versión Final Certificada — Cierre de Fase 11)**
- **Fecha:** 2026-12-01
- **Organización:** CIRYN Artificial Intelligence Research & Development
- **Gobernanza:** Regla 11, Regla 16, Regla 17 y Regla 18 · Dictamen Puerta Beta §30.2: **`BETA_APPROVED` (`4/4`)**

---

## 1. Identificación del Modelo y Linaje Inmutable

| Campo | Valor verificado |
| :--- | :--- |
| **Nombre y versión oficial** | **`CIRYN-1-small-v1.0.0-beta`** *(Release certificado Beta — asistente conversacional bilingüe local ES/EN)* |
| **Etiqueta Git (GitHub)** | **`v1.0.0-beta`** en `https://github.com/eduardoevz/CIRYN-1` |
| **Linaje completo (Regla 17)** | Pesos aleatorios (`seed=42`) → `v0.5.0-pretrain` (`405bc775...`, 212M tok) → `v0.5.0-alpha` (`2fbc89cf...`, Puerta Alpha `4/4`) → `v0.6.0-sft` (`ff43339c...`, Stage-1 3 ép.) → `v0.6.1-sft` (`12b864fa...`, Stage-2 + 15% replay) → **`v1.0.0-beta`** *(paridad bit-a-bit de tensores con `v0.6.1-sft`; todas las versiones previas preservadas intactas)* |
| **Tipo de modelo** | Transformer Decoder-only autoregresivo entrenado **100% desde cero** (sin pesos preentrenados ni destilación de terceros) |
| **Arquitectura** | `CIRYNTransformer` (PyTorch puro): `L = 8`, `d_model = 256`, `n_heads = 4`, `n_kv_heads = 4`, `d_ff = 704`, `T = 512`, `RoPE` ($\theta = 10{,}000$), `Pre-RMSNorm`, `SwiGLU`, `Weight Tying`, `bias = False` |
| **Parámetros exactos** | **`10,621,184`** únicos (`4,194,304` embeddings compartidos + `6,426,880` bloques/norm) |
| **Tokenizador y plantilla** | **`CIRYN-Tok-v1`** (`V = 16,384`, Byte-Level BPE, NFC, 0 `[UNK]`, SHA-256 `7ae9dbf6ac511e3b4a996cd05419a745a6873f77d6a3cf504deb95ba9c80ca29`) + **`CIRYN ChatML v1`** (`<\|im_start\|>`, `<\|system\|>`, `<\|user\|>`, `<\|assistant\|>`, `<\|im_end\|>`) |
| **Idiomas** | Bilingüe **Español (ES)** e **Inglés (EN)** |
| **Formato de pesos** | `.safetensors` FP32 (`40.52 MB`, `42,492,304` B, carga zero-pickle con verificación SHA-256) |
| **SHA-256 (`model.safetensors`)** | `4098affbec386f84f5b843f8561b480611e257a26da048666b71a2fb519d9869` |
| **Configuración de producción** | `configs/infer/default.yaml` (`T=0.7`, `top_k=40`, `top_p=0.9`, `repetition_penalty=1.15`, **`no_repeat_ngram_size=4`**, `use_cache=true`, `FP32` AVX-512) |
| **Respaldo externo (Regla 18)** | Google Drive `CIRYN-1-Backups/05_Releases_Safetensors/CIRYN-1-small-v1.0.0-beta/` (`folder_id: 16m6R9kyfU9OUXQXLhOdwxFInqVNO6Etv`, `model.safetensors ID: 1vXvpeNtQ09na9WSKg6boCe_D7QWxtzKf`, SHA-256 verificado mediante descarga física) |

---

## 2. Datos de Entrenamiento, Curaduría y Atribución Legal (Regla 11)

1. **Tokenizador (`EXP-02-20261128-001`):** `60.03 MB` (`54.98% ES / 45.02% EN`) de `FineWeb-2`, `Wikipedia ES/EN` y `FineWeb-Edu` (`0` overlap con `4.05 MB` eval). Fertilidad ES `1.5304` / EN `1.5983`, ratio `0.9575`, `210/210` round-trip lossless.
2. **Pretraining Base (`dataset_v1` / `EXP-06-PRETRAIN-SMALL-001`):** `212,008,960` tokens (`54.86% ES / 45.14% EN`, óptimo Chinchilla $20N$) entrenados en `31.59 h` netas (12 sesiones CPU local, `0` NaN). Fuentes auditadas: `HuggingFaceFW/fineweb-2` (`ODC-By 1.0`), `wikimedia/wikipedia` ES/EN (`CC BY-SA 4.0 / GFDL`), `HuggingFaceFW/fineweb-edu` (`ODC-By 1.0`) y `HuggingFaceTB/cosmopedia` (`Apache 2.0`). Limpieza NFC, anti-OCR, deduplicación exacta + MinHash LSH, enmascaramiento PII y `0` contaminación 13-gramas con `val`/`test`.
3. **SFT Conversacional (`sft_v1` + `sft_v1_stage2` / `EXP-08-SFT-SMALL-001` y `002`):**
   - Fuentes auditadas: `OpenAssistant/oasst2` (`Apache 2.0`), `CohereLabs/aya_dataset` (`Apache 2.0`), `databricks/databricks-dolly-15k` (`CC BY-SA 3.0` — atribución requerida cumplida aquí y en `ESTRATEGIA_Y_INVENTARIO_DATOS.md`) y `data_curated/ciryn_identity_es_en.jsonl` (`Proprietary-CIRYN`, `320` conversaciones manuales).
   - Stage-1: `12,273` conversaciones (`54.65% ES / 45.35% EN`), `3` épocas, `loss_mask = -100` en sistema/usuario.
   - Stage-2: `8,411` conversaciones concisas (`51.41% ES / 48.59% EN`) con **`15%` de replay de `dataset_v1/train.bin`** (`0` solapamiento verificado con `val`/`test`/`CIRYN-Eval-Chat-v1`).

---

## 3. Resultados Consolidados de Evaluación y Rendimiento Real

| Dimensión | Base Alpha `v0.5.0-alpha` (`EXP-07`) | SFT `v0.6.1-sft` sin n-gram (`EXP-08`) | **Beta Producción `v1.0.0-beta` (`EXP-11`, `ngram=4`)** |
| :--- | :---: | :---: | :---: |
| **Perplejidad `test_es` / `test_en` (no vistos)** | `47.43` / `53.58` | `60.60` / `68.14` | **`60.60` / `68.14`** *(drift `+0.2426` nats `<= 0.35`)* |
| **Cierre `<\|im_end\|>` (`CIRYN-Eval-Chat-v1`, 80 prompts)** | `0.00%` (`0/80`) | `95.00%` (`76/80`) | **`92.50%` (`74/80`: `92.5% ES` / `92.5% EN`)** |
| **Fidelidad de idioma (80 prompts)** | `77.50%` (`switch 0%`) | `90.00%` (`switch 30%`) | **`88.75%`** *(100% en 5/7 cat. monolingües; `switch 30%`)* |
| **Aciertos `keyword_hit` (`identity` + `context_memory`)** | `10.00%` | `30.00%` | **`30.00%`** (`context_memory 40%`, `identity 20%`) |
| **Repetición `rep-2` / `rep-3` / `rep-4`** | `15.16%` / `—` / `8.45%` | `4.80%` / `—` / `2.32%` | **`2.96%` / `1.05%` / `0.00%` (cero bucles 4-grama)** |
| **Diversidad léxica `distinct-1` / `distinct-2`** | `69.03%` / `84.84%` | `87.58%` / `95.19%` | **`88.95%` / `97.04%`** |
| **Velocidad CPU FP32 (KV-cache) / TTFT** | `143.8 tok/s` / `11–44 ms` | `98.65 tok/s` / `—` | **`123.02 tok/s` (`165.9` bench) / `19.66 ms` TTFT** |
| **Estabilidad y memoria (CPU i5-1135G7)** | `100/100` (`448.8 MB`) | `412.9 MB` RSS | **`100/100` (`0` fallos, `-2.22 MB` delta) · `571.2 MB` API+Web** |

> **Decisión de precisión (`EXP-09-INFER-BENCH-001`):** Se mantiene **`FP32` puro** (`AVX-512 / MKL-DNN`), ya que la cuantización dinámica INT8 en PyTorch CPU degradó tanto la velocidad (`-47.31%`, `80.35` vs `152.50 tok/s`) como la perplejidad (`+7.79%`, `65.07` vs `60.37`).

---

## 4. Interfaces Locales y Ejecución Reproducible (`100%` Offline)

1. **Lanzador de 1 comando (Windows PowerShell):** `.\scripts\start_ciryn.ps1` *(o `uv run python scripts/start_ciryn_local.py`)* — inicia API FastAPI (`127.0.0.1:8000`) + aplicación web `CIRYN-1 Studio` (`http://127.0.0.1:3000`).
2. **CLI interactiva:** `uv run ciryn-chat --lang es` (o `--once "..."`).
3. **API local FastAPI (SSE):** `uv run ciryn-api` (`GET /health`, `GET /model/info`, `POST /v1/chat`).

---

## 5. Uso Previsto, Limitaciones Reales y Seguridad (Regla 16)

### Uso previsto de `CIRYN-1-small-v1.0.0-beta`
- Demostración transparente, educativa y de investigación de un ciclo de vida completo de un LLM bilingüe entrenado e integrado 100% desde cero en hardware doméstico sin GPU.
- Estación conversacional local privada (`100%` offline, sin envío de datos a terceros) y plataforma de referencia reproducible para evolucionar hacia `CIRYN-1-Plus` (`18.88M`), `CIRYN-1-Exp` (`42.22M`) y `CIRYN-2` en GPU.

### Limitaciones explícitas y usos fuera de alcance
1. **Techo real de capacidad (`10.62M` parámetros):** Aunque domina el formato conversacional (`92.5%–95.0%` `<|im_end|>`) y elimina los bucles 4-grama (`0.00%`), su conocimiento enciclopédico, razonamiento lógico multi-paso, aritmética y seguimiento complejo de instrucciones son modestos (rúbrica humana `0.91 / 2.0` en `REPORTE_EVALUACION_SFT.md`).
2. **Alucinaciones frecuentes:** Puede generar afirmaciones factualmente falsas con tono seguro, inventar fechas/cifras o desconocer eventos recientes. **Prohibido utilizar CIRYN-1 para asesoramiento médico, legal, financiero, educativo de alto impacto o decisiones críticas.**
3. **Cambio de idioma y memoria de contexto parciales:** Mide `30%` en `language_switch` y `40%` en `context_memory`; puede olvidar detalles tempranos en conversaciones largas o truncadas.
4. **Ventana de contexto fija:** Máximo **`512` tokens totales** (sistema + historial + respuesta). El gestor `ChatContextManager` recorta turnos antiguos preservando siempre el prompt de sistema y el último turno del usuario.
5. **Seguridad y despliegue:** Diseñado exclusivamente para ejecución local en `127.0.0.1` sin exposición pública a Internet; no incluye moderación externa ni filtro de seguridad de grado empresarial.
