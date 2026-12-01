# MODEL CARD — CIRYN-1 (`CIRYN-1-small-v0.6.1-sft`)
## Documento Obligatorio #18 — `Documentacion/10_Versiones_y_Cambios/`

- **Versión del documento:** `0.6.1-sft` *(Actualizado al cierre de Fase 08 — SFT Conversacional Bilingüe; versión previa `0.5.0-alpha` preservada intacta; se cerrará como Beta en Fase 11)*
- **Fecha:** 2026-12-01
- **Organización:** CIRYN Artificial Intelligence Research & Development
- **Gobernanza:** Regla 11, Regla 16, Regla 17 y Regla 18

---

## 1. Identificación del Modelo y Linaje Inmutable

| Campo | Valor verificado |
| :--- | :--- |
| **Nombre y versión activa** | **`CIRYN-1-small-v0.6.1-sft`** *(Asistente conversacional bilingüe SFT Stage-2 + 15% replay)* |
| **Linaje de pesos (Regla 17)** | Inicialización aleatoria → `v0.5.0-alpha` (`2fbc89cf...`, 212M pretraining) → `v0.6.0-sft` (`ff43339c...`, Stage-1 3 ép.) → **`v0.6.1-sft`** (`12b864fa...`, Stage-2 + 15% replay) |
| **Tipo de modelo** | Transformer Decoder-only autoregresivo entrenado **100% desde cero** (pretraining + SFT propios) |
| **Arquitectura** | `CIRYNTransformer` (PyTorch puro): `L = 8`, `d_model = 256`, `n_heads = 4`, `n_kv_heads = 4`, `d_ff = 704`, `T = 512`, `RoPE` ($\theta = 10{,}000$), `Pre-RMSNorm`, `SwiGLU`, `Weight Tying`, `bias = False` |
| **Parámetros exactos** | **`10,621,184`** únicos (`4,194,304` embeddings compartidos + `6,426,880` bloques/norm) |
| **Tokenizador y plantilla** | **`CIRYN-Tok-v1`** (`V = 16,384`, SHA-256 `7ae9dbf6...`) + **`CIRYN ChatML v1`** (`<\|im_start\|>`, `<\|system\|>`, `<\|user\|>`, `<\|assistant\|>`, `<\|im_end\|>`) |
| **Idiomas** | Bilingüe **Español (ES)** e **Inglés (EN)** |
| **Formato de pesos** | `.safetensors` FP32 (`40.52 MB`, `42,492,128` B, cero pickle) |
| **SHA-256 (`model.safetensors`)** | `12b864fade8b1c973396f5e53d5fc75513c13be20547dbea39b350cc01914119` |
| **Respaldo externo (Regla 18)** | Google Drive `CIRYN-1-Backups/04_Checkpoints_SFT/CIRYN-1-small-v0.6.1-sft/` (`ID: 1Rinevwb8-RLVnObY8Wazo9GndmHOmOrZ`; `v0.5.0-alpha` intacto en `1h-aQ3MYiiknWcbo30LbC-bDzLBejZYNE`) |

---

## 2. Datos de Entrenamiento y Licencias (Pretraining + SFT)

1. **Pretraining (`dataset_v1`, Fase 03 / `EXP-06-PRETRAIN-SMALL-001`):** `212,008,960` tokens (`54.86% ES / 45.14% EN`, óptimo Chinchilla $20N$) en `31.59 h` sobre CPU local (`FineWeb-2` `ODC-By 1.0`, `Wikipedia ES/EN` `CC BY-SA 4.0/GFDL`, `FineWeb-Edu` `ODC-By 1.0`, `Cosmopedia` `Apache 2.0`). Limpieza NFC, anti-OCR, MinHash LSH, enmascaramiento PII y `0` contaminación verificada con `val`/`test`.
2. **SFT Conversacional (`sft_v1` + `sft_v1_stage2`, Fase 08 / `EXP-08-SFT-SMALL-001` y `002`):**
   - Fuentes auditadas: `OpenAssistant/oasst2` (`Apache 2.0`), `CohereLabs/aya_dataset` (`Apache 2.0`), `databricks/databricks-dolly-15k` (`CC BY-SA 3.0`, atribución obligatoria) y `data_curated/ciryn_identity_es_en.jsonl` (`Proprietary-CIRYN`, `320` conversaciones manuales).
   - Stage-1: `12,273` conversaciones (`54.65% ES / 45.35% EN`), `3` épocas, `loss_mask = -100` en sistema/usuario.
   - Stage-2: `8,411` conversaciones concisas (`<= 96` tokens supervisados externos + identidad/cambio de idioma calibrados) con **`15%` de replay de `dataset_v1/train.bin`** para contener el olvido catastrófico (`0` solapamiento verificado con `val`/`test`/`CIRYN-Eval-Chat-v1`).

---

## 3. Resultados de Evaluación Verificados (Base `v0.5.0-alpha` vs SFT `v0.6.1-sft`)

| Dimensión | Base `v0.5.0-alpha` (`EXP-07`) | SFT `v0.6.1-sft` (`EXP-08-EVAL-CHAT-002`) |
| :--- | :---: | :---: |
| **Perplejidad `test_es` / `test_en` (no vistos)** | `47.43` / `53.58` | **`60.60` / `68.14`** *(drift `+0.2426` nats `<= 0.35`, sin olvido catastrófico)* |
| **Cierre de turno `<\|im_end\|>` (`CIRYN-Eval-Chat-v1`, 80 prompts)** | `0.00%` (`0/80`) | **`95.00%` (`76/80`: `95.0% ES` / `95.0% EN`)** |
| **Fidelidad de idioma (80 prompts)** | `77.50%` (`language_switch 0%`) | **`90.00%` (`language_switch 30%`, `100%` en 6/7 cat. monolingües)** |
| **Aciertos `keyword_hit` (`identity` + `context_memory`)** | `10.00%` | **`30.00%` (`3×`; `context_memory = 40%`, `identity = 20%`)** |
| **Repetición `rep-2` / `rep-4`** | `15.16%` / `8.45%` | **`4.80%` (`3.16×` menor) / `2.32%` (`3.64×` menor)** |
| **Diversidad `distinct-1` / `distinct-2`** | `69.03%` / `84.84%` | **`87.58%` / `95.19%`** |
| **Velocidad CPU (KV-cache) / RAM pico** | `92.1 tok/s` (`143.8` greedy) / `448.8 MB` | **`98.65 tok/s` / `412.9 MB` RSS** |

---

## 4. Uso Previsto, Limitaciones Reales y Riesgos (Regla 16)

### Uso previsto de `v0.6.1-sft`
- Motor conversacional local para la CLI y API FastAPI de **Fase 09** y la interfaz web local de **Fase 10**.
- Demostración transparente, educativa y de investigación de un LLM bilingüe (`10.62M` parámetros) entrenado y alineado 100% desde cero en CPU doméstica.

### Usos fuera de alcance y limitaciones explícitas
1. **Frontera real de capacidad (`10.62M` parámetros):** Aunque domina la estructura de turnos (`95%` `<|im_end|>`) y el registro conversacional bilingüe, la precisión factual, el razonamiento lógico multi-paso, el cálculo aritmético y el seguimiento complejo de instrucciones son modestos (rúbrica cualitativa `0.91 / 2.0` en `REPORTE_EVALUACION_SFT.md`).
2. **Alucinaciones frecuentes:** Inventa con regularidad datos científicos, fechas y cifras, especialmente ante preguntas sobre hechos en tiempo real. **Prohibido para asesoramiento médico, legal, financiero o decisiones críticas.**
3. **Cambio de idioma y memoria de contexto parciales:** Logra `30%` en `language_switch` y `40%` en `context_memory`; no garantiza retención fiel de todos los detalles del historial.
4. **Ráfagas residuales de repetición:** En `3/80` casos (`3.75%`) pueden aparecer repeticiones breves; usar siempre `temperature = 0.7`, `top_k = 40`, `top_p = 0.9` y `repetition_penalty = 1.15` (y filtro anti-bucle opcional en Fase 09).
5. **Ventana de contexto:** Máximo `512` tokens totales (sistema + historial + respuesta).
