# MODEL CARD — CIRYN-1 (`CIRYN-1-small-v0.5.0-alpha`)
## Documento Obligatorio #18 — `Documentacion/10_Versiones_y_Cambios/`

- **Versión del documento:** `0.5.0-alpha` *(Borrador inicial al cierre de Fase 07; se actualizará tras SFT en Fase 08 y versión final en Fase 11 — Beta)*
- **Fecha:** 2026-11-30
- **Organización:** CIRYN Artificial Intelligence Research & Development
- **Gobernanza:** Regla 11, Regla 16, Regla 17 y Regla 18

---

## 1. Identificación del Modelo

| Campo | Valor verificado |
| :--- | :--- |
| **Nombre y versión** | **`CIRYN-1-small-v0.5.0-alpha`** *(modelo base preentrenado, aún sin SFT)* |
| **Tipo de modelo** | Transformer Decoder-only autoregresivo entrenado **100% desde pesos aleatorios** |
| **Arquitectura** | `CIRYNTransformer` (PyTorch puro): `L = 8` capas, `d_model = 256`, `n_heads = 4`, `n_kv_heads = 4`, `d_ff = 704`, `T = 512`, `RoPE` ($\theta = 10{,}000$), `Pre-RMSNorm`, `SwiGLU`, `Weight Tying`, `bias = False` |
| **Parámetros exactos** | **`10,621,184`** únicos (`4,194,304` embeddings compartidos + `6,426,880` bloques/norm) |
| **Tokenizador propio** | **`CIRYN-Tok-v1`** (Byte-Level BPE, `V = 16,384`, Unicode NFC, 0 `[UNK]`, 16 tokens ChatML `0..15`, SHA-256 `7ae9dbf6ac511e3b4a996cd05419a745a6873f77d6a3cf504deb95ba9c80ca29`) |
| **Idiomas** | Bilingüe **Español (ES)** e **Inglés (EN)** (mezcla `54.86% ES / 45.14% EN`) |
| **Formato de pesos** | `.safetensors` FP32 (`40.52 MB`, cero pickle) |
| **SHA-256 (`model.safetensors`)** | `2fbc89cf65e8d450592cdc5db73ec2915e6af227c25f24046b2462486a1ede67` |
| **Respaldo externo (Regla 18)** | Google Drive `CIRYN-1-Backups/05_Releases_Safetensors/CIRYN-1-small-v0.5.0-alpha/` (`ID: 1h-aQ3MYiiknWcbo30LbC-bDzLBejZYNE`) |

---

## 2. Datos de Entrenamiento y Licencias (`dataset_v1`)

Entrenado exclusivamente sobre **`dataset_v1`** (`250,530,899` tokens `np.uint16`; `train.bin` = `230,015,443` tokens):
- **Fuentes verificadas y licencias (Regla 11):**
  - `HuggingFaceFW/fineweb-2` (`spa_Latn`) — `ODC-By 1.0`
  - `wikimedia/wikipedia` (`20231101.es` y `20231101.en`) — `CC BY-SA 4.0` / `GFDL` *(con atribución obligatoria)*
  - `HuggingFaceFW/fineweb-edu` (`sample-10BT`) — `ODC-By 1.0`
  - `HuggingFaceTB/cosmopedia` (`stories`) — `Apache 2.0`
- **Controles de calidad y privacidad aplicados:** Normalización NFC, filtrado anti-OCR/calidad, validación de idioma (`fast-langdetect >= 0.80`), deduplicación exacta SHA-256 + aproximada MinHash LSH (`0.80`), enmascaramiento de PII (`<EMAIL>`, `<PHONE>`, `<IP>`, Luhn `<CARD>`) con descarte de documentos >5 coincidencias, y descontaminación de 13-gramas (`0` solapamiento verificado con `val`/`test`).
- **Pretraining ejecutado (`EXP-06-PRETRAIN-SMALL-001`):** `6,470` pasos × `32,768` tok/paso = **`212,008,960` tokens** (óptimo Chinchilla $20N$) en **`31.59 h`** netas sobre CPU Intel Core i5-1135G7 (`12` sesiones reanudables, `0` NaN).

---

## 3. Resultados de Evaluación Verificados (`EXP-07-EVAL-BASE-001`)

Evaluado sobre `test_es.bin` y `test_en.bin` estrictamente no vistos (`512` bloques no solapados por idioma = `524,288` tokens):

| Dimensión | Métrica medida |
| :--- | :--- |
| **Perplejidad `test_es`** | **`47.43`** (IC95% `[46.00, 48.92]`, loss `3.8594`, `5.568 bits/tok` — mejora **`362.8×`** vs aleatorio) |
| **Perplejidad `test_en`** | **`53.58`** (IC95% `[52.08, 55.13]`, loss `3.9812`, `5.744 bits/tok` — mejora **`322.4×`** vs aleatorio) |
| **Paridad bilingüe ES/EN** | Ratio `PPL_ES / PPL_EN = 0.8853` ($\Delta\text{PPL} = -6.15$) |
| **Fidelidad de idioma (20 prompts)** | **`100.0%` (`10/10` ES + `10/10` EN)** en ambos regímenes |
| **Repetición y diversidad (muestreo controlado)** | `rep-2 = 3.10%`, `rep-3 = 0.89%`, `rep-4 = 0.41%`, `distinct-1 = 81.28%`, `distinct-2 = 96.91%` |
| **Velocidad de inferencia CPU (KV-cache)** | **`143.8 tok/s`** (greedy, aceleración **`2.69×`** vs sin cache) / **`119–125 tok/s`** (muestreo controlado) |
| **Latencia TTFT (32 / 128 / 256 tok)** | **`11.2 ms` / `24.2 ms` / `43.5 ms`** |
| **Carga + SHA-256 / RAM pico / Estabilidad** | **`0.285 s`** / **`448.8 MB` RSS** / **`100/100`** generaciones seguidas con `0` fallos y `0` fugas |

---

## 4. Uso Previsto, Limitaciones Reales y Riesgos (Regla 16)

### Uso previsto de la versión `v0.5.0-alpha`
- Punto de partida verificado para el ajuste conversacional supervisado (**Fase 08 — SFT**).
- Investigación, experimentación educativa y demostración de entrenamiento completo desde cero de un LLM bilingüe en CPU local.

### Usos fuera de alcance y limitaciones explícitas
1. **No es todavía un asistente conversacional:** Esta versión Alpha es un **modelo base de continuación de texto**; aún no ha sido entrenado con pares usuario/asistente ni con cierre de turno `<|im_end|>`.
2. **Alucinaciones factuales inevitables:** Con `10.62M` parámetros (`40.5 MB`), el modelo inventa con frecuencia fechas, cifras, siglas y hechos históricos/científicos. **No debe utilizarse para asesoramiento médico, legal, financiero ni tareas críticas de precisión factual.**
3. **Sensibilidad a decodificación *greedy*:** En decodificación *greedy* pura (`T=0, repetition_penalty=1.0`) cae en bucles (`rep-2 = 68.7%`); se recomienda siempre `temperature=0.7–0.8`, `top_k=40`, `top_p=0.9` y `repetition_penalty=1.15`.
4. **Ventana de contexto acotada:** Máximo `512` tokens totales (prompt + respuesta).
5. **Sesgos heredados del corpus web/enciclopédico:** Aunque el corpus fue limpiado y filtrado contra PII, puede reflejar sesgos lingüísticos o culturales presentes en fuentes web públicas.
