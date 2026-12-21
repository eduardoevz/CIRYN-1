# DOCUMENTO DE ARQUITECTURA DEL MODELO — `CIRYNTransformer`
## Documento Obligatorio #5 — `Documentacion/01_Arquitectura/`

- **Versión:** `1.0.0` (Fase 04 — 2026-11-28)
- **Implementación:** `src/ciryn/model/` (100% PyTorch puro `2.9.1+cpu`, sin `transformers` ni pesos externos)
- **Tokenizador acoplado:** `CIRYN-Tok-v1` (`vocab_size = 16,384`, `ADR-002`)
- **Decisiones arquitectónicas vinculadas:** `ADR-001`, `ADR-003`, `ADR-004`

---

## 1. Diseño Arquitectónico General

`CIRYNTransformer` es un **Decoder-only Transformer autoregresivo moderno** parametrizado por configuración YAML validada con Pydantic (`ModelConfig`), que comparte exactamente el mismo código base para perfiles locales en CPU (`Micro`, `Small`, `Plus`) y perfiles futuros en GPU (`Exp`, `Scale`).

### Componentes implementados (`src/ciryn/model/`)
1. **`RMSNorm` (`norm.py`):** Normalización Pre-Norm sin sesgo con acumulación de varianza en FP32 estable ($\epsilon = 10^{-6}$).
2. **`RotaryEmbedding` (`rope.py`):** Codificación posicional rotatoria (**RoPE**, $\theta = 10{,}000$, buffers no persistentes `cos_cached` / `sin_cached`) con soporte de `pos_offset` para KV-cache y validación de desbordamiento `pos_offset + T <= max_seq_len`.
3. **`CausalSelfAttention` (`attention.py`):** Proyecciones `w_q`, `w_k`, `w_v`, `w_o` (`bias=False`), soporte unificado **MHA y GQA** mediante `F.scaled_dot_product_attention` (en GQA se repiten K y V antes de la llamada, porque `enable_gqa=True` es más lento en la T4; la caché KV los guarda sin repetir, `EXP-17-PREVIA-KAGGLE-001`) y **3 regímenes exactos de máscara causal** (mitigación de `R4.1`):
   - `past_len == 0` (entrenamiento / prefill): `is_causal=True, attn_mask=None`.
   - `past_len > 0` y `T_q == 1` (decodificación incremental): `is_causal=False, attn_mask=None`.
   - `past_len > 0` y `T_q > 1` (continuación por bloques): máscara booleana explícita `(T_q, past_len + T_q)` con `k_pos <= q_pos` y `is_causal=False`.
4. **`SwiGLU` (`ffn.py`):** Red Feed-Forward de 3 matrices (`w_gate`, `w_up`, `w_down`, `bias=False`): $\text{SwiGLU}(x) = (\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})) W_{\text{down}}$.
5. **`CIRYNTransformer` (`transformer.py`):**
   - **Weight Tying:** `lm_head.weight = tok_emb.weight` (`data_ptr()` idéntico).
   - **Inicialización controlada:** $\mathcal{N}(0, 0.02^2)$ general; proyecciones residuales `w_o` y `w_down` escaladas por $0.02 / \sqrt{2L}$; `RMSNorm.weight = 1.0`.
   - **Pérdida autoregresiva:** Cross-Entropy con soporte nativo de `ignore_index = -100` (listo para enmascaramiento SFT en Fase 08).
   - **Serialización segura `.safetensors` (`R4.2`):** Escritura atómica `.tmp → SHA-256 → os.replace`, omitiendo `lm_head.weight` cuando hay Weight Tying para evitar duplicación y re-enlazándolo al cargar.

```mermaid
flowchart TD
    IN["input_ids (B, T) int64"] --> EMB["tok_emb (V=16384, d)"]
    EMB --> BLK["TransformerBlock x L (Pre-RMSNorm)"]
    BLK --> NORM["final_norm (RMSNorm)"]
    NORM --> HEAD["lm_head (Weight Tied a tok_emb.weight)"]
    HEAD --> OUT["CIRYNOutput: logits (B, T, 16384), loss opcional, past_key_values"]
```

---

## 2. Perfiles Oficiales Verificados (`tests/test_model.py`)

Conteo exacto verificado al entero tanto por fórmula (`ModelConfig.expected_parameters()`) como por introspección real de tensores únicos (`CIRYNTransformer.count_parameters()`):

| Perfil (`configs/model/`) | $L$ | $d$ | $n_h / n_{kv}$ | $d_{ff}$ | $T$ | $V$ | Parámetros totales exactos | No-embedding | Peso `.safetensors` FP32 |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :---: | :---: | :---: |
| `micro_7m.yaml` | 4 | 256 | 4 / 4 (MHA) | 704 | 256 | 16,384 | **`7,407,872`** | `3,213,568` | ~`29.6 MB` |
| **`small_10m.yaml` (Objetivo CPU)** | **8** | **256** | **4 / 4 (MHA)** | **704** | **512** | **16,384** | **`10,621,184`** | **`6,426,880`** | **~`42.5 MB`** |
| `plus_19m.yaml` | 8 | 384 | 6 / 2 (GQA 3:1) | 1,024 | 512 | 16,384 | **`18,880,896`** | `12,589,440` | ~`75.5 MB` |
| `exp_42m.yaml` | 12 | 512 | 8 / 2 (GQA 4:1) | 1,408 | 1,024 | 16,384 | **`42,217,984`** | `33,829,376` | ~`168.9 MB` |
| **`base_50m.yaml` (Hito 2, GPU, `ADR-011`)** | **15** | **512** | **8 / 2 (GQA 4:1)** | **1,408** | **1,024** | **16,384** | **`50,675,200`** | **`42,286,592`** | **`202.7 MB`** (medido) |

`CIRYN-1-Base-50M` se añadió en la Fase 17, sin máscara de documento (acuerdo 7). `tests/test_model.py` comprueba su conteo, la causalidad y la caché KV con el contexto completo de `1,024` tokens. En Kaggle, con 2× T4 y FP16, entrena a `40,371 tok/s` y su checkpoint completo ocupa `580.07 MB` (`EXP-17-BENCH-50M-GPU`); genera los mismos tokens en GPU que en CPU.

---

## 3. Verificación Matemática (Regla 8)

Verificado en `tests/test_model.py` (`40/40` pruebas totales del repositorio en verde):
- **Invarianza causal estricta:** diferencia máxima exactamente **`0.0`** en posiciones `<= t` al perturbar tokens en `> t`, tanto en MHA (`4/4`) como en GQA (`4/2`).
- **Paridad KV-cache (`atol=1e-5`):** coincidencia exacta entre forward completo, decodificación incremental 1 token/paso y continuación por bloques (`T_q=4` sobre `past_len=8`), tanto en MHA como en GQA.
- **Weight Tying + `.safetensors`:** `tok_emb.weight.data_ptr() == lm_head.weight.data_ptr()` verificado antes y después de guardar/recargar, sin bytes duplicados en disco y con rechazo inmediato ante hash SHA-256 alterado.
- **Gradientes y pérdida inicial:** pérdida aleatoria inicial medida `9.75–9.77` ($\ln(16384) \approx 9.704$), gradientes finitos y no nulos en el 100% de los parámetros, y verificación exacta de `ignore_index=-100`.

---

## 4. Micro-Benchmark Real en CPU (`EXP-04-20261128-001`)

Medición real en **Dell Inspiron 15 3520 — Intel Core i5-1135G7 (`torch 2.9.1+cpu`, AVX-512, FP32)** sobre 10 pasos `forward + backward` (sin paso `AdamW` ni E/S de disco; se calibrará completo en Fase 05):

| Perfil | $B$ | $T$ | Hilos | `ms / paso` | `tokens / s` | `GFLOP/s` reales | Pico RAM RSS | Proyección 100M / 212M tok *(solo fwd+bwd)* |
| :--- | :-: | :-: | :-: | :---: | :---: | :---: | :---: | :---: |
| `CIRYN-1-Micro` | 4 | 256 | 4 | `382.0 ms` | **`2,680.3`** | `127.57` | `467.8 MB` | `10.4 h` / `22.0 h` |
| `CIRYN-1-Small` | 2 | 512 | 3 | `643.6 ms` | `1,591.0` | `121.41` | `682.9 MB` | `17.5 h` / `37.0 h` |
| **`CIRYN-1-Small` (Óptimo medido)** | **2** | **512** | **4** | **`517.3 ms`** | **`1,979.5`** | **`151.06`** | **`744.9 MB`** | **`14.0 h` / `29.8 h`** |
| `CIRYN-1-Small` | 4 | 512 | 3 | `1,255.8 ms` | `1,630.9` | `124.45` | `1,079.5 MB` | `17.0 h` / `36.1 h` |
| `CIRYN-1-Small` | 4 | 512 | 4 | `1,263.1 ms` | `1,621.4` | `123.73` | `1,088.2 MB` | `17.1 h` / `36.3 h` |

**Hallazgo clave para Fase 05 (Regla 10):** `B=2, T=512, threads=4` supera a `B=4, T=512, threads=4` en **+22.1% de rendimiento** (`1,979.5` vs `1,621.4 tok/s`) y ahorra **`343 MB` de RAM** (`744.9` vs `1,088.2 MB`) gracias a mejor localidad de caché L2/L3 en Tiger Lake. Para Fase 05–06 se recomienda **`micro_batch = 2` + `grad_accum = 32`** (mismo batch efectivo de `32,768` tokens/paso).
