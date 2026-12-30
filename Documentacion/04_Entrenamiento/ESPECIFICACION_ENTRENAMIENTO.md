# ESPECIFICACIÓN DE ENTRENAMIENTO — CIRYN-1
## Documento Obligatorio #8 — `Documentacion/04_Entrenamiento/`

- **Versión:** `1.0.0` (Validado empíricamente en Fase 05)
- **Gobernanza:** `ADR-001`, `ADR-003`, `ADR-004`, Regla 7, Regla 9, Regla 10 y Regla 16
- **Perfiles oficiales:** `configs/train/smoke_micro.yaml` (Fase 05) y `configs/train/bench_small.yaml` (base para Fase 06)

---

## 1. Objetivo Matemático de Pretraining Autoregresivo

Dado un flujo de tokens tokenizados por `CIRYN-Tok-v1` ($V = 16{,}384$, `dtype=np.uint16`), cada ventana de longitud $T+1$ produce pares desplazados $(x, y) \in \{0, \dots, V-1\}^{B \times T}$ donde $y_{b,t} = x_{b,t+1}$. El entrenamiento minimiza la pérdida cross-entropy media por token:

$$\mathcal{L}(\theta) = -\frac{1}{B \cdot T} \sum_{b=1}^{B} \sum_{t=1}^{T} \log p_\theta(y_{b,t} \mid x_{b,1:t})$$

- **Línea base teórica en inicialización aleatoria:** $\mathcal{L}_0 \approx \ln(16{,}384) = 9.7041$ ($\text{PPL}_0 \approx 16{,}384$).
- **Valor medido en paso 0 (`EXP-05-HUMO-MICRO`):** `val_es = 9.7513` (`PPL 17,177.2`), `val_en = 9.7630` (`PPL 17,377.9`), confirmando inicialización bien calibrada y sin explosión de logits.
- **Soporte nativo para SFT futuro (Fase 08):** `CIRYNTransformer.forward()` acepta `ignore_index = -100` en `F.cross_entropy`, permitiendo enmascarar turnos de sistema/usuario sin modificar la arquitectura.

---

## 2. Optimizador y Agrupación de Parámetros (`AdamW`)

Implementado en `src/ciryn/training/optim.py` (`build_adamw_optimizer`):

| Parámetro | Valor oficial | Justificación técnica |
| :--- | :---: | :--- |
| Optimizador | `torch.optim.AdamW` (FP32) | Desacopla *weight decay* de la estimación de momentos adaptativos. |
| $\beta_1$ / $\beta_2$ | `0.9` / `0.95` | Estándar estable en pretraining de LLMs Decoder-only (menos memoria de gradientes antiguos que `0.999`). |
| $\epsilon$ | `1.0e-8` | Estabilidad numérica en FP32. |
| `weight_decay` (tensores 2D+) | `0.1` | Regularización aplicada a `tok_emb.weight` (compartido con `lm_head.weight` vía Weight Tying, deduplicado por `data_ptr()`) y proyecciones lineales `w_q, w_k, w_v, w_o, w_gate, w_up, w_down`. |
| `weight_decay` (tensores 1D) | `0.0` | Excluye explícitamente todos los pesos 1D de `RMSNorm` (`9` tensores / `2,304` params en `Micro`; `17` tensores / `4,352` params en `Small`). |
| `grad_clip` | `1.0` (norma L2 global) | Aplicado sobre parámetros entrenables únicos antes de `optimizer.step()`, con guarda estricta de finitud (`math.isfinite`). |

---

## 3. Planificador de Learning Rate (`Cosine Warmup`)

Implementado en `compute_cosine_warmup_lr(step, max_steps, warmup_steps, lr_max, lr_min)` sobre paso 0-indexado $s \in [0, S - 1]$ ($t = s + 1$):

1. **Fase de Warmup lineal ($1 \le t \le W$):**
   $$\eta(t) = \eta_{\max} \cdot \frac{t}{W}$$
2. **Fase de Decaimiento Cosenoidal ($W < t \le S$):**
   $$\eta(t) = \eta_{\min} + \frac{1}{2}\left(1 + \cos\!\left(\pi \cdot \frac{t - W}{S - W}\right)\right)(\eta_{\max} - \eta_{\min})$$

- **Valores oficiales:** $\eta_{\max} = 6.0 \times 10^{-4}$, $\eta_{\min} = 6.0 \times 10^{-5}$ ($10\%$ del pico), warmup $\approx 5\text{–}6.5\%$ de los pasos totales (`40` pasos en `smoke_micro.yaml`, `320` pasos en `bench_small.yaml`).

---

## 4. Perfiles de Entrenamiento Especificados y Validados

| Parámetro | `smoke_micro.yaml` *(Fase 05 — Ejecutado)* | `bench_small.yaml` *(Calibrado para Fase 06)* |
| :--- | :---: | :---: |
| Perfil de modelo | `CIRYN-1-Micro` (`7,407,872` params) | `CIRYN-1-Small` (`10,621,184` params) |
| Longitud de contexto ($T$) | `256` | `512` |
| Micro-batch ($B$) | `4` | **`2`** *(óptimo L2/L3 verificado en `EXP-04` y `EXP-05`)* |
| `grad_accum_steps` | `8` | `32` |
| Batch efectivo por paso | `8,192` tokens | `32,768` tokens |
| Pasos totales (`max_steps`) | `611` (`5,005,312` tokens) | `6,470` (`212,008,960` tokens, óptimo Chinchilla $20N$) |
| Hilos CPU (`torch_num_threads`) | `4` | `4` *(fallback silencioso térmico: `3`)* |
| Frecuencia `eval_interval` | Cada `50` pasos (`24` lotes por split) | Cada `250` pasos (`24` lotes por split) |
| Frecuencia `checkpoint_interval` | Cada `150` pasos (`keep_last_k = 3`) | Cada `500` pasos (`keep_last_k = 3` + `milestone_steps`) |

---

## 5. Resultados Reales de la Corrida de Humo (`EXP-05-HUMO-MICRO`) **[HECHO MEDIDO]**

Ejecutada en 2 sesiones consecutivas (`0 → 150` con `--max-session-steps 150` y `150 → 611` con `--resume latest`), completando **`5,005,312` tokens** sobre `dataset_v1` en `32.22 min` de cómputo neto (`~33.7 min` de reloj incluyendo 14 evaluaciones y 4 checkpoints):

| Paso | Tokens vistos | `val_es_loss` | `val_es_ppl` | `val_en_loss` | `val_en_ppl` | `val_mean_loss` | RSS (MB) |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `0` | `0` | `9.7513` | `17,177.2` | `9.7630` | `17,377.9` | `9.7571` | `587.1` |
| `50` | `409,600` | `7.5021` | `1,811.9` | `7.7058` | `2,221.2` | `7.6040` | `823.3` |
| `100` | `819,200` | `6.9858` | `1,081.2` | `7.1748` | `1,306.1` | `7.0803` | `849.9` |
| `150`* | `1,228,800` | `6.6045` | `738.4` | `6.8231` | `918.8` | `6.7138` | `835.0` |
| `250` | `2,048,000` | `6.2251` | `505.3` | `6.4678` | `644.1` | `6.3465` | `845.5` |
| `350` | `2,867,200` | `6.0182` | `410.8` | `6.2634` | `525.0` | `6.1408` | `880.0` |
| `450` | `3,686,400` | `5.8849` | `359.6` | `6.1463` | `467.0` | `6.0156` | `889.0` |
| `550` | `4,505,600` | `5.8165` | `335.8` | `6.0813` | `437.6` | `5.9489` | `901.6` |
| **`611`** | **`5,005,312`** | **`5.7943`** | **`328.4`** | **`6.0604`** | **`428.6`** | **`5.9274`** | **`915.2` (pico)** |

*\*Frontera exacta de parada segura y reanudación en vivo vía `--resume latest`.*

### Observaciones críticas (Regla 16)
1. **Descenso monótono y sin sobreajuste:** `train_loss` final (`5.8207`) acompaña de cerca a `val_mean_loss` (`5.9274`), sin divergencias ni picos de gradiente (`gnorm` estable entre `0.46` y `0.85`).
2. **Estabilidad térmica sostenida:** La Sesión 2 (`24.66 min` continuos) promedió **`2,665.9 tok/s`** (promedio acumulado `2,589.1 tok/s`), demostrando que el equipo sostiene alta velocidad sostenida sin colapso térmico ni fugas de RAM.
3. **Alcance cualitativo honesto a 5M tokens:** Las muestras greedy finales ya generan vocabulario, ortografía (acentos `años`) y separación idiomática correcta (ES permanece en ES, EN permanece en EN), pero exhiben repetición léxica propia de un modelo base diminuto con apenas `5M` tokens (~2.4% de un ciclo Chinchilla) y sin penalización de repetición ni SFT.

---

## 6. Especificación de Ajuste Conversacional Supervisado — SFT (Fase 08)

Implementado en `src/ciryn/data/sft_dataset.py` y `src/ciryn/training/sft_trainer.py` (`scripts/train_sft.py`), con esquema validado `SFTConfig` en `src/ciryn/config/schema.py`.

### 6.1. Plantilla `CIRYN ChatML v1` y Máscara de Pérdida (`loss_mask = -100`)
Cada conversación se serializa con los tokens especiales congelados de `CIRYN-Tok-v1`:
`<|im_start|><|system|>\n{sys}<|im_end|>\n<|im_start|><|user|>\n{usr}<|im_end|>\n<|im_start|><|assistant|>\n{asst}<|im_end|>\n`

- **Enmascaramiento estricto:** Las etiquetas objetivo `y` reciben `ignore_index = -100` en todos los tokens de `<|system|>`, `<|user|>`, cabeceras de rol (`<|im_start|><|assistant|>\n`) y relleno `<|pad|>`. El gradiente fluye **exclusivamente** sobre los tokens de contenido de cada turno de `<|assistant|>` y su delimitador de cierre **`<|im_end|>`** (`ID = 5`), validado unitariamente en `tests/test_sft.py`.
- **Padding dinámico por micro-lote:** `collate_sft_batch` rellena cada micro-batch únicamente hasta el múltiplo de 8 más cercano de su secuencia máxima (`<= 512`), reduciendo FLOPs desperdiciados en CPU.
- **Truncamiento seguro:** Si una conversación multi-turno excede `512` tokens, se conservan únicamente los pares `(user, assistant)` íntegros desde el inicio; nunca se trunca a mitad de una respuesta del asistente.
- **Peso de cada token en la pérdida (Fase 20, opcional):** solo cambia el entrenamiento; la evaluación en `val` sigue siendo por token y cada micro-lote de replay sigue pesando `1/n`.
  - `sft.loss_reduction`: `"token"` (por defecto) da el mismo peso a cada token supervisado del paso; `"example"` promedia dentro de cada conversación y después entre las conversaciones del paso.
  - `sft.decision_tokens` (`0`) y `sft.decision_token_weight` (`1.0`): multiplican el peso de los primeros tokens de cada respuesta del asistente. El promedio se divide entre la suma de los pesos, así que con `"example"` cada conversación sigue pesando igual.
  - Con otros valores, `train_loss` no se puede comparar con el de corridas anteriores; las pérdidas de `val` sí.
- **Cada cuánto se evalúa y se guarda:** `evals_per_epoch` veces por época o, si se indica `sft.eval_interval`, cada ese número de pasos.

### 6.2. Hiperparámetros Oficiales SFT y Control Anti-Olvido (`EXP-08-SFT-SMALL-001` y `002`)

| Parámetro | Stage-1 (`sft_small_v1.yaml` / `EXP-08-SFT-SMALL-001`) | Stage-2 Contingencia (`sft_small_v1_stage2.yaml` / `EXP-08-SFT-SMALL-002`) |
| :--- | :---: | :---: |
| Pesos iniciales (inmutables, SHA-256) | `CIRYN-1-small-v0.5.0-alpha` (`2fbc89cf...`) | `CIRYN-1-small-v0.6.0-sft` (`ff43339c...`) |
| Dataset SFT | `data/sft/v1` (`12,273` conv.) | `data/sft/v1_stage2` (`8,411` conv. concisas `<=96` sup + curadas) |
| Batch efectivo | `B=2 × grad_accum=16 = 32` conv./paso | `B=2 × grad_accum=16 = 32` conv./paso |
| Épocas / Pasos totales | `3.0` épocas (`1,149` pasos) | `2.0` épocas (`524` pasos; mejor checkpoint `step_131` = `0.5` ép.) |
| `lr_max` → `lr_min` (Cosine Warmup) | `8.0e-5` → `8.0e-6` (warmup `6%`) | `4.0e-5` → `4.0e-6` (warmup `8%`) |
| `weight_decay` / `betas` / `grad_clip` | `0.01` / `(0.9, 0.95)` / `1.0` | `0.01` / `(0.9, 0.95)` / `1.0` |
| **Replay de pretraining (`train.bin`)** | `0.00` (desactivado) | **`0.15` (15% de micro-lotes)** |
| Monitoreo anti-olvido (`val_es/en.bin`, `128` bl.) | Cada `0.5` épocas (`max_drift <= 0.35` nats) | Cada `0.5` épocas (`max_drift <= 0.35` nats) |
| Resultado medido (`val_sft_mean` / `drift` vs Alpha) | **`3.2567`** / `+0.2640` nats (`2.09 h`, `1,589.6 MB` RSS) | **`3.3139`** / **`+0.2599` nats** (`-0.0041` vs Stage-1; `49 min`, `1,441.5 MB` RSS) |
| Release exportado | `CIRYN-1-small-v0.6.0-sft` (`ff43339c...`) | **`CIRYN-1-small-v0.6.1-sft`** (`12b864fa...`, **GANADOR Fase 08**) |

---

## 7. Preentrenamiento de `CIRYN-1-Base-50M` en GPU (Hito 2, Fase 17)

Perfil `configs/train/pretrain_base_50m_gpu.yaml` con `configs/model/base_50m.yaml` (`ADR-011`, `ADR-012`). Se lanza con `torchrun` y `scripts/train.py`; el comando y los pasos en Kaggle están en la sección 11 de `MANUAL_ENTRENAMIENTO.md`. Los perfiles de CPU de las secciones 4 y 5 no cambian.

### 7.1. Precisión, paralelismo y datos
- **Hardware:** solo 2× NVIDIA T4 en Kaggle (acuerdo 17), un proceso por GPU con DDP (`nccl`). En CPU se mantiene FP32 para pruebas e inferencia.
- **FP16 con `GradScaler` (acuerdo 4):** `autocast` en el forward y orden fijo `scale(loss / accum).backward()` → `unscale_` → `clip_grad_norm_(1.0)` → `step` → `update`. Si la escala baja, el paso cuenta como saltado; tras `20` pasos saltados seguidos el entrenamiento se detiene. `RMSNorm` calcula en FP32.
- **Acumulación:** `grad_accum_steps` se calcula a partir de `target_effective_batch_tokens` y del número de GPU. Durante los micro-pasos intermedios no se sincronizan gradientes (`no_sync`).
- **Muestreo (`sampler_mode: sequential_epoch`, mezcla por secuencia, acuerdo 5):** ventanas de `1,024` tokens sin solapamiento, barajadas en cada época con la semilla `[seed, época]` y repartidas entre GPU sin repetirse. El cursor y la época se guardan en el checkpoint. No hay máscara de documento (acuerdo 7).
- **Checkpoints `ciryn_ckpt_v2`:** añaden el estado del `GradScaler`, el del muestreo, los pasos saltados y el RNG de CUDA de cada GPU. Solo escribe la GPU 0. `--resume` acepta una carpeta de solo lectura (`/kaggle/input/...`) y escribe en otra. Los checkpoints `v1` se siguen leyendo.

### 7.2. Receta (decisiones del equipo del 2026-12-20 y del 2026-12-23)

| Parámetro | Valor | Origen |
| :--- | :---: | :--- |
| Contexto ($T$) | `1,024` | Acuerdo 16 |
| Lote por GPU × GPU × acumulación | `16 × 2 × 2` | Medido en Kaggle (`EXP-17-PREVIA-KAGGLE-001`: cabe hasta `22` en FP16) |
| Tokens por paso | `65,536` | `target_effective_batch_tokens` |
| `max_steps` | `15,023` (`984,547,328` tokens) | Equipo, 2026-12-23: una pasada por los `984,571,366` tokens de entrenamiento de `dataset_v2` (acuerdo 6). Antes eran `15,259` pasos para `1,000M` |
| `require_single_pass` | `true` | El entrenamiento no arranca si `max_steps` no es una pasada exacta por el `train.bin` cargado (2026-12-26) |
| `warmup_steps` | `751` (`5 %`) | Equipo; antes `763` |
| `lr_max` → `lr_min` | `6.0e-4` → `6.0e-5` (coseno) | Equipo |
| AdamW | $\beta$ `(0.9, 0.95)`, `eps 1e-8`, `weight_decay 0.1`, `grad_clip 1.0` | Igual que la sección 2 |
| Evaluación | Cada `250` pasos, `24` lotes por idioma; si mejora, se guarda `best/` | Seguir la curva de validación |
| Checkpoint de rotación | Cada `750` pasos, `keep_last_k = 2` | Propuesto por Owen el 2026-12-25 y confirmado por Hernán el 2026-12-26; antes cada `250`. Si se corta la sesión, se pierden como mucho unos `21` min. Límite de `20 GB` en `/kaggle/working` |
| Sesión | `max_session_minutes = 690` | `30` min de margen antes de las `12 h` de Kaggle |

Los pasos salen de dividir los tokens de entrenamiento de `meta.json` (`splits.train.tokens`) entre `65,536`, y el calentamiento es el `5 %` de ese valor. La configuración apunta a `data/tokenized/v2`; en Kaggle la carpeta se indica con `--tokenized-dir`. Los hitos de guardado son `milestone_steps: [3750, 7500, 11250, 15023]`, aproximadamente cada cuarto del entrenamiento (Owen y Hernán, 2026-12-27).

### 7.3. Resultados medidos (`EXP-17-BENCH-50M-GPU`) **[HECHO MEDIDO]**
Ensayo B3 de 75 minutos con esta receta sin cambios y textos del repositorio:

| Métrica | Valor |
| :--- | :---: |
| Velocidad sostenida | `40,371 tok/s` (tramos de 10 min entre `40,030` y `40,564`) |
| Velocidad con evaluaciones y guardados | `39,433 tok/s` |
| Pasos saltados / NaN | `0` / `0` |
| Memoria por GPU (máx. reservada) | `12.6 GB` de `14.56 GB` |
| RAM por proceso | `1.72 GB` |
| Checkpoint completo | `580.07 MB`, `2.2`–`2.5 s` |
| Disco máximo | `2.3 GB` de `20 GB` |

**Estimado, no medido:** a `39,433 tok/s`, la receta completa tardaría unas `6.9 h`, dentro de una sola sesión de Kaggle. Las pérdidas del ensayo no indican calidad, porque los textos se repitieron `182` veces.

### 7.4. Umbrales del criterio 6 del plan
Aprobados por el equipo el 2026-12-20, con los datos de `EXP-17-BENCH-50M-GPU`:

- **Lote:** `16` por GPU.
- **Velocidad mínima:** `36,000 tok/s`, contando evaluaciones y guardados.
- **VRAM:** al menos `1.5 GB` libres por GPU.

El entrenador no los comprueba por sí solo; se miran en `metrics.jsonl`.
