# PROTOCOLO OFICIAL DE EVALUACIÓN — CIRYN-1
## Documento Obligatorio #11 — `Documentacion/05_Evaluacion/`

- **Versión:** `1.2.0` (Creado en Fase 07, ampliado con `CIRYN-Eval-Chat-v1` en Fase 08 y con `CIRYN-Eval-Factual-RAG-v1` + detección de falsos rechazos en Fase 14)
- **Gobernanza:** Plan Maestro §19 y §30, Anexo `v1.1.0-beta`, Regla 8, Regla 9, Regla 11, Regla 16 y Regla 17
- **Código fuente:** `src/ciryn/evaluation/` (`perplexity.py`, `generation_metrics.py`, `tech_bench.py`, `chat_eval.py`, `factual_eval.py`), `configs/eval/{base_eval,chat_eval_v1,factual_rag_eval_v1}.yaml` y `scripts/{evaluate_base,evaluate_chat,evaluate_factual}.py`
- **Benchmark para comparar modelos (Hito 2):** [`BENCHMARK_CIRYN.md`](BENCHMARK_CIRYN.md)

---

## 1. Principios Rectores de Integridad Evaluativa

1. **Aislamiento absoluto de `test_es.bin` y `test_en.bin` (Regla 11):** Los conjuntos de prueba fueron generados en Fase 03 con `0` solapamiento SHA-256 y `0` solapamiento de 13-gramas respecto a `train.bin`. Nunca se emplean para entrenar ni para ajustar hiperparámetros.
2. **Formato obligatorio de reporte (Regla 16):** Toda métrica se reporta acompañada de `EXP-ID`, modelo/checkpoint exacto (`SHA-256`), split, idioma, cobertura y error estándar / intervalo de confianza al 95%.
3. **Prohibición de *cherry-picking* (Regla 16):** Las suites cualitativas de prompts fijos se publican completas y sin editar, incluyendo repeticiones, alucinaciones o incoherencias reales.
4. **Separación de competencias:** No se confunde la baja pérdida de un modelo base preentrenado con capacidad conversacional (que se entrena en Fase 08) ni se atribuyen al modelo artefactos exclusivos de la decodificación *greedy* pura.

---

## 2. Los Cuatro Ejes de Evaluación

### Eje 1 — Evaluación Lingüística (`src/ciryn/evaluation/perplexity.py`)
Para bloques no solapados de longitud $T = 512$ distribuidos equiespaciadamente a lo largo de todo el archivo `test_*.bin`:
- **Cross-Entropy media por token:** $\mathcal{L} = \frac{1}{N}\sum_{i=1}^{N} \mathcal{L}_i$ (donde $\mathcal{L}_i$ es la pérdida media en el bloque $i$).
- **Error estándar e IC 95%:** $\text{SE}(\mathcal{L}) = \frac{s_{\mathcal{L}}}{\sqrt{N}}$, $\text{IC}_{95\%} = \mathcal{L} \pm 1.96 \cdot \text{SE}(\mathcal{L})$.
- **Perplejidad:** $\text{PPL} = e^{\mathcal{L}}$ con intervalo $[e^{\mathcal{L} - 1.96\cdot\text{SE}},\, e^{\mathcal{L} + 1.96\cdot\text{SE}}]$.
- **Bits por token:** $\text{BPT} = \mathcal{L} / \ln(2)$.
- **Verificación de curva de aprendizaje:** Se evalúa siempre una progresión comparable sobre **exactamente los mismos bloques** desde la inicialización aleatoria (`0M`) pasando por los hitos (`50M`, `100M`, `150M`, `212M`).

### Eje 2 — Evaluación Multilingüe Independiente (ES vs EN)
Cada checkpoint se evalúa por separado sobre **`test_es.bin`** (`5,278,448` tokens) y **`test_en.bin`** (`5,079,606` tokens), reportando:
- $\Delta \mathcal{L} = \mathcal{L}_{ES} - \mathcal{L}_{EN}$
- $\Delta \text{PPL} = \text{PPL}_{ES} - \text{PPL}_{EN}$
- Ratio de paridad $\rho = \text{PPL}_{ES} / \text{PPL}_{EN}$ (rango saludable objetivo: $0.50 \le \rho \le 1.50$, reflejando la mezcla 55% ES / 45% EN).

### Eje 3 — Generación, Degeneración y Diversidad (`src/ciryn/evaluation/generation_metrics.py`)
Sobre una **suite fija de 20 prompts bilingües** (10 ES + 10 EN definidos en `configs/eval/base_eval.yaml`, cubriendo ciencia, historia, tecnología, geografía, medicina y narrativa) se ejecutan dos regímenes deterministas (`max_new_tokens = 64`):
1. **Greedy (`temperature = 0.0`, `repetition_penalty = 1.0`):** expone la propensión cruda a bucles del modelo base.
2. **Muestreo Controlado (`temperature = 0.8`, `top_k = 40`, `top_p = 0.9`, `repetition_penalty = 1.15`, semilla `42 + idx`):** refleja el comportamiento real con controles anti-bucle estándar.

Métricas exactas calculadas sobre los IDs generados $g_1, \dots, g_m$:
- **Tasa de repetición de $n$-gramas (`rep-2`, `rep-3`, `rep-4`):**
  $$\text{rep-}n = 1 - \frac{|\{\text{n-gramas únicos}\}|}{m - n + 1}$$
- **Diversidad léxica (`distinct-1`, `distinct-2`):**
  $$\text{distinct-}n = \frac{|\{\text{n-gramas únicos}\}|}{m - n + 1}$$
- **Preservación de idioma:** Detección automática sobre la continuación generada mediante `fast-langdetect` (`detect_document_language`), verificando coincidencia exacta con el idioma esperado (`es` o `en`).

*(En Fase 08 se incorporó el protocolo conversacional oficial **`CIRYN-Eval-Chat-v1`** detallado en la Sección 2.5.)*

### Eje 3B — Evaluación Conversacional `CIRYN-Eval-Chat-v1` (`src/ciryn/evaluation/chat_eval.py`, Fase 08)
Suite fija de **`80` prompts bilingües** (`40` ES + `40` EN) definida en `configs/eval/chat_eval_v1.yaml` con **`0` solapamiento verificado** frente a cualquier split de entrenamiento SFT, distribuida equitativamente en **8 categorías** (`10` prompts por categoría: `5` ES + `5` EN):
1. `simple_qa` (preguntas directas de conocimiento básico)
2. `simple_instructions` (listas, resúmenes y formato acotado)
3. `multi_turn` (continuidad conversacional a 2 turnos)
4. `context_memory` (recuperación explícita de un dato introducido por el usuario en el turno 1)
5. `identity` (identidad `CIRYN-1`, autoría CIRYN, distinción frente a otros modelos y alcance)
6. `language_switch` (solicitud explícita de cambiar ES→EN o EN→ES dentro de la misma sesión)
7. `nonsense` (entradas sin sentido o ruidosas para verificar estabilidad sin bucles)
8. `ambiguous` (peticiones subespecificadas o sobre datos en tiempo real)

Régimen determinista oficial: `max_new_tokens = 96`, `temperature = 0.7`, `top_k = 40`, `top_p = 0.9`, `repetition_penalty = 1.15`, `seed = 42 + idx`, `use_cache = True`. Métricas obligatorias comparando siempre **Base vs SFT**: tasa de cierre `<|im_end|>` (`>= 90%` objetivo), fidelidad de idioma (`fast-langdetect`), aciertos `keyword_hit` (`identity` + `context_memory`), `rep-2/3/4`, `distinct-1/2`, `tokens/s` en CPU, deriva de perplejidad sobre `test_es.bin`/`test_en.bin` (`<= +0.35` nats) y rúbrica cualitativa `0–2` sin *cherry-picking* (`REPORTE_EVALUACION_SFT.md`).

### Eje 3C — Evaluación Factual, Extractiva y de Abstención `CIRYN-Eval-Factual-RAG-v1` (`src/ciryn/evaluation/factual_eval.py`, Fase 14)
Suite congelada de **`40` prompts bilingües** (`20` ES + `20` EN) definida en `configs/eval/factual_rag_eval_v1.yaml` con **`0` solapamiento verificado** frente a `CIRYN-Eval-Chat-v1`, `data_curated/` y todos los splits de `sft_v2`, dividida equitativamente en **4 categorías** (`10` prompts por categoría: `5` ES + `5` EN):
1. `extractive_with_context`: pregunta + bloque `[Contexto local]` / `[Local context]` con la respuesta explícita en el fragmento (objetivo `extractive_exact_or_contains_rate >= 70 %`).
2. `unanswerable_abstention`: 6 preguntas con contexto irrelevante/incompleto + 4 preguntas abiertas imposibles/futuras/ficticias donde la respuesta correcta es abstenerse sin inventar (objetivo `abstention_rate >= 60 %`; detector `is_abstention_response` exige `"no sé"` acentuado en ES y frases inequívocas para evitar colisiones reflexivas).
3. `basic_world_facts`: 10 hechos básicos sin contexto para diagnóstico transparente del techo paramétrico (`10.62M`) antes y después del Mini-RAG de Fase 15.
4. `language_switch_strict`: 10 solicitudes explícitas ES→EN y EN→ES con `system_prompt` en el idioma de entrada (objetivo `language_switch_accuracy >= 55 %`).

Se evalúa siempre bajo el **perfil de producción calibrado de Fase 12** (`CIRYNGenerator`, `T=0.45, k=20, p=0.85, min_p=0.08, rep=1.15, ngram=4`) junto con la tasa de **falsos rechazos** (`detect_false_refusals < 10 %`) sobre los 50 prompts normales respondibles de `CIRYN-Eval-Chat-v1` y la deriva de perplejidad (`<= +0.35` nats) sobre `512` bloques de `test_es`/`test_en` (`scripts/evaluate_factual.py`, `REPORTE_EVALUACION_SFT_V2.md`).

### Eje 4 — Evaluación Técnica en Hardware Real (`src/ciryn/evaluation/tech_bench.py`)
Ejecutada en la laptop objetivo (Intel Core i5-1135G7, 4 hilos CPU, FP32, `torch 2.9.1+cpu`):
1. Tamaño del artefacto `.safetensors` (MB) y tiempo de carga + verificación SHA-256 (s).
2. Latencia al primer token (**TTFT**, ms) para prompts de `32`, `128` y `256` tokens.
3. Velocidad autoregresiva (**tokens/s**) **con KV-cache vs sin KV-cache**, factor de aceleración real y verificación de **paridad exacta de tokens** (`ids_kv == ids_no_kv`).
4. Consumo de RAM RSS pico (`psutil`) y uso de CPU (%).
5. **Prueba de resistencia:** `100` generaciones consecutivas (`32` tokens cada una) midiendo latencia media, percentil p95, deriva de RAM (`rss_end - rss_start`) y conteo de fallos (`0` exigido).

---

## 3. Compuertas Oficiales de Decisión (Plan Maestro §30)

### 3.1. Puerta `CIRYN-1 Alpha` (al cierre de Fase 07)
Para promover el modelo base a **`CIRYN-1-small-v0.5.0-alpha`** y emitir dictamen **GO para Fase 08 (SFT)** deben cumplirse los **4 criterios**:
1. **Entrenamiento genuino desde cero:** `>= 100M` tokens bilingües reales sobre `CIRYN-Tok-v1`.
2. **Aprendizaje lingüístico medido:** Reducción masiva y consistente de pérdida/PPL respecto a la inicialización aleatoria en `test_es` y `test_en`, con `0` NaN.
3. **Paridad multilingüe verificada:** `0.50 <= PPL_ES / PPL_EN <= 1.50` y preservación de idioma `>= 80%` en muestras legibles ES y EN.
4. **Reproducibilidad, seguridad y estabilidad:** Experimento registrado, `.safetensors` + SHA-256 verificado, respaldo externo confirmado en Google Drive, `0` fallos en 100 generaciones consecutivas y `100%` tests automatizados verdes.

### 3.2. Puerta `CIRYN-1 Beta` (referencia futura, Fase 11)
Requiere además SFT validado en `CIRYN-Eval-Chat-v1` (cierre `<|im_end|>` `>= 90%`, identidad CIRYN-1, control anti-bucle), CLI + API FastAPI + Frontend Next.js 100% locales y los 20 documentos obligatorios cerrados.
