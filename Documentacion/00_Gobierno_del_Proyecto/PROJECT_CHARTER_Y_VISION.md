# PROJECT CHARTER, VISIÓN Y REQUISITOS DE CIRYN-1
## Documentos Obligatorios #1, #2 y #3 — Gobierno del Proyecto

- **Proyecto:** CIRYN-1 (Large Language Model propio de CIRYN)
- **Organización:** CIRYN — Artificial Intelligence Research & Development
- **Fase de creación:** Fase 0 (Investigación y Planificación) · **Cerrado y verificado en Fase 11 (`v1.0.0-beta`)**
- **Fecha:** 2026-11-28 *(actualización final de cierre: 2026-12-01)*
- **Estado:** **Cerrado y certificado — `CIRYN-1-small-v1.0.0-beta` (`BETA_APPROVED` 4/4 criterios §30.2)**

---

## 1. Project Charter (Documento #1)

### 1.1. Propósito del proyecto
Establecer la primera iniciativa formal de investigación, arquitectura e ingeniería de modelos de lenguaje propios de **CIRYN**, demostrando la capacidad interna de construir, entrenar desde cero, evaluar y desplegar localmente un modelo Transformer autoregresivo bilingüe (español e inglés) sin dependencia de APIs ni pesos preentrenados de terceros.

### 1.2. Patrocinador y Gobernanza
- **Dirección y aprobación de hitos:** Responsable humano de CIRYN (autoridad exclusiva de aprobación entre fases según Regla 5).
- **Ejecución técnica asistida:** Equipo de agentes de Google Antigravity coordinados centralmente bajo el [Reglamento General de Desarrollo](REGLAMENTO_GENERAL_DE_DESARROLLO.md).
- **Normativa vinculante:** Las 20 reglas del Reglamento General prevalecen sobre cualquier instrucción particular de fase.

### 1.3. Alcance de alto nivel y exclusiones
- **Incluye:** Investigación y planificación (Fase 0), entorno reproducible en Windows CPU (Fase 1), tokenizador propio Byte-Level BPE 16K (Fase 2), pipeline de datos auditable ES/EN (Fase 3), arquitectura Decoder-only Transformer moderna (Fase 4), validación de entrenamiento y benchmarks CPU (Fase 5), pretraining desde pesos aleatorios (Fase 6), evaluación cuantitativa/multilingüe (Fase 7), SFT conversacional (Fase 8), motor de inferencia local CLI + FastAPI (Fase 9), interfaz web local Next.js/TS (Fase 10) e integración `CIRYN-1 Beta` (Fase 11).
- **Excluye en v1:** Pesos preentrenados de terceros, dependencia de GPU dedicada obligatoria, entrenamiento distribuido multi-nodo, RLHF/DPO, RAG externo, multimodalidad y despliegue cloud multiusuario.

### 1.4. Restricciones clave
1. **Hardware inicial:** Dell Inspiron 15 3520, Intel Core i5-1135G7 (4C/8T), 16 GB RAM DDR4-3200, sin GPU dedicada utilizable para entrenamiento PyTorch, 313.15 GiB SSD NVMe libres.
2. **Calidad y trazabilidad:** Cero avances sin pruebas, documentación y cierre formal de fase con Git/GitHub.
3. **Honestidad técnica:** Diferenciación estricta entre lo medido, lo estimado, lo implementado y lo validado (Regla 16).

---

## 2. Documento de Visión (Documento #2)

### 2.1. Visión estratégica
Construir una familia evolutiva de modelos de lenguaje propios (**familia CIRYN**) donde cada generación amplíe capacidades, idiomas y escala sobre una base de ingeniería reproducible, transparente y auditable.

### 2.2. Posicionamiento de CIRYN-1
CIRYN-1 no busca competir en conocimiento general con modelos comerciales de decenas o cientos de miles de millones de parámetros. Su valor estratégico radica en:
1. **Soberanía tecnológica:** Control integral de tokenizador, corpus, arquitectura, entrenamiento, checkpoints e inferencia.
2. **Prioridad real al español:** Diseño bilingüe equilibrado (55% español / 45% inglés) desde el vocabulario base.
3. **Arquitectura escalable:** El mismo código y contratos de configuración que entrenan `CIRYN-1-Small` (10.62M) en CPU podrán escalar a `CIRYN-1-Exp` (42.22M) y generaciones futuras (`100M–1B+`) en GPU sin rediseño estructural.

### 2.3. Filosofía de progresión por capacidades
Las capacidades se construyen y evalúan por separado:
1. Aprendizaje de patrones estadísticos del lenguaje (pretraining).
2. Generación coherente de texto controlado (inferencia).
3. Adherencia a formato conversacional multi-turno e identidad (SFT).
4. Seguimiento de instrucciones simples y detección de entradas sin sentido (evaluación conversacional).

---

## 3. Requisitos Funcionales y No Funcionales (Documento #3)

### 3.1. Requisitos Funcionales
| ID | Requisito | Fase de verificación |
| :--- | :--- | :---: |
| **RF-01** | Tokenizador Byte-Level BPE propio (`V=16,384`, NFC, 0 `[UNK]`, tokens ChatML). | Fase 2 |
| **RF-02** | Pipeline de datos auditable con licencias, detección de idioma, limpieza, deduplicación exacta/aproximada, filtro PII y binarios `uint16` `mmap`. | Fase 3 |
| **RF-03** | Modelo Decoder-only Transformer modular configurable por YAML + validación Pydantic (`RoPE`, `Pre-RMSNorm`, `SwiGLU`, `MHA/GQA`, `Weight Tying`). | Fase 4 |
| **RF-04** | Entrenamiento autoregresivo desde cero con Cross-Entropy, `AdamW`, warmup + cosine decay, `grad_accum` y `grad_clip`. | Fases 5 y 6 |
| **RF-05** | Checkpointing atómico (`.safetensors` + estado de entrenamiento + SHA-256) y reanudación exacta ante pausas o cortes. | Fases 5 y 6 |
| **RF-06** | Evaluación cuantitativa separada por idioma (`test_es` y `test_en`), métricas de repetición y benchmarks técnicos. | Fase 7 |
| **RF-07** | Entrenamiento SFT conversacional con enmascaramiento de pérdida en sistema/usuario (`ignore_index=-100`). | Fase 8 |
| **RF-08** | Motor de inferencia local con KV-cache, greedy, temperature, top-k, top-p, repetition penalty y stop tokens. | Fase 9 |
| **RF-09** | CLI interactiva + API local FastAPI con streaming SSE y validación de entradas. | Fase 9 |
| **RF-10** | Aplicación web local (Next.js + React + TS) con chat, historial local, controles de generación y versión del modelo, sin APIs LLM externas. | Fase 10 |

### 3.2. Requisitos No Funcionales
| ID | Categoría | Criterio medible |
| :--- | :--- | :--- |
| **RNF-01** | Memoria RAM | Proceso de entrenamiento ≤ 3.0 GB RSS (límite duro 3.5 GB) en `CIRYN-1-Small`. |
| **RNF-02** | Almacenamiento | Huella total local ≤ 30 GB (<10% del espacio libre). |
| **RNF-03** | Estabilidad térmica | Sesiones configurables por tiempo/pasos, hilos CPU ajustables (`3–4`), pausa limpia por señal. |
| **RNF-04** | Reproducibilidad | Semillas deterministas, config congelada y registro completo de cada experimento (Regla 9). |
| **RNF-05** | Seguridad | Inferencia exclusivamente vía `.safetensors`, `.gitignore` estricto sin secretos ni datos grandes, API solo en `127.0.0.1`. |
| **RNF-06** | Calidad de software | Tipado estático, `ruff`, `pytest` con cobertura de tensores/causalidad/gradientes/checkpoints. |
| **RNF-07** | Portabilidad futura | Código agnóstico de dispositivo (`cpu` / `cuda`) sin reescritura de arquitectura. |

---

## 4. Trazabilidad de los 20 Documentos Obligatorios y Verificación Final Beta (`v1.0.0-beta`)

La matriz completa de responsabilidad, ruta y fase de los 20 documentos obligatorios reside en la Sección 29 del [Plan Maestro de Implementación](../../Fases%20de%20implementacion/00_Plan_Maestro/PLAN_MAESTRO_CIRYN_1.md) y su auditoría final (`20/20` presentes y verificados) en [AUDITORIA_FINAL_BETA.md](../05_Evaluacion/AUDITORIA_FINAL_BETA.md).

### 4.1. Estado de Cumplimiento de Requisitos al Cierre de Fase 11 (`2026-12-01`)

| ID | Resultado Medido y Verificado | Estado |
| :--- | :--- | :---: |
| **RF-01** | `CIRYN-Tok-v1` (`V=16,384`, NFC, `0 UNK`, `210/210` round-trip, 16 tokens ChatML, SHA-256 `7ae9dbf6...`) | **Verificado (Fase 02)** |
| **RF-02** | `dataset_v1` (`250.53M` tokens `uint16` `mmap`, `54.86% ES / 45.14% EN`, MinHash + PII + `0` overlap) | **Verificado (Fase 03)** |
| **RF-03** | `CIRYNTransformer` modular (RoPE, Pre-RMSNorm, SwiGLU, MHA/GQA, Weight Tying, `Small=10,621,184` params) | **Verificado (Fase 04)** |
| **RF-04** | `EXP-06-PRETRAIN-SMALL-001` (`212,008,960` tokens Chinchilla $20N$, `31.59 h`, `0` NaN, `val_es/en` PPL `45.32/54.08`) | **Verificado (Fases 05–06)** |
| **RF-05** | Checkpointing atómico dual `.safetensors` + `trainer_state.pt` + SHA-256; `11/11` reanudaciones exactas en Fase 06 | **Verificado (Fases 05–06)** |
| **RF-06** | `EXP-07-EVAL-BASE-001` (`test_es PPL 47.43`, `test_en PPL 53.58`, ratio `0.885`, Puerta Alpha `4/4`) | **Verificado (Fase 07)** |
| **RF-07** | `EXP-08-SFT-SMALL-001/002` (`loss_mask=-100`, `15%` replay, `im_end 95.0%` / `92.5%` prod, drift `+0.2426` nats) | **Verificado (Fase 08)** |
| **RF-08** | `CIRYNGenerator` con KV-cache (`165.9 tok/s`, paridad exacta), `no_repeat_ngram_size=4` (`rep-4=0.00%`) y UTF-8 lossless | **Verificado (Fase 09)** |
| **RF-09** | CLI `ciryn-chat` + API FastAPI local (`127.0.0.1:8000`) JSON/SSE, candado `429` y `100/100` generaciones sin fugas | **Verificado (Fase 09)** |
| **RF-10** | `CIRYN-1 Studio` (`frontend/`, Next.js 15.5 + React 19 + TS `strict`), `localStorage`, SSE + `AbortController`, E2E en vivo | **Verificado (Fases 10–11)** |
| **RNF-01** | Pico RAM medido: `1,106.8 MB` en pretraining, `1,589.6 MB` en SFT, `571.2 MB` API+Web (muy por debajo de `3.0 GB`) | **Cumplido** |
| **RNF-02** | Huella total local en `C:\Projects\CIRYN-1`: **`5.40 GB`** (`<= 30 GB`) | **Cumplido** |
| **RNF-03** | 12 sesiones acotadas con lanzadores `.bat`, `STOP_REQUESTED.flag`, 4 hilos CPU y `0` cierres térmicos | **Cumplido** |
| **RNF-04** | Semillas fijas, configs congeladas y 10 experimentos formales (`EXP-02`..`EXP-11`) registrados en `experiments/` | **Cumplido** |
| **RNF-05** | `.safetensors` zero-pickle + SHA-256, `0` secretos/binarios en 322 rutas Git, API exclusiva en `127.0.0.1` | **Cumplido** |
| **RNF-06** | `77/77` `pytest` Python + `0` `ruff` + `0` `mypy` (50 archivos) + `6/6` tests Node + `0` `tsc`/`eslint` | **Cumplido** |
| **RNF-07** | Arquitectura y entrenador agnósticos (`cpu`/`cuda`) + perfiles GQA `Plus` (`18.88M`) y `Exp` (`42.22M`) listos | **Cumplido** |
