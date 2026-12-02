# REGISTRO DE INCIDENCIAS — FASE 14 (SFT v2 EXTRACTIVO, ABSTENCIÓN Y `language_switch`)
## CIRYN-1 — `Documentacion/07_Registro_de_Incidencias/`

Registro auditable conforme a la **Regla 15** del Reglamento General de Desarrollo. Ninguna incidencia resuelta se oculta ni se elimina.

---

## INC-020: `datasets==4.8.5` rechazó scripts Python heredados en `facebook/mlqa`, `ccasimiro/squad_es` y `PlanTL-GOB-ES/SQAC`

- **ID:** `INC-020`
- **Fecha:** 2026-12-01
- **Contexto:** Sondeo de solo lectura previo al diseño de `scripts/prepare_sft_v2.py` para verificar la disponibilidad de las fuentes QA extractivas ES/EN propuestas en `PLAN_FASE_14_SFT_V2.md` y `ADR-008`.
- **Gravedad:** Media (bloqueaba la ingesta automática si no se sustituían las fuentes con script `.py` por repositorios Parquet nativos).
- **Descripción:** Al invocar `load_dataset(...)` con `datasets==4.8.5`, los repositorios `facebook/mlqa`, `ccasimiro/squad_es` y `PlanTL-GOB-ES/SQAC` lanzaron `RuntimeError: Dataset scripts are no longer supported`.
- **Causa raíz comprobada:** `datasets>=4.0` eliminó definitivamente el soporte de ejecución de scripts Python heredados (`.py`) en Hugging Face Hub por seguridad y reproducibilidad, requiriendo datasets en formato Parquet nativo (`refs/convert/parquet` o repositorios Parquet directos).
- **Solución aplicada:**
  1. Verificar fuentes equivalentes **100 % Parquet nativas con licencias abiertas compatibles (Regla 11)**:
     - **`CarPeAs/squad-es-v2-1-filtrado`** (`CC BY 4.0`, `68,731` respondibles + `34,407` no respondibles en español).
     - **`AdaMLLab/mlqa_repaired`** (`mlqa.es.es`, `CC BY-SA 3.0`, `5,253` pares extractivos en español).
     - **`google/xquad`** (`xquad.es` + `xquad.en`, `CC BY-SA 4.0`, `1,190` ES + `1,190` EN).
     - **`rajpurkar/squad_v2`** (`CC BY-SA 4.0`, `86,821` respondibles + `43,498` no respondibles en inglés).
  2. Documentar las licencias y conteos exactos en `scripts/prepare_sft_v2.py`, `experiments/EXP-14-SFT-DATA-001..003/summary.json` y `ESTRATEGIA_Y_INVENTARIO_DATOS.md`.
- **Archivos afectados:** `scripts/prepare_sft_v2.py`, `Documentacion/03_Datasets/ESTRATEGIA_Y_INVENTARIO_DATOS.md`.
- **Pruebas posteriores:** `EXP-14-SFT-DATA-001`, `002` y `003` completados en `17–21 s` cada uno sin errores y con `0` solapamiento verificado.
- **Estado:** **Resuelta y verificada.**

---

## INC-021: Colisión léxica en detector de abstención ES, solapamiento legacy de `sft_v1_stage2` y sub-extracción inicial en `EXP-14-SFT-V2-001/002`

- **ID:** `INC-021`
- **Fecha:** 2026-12-01
- **Contexto:** Verificación de `src/ciryn/evaluation/factual_eval.py`, construcción de `data/sft/v2` (`prepare_sft_v2.py`) y diagnóstico de resultados de las corridas 1 y 2 (`EXP-14-EVAL-SFT2-001` y `002`).
- **Gravedad:** Alta (afectaba la precisión del evaluador, la garantía anti-fuga y el rendimiento real de lectura extractiva y falsos rechazos del modelo `10.62M`).
- **Descripción de los tres sub-problemas detectados:**
  1. **Detector de abstención (`factual_eval.py`):** La frase normalizada sin acento `"no se "` en español colisionaba con verbos reflexivos normales (p. ej. `"no se ven las estrellas"`), produciendo falsos positivos de abstención; en inglés faltaba la variante `"do not have live or verified"`.
  2. **Solapamiento legacy de 12 registros en `sft_v1_stage2`:** La aserción estricta `eval_factual_overlap == 0` de `prepare_sft_v2.py` detectó y bloqueó automáticamente 12 preguntas de `sft_v1_stage2` que coincidían con prompts de la nueva suite fija `CIRYN-Eval-Factual-RAG-v1`.
  3. **Sub-extracción (`20 %`) y sobre-abstención (`false_ref = 38 % → 16 %`) en Runs 1 y 2:** En `EXP-14-SFT-V2-001`, la combinación de respuestas SQuAD de *span* corto (`"Según el contexto, 1911."`) con `val` desbalanceada hacia chat general congeló el mejor checkpoint en `step 190` (`ep 0.5`), dejando `ext = 20 %`, `abs = 20 %` y `false_ref = 38 %`. En `EXP-14-SFT-V2-002` (contextos recortados a la oración clave y `val` 50/50), la abstención subió a `70 %` y `im_end` a `100 %`, pero la extracción permaneció en `20 %` y `false_ref` en `16 %`.
- **Causas raíz comprobadas:**
  1. La normalización sin tildes unifica `"no sé"` (saber) con `"no se"` (pronombre reflexivo).
  2. La suite `CIRYN-Eval-Factual-RAG-v1` contiene preguntas básicas frecuentes que aparecían incidentalmente en `OASST2`/`Aya`/`Dolly` dentro de `sft_v1_stage2`.
  3. Un modelo causal de `10.62M` parámetros no consigue generalizar la copia de un *span* aislado de 1–3 palabras desde contextos largos, pero sí aprende a copiar de forma fiable una **oración completa** precedida por un prefijo uniforme (`"Según el contexto: ..."` / `"Based on the context: ..."`).
- **Soluciones aplicadas:**
  1. Corregir `is_abstention_response` en `src/ciryn/evaluation/factual_eval.py` para exigir `"no sé"` acentuado en el texto original y frases inequívocas de abstención; verificado con **`300/300` verdaderos positivos** en `ciryn_abstention_es_en.jsonl`, **`0/440` falsos positivos** en `ciryn_basics_and_switch_es_en.jsonl` y pruebas unitarias en `tests/test_evaluation.py`.
  2. Añadir filtrado automático contra `CIRYN-Eval-Factual-RAG-v1` sobre `sft_v1_stage2` en `scripts/prepare_sft_v2.py` (`skipped_stage2_eval_overlap: 12`, confirmando `0` fuga residual en las 3 construcciones `EXP-14-SFT-DATA-001..003`).
  3. Ejecutar pulido Stage-2 (`--profile polish`, `EXP-14-SFT-DATA-003` + `EXP-14-SFT-V2-003`, 100 % copia de oración completa con señal uniforme y 12 plantillas diversificadas de abstención) y combinar los pesos en la misma trayectoria mediante **Model Soup convexo** (`scripts/merge_sft2_soup.py`, $\alpha = 0.70$) produciendo **`CIRYN-1-small-v0.8.3-sft2`**.
- **Archivos afectados:** `src/ciryn/evaluation/factual_eval.py`, `scripts/prepare_sft_v2.py`, `scripts/merge_sft2_soup.py`, `configs/sft/sft_small_v2_c2.yaml`, `configs/sft/sft_small_v2_c3.yaml`, `tests/test_evaluation.py`.
- **Pruebas posteriores:** `EXP-14-EVAL-SFT2-FINAL` (`ext = 80.0 %`, `sw = 100.0 %`, `im_end = 100.0 %`, `rep-4 = 0.00 %`, `false_ref = 8.0 %`, `drift = +0.1708` nats, `abs = 50.0 %` vs `0.0 %` en Beta) + `84/84` `pytest`.
- **Estado:** **Resuelta y verificada.**
