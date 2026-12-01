# PLAN DE IMPLEMENTACIÓN — FASE 14: SFT v2 (LECTURA EXTRACTIVA, ABSTENCIÓN Y `language_switch`)
## CIRYN-1 (`v1.1.0-beta`) — `Fases de implementacion/14_SFT_v2_Extractivo_Abstencion/`

- **Estado:** Plan formal elaborado en ciclo de extensión `v1.1.0-beta` (**NO iniciar sin aprobación humana — Regla 5 y Regla 20**)
- **Referencia arquitectónica:** `ANEXO_V1_1_MEJORAS_CPU.md` y `ADR-008` (`Documentacion/08_Decisiones_Tecnicas/ADRS_EXTENSION_V1_1.md`)

---

## 1. Identificación y Nombre de la Fase
**FASE 14 — Curaduría de `sft_v2`, Nueva Suite `CIRYN-Eval-Factual-RAG-v1` y Entrenamiento SFT v2 Anti-Alucinación (`CIRYN-1-small-v0.8.0-sft2`).**

## 2. Objetivo General
Alinear los pesos base ganadores (`CIRYN-1-small-v0.7.0-anneal` de Fase 13, o `v0.5.0-alpha` si se activó contingencia) mediante un ajuste supervisado de segunda generación (`sft_v2`) especializado en las capacidades más útiles para un LLM de `10.62M` parámetros: **extracción fiel desde un contexto inyectado** (preparando el terreno al Mini-RAG de Fase 15), **abstención honesta ante datos desconocidos**, **cambio de idioma (`language_switch`)** y **hechos básicos frecuentes**, manteniendo `>= 90 %` de cierre `<|im_end|>` y control estricto anti-olvido (`15 %` replay).

## 3. Objetivos Específicos
1. Diseñar y congelar la suite de evaluación fija **`CIRYN-Eval-Factual-RAG-v1`** (`configs/eval/factual_rag_eval_v1.yaml`: `40` prompts ES/EN en 4 categorías: `extractive_with_context`, `unanswerable_abstention`, `basic_world_facts` y `language_switch_strict`) estrictamente aislada de todo conjunto de entrenamiento (`0` solapamiento).
2. Construir el corpus auditable **`sft_v2`** (`~10,000 – 14,000` conversaciones cortas y limpias, `55 % ES / 45 % EN`, respuestas `<= 96` tokens) integrando fuentes con licencia verificable (Regla 11):
   - Lectura comprensiva extractiva ES/EN (`SQuAD v2` `CC BY-SA 4.0`, `MLQA` `CC BY-SA 3.0`, `XQuAD` / `TyDiQA` `Apache 2.0`),
   - Abstención honesta (`SQuAD v2 unanswerable` + `data_curated/ciryn_abstention_es_en.jsonl` propia),
   - Refuerzo de hechos básicos universales, `language_switch` e identidad CIRYN (`data_curated/ciryn_basics_and_switch_es_en.jsonl` + `ciryn_identity_es_en.jsonl`),
   - Núcleo limpio y conciso de `sft_v1_stage2`.
3. Entrenar **`EXP-14-SFT-V2-001`** (~`1.5 – 2.5 h` en CPU local con `loss_mask = -100` en sistema/contexto/usuario y `15 %` de replay del corpus base), exportando el release inmutable **`CIRYN-1-small-v0.8.0-sft2`**.
4. Evaluar de forma comparativa e imparcial `v1.0.0-beta` vs `v0.8.0-sft2` sobre **`CIRYN-Eval-Chat-v1`** (80 prompts), **`CIRYN-Eval-Factual-RAG-v1`** (40 prompts) y `test_es`/`test_en` (`EXP-14-EVAL-SFT2-001`), respaldando en Google Drive (`04_Checkpoints_SFT/`).

## 4. Alcance
- **Obligatorio:** `configs/eval/factual_rag_eval_v1.yaml`, `configs/sft/sft_small_v2.yaml`, datasets curados propios `data_curated/ciryn_abstention_es_en.jsonl` y `data_curated/ciryn_basics_and_switch_es_en.jsonl`, `scripts/prepare_sft_v2.py`, `src/ciryn/evaluation/factual_eval.py`, entrenamiento `EXP-14-SFT-V2-001`, evaluación comparativa `EXP-14-EVAL-SFT2-001`, release `CIRYN-1-small-v0.8.0-sft2` respaldado en Drive y documentación de cierre.
- **Opcional:** Corrida correctiva corta `EXP-14-SFT-V2-002` (ajuste de pesos de mezcla o `lr` más bajo) si la primera evaluación muestra `im_end < 90 %` o drift `> +0.35` nats.
- **Fuera de alcance:** Motor de recuperación SQLite FTS5/BM25 o cambios en la UI de CIRYN-1 Studio (corresponden a Fase 15), o modificación de `CIRYN-1-small-v1.0.0-beta` (permanece intacto).

## 5. Actividades, 6. Tareas y 7. Subtareas
- **Act. 14.1 — Definición de la suite fija `CIRYN-Eval-Factual-RAG-v1` (Obligatoria)**
  - **T14.1.1:** Crear `configs/eval/factual_rag_eval_v1.yaml` con 40 casos equilibrados (20 ES / 20 EN): 10 extracción con contexto breve (incluyendo capitales/datos sintéticos controlados que el modelo NO puede adivinar sin leer el contexto), 10 preguntas imposibles/fuera de contexto que exigen abstención honesta, 10 hechos básicos universales (p. ej. *"¿Cuál es la capital de Francia?"*) y 10 cambios de idioma explícitos.
  - **T14.1.2:** Implementar `src/ciryn/evaluation/factual_eval.py` con métricas objetivas: `extractive_exact_or_contains_rate`, `abstention_rate`, `basic_fact_accuracy`, `language_switch_accuracy` e `im_end_closure_rate`, más pruebas unitarias en `tests/test_evaluation.py`.
- **Act. 14.2 — Curaduría auditable y descontaminación de `sft_v2` (Obligatoria)**
  - **T14.2.1:** Redactar los micro-corpus propios `data_curated/ciryn_abstention_es_en.jsonl` (~`300` pares ES/EN) y `data_curated/ciryn_basics_and_switch_es_en.jsonl` (~`400` pares ES/EN: hechos fundamentales + `language_switch`), verificando `0` coincidencia con `CIRYN-Eval-Chat-v1` y `CIRYN-Eval-Factual-RAG-v1`.
  - **T14.2.2:** Implementar `scripts/prepare_sft_v2.py` para ingerir y normalizar subconjuntos licenciados de lectura extractiva (`SQuAD v2`, `MLQA`, `XQuAD`/`TyDiQA`) en el formato canónico `CIRYN ChatML v1` con bloque `Contexto:\n...\n\nPregunta: ...`, aplicar filtro PII/calidad/longitud (`<= 96` tok respuesta) y verificar `0` solapamiento con todos los splits de evaluación (`EXP-14-SFT-DATA-001`).
- **Act. 14.3 — Entrenamiento SFT v2 con replay anti-olvido (Obligatoria)**
  - **T14.3.1:** Definir `configs/sft/sft_small_v2.yaml` (`epochs=2` o `3` con evaluación cada `0.5` épocas, `lr_max=6e-5 → 6e-6`, `pretrain_replay_ratio=0.15`, `loss_mask=-100`, `B=2`, `grad_accum=16`).
  - **T14.3.2:** Ejecutar `scripts/train_sft.py --config configs/sft/sft_small_v2.yaml --experiment-id EXP-14-SFT-V2-001`, seleccionar automáticamente el mejor checkpoint respetando `drift <= +0.35` nats y exportar `checkpoints/releases/CIRYN-1-small-v0.8.0-sft2/`.
- **Act. 14.4 — Evaluación comparativa y respaldo Drive (Obligatoria)**
  - **T14.4.1:** Ejecutar `EXP-14-EVAL-SFT2-001` comparando `v1.0.0-beta` vs `v0.8.0-sft2` con el motor de producción de Fase 12 (`min_p` + `no_repeat_ngram_size=4`).
  - **T14.4.2:** Respaldar `CIRYN-1-small-v0.8.0-sft2` en Google Drive `04_Checkpoints_SFT/CIRYN-1-small-v0.8.0-sft2/` con verificación física SHA-256 y redactar `REPORTE_EVALUACION_SFT_V2.md`.

## 8. Dependencias
- Cierre aprobado de **Fase 12** (muestreo `min_p`) y **Fase 13** (modelo base ganador `v0.7.0-anneal` o `v0.5.0-alpha`).

## 9. Orden de Ejecución
`Act. 14.1 (Suite Factual-RAG-v1 + evaluador) → Act. 14.2 (Curaduría sft_v2 + verificación 0 fuga) → Act. 14.3 (Entrenamiento EXP-14-SFT-V2-001) → Act. 14.4 (Eval comparativa, respaldo Drive y cierre Regla 19)`.

## 10. Tecnologías y Herramientas
Python `3.11.9`, PyTorch `2.9.1+cpu`, `datasets`, `fast-langdetect`, `CIRYNSFTTrainer`, `CIRYNGenerator` (`min_p`), `gdrive` CLI, `pytest`, `ruff`, `mypy`.

## 11. Archivos y Módulos Involucrados
- Configs y curados: `configs/eval/factual_rag_eval_v1.yaml`, `configs/sft/sft_small_v2.yaml`, `data_curated/ciryn_abstention_es_en.jsonl`, `data_curated/ciryn_basics_and_switch_es_en.jsonl`.
- Código: `scripts/prepare_sft_v2.py`, `src/ciryn/evaluation/factual_eval.py`, `scripts/evaluate_factual.py`, `tests/test_sft.py`, `tests/test_evaluation.py`.
- Experimentos y Docs: `experiments/EXP-14-SFT-DATA-001/`, `experiments/EXP-14-SFT-V2-001/`, `experiments/EXP-14-EVAL-SFT2-001/`, `Documentacion/05_Evaluacion/REPORTE_EVALUACION_SFT_V2.md`, `ESTRATEGIA_Y_INVENTARIO_DATOS.md`, `PROTOCOLO_EVALUACION.md`, `REGISTRO_EXPERIMENTOS.md`, `CHANGELOG_Y_VERSIONADO.md`, `AGENTS.md`, `INFORME_CIERRE_FASE_14.md`.

## 12. Estrategia de Implementación
Construir primero la suite de evaluación fija y las pruebas de cero contaminación antes de preparar `sft_v2`. Mantener una plantilla explícita y coherente entre los ejemplos extractivos de Fase 14 y el formato exacto de inyección que usará el Mini-RAG en Fase 15 (`[Contexto local]\n...\n[/Contexto local]`).

## 13. Pruebas Previstas
1. `tests/test_evaluation.py`: pruebas unitarias de `factual_eval.py` (detección de extracción fiel, abstención, cambio de idioma).
2. `tests/test_sft.py`: verificación de `loss_mask = -100` sobre bloques de contexto RAG + pregunta, preservando gradiente solo en la respuesta del asistente y `<|im_end|>`.
3. Auditoría automática `0` solapamiento entre `sft_v2/train.jsonl` y `val`/`test`/`CIRYN-Eval-Chat-v1`/`CIRYN-Eval-Factual-RAG-v1`.
4. Regresión completa `pytest`, `ruff`, `mypy`.

## 14. Criterios de Aceptación
1. `sft_v2` auditado con licencias verificadas y `0` contaminación frente a todas las suites de evaluación.
2. `CIRYN-1-small-v0.8.0-sft2` cumple: `im_end >= 90 %`, `rep-4 == 0.00 %` y `drift <= +0.35` nats en `test_es`/`test_en`.
3. Mejoras medibles frente a `v1.0.0-beta` en `CIRYN-Eval-Factual-RAG-v1`: extracción desde contexto `>= 70 %`, abstención en imposibles `>= 60 %` y `language_switch >= 55 %`.
4. Release `v0.8.0-sft2` respaldado en Google Drive (SHA-256 verificado), `v1.0.0-beta` intacto, tests en verde y GitHub sincronizado.

## 15. Riesgos
- **R14.1:** Sobre-abstención ("No lo sé" incluso cuando la respuesta sí está en el contexto o es un saludo normal).
- **R14.2:** Pérdida de fluidez conversacional general al introducir muchos pares extractivos breves.
- **R14.3:** Desajuste entre el formato de prompt extractivo usado en SFT v2 y el que inyectará el Mini-RAG en Fase 15.

## 16. Plan de Contingencia
- **Ante R14.1:** Calibrar la proporción de abstención al `10–15 %` de la mezcla y verificar explícitamente falsos rechazos sobre los 80 prompts de `CIRYN-Eval-Chat-v1` (ejecutando `EXP-14-SFT-V2-002` si los falsos rechazos superan el `10 %`).
- **Ante R14.2:** Conservar un `35–40 %` del núcleo conversacional limpio de `sft_v1_stage2` + `15 %` de replay del corpus base.
- **Ante R14.3:** Definir la plantilla canónica de contexto RAG en un módulo compartido (`src/ciryn/inference/chat_manager.py`) desde la Fase 14 para que SFT v2 y Fase 15 usen exactamente los mismos delimitadores.

## 17. Entregables
Suite `CIRYN-Eval-Factual-RAG-v1`, corpus `sft_v2` (gitignored + manifiestos), micro-corpus curados en `data_curated/`, `CIRYN-1-small-v0.8.0-sft2` (local + Drive), `REPORTE_EVALUACION_SFT_V2.md`, experimentos `EXP-14-*`, docs actualizados e `INFORME_CIERRE_FASE_14.md`.

## 18. Condiciones para Considerar Terminada la Fase
Cumplimiento íntegro de los 13 pasos de la **Regla 19**, verificación remota en GitHub y **aprobación humana explícita** antes de iniciar la Fase 15.
