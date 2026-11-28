# PLAN DE IMPLEMENTACIÓN — FASE 08: AJUSTE CONVERSACIONAL (SFT)
## CIRYN-1 — `Fases de implementacion/08_Ajuste_Conversacional/`

- **Estado:** Plan preliminar elaborado en Fase 0 (NO iniciar sin aprobación humana — Regla 5 y Regla 20)

---

## 1. Identificación y Nombre de la Fase
**FASE 08 — Curaduría de Corpus Conversacional y Supervised Fine-Tuning (SFT) Bilingüe.**

## 2. Objetivo General
Transformar el modelo base preentrenado (`CIRYN-1-small-alpha`) en un modelo capaz de seguir el formato conversacional estructurado (`CIRYN ChatML v1`), responder en español e inglés, sostener turnos breves, presentarse como CIRYN-1 y manejar instrucciones sencillas mediante SFT con enmascaramiento de pérdida.

## 3. Objetivos Específicos
1. Recopilar, licenciar, limpiar y validar el corpus SFT bilingüe (~15,000–30,000 ejemplos: `OASST2`, `Aya Dataset`, `Dolly-15k` si se aprueba `CC BY-SA`, y set propio de identidad CIRYN-1).
2. Implementar el formateador `CIRYN ChatML v1` y el cargador SFT con máscara estricta de pérdida (`ignore_index = -100` en sistema, usuario y padding).
3. Implementar la suite fija de evaluación conversacional `CIRYN-Eval-Chat-v1` (60–100 prompts en 8 categorías, 50% ES / 50% EN).
4. Ejecutar el entrenamiento SFT en CPU monitorizando tanto `val_sft` como `val_pretrain` (para controlar olvido catastrófico).
5. Evaluar cuantitativa y cualitativamente el modelo SFT y respaldar externamente el mejor checkpoint (`CIRYN-1-small-sft`).

## 4. Alcance
- **Obligatorio:** Pipeline SFT (`data/sft`), set propio de identidad CIRYN-1 (300–500 ejemplos revisados por humanos), entrenamiento SFT con `loss_mask`, suite `CIRYN-Eval-Chat-v1`, evaluación post-SFT y actualización de documentos #7, #8, #11, #18 y #19.
- **Opcional:** Ablación de tasa de aprendizaje SFT (`5e-5` vs `1e-4`) en corridas cortas si la primera corrida muestra subajuste u olvido.
- **Fuera de alcance:** RLHF, DPO, PPO, datasets destilados de APIs propietarias con restricciones ToS, o desarrollo del servidor/UI web (Fases 9–10).

## 5. Actividades, 6. Tareas y 7. Subtareas
- **Act. 8.1 — Curaduría y validación del dataset SFT (Obligatoria)**
  - **T8.1.1:** Auditar licencias y filtrar `OpenAssistant/oasst2` (ES+EN, ramas mejor puntuadas), `CohereLabs/aya_dataset` (ES+EN) y `databricks/databricks-dolly-15k` (si la política de licencias lo permite).
  - **T8.1.2:** Redactar y revisar el micro-corpus propio `ciryn_identity_es_en.jsonl` (identidad CIRYN-1, límites honestos, manejo de entradas sin sentido/ambiguas).
  - **T8.1.3:** Aplicar limpieza anti-contradicciones, eliminación de respuestas vacías/truncadas, deduplicación, filtro PII y verificación de ajuste al contexto $T=512$.
- **Act. 8.2 — Formateo ChatML y enmascaramiento de pérdida (Obligatoria)**
  - **T8.2.1:** Implementar `src/ciryn/data/sft_dataset.py` generando pares `(input_ids, labels)` donde solo tokens del `<|assistant|>` + `<|im_end|>` tienen etiquetas activas (`!= -100`).
  - **T8.2.2:** Crear `tests/test_sft.py` verificando bit a bit que el prompt de sistema y usuario quedan enmascarados en `-100` y `<|im_end|>` sí recibe gradiente.
- **Act. 8.3 — Ejecución de SFT y control de olvido (Obligatoria)**
  - **T8.3.1:** Configurar `configs/sft/sft_small_v1.yaml` (partiendo del checkpoint `.safetensors` de Fase 06, `lr_max=5e-5..1e-4`, 2–3 épocas, early stopping sobre `val_sft`).
  - **T8.3.2:** Ejecutar `EXP-08-SFT-SMALL-001` monitoreando `val_sft_es`, `val_sft_en` y `val_pretrain` en cada época.
  - **T8.3.3:** Exportar mejor checkpoint en `.safetensors` + respaldo externo verificado (Regla 18).
- **Act. 8.4 — Evaluación conversacional `CIRYN-Eval-Chat-v1` (Obligatoria)**
  - **T8.4.1:** Crear el banco fijo de 60–100 pruebas conversacionales (8 categorías: identidad, preguntas simples, instrucciones, multi-turno, contexto, cambio de idioma, sinsentidos, ambigüedad).
  - **T8.4.2:** Evaluar el modelo SFT frente al modelo base y documentar resultados reales con rúbrica humana y métricas automáticas (tasa de cierre en `<|im_end|>`, idioma correcto, repetición).

## 8. Dependencias
- Aprobación de **Fase 07** (modelo base Alpha validado y dictamen Go para SFT).
- `CIRYN-Tok-v1` con tokens especiales ChatML definidos desde Fase 02.

## 9. Orden de Ejecución
`Act. 8.1 (Curaduría SFT + licencias) → Act. 8.2 (Dataset SFT + tests loss_mask) → Act. 8.3 (Entrenamiento SFT + backup) → Act. 8.4 (Evaluación Chat-v1 y cierre Regla 19)`.

## 10. Tecnologías y Herramientas
PyTorch CPU, `datasets`, `CIRYN-Tok-v1`, `safetensors`, `fast-langdetect`, `lingua-language-detector`, `pytest`.

## 11. Archivos y Módulos Involucrados
`configs/sft/sft_small_v1.yaml`, `src/ciryn/data/sft_dataset.py`, `src/ciryn/training/sft_trainer.py`, `scripts/prepare_sft_data.py`, `scripts/train_sft.py`, `scripts/evaluate_chat.py`, `tests/test_sft.py`, `Documentacion/05_Evaluacion/REPORTE_EVALUACION_SFT.md`.

## 12. Estrategia de Implementación
Reutilizar el motor de entrenamiento de Fase 05 parametrizando el modo SFT (`loss_mask`) para evitar duplicación de código (Regla 7). Comenzar verificando sobre un mini-set de 100 conversaciones antes de la corrida completa.

## 13. Pruebas Previstas
- Test exacto de `loss_mask` en conversaciones de 1 turno y multi-turno (2–3 turnos).
- Test de truncamiento seguro cuando una conversación excede 512 tokens (sin cortar un token especial a la mitad).
- Test de carga del checkpoint base de Fase 06 como inicialización SFT y conservación intacta del checkpoint base original (Regla 17).

## 14. Criterios de Aceptación
1. 100% de tests en `tests/test_sft.py` aprobados.
2. Corpus SFT documentado, licenciado, limpio y separado en `train/val/test`.
3. Entrenamiento SFT converge en `val_sft` sin colapso severo de `val_pretrain` (olvido catastrófico controlado y medido).
4. Evaluación completa en `CIRYN-Eval-Chat-v1` documentada honestamente (tasa de cierre `<|im_end|>`, idioma correcto, muestras reales ES/EN, limitaciones).
5. Checkpoint SFT respaldado externamente y sin sobrescribir pesos Alpha (Reglas 17 y 18).

## 15. Riesgos
- **R8.1:** Sobreajuste rápido (memorización de plantillas o respuestas repetitivas) por capacidad limitada de 10.62M parámetros.
- **R8.2:** Olvido catastrófico del lenguaje natural por learning rate excesivo o demasiadas épocas.
- **R8.3:** Conversaciones de `OASST2` mayores a 512 tokens truncadas abruptamente.

## 16. Plan de Contingencia
- **Ante R8.1 / R8.2:** Aplicar early stopping por checkpoint intermedio (cada media época), reducir `lr` o mezclar 10–15% de texto de pretraining como replay regularizador (nuevo `EXP-ID`).
- **Ante R8.3:** Filtrar o segmentar conversaciones largas por ventana de turnos completos que quepan íntegramente en ≤512 tokens.

## 17. Entregables
Módulos y scripts SFT, manifiesto del corpus SFT + set identidad CIRYN-1, `CIRYN-Eval-Chat-v1`, checkpoint `CIRYN-1-small-sft` (local + respaldo externo), `REPORTE_EVALUACION_SFT.md`, actualización de Model Card e informe de cierre.

## 18. Condiciones para Considerar Terminada la Fase
Cumplimiento de los 13 pasos de la **Regla 19**, verificación de criterios de aceptación y **aprobación humana explícita** para iniciar Fase 09 (Inferencia).
