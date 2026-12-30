# PLAN DE IMPLEMENTACIÓN — FASE 20: SFT v3 ROBUSTO Y ENDURECIMIENTO DE COMPUERTA RAG (SIN PESOS EXTERNOS)
## CIRYN-1 Hito 2 (`CIRYN-1-Base-50M` / `v0.2` en rama `features`) — `Fases de implementacion/20_SFT_v3_y_Endurecimiento_RAG/`

- **Estado:** **Aprobado por el equipo el 2026-12-19 (acuerdos cerrados `#2 C`, `#4 A`, `#11 A+B`, `#13 B`, `#16 A` — Reglas 3, 5 y 20)**
- **Referencia arquitectónica:** [ANEXO_HITO_2_ESCALADO_50M_COLAB.md](../00_Plan_Maestro/ANEXO_HITO_2_ESCALADO_50M_COLAB.md) y `ADR-014` ([ADRS_HITO_2_50M_COLAB.md](../../Documentacion/08_Decisiones_Tecnicas/ADRS_HITO_2_50M_COLAB.md)) — ratificando `ADR-009`
- **Responsables:** Owen (curaduría `sft_v3`, compuerta RAG y validación) + Hernán (entrenamiento `CIRYNSFTTrainer` en Kaggle/local y verificación)
- **Hallazgos cubiertos:** `Lim 4`, `Lim 5`, `Lim 8`, `Lim 10`, `Lim 11` (validación separada para selección/Model Soup), `L-03`, `L-06` (`user_docs`), `L-09`, `L-11`, `L-12`, `L-14`, `L-15`, `L-21`, `G-04`, `G-05`.

---

## 1. Identificación y Nombre de la Fase
**FASE 20 — Robustecimiento de `CIRYNSFTTrainer`, Alineación SFT v3 (Lectura Multi-Oración, Abstención, Identidad Balanceada y Multi-Turno) y Endurecimiento del Mini-RAG Local (`ADR-009`).**

## 2. Objetivo General
Corregir los defectos estructurales del entrenador y datos de SFT para convertir **`CIRYN-1-Base-50M-v0.2`** (manteniendo **preentrenamiento y SFT v2 estrictamente separados, `#13 B`**, sobre ventana **`T = 1,024`, `#16 A`**) en un asistente capaz de **leer realmente pasajes multi-oración sin sesgo posicional**, abstenerse honestamente, mantener coherencia en conversaciones multi-turno y respetar su identidad sin colapsar; y endurecer la compuerta anti-ruido y la ingesta `user_docs` del Mini-RAG local **manteniendo 100 % el principio `ADR-009` (cero embeddings ni pesos preentrenados de terceros)**.

## 3. Objetivos Específicos
1. Robustecer `src/ciryn/training/sft_trainer.py` resolviendo todos los defectos verificados (`L-14`, `G-04`):
   - **Ponderación exacta por tokens supervisados reales (`sup_n`)** a lo largo de la acumulación de gradientes (evitando que lotes cortos y lotes largos de replay pesen igual).
   - **Guarda explícita `sup_n == 0`** en el bucle de entrenamiento para eliminar el riesgo de `NaN` en `F.cross_entropy`.
   - **Soporte `resume_from()` atómico** con `ciryn_ckpt_v2` (compatible con GPU `FP16 + GradScaler` `#4 A` con `unscale_` previo a `clip_grad_norm_` en Kaggle `2× T4` `#17 A` y CPU FP32 local).
   - **Freno estricto de deriva (`max_pretrain_loss_drift`):** nunca promocionar silenciosamente el último paso a `best/` si todos los checkpoints evaluados violaron el límite de deriva.
2. Construir el corpus **`sft_v3`** (`scripts/prepare_sft_v3.py`, descontaminado `0` overlap frente a `val`/`test` y **`CIRYN-Eval-Blind-v1`**):
   - Leer y respetar `identity_repeat_factor` desde la configuración YAML (corrigiendo el hardcode `identity: 12` de `prepare_sft_v2.py`), reducir la sobre-repetición que causa colapso a identidad (`Lim 4`) y verificar fidelidad exacta del nombre `"CIRYN"` (`Lim 5`, `L-15`).
   - Incorporar ejemplos de **lectura comprensiva multi-oración (2 a 6 oraciones seguidas, respuesta en posición variada y varias preguntas por pasaje)** + preguntas no respondibles desde el pasaje para erradicar la copia posicional (`L-03`, `Lim 8`).
   - Ampliar ejemplos de abstención honesta ES/EN (`L-11`) y **conversaciones multi-turno reales** (`L-21`) aprovechando la nueva ventana `T = 1024`.
   - Reservar un **split de validación separado (`val_sft_dev`)** para seleccionar checkpoints y, en caso de usar Model Soup, elegir `α` exclusivamente en validación (nunca sobre la suite ciega `CIRYN-Eval-Blind-v1`, resolviendo `Lim 11`).
3. Endurecer el Mini-RAG local en `src/ciryn/rag/` respetando estrictamente **`ADR-009`** (sin embeddings ni pesos externos):
   - Eliminar el bypass de filtros cuando `total_docs < 20` (`retriever.py:98,114`).
   - Reforzar `_passes_gate` exigiendo correspondencia de entidad/título y umbral BM25 calibrado en una suite de desarrollo de control de irrelevancia (`Lim 10`, `L-12`).
   - Corregir la pérdida silenciosa de datos en `src/ciryn/rag/ingest.py` (`L-06`): generar `doc_id` a partir de la ruta relativa normalizada (evitando colisión entre archivos homónimos), no descartar secciones cortas útiles (`< 24` chars) ni truncar listas largas sin puntuación, y emitir advertencias explícitas ante cualquier contenido omitido.
   - Evaluar e implementar de forma configurable la mitigación de historial en presencia de contexto RAG (`P-13` / `L-21`), midiendo en validación el compromiso entre precisión multi-turno y preguntas de seguimiento.

## 4. Alcance
- **Obligatorio:** Refactorización probada de `src/ciryn/training/sft_trainer.py`, construcción y descontaminación de `sft_v3` (`scripts/prepare_sft_v3.py`, `configs/sft/sft_base_50m_v3.yaml`), entrenamiento SFT v3 (`EXP-20-SFT-V3-*`) con selección exclusivamente en validación separada, endurecimiento de `src/ciryn/rag/{retriever,normalizer,ingest}.py` bajo `ADR-009`, pruebas unitarias/regresión y respaldo triple (`#2 C`) del checkpoint candidato SFT v3.
- **Opcional:** Model Soup convexo entre checkpoints SFT v3 solo si demuestra mejora consistente sobre el split de validación separado `val_sft_dev`.
- **Fuera de alcance:** Agregar modelos de embeddings neuronales o pesos preentrenados de terceros al RAG (`ADR-009`), ejecutar la certificación final sobre `CIRYN-Eval-Blind-v1` (reservada para Fase 21), o cambios de frontend/legal/docs históricos (Fase 21).

## 5. Actividades, 6. Tareas y 7. Subtareas
- **Act. 20.1 — Endurecimiento de `CIRYNSFTTrainer` (Obligatoria)**
  - **T20.1.1:** Implementar acumulación ponderada por `sup_n` total de la ventana de acumulación, guarda `sup_n == 0` (saltando micro-lotes sin tokens supervisados sin generar `NaN`), soporte CUDA FP16 + `GradScaler` (`unscale_` antes de `clip_grad_norm_`) y telemetría VRAM/RSS.
  - **T20.1.2:** Implementar `resume_from()` completo en `CIRYNSFTTrainer` y eliminar el fallback inseguro de `best/` (`sft_trainer.py:475-477`): si ningún checkpoint cumple `max_pretrain_loss_drift`, finalizar con estado explícito `no_valid_checkpoint` sin marcar `best/`.
  - **T20.1.3:** Escribir pruebas unitarias de paridad tras `resume_from()`, ponderación exacta con longitudes desiguales, lote con `sup_n == 0` y rechazo estricto por deriva.
- **Act. 20.2 — Corpus `sft_v3` y Entrenamiento SFT sobre `CIRYN-1-Base-50M-v0.2` (Separado del Preentrenamiento `#13 B`) (Obligatoria)**
  - **T20.2.1:** Implementar `scripts/prepare_sft_v3.py` respetando `identity_repeat_factor` desde YAML, balanceando identidad/abstención/lectura multi-oración (2–6 oraciones seguidas, respuesta en posición variada)/multi-turno y fijando `revision` HF en las fuentes SFT externas (composición exacta y proporciones definidas en el Criterio 5).
  - **T20.2.2:** Descontaminar `sft_v3` con `0` fuga frente a `val_sft_dev`, `val`/`test` de pretraining y `CIRYN-Eval-Blind-v1` (respetando custodia de 1 persona y sellado SHA-256 `#11 A+B`).
  - **T20.2.3:** Ejecutar `EXP-20-SFT-V3-001` (con replay controlado de `dataset_v2` y freno `max_pretrain_loss_drift`), evaluar exclusivamente sobre `val_sft_dev` y respaldar el candidato SFT v3 en el **respaldo triple Kaggle + Google Drive (`04_Checkpoints_SFT/`) + Hugging Face privado (`#2 C`)**.
- **Act. 20.3 — Endurecimiento de Compuerta RAG e Ingesta `user_docs` (`ADR-009`) (Obligatoria)**
  - **T20.3.1:** Corregir `src/ciryn/rag/retriever.py` eliminando el bypass `total_docs < 20` y reforzando `_passes_gate` con verificación de entidad/título y umbral calibrado en validación de desarrollo (cero pesos de terceros).
  - **T20.3.2:** Corregir `src/ciryn/rag/ingest.py` (`L-06`: `doc_id` por ruta relativa, particionado completo de listas sin truncar y sin descartes silenciosos de secciones `< 24` chars).
  - **T20.3.3:** Añadir opción configurable de manejo de historial en `ChatContextManager` cuando el RAG inyecta contexto (`P-13`) y validar su efecto en conversaciones de 4 y 10 turnos sobre el conjunto de desarrollo.

## 8. Dependencias
- Cierre y aprobación humana de **Fase 18** (`CIRYN-Eval-Blind-v1` custodiada y sellada `#11 A+B`) y **Fase 19** (`CIRYN-1-Base-50M-v0.2` certificado y respaldado).
- Aprobación del equipo el `2026-12-19` de `ADR-014` y este `PLAN_FASE_20` (versión objetivo `v0.2` en rama `features`).

## 9. Orden de Ejecución
`Act. 20.1 (CIRYNSFTTrainer robusto + tests) ∥ Act. 20.3 (Compuerta RAG + ingest user_docs + tests) → Act. 20.2 (sft_v3 descontaminado + entrenamiento EXP-20-SFT-V3-001 + selección en val_sft_dev + respaldo triple #2 C) → Cierre Regla 19`.

## 10. Tecnologías y Herramientas
PyTorch (CUDA FP16 + `GradScaler` en Kaggle `2× T4` / CPU FP32 en local), `sqlite3` FTS5/BM25 (estándar Python, sin modelos externos), `safetensors`, `CIRYN-Tok-v1`, `pytest`, `ruff`, `mypy`, Kaggle + Google Drive + Hugging Face privado (`#2 C`).

## 11. Archivos y Módulos Involucrados
- SFT: `src/ciryn/training/sft_trainer.py`, `scripts/prepare_sft_v3.py`, `scripts/train_sft.py`, `configs/sft/sft_base_50m_v3.yaml`.
- RAG e inferencia: `src/ciryn/rag/{retriever,normalizer,ingest,store}.py`, `src/ciryn/inference/chat_manager.py`, `src/ciryn/config/schema.py`.
- Pruebas y docs: `tests/test_sft.py`, `tests/test_rag.py`, `tests/test_inference.py`, `Documentacion/04_Entrenamiento/ESPECIFICACION_ENTRENAMIENTO.md`, `Documentacion/06_Registro_de_Experimentos/REGISTRO_EXPERIMENTOS.md`, `INFORME_CIERRE_FASE_20.md`.

## 12. Estrategia de Implementación
Separar estrictamente la validación de desarrollo (`val_sft_dev` y casos de desarrollo RAG) de la suite ciega `CIRYN-Eval-Blind-v1`: la suite ciega **no se consulta ni una sola vez** durante la iteración de Fase 20. Mantener retrocompatibilidad con `sft_v1`/`sft_v2` y con `ADR-009`.

## 13. Pruebas Previstas
1. `tests/test_sft.py`: paridad exacta de pérdida/pesos tras `resume_from()`, ponderación exacta por `sup_n`, lote con `sup_n == 0` sin `NaN`, rechazo estricto cuando todos los checkpoints exceden `max_pretrain_loss_drift`, y respeto efectivo de `identity_repeat_factor` desde YAML.
2. `tests/test_rag.py`: aplicación efectiva de la compuerta incluso con `< 20` fichas, rechazo de fichas irrelevantes de control (e.g. entidad ajena), preservación de `40/40` ítems en una lista larga en `user_docs` y convivencia sin sobrescritura de dos archivos con el mismo nombre en subcarpetas distintas (`L-06`).
3. `tests/test_inference.py`: pruebas multi-turno con `T = 1024` y opción de recorte de historial en presencia de RAG.

## 14. Criterios de Aceptación
1. `CIRYNSFTTrainer` supera `100 %` de las pruebas de `resume`, ponderación por `sup_n`, guarda `sup_n == 0` y freno estricto de deriva.
2. `sft_v3` construido con `0` solapamiento verificado frente a `val`/`test`/`val_sft_dev`/`CIRYN-Eval-Blind-v1` y `identity_repeat_factor` leído desde configuración.
3. Candidato SFT v3 entrenado y seleccionado exclusivamente sobre `val_sft_dev` (sin haber tocado `CIRYN-Eval-Blind-v1`), cumpliendo `max_pretrain_loss_drift`, respaldado con SHA-256 en Kaggle + Google Drive + Hugging Face privado (`#2 C`).
4. `src/ciryn/rag/` supera pruebas de ingesta `user_docs` (`L-06`), eliminación de bypass `< 20` y compuerta anti-ruido sin dependencias de embeddings ni pesos externos (`ADR-009`).
5. Composición de `sft_v3` y umbrales en `val_sft_dev` (decisiones aprobadas el 2026-12-29):
   - **Conversación general:** 2,500 ejemplos únicos de OASST2, Aya y Dolly (1,375 ES y 1,125 EN), tomados de `data/sft/v1/train.jsonl`; primero las conversaciones OASST2 de 2 o más turnos (≤ 128 tokens por respuesta) y se completa con turno único (≤ 96 tokens).
   - **Lectura:** base del perfil `polish` de `v2_c3` más 800 ejemplos nuevos de SQuAD, MLQA y XQuAD: 440 ES (330 con respuesta y 110 sin respuesta, de `squad-es-v2`) y 360 EN (270 y 90, de `squad_v2`). Pasajes de 2 a 6 oraciones seguidas, respuesta en posición variada, formato "Según el contexto:" / "Based on the context:", sin repetir pares pasaje-pregunta de la base.
   - **Limitación conocida:** la base `v2_c3` tiene algunos ejemplos de lectura mal etiquetados; la cantidad no se ha medido.
   - **Limitación conocida:** `squad-es-v2` es una traducción automática: tiene ruido y algunos "no sé" dudosos.
   - **Pendiente:** reducir la duplicación entre `prepare_sft_v3.py` y `prepare_sft_v2.py`.
   - **Fichas:** `identity_repeat_factor: 3` leído del YAML; `multi_turn` y `context_memory`, máximo 4 repeticiones. Prohibido usar `data_curated/ciryn_world_reference_es_en.jsonl`.
   - **`val_sft_dev`:** 200 ES y 200 EN (80 de conversación, 80 de lectura y 40 de abstención por idioma). Ningún pasaje está a la vez en `train` y en `val_sft_dev`, tampoco en el otro idioma.
   - **Umbrales, aceptados antes de entrenar:**
     - Lectura con contexto: ≥ 70 % global y ≥ 60 % en cada idioma.
     - Abstención: ≥ 60 %. Con 50 % o más y menos de 60 % queda como candidato documentado si lo demás pasa; con menos de 50 % se ajusta y se reentrena.
     - Falsos rechazos: < 10 %. Cierre: ≥ 90 %. Deriva: ≤ +0.35.
     - Cambio de idioma: ≥ 55 %, y la revisión humana comprueba que conteste la pregunta.
     - Revisión humana: ≥ 1.2 de 2.0, con igual cantidad de casos ES y EN (0 = incoherente o no responde, 1 = responde a medias, 2 = responde bien).
   - **Se registran y no bloquean:** lectura de 2 a 6 oraciones, conversación de 4 turnos, colapso a identidad y fidelidad del nombre `"CIRYN"`.
   - **Precisión del entrenamiento SFT:** FP32 en una T4 en vez de FP16 + `GradScaler`, porque es más simple y el SFT es corto. Difiere de los acuerdos `#4` y `#17` y de `ADR-012`; lo cubre la adenda de Fase 20 de `ADR-012`, aprobada por Owen y Hernán el 2026-12-29.
   - **Peso del replay en la pérdida:** cada micro-lote de replay conserva su peso de `1/16` y el resto se reparte entre los micro-lotes SFT según su `sup_n`. Se aparta del objetivo específico 1 (sección 3) y de `T20.1.1`, que piden ponderar toda la acumulación por `sup_n`: así el replay pesaría cerca del `87 %` del gradiente en vez del `20 %` (simulación con `sft_v3`, `530` pasos y semilla `42`). Aprobado por Hernán el 2026-12-29.
   - **Ajuste `sft_v3_1` (`EXP-20-SFT-DATA-002`):** aprobado por Owen Sang y ratificado por Hernán el 2026-12-29. Parte de `sft_v3` y no cambia `val_sft_dev` ni los umbrales. Lo motiva una medición preliminar, no oficial y sin artefacto en el repo: abstención `0/80` con `EXP-20-SFT-V3-001`.
     - Retira `25` conversaciones de OASST2 donde el asistente menciona a Open Assistant.
     - Deja una sola respuesta por idioma en `abstention_contextual` y `abstention_multi`.
     - Agrega `700` `abstention_contrast` (385 ES y 315 EN; 350 al azar y 350 difíciles).
     - Reemplaza `1,200` `extractive_qa` (650 ES y 550 EN) por `extractive_joined`, con dos contextos unidos.
     - Sube `identity_repeat_factor` de `3` a `8`.
     - `configs/sft/sft_base_50m_v3_1.yaml` es provisional hasta ver `EXP-20-SFT-V3-002`: `3` épocas, LR `8e-5` → `8e-6` y calentamiento `0.06`.
     - **Orden** (Hernán, 2026-12-29): primero `EXP-20-SFT-V3-003` (`sft_v3_1`) y después `EXP-20-SFT-V3-002` (`sft_v3`), solo como control y no como candidata.
     - Excluye `26` pares difíciles que el contexto respondía o eran dudosos (`configs/sft/sft_v3_1_excluded_pairs.txt`, solo ids).
     - Al final quita sin reemplazo `18` filas tras una auditoría independiente (`configs/sft/sft_v3_1_excluded_rows.txt`, solo ids): `1` `abstention_contrast`, `3` `extractive_joined` y `14` heredadas. `train` queda en `9,392` ejemplos (`5,008` ES / `4,384` EN), SHA-256 `11776a2e...`.
     - **Aceptado:** `23` filas comparten 13 palabras seguidas con `val_sft_dev`, solo por la plantilla de la instrucción.
     - **Limitación conocida:** hereda de `sft_v3` ejemplos de lectura cuya respuesta no contesta la pregunta; no se corrigen y el total no se ha medido. En la muestra auditada, `2` de `20` `extractive_joined` estaban mal etiquetados.
   - **Resultados de `EXP-20-SFT-V3-002`, `EXP-20-SFT-V3-003`, `EXP-20-SFT-PROBE-ORDEN`, `EXP-20-SFT-PROBE-PARES` y `EXP-20-SFT-PROBE-PARES-LARGO` (2026-12-30, `INC-031` abierta):**
     - `EXP-20-SFT-V3-003` (`sft_v3_1`, `879` pasos) y `EXP-20-SFT-V3-002` (`sft_v3`, `795` pasos, solo control por `7` filas que comparten texto con `val_sft_dev`) terminaron sin deriva (`+0.099` y `+0.097`), pero **ninguna es candidata**: en la medición no oficial en `val_sft_dev`, `003` final alcanzó `25/80` de abstención, `40/160` de lectura y `29/160` rechazos indebidos (`003` release paso `292`: `4/80`, `41/160`, `3/160`; `002` final paso `795`: `2/80`, `42/160`, `1/160`). La subida de abstención vino de `sft_v3_1`, pero sin generalizar y sin mejorar lectura; exportar por `best_step` (pérdida de `val`) eligió mal en `003` por el desajuste de plantillas de abstención entre `train` y `val_sft_dev`.
     - **Hipótesis de orden del prompt descartada (`EXP-20-SFT-PROBE-ORDEN`):** en el probe A/B de `250` pasos sobre `4,000` ejemplos de `sft_v3_1`, anteponer la pregunta al contexto (`B`: abstención `9/80`, lectura `36/160`, rechazos `9/160`) no mostró diferencia clara frente al orden original (`A`: `16/80`, `31/160`, `32/160`); ninguna variante se abstuvo en español (`0/40`) y la copia siguió dominando. Se descarta cambiar el orden del prompt para `EXP-20-SFT-V3-004`.
     - **Pares del mismo pasaje no concluyentes (`EXP-20-SFT-PROBE-PARES`):** en el probe A/B de `250` pasos, las abstenciones con el mismo pasaje (B: abstención `8/80`, lectura `42/160`, rechazos `13/160`) no mostraron diferencia clara frente a las de contexto no relacionado (A: `11/80`, `49/160`, `6/160`). Ninguna variante se abstiene de forma significativa (ES `1/40` y `0/40`) y `003` necesitó `879` pasos para llegar a `25/80`; la hipótesis no queda confirmada ni descartada.
     - **Pista (confundida):** la lectura subió respecto a `EXP-20-SFT-PROBE-ORDEN` (A: `49/160` frente a `31/160`; B: `42/160` frente a `36/160`), posiblemente porque esta muestra agrega `500` ejemplos de `extractive_multi`; como cambiaron `1,000` ejemplos (`500` de lectura y `500` de abstención), el efecto no está aislado.
     - **Pares del mismo pasaje descartados como palanca (`EXP-20-SFT-PROBE-PARES-LARGO`):** con los mismos datos y `750` pasos, **B no gana**. En el paso `750`, A tuvo abstención `10/80`, lectura `44/160` y rechazos `12/160`; B, `21/80`, `36/160` y `38/160`. B osciló entre checkpoints y no discriminó (separa ≈ `2` puntos, A ≈ `5`); los distractores parecidos no rompen el atajo del solapamiento.
     - **Checkpoints intermedios de `EXP-20-SFT-V3-003`:** la abstención se estanca en ~`22–28/80` desde el paso `584` (techo ~`30 %`); elegir otro checkpoint no lo resuelve (`INC-031`).
     - **Siguiente paso:** por decidir con Hernán y Eduardo (manteniendo intactos los umbrales y sin tocar `CIRYN-Eval-Blind-v1`).
     - Pruebas posibles: repetir el mismo probe con entrenamiento completo (`~800` pasos); un probe de peso de la pérdida; y una prueba que aísle el efecto de `extractive_multi`.
   - **Pendiente:** umbral de inyección irrelevante del RAG: **`[Pendiente de investigación — Owen y Hernán]`**.
6. `100 %` pruebas `pytest`, `ruff`, `mypy` y CI verdes.

## 15. Riesgos
- **R20.1 (Degradación de PPL base durante SFT):** Un LR demasiado alto o pocas proporciones de replay pueden borrar conocimiento aprendido en Fase 19.
- **R20.2 (Compuerta RAG demasiado estricta):** Exigir coincidencia exacta de entidad sin contemplar sinónimos básicos léxicos/raíces podría reducir el recall válido.
- **R20.3 (Pérdida de contexto en preguntas de seguimiento al recortar historial `P-13`):** Preguntas elípticas (*"¿Y la de Italia?"*) pueden perder referencia si el historial se omite completamente.

## 16. Plan de Contingencia
- **Ante R20.1:** Mantener replay de `dataset_v2` y freno estricto `max_pretrain_loss_drift`; si se viola, bajar LR o reducir épocas antes de promocionar ningún checkpoint.
- **Ante R20.2:** Calibrar la compuerta léxica/entidad sobre `val_rag_dev` buscando equilibrio precisión/recall documentado sin recurrir a pesos externos (`ADR-009`).
- **Ante R20.3:** Exponer la política de historial con RAG como parámetro configurable validado por A/B en desarrollo (conservando al menos el último intercambio o el modo óptimo medido).

## 17. Entregables
`CIRYNSFTTrainer` robusto + pruebas, `scripts/prepare_sft_v3.py`, `configs/sft/sft_base_50m_v3.yaml`, `EXP-20-SFT-V3-001` y candidato SFT v3 con respaldo triple (`#2 C`), paquete `src/ciryn/rag/` endurecido (`ADR-009`, `L-06`, bypass `< 20`), pruebas verdes e `INFORME_CIERRE_FASE_20.md`.

## 18. Condiciones para Considerar Terminada la Fase
Cumplimiento íntegro de los 13 pasos de la **Regla 19**, verificación de que `CIRYN-Eval-Blind-v1` permaneció sin tocar durante todo el ajuste, CI en verde tras `git push` y **aprobación humana explícita** para pasar a la evaluación ciega final de Fase 21.

