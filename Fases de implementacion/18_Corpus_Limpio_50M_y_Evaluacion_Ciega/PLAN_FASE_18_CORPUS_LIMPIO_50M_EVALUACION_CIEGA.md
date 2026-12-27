# PLAN DE IMPLEMENTACIÓN — FASE 18: CORPUS LIMPIO `55 % ES / 45 % EN` (`dataset_v2`) Y EVALUACIÓN CIEGA SELLADA (`CIRYN-Eval-Blind-v1`)
## CIRYN-1 Hito 2 (`CIRYN-1-Base-50M` / `v0.2` en rama `features`) — `Fases de implementacion/18_Corpus_Limpio_50M_y_Evaluacion_Ciega/`

- **Estado:** **Aprobado por el equipo el 2026-12-19 (acuerdos cerrados `#2 C`, `#3 C`, `#5 B`, `#6 C`, `#8 A+C`, `#9 A`, `#10 B+C`, `#11 A+B`, `#14 A`, `#15 A` — Reglas 3, 5, 11 y 20)** · **Fase cerrada el 2026-12-27** (`INFORME_CIERRE_FASE_18.md`)
- **Referencia arquitectónica:** [ANEXO_HITO_2_ESCALADO_50M_COLAB.md](../00_Plan_Maestro/ANEXO_HITO_2_ESCALADO_50M_COLAB.md), `ADR-013` y `ADR-014` ([ADRS_HITO_2_50M_COLAB.md](../../Documentacion/08_Decisiones_Tecnicas/ADRS_HITO_2_50M_COLAB.md))
- **Responsable principal:** Owen José Aburto Sang *(en paralelo con Fase 17 de Hernán)*
- **Hallazgos cubiertos:** `Lim 11`, `Lim 12`, `L-03`, `L-04`, `L-05`, `L-07` (datos), `L-10`, `L-16` (`revision` HF), `G-06`, `G-07`.

---

## 1. Identificación y Nombre de la Fase
**FASE 18 — Curaduría del Corpus Limpio `dataset_v2` (`55 % ES / 45 % EN`, Solo Texto Limpio, ETL Python + PyArrow) y Construcción de la Suite de Evaluación Ciega Custodiada y Sellada (`CIRYN-Eval-Blind-v1`).**

## 2. Objetivo General
Construir un corpus de preentrenamiento lo más limpio posible en **proporción cerrada `55 %` español / `45 %` inglés, solo texto limpio (`#14 A`)**, procesado mediante **ETL en Python + PyArrow (`#9 A`)**, deduplicación **conservar primero + confirmar similitud (`#8 A+C`)**, **PII con validación + contexto y política por fuente (`#10 B+C`)**, **Capa 1: textos originales crudos conservados con plazo de borrado (`#3 C`)**, preparado para **mezcla en línea por secuencia (`#5 B`)**, tokenizado con **`CIRYN-Tok-v1` (`16,384`, `#15 A`)** y con `revision` HF fijada, ajustando la receta de entrenamiento al tamaño real obtenido (`#6 C`); y congelar **antes del preentrenamiento** la suite de evaluación ciega **`CIRYN-Eval-Blind-v1`** bajo **custodia de 1 persona y preguntas selladas con SHA-256 (`#11 A+B`)** junto con un evaluador estricto sin coincidencia ingenua por subcadena `in`.

## 3. Objetivos Específicos
1. Cerrar el listado definitivo de fuentes limpias conforme a `ADR-013` (Reglas 6 y 11) respetando los acuerdos aprobados el `2026-12-19`:
   - **Proporción y tipo de datos cerrados (`#14 A`):** **`55 %` español / `45 %` inglés, solo texto limpio**.
   - **Estrategia ante el volumen real (`#6 C`):** **ajustar la receta de entrenamiento al tamaño real limpio obtenido** tras cruzar el volumen resultante con la prueba previa en Kaggle (`#1 A`) y el ensayo B3 corto de 1–2 h (`#12 B`).
   - Selección verificada de **fuentes concretas y licencias** para ampliar el corpus limpio: **`[Pendiente de investigación — Owen y Hernán]`**.
2. Endurecer `src/ciryn/data/ingest.py` para exigir/registrar el parámetro **`revision`** (commit SHA de Hugging Face) en cada fuente descargada, garantizando reconstrucción reproducible (`L-16`).
3. Ejecutar el **pipeline ETL en Python + PyArrow (`#9 A`)** con limpieza, deduplicación **conservar primero + confirmar similitud (`#8 A+C`)**, **PII con validación + contexto y política por fuente (`#10 B+C`)**, descontaminación 13-gramas (`verified_remaining_overlap = 0` contra `val`, `test` y `CIRYN-Eval-Blind-v1`), **Capa 1: textos originales crudos conservados con plazo de borrado (`#3 C`)** y empaquetado `np.uint16` `memmap` con **`CIRYN-Tok-v1` (`16,384`, `#15 A`)** (`data/tokenized/v2/`), preservando intacto `dataset_v1` y respaldando en **Kaggle + Google Drive + Hugging Face privado (`#2 C`)**.
4. Diseñar y congelar la suite de evaluación ciega **`CIRYN-Eval-Blind-v1`** bajo **custodia exclusiva de 1 persona y preguntas selladas con SHA-256 (`#11 A+B`)** (separada estrictamente de entrenamiento, SFT y almanaque RAG), incorporando:
   - Casos nuevos (`55 % ES / 45 % EN` alineado a `#14 A`, tamaño mínimo objetivo ≥ 100 casos; distribución final `[Pendiente de investigación — Owen y Hernán]`).
   - Lectura comprensiva multi-oración (2 a 6 oraciones en orden normal e invertido) para medir lectura real y no copia posicional (`L-03`).
   - Casos de control de abstención y rechazo de contexto RAG irrelevante (`Lim 10`, `L-11`, `L-12`).
   - Casos multi-turno controlados (0, 4 y 10 turnos previos, `L-21`).
   - Rúbrica estructurada de evaluación humana separando **contenido, idioma y formato** (`L-05`).
5. Reemplazar el evaluador ingenuo por subcadena `in` (`src/ciryn/evaluation/factual_eval.py:122-127`) por un evaluador estricto con intervalos de confianza de **Wilson al 95 %** sobre múltiples semillas, y medir la **línea base honesta de `CIRYN-1-small-v1.1.0-beta`** sobre `CIRYN-Eval-Blind-v1` (documentando explícitamente que el resultado será inferior al `85.0 %` histórico y que ese descenso es el comportamiento esperado y auditable).

## 4. Alcance
- **Obligatorio:** Investigación y ficha de fuentes (`Documentacion/03_Datasets/`), fijación de `revision` HF en `src/ciryn/data/ingest.py`, configuración `configs/data/dataset_v2.yaml`, generación y manifiesto de `dataset_v2` (`EXP-18-DATA-V2-*`, respaldo triple de manifiestos `#2 C`), congelamiento de `CIRYN-Eval-Blind-v1`, nuevo evaluador estricto con intervalos de Wilson, y corrida de línea base honesta `EXP-18-BASELINE-BLIND-V1_1`.
- **Opcional:** Análisis comparativo de filtros de calidad textual adicionales (e.g., densidad alfanumérica, proporción de líneas cortas, repetición de $n$-gramas por documento) medido sobre muestra piloto antes de procesar el corpus completo.
- **Fuera de alcance:** Re-entrenar el tokenizador (se conserva `CIRYN-Tok-v1` por decisión cerrada), entrenar el modelo `CIRYN-1-Base-50M` (Fase 19), entrenar SFT v3 (Fase 20) o modificar las suites históricas de `v1.0.0-beta` / `v1.1.0-beta`.

## 5. Actividades, 6. Tareas y 7. Subtareas
- **Act. 18.1 — Investigación de Fuentes, Proporción ES/EN y Déficit de Tokens (Obligatoria)**
  - **T18.1.1:** Auditar fuentes candidatas en español e inglés verificando origen, licencia (Regla 11: sin licencias desconocidas ni destilaciones que violen ToS), calidad textual y ausencia de corrupción OCR (`[Pendiente de investigación — Owen y Hernán]`).
  - **T18.1.2:** Cuantificar el volumen real limpio obtenido y ajustar la receta de entrenamiento al tamaño real (**Acuerdo #6 C**) cruzándolo con la prueba previa en Kaggle (`#1 A`) y el ensayo B3 corto (`#12 B`), respetando la proporción cerrada **`55 % ES / 45 % EN`, solo texto limpio (`#14 A`)**.
  - **T18.1.3:** Registrar las fichas documentales completas de cada fuente y la política PII por fuente (`#10 B+C`) en `Documentacion/03_Datasets/ESTRATEGIA_Y_INVENTARIO_DATOS.md` (o adenda `v2`).
- **Act. 18.2 — Suite de Evaluación Ciega `CIRYN-Eval-Blind-v1` Custodiada/Sellada (`#11 A+B`) y Evaluador Estricto (Obligatoria — *antes de construir/filtrar `train`*)**
  - **T18.2.1:** Construir y congelar `CIRYN-Eval-Blind-v1` bajo **custodia exclusiva de 1 persona y sellado SHA-256 de las preguntas (`#11 A+B`)**: las preguntas y respuestas quedan con la persona custodia, fuera del repositorio público, y `configs/eval/blind_eval_v1.yaml` contiene solo metadatos y la huella SHA-256. La suite cubre hechos sin almanaque a medida, lectura multi-oración (2–6 oraciones en orden directo e invertido), abstención, control de irrelevancia RAG y degradación multi-turno (0/4/10 turnos).
  - **T18.2.2:** Implementar el evaluador estricto en `src/ciryn/evaluation/` reemplazando el matching ingenuo `in`: exigir coincidencia normalizada sin contradicción explícita (penalizar respuestas que incluyan entidades incompatibles en la misma salida, como el caso `Pacífico` + `Atlántico` de `ext_es_03`), calcular intervalos de confianza de Wilson al 95 % sobre múltiples semillas y exportar hoja estructurada para rúbrica humana (0–2 puntos en contenido, idioma y formato por separado).
  - **T18.2.3:** Ejecutar `EXP-18-BASELINE-BLIND-V1_1` evaluando `CIRYN-1-small-v1.1.0-beta` sobre `CIRYN-Eval-Blind-v1` y publicar los resultados reales como línea base honesta (esperablemente inferiores al `85.0 %` de `v1.1.0-beta`, documentándolo conforme a la Regla 16).
- **Act. 18.3 — Pipeline ETL Python+PyArrow (`#9 A`) y Empaquetado de `dataset_v2` (Obligatoria)**
  - **T18.3.1:** Actualizar `src/ciryn/data/ingest.py` y `src/ciryn/config/schema.py` para aceptar y registrar `revision` (commit SHA de Hugging Face) en cada fuente, implementar ETL en **Python + PyArrow (`#9 A`)**, deduplicación **conservar primero + confirmar similitud (`#8 A+C`)** y **PII con validación + contexto y política por fuente (`#10 B+C`)**.
  - **T18.3.2:** Ejecutar prueba piloto sobre muestra pequeña (Regla 10 y Regla 11) verificando limpieza, tasa de rechazo de idioma, deduplicación confirmada, PII por fuente y fertilidad con `CIRYN-Tok-v1` (`16,384`, `#15 A`).
  - **T18.3.3:** Construir `data/tokenized/v2/` (`train.bin`, `val_es.bin`, `test_es.bin`, `val_en.bin`, `test_en.bin` en `np.uint16`, preparado para **mezcla en línea por secuencia `#5 B`** y manteniendo compatibilidad con `test_es`/`test_en` de `dataset_v1`) ejecutando descontaminación por 13-gramas tanto contra `val`/`test` como contra `CIRYN-Eval-Blind-v1` (`verified_remaining_overlap = 0`), y manteniendo la **Capa 1: textos originales crudos conservados con plazo de borrado (`#3 C`)**.
  - **T18.3.4:** Generar manifiesto completo (`EXP-18-DATA-V2-001`), calcular SHA-256 de los binarios bajo LF canónico y distribuir en el **respaldo triple Kaggle (Dataset privado `/kaggle/input/`) + Google Drive + Hugging Face privado (`#2 C`)**.

## 8. Dependencias
- Cierre aprobado de **Fase 16** (lazy imports, LF canónico, CI).
- Aprobación por el equipo el `2026-12-19` de `ADR-013`, `ADR-014` y este `PLAN_FASE_18` (versión objetivo `v0.2` en rama `features`).
- **Coordinación con Fase 17:** La construcción de `CIRYN-Eval-Blind-v1` y la auditoría de fuentes arrancan de inmediato en paralelo con Fase 17; el ajuste de la receta al tamaño real (`#6 C`) se alimenta de la prueba previa `#1 A` y del ensayo B3 corto `#12 B` (`EXP-17-BENCH-50M-GPU`).

## 9. Orden de Ejecución
`Act. 18.1 (Investigación fuentes/proporción/déficit) ∥ Act. 18.2 (Congelar CIRYN-Eval-Blind-v1 + evaluador estricto + línea base v1.1.0-beta) → Prueba previa en Kaggle superada (#1 A, T17.4.1) → Act. 18.3 (Piloto + construcción dataset_v2 descontaminado contra val/test/blind + respaldo triple #2 C) → Cierre Regla 19`.

## 10. Tecnologías y Herramientas
Python `>= 3.11`, `datasets` (con `revision` fijado), `pyarrow`, `fast-langdetect`, `datasketch` (MinHash LSH), `tokenizers` (`CIRYN-Tok-v1`), `numpy` (`uint16` `memmap`), `gdrive` CLI, Kaggle y Hugging Face privado (`#2 C`), `pytest`, `ruff`, `mypy`.

## 11. Archivos y Módulos Involucrados
- Datos: `src/ciryn/data/{ingest,clean,dedup,pii,decontaminate,pack}.py`, `src/ciryn/config/schema.py`, `configs/data/dataset_v2.yaml`, `scripts/prepare_dataset_v2.py` (o extensión de `scripts/build_dataset.py`).
- Evaluación ciega: `configs/eval/blind_eval_v1.yaml` (solo metadatos y huella SHA-256, sin preguntas), `src/ciryn/evaluation/{factual_eval,blind_eval,stats}.py`, `scripts/evaluate_blind.py`.
- Pruebas y documentación: `tests/test_data_pipeline.py`, `tests/test_evaluation.py`, `Documentacion/03_Datasets/ESTRATEGIA_Y_INVENTARIO_DATOS.md`, `Documentacion/05_Evaluacion_y_Metricas/PLAN_DE_PRUEBAS.md`, `Documentacion/06_Registro_de_Experimentos/REGISTRO_EXPERIMENTOS.md`, `INFORME_CIERRE_FASE_18.md`.

## 12. Estrategia de Implementación
Construir y congelar `CIRYN-Eval-Blind-v1` **antes** de finalizar `dataset_v2` para poder incluir los textos/preguntas de la suite ciega en la descontaminación por 13-gramas, garantizando matemáticamente `0` fuga hacia entrenamiento. Reutilizar `test_es`/`test_en` de `dataset_v1` (además de eventuales splits v2) para poder comparar la perplejidad de `CIRYN-1-Base-50M` directamente contra `CIRYN-1-small-v0.5.0-alpha` (`47.43 / 53.58`) sobre el mismo tokenizador `CIRYN-Tok-v1`.

## 13. Pruebas Previstas
1. `tests/test_data_pipeline.py`: propagación y registro de `revision` HF, filtros de calidad/idioma/PII/dedup y verificación `0` overlap de 13-gramas contra `val`, `test` y `CIRYN-Eval-Blind-v1`.
2. `tests/test_evaluation.py`: casos adversarios para el nuevo evaluador estricto (incluyendo el caso real `ext_es_03` `"océano Pacífico… océano Atlántico"` que debe puntuar `False`), cálculo exacto de intervalos de Wilson al 95 % y agregación multi-semilla.
3. Ejecución real `EXP-18-BASELINE-BLIND-V1_1` sobre `CIRYN-1-small-v1.1.0-beta` verificando reproducibilidad y trazabilidad.

## 14. Criterios de Aceptación
1. Adenda de `ADR-013` cerrada con fuentes concretas y licencias verificadas respetando **`55 % ES / 45 % EN`, solo texto limpio (`#14 A`)** y **receta ajustada al tamaño real (`#6 C`)** (listado concreto de fuentes: el fijado en la adenda de `ADR-013`).
2. `dataset_v2` generado mediante **ETL Python + PyArrow (`#9 A`)** con `CIRYN-Tok-v1` (`16,384`, `#15 A`), `revision` HF fijada por fuente, deduplicación **conservar primero + confirmar similitud (`#8 A+C`)**, **PII con validación + contexto y política por fuente (`#10 B+C`)**, `verified_remaining_overlap == 0` frente a `val`/`test`/`CIRYN-Eval-Blind-v1`, **Capa 1: textos originales crudos conservados con plazo de borrado (`#3 C`)**, manifiestos SHA-256 LF y respaldo triple en **Kaggle + Google Drive + Hugging Face privado (`#2 C`)**.
3. `CIRYN-Eval-Blind-v1` congelada bajo **custodia de 1 persona y preguntas selladas con SHA-256 (`#11 A+B`)**, evaluador estricto sin `in` probado con casos adversarios y línea base honesta `EXP-18-BASELINE-BLIND-V1_1` de `v1.1.0-beta` documentada (con advertencia explícita de su diferencia respecto al `85.0 %` histórico).
4. `100 %` pruebas `pytest`, `ruff`, `mypy` y CI verdes; `0` archivos `.bin` o datasets masivos en Git (Regla 12).
5. Tamaños exactos por categoría y umbrales definitivos de la suite ciega, acordados por el equipo el 2026-12-23: **100 casos (55 ES / 45 EN; hechos 20, conversación de varios turnos 20, contexto irrelevante 15, lectura de varias oraciones 30, abstención 15). Umbrales: aciertos totales `≥ 30 %`, español `≥ 25 %`, inglés `≥ 35 %`, elección entre opciones `≥ 60 %`, idioma correcto `≥ 95 %`, bucles `≤ 3 %` y respuestas vacías `0 %`** (adenda de `ADR-014`).

## 15. Riesgos
- **R18.1 (Espacio en disco local):** Un corpus hacia `~1,000M` tokens ocupa `~2 GB` en `uint16` empaquetado pero puede exigir varias decenas de GB en texto intermedio si se materializa completo en disco.
- **R18.2 (Calidad desigual en fuentes en español):** Textos web o libros en español con ruido OCR o traducciones automáticas degradan fuertemente modelos de `50M`.
- **R18.3 (Contaminación accidental de `CIRYN-Eval-Blind-v1`):** Usar la suite ciega durante la depuración de entrenamiento o SFT invalidaría su carácter ciego.

## 16. Plan de Contingencia
- **Ante R18.1:** Procesar las fuentes por *streaming* y particiones (*shards*) escribiendo a `uint16` empaquetado sin duplicar copias intermedias, y manteniendo la Capa 1: textos originales crudos conservados con plazo de borrado (`#3 C`), verificando espacio libre antes de cada ejecución (Regla 10).
- **Ante R18.2:** Ejecutar siempre una muestra piloto auditable de cada fuente candidata antes de aprobarla (siguiendo el precedente de `INC-008` cuando se descartó `Spanish-PD-Books`).
- **Ante R18.3:** Separar estrictamente un conjunto de **validación de desarrollo** (para ajustar hiperparámetros/SFT/RAG) y mantener `CIRYN-Eval-Blind-v1` bloqueada exclusivamente para la línea base de Fase 18 y la evaluación final de Fase 21.

## 17. Entregables
Adenda cerrada de `ADR-013`, fichas de fuentes en `Documentacion/03_Datasets/`, `src/ciryn/data/ingest.py` con `revision` fijada, `configs/data/dataset_v2.yaml`, binarios `dataset_v2` (gitignored + manifiestos + respaldo triple `#2 C`), `configs/eval/blind_eval_v1.yaml` (solo metadatos y huella SHA-256, sin preguntas), evaluador estricto con intervalos de Wilson y rúbrica humana, reporte `EXP-18-BASELINE-BLIND-V1_1` e `INFORME_CIERRE_FASE_18.md`.

## 18. Condiciones para Considerar Terminada la Fase
Cumplimiento íntegro de los 13 pasos de la **Regla 19**, verificación de `0` fuga y respaldo de manifiestos en Kaggle + Google Drive + Hugging Face privado (`#2 C`), `git push` verificado con CI verde y **aprobación humana explícita** antes de iniciar el preentrenamiento de Fase 19.

