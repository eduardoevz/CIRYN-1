# ANEXO AL PLAN MAESTRO — HITO 2: ESCALADO `CIRYN-1-Base-50M` EN KAGGLE (FASES 16 A 21)
## Hoja de Ruta de Escalado a `50.68M` Parámetros en `2× NVIDIA T4` (Kaggle, solo `2× T4`), Corpus Limpio `55 % ES / 45 % EN` y Evaluación Ciega

- **Proyecto:** CIRYN-1 (CIRYN Artificial Intelligence Research & Development)
- **Versión / perfil objetivo:** **`CIRYN-1-Base-50M`** / **`v0.2` en rama `features`** *(preservando bit a bit todos los releases históricos `v0.5.0-alpha` a `v1.1.0-beta` y sus tags — Regla 17)*
- **Fecha de elaboración:** 2026-12-17 *(actualizado con acuerdos de equipo el 2026-12-19)*
- **Fecha objetivo del Hito 2:** 2026-12-23
- **Equipo responsable:** Owen José Aburto Sang (Responsable 01: investigación, arquitectura, datos y diseño de evaluación ciega), Hernán (Responsable 02: motor GPU `2× T4` en Kaggle, pipelines y ejecución), Francisco (apoyo desde 2026-12-18 en compatibilidad multi-OS y CI)
- **Estado:** **Aprobado por el equipo el 2026-12-19 (17 acuerdos cerrados en rama `features` — Reglas 3, 5 y 20)**
- **Documento base:** [PLAN_MAESTRO_CIRYN_1.md](PLAN_MAESTRO_CIRYN_1.md) y [ANEXO_V1_1_MEJORAS_CPU.md](ANEXO_V1_1_MEJORAS_CPU.md) (`Fases 00–15` cerradas e inmutables)
- **Decisiones técnicas asociadas:** [ADRS_HITO_2_50M_COLAB.md](../../Documentacion/08_Decisiones_Tecnicas/ADRS_HITO_2_50M_COLAB.md) (`ADR-010` a `ADR-014`, **Aprobadas por el equipo el 2026-12-19**)

---

## 1. Motivación Empírica y Diagnóstico (Regla 16)

Las dos auditorías técnicas independientes realizadas sobre `CIRYN-1-small-v1.1.0-beta` (`Auditoria_CIRYN-1_Owen_Aburto.docx` y `Auditoria_tecnica_CIRYN-1.docx`), verificadas directamente contra el código del repositorio en el commit `02ab83d`, confirmaron que la ingeniería base de CIRYN-1 es sólida pero presenta limitaciones estructurales que impiden escalar el modelo o confiar plenamente en las métricas actuales:

### Causas raíz comprobadas en código y auditorías
1. **Bloqueos de portabilidad Multi-OS y Linux (Kaggle):**
   - Checksums SHA-256 sensibles a CRLF/LF en `artifacts/tokenizer/ciryn_tok_v1/tokenizer_meta.json` (`checksums.json` calculado con CRLF) y escritura sin `newline="\n"` en `src/ciryn/tokenizer/trainer.py:111` y `src/ciryn/training/checkpoint.py:150,159` (`config_resolved.json` y `checksums.json`).
   - Imports ansiosos de `datasketch` y `datasets` en `src/ciryn/data/__init__.py` y `src/ciryn/tokenizer/__init__.py` que rompen la recolección de `pytest` sin `--extra data`.
   - `tests/test_environment.py:17-23` exige `Python == 3.11` y `torch.cuda.is_available() is False`, bloqueando Kaggle y cualquier entorno GPU.
2. **Ausencia de soporte real de GPU (brecha frente a `RNF-07`):**
   - `src/ciryn/config/schema.py:56-57` bloquea `dtype: Literal["float32"]`; `trainer.py`, `sft_trainer.py`, `checkpoint.py` y `loader.py` no soportan CUDA, AMP `float16` + `GradScaler`, `DDP` ni telemetría de VRAM.
   - `MemmapDataset` (`src/ciryn/training/dataset.py:59`) muestrea ventanas al azar con reemplazo ($\approx 40\%$ de `train.bin` quedó sin recorrer en `v0.5.0-alpha`, `Estimado`) y carece de particionado por `rank` y `pin_memory` para `2× T4`.
3. **Techo de capacidad y ventana corta en `CIRYN-1-Small` (`10.62M`, `T = 512`):**
   - `39.49 %` de los parámetros residen en la tabla de embeddings (`4.19M` de `10.62M`), dejando solo `6.43M` en las 8 capas Transformer.
   - El contexto `T = 512` restringe simultáneamente el `system_prompt`, el bloque RAG, el historial y la respuesta, agravando el colapso en conversaciones multi-turno.
4. **Sesgos de evaluación y debilidades en SFT v2 / Mini-RAG:**
   - `src/ciryn/evaluation/factual_eval.py:122-127` valida por subcadena `in` (contando respuestas contradictorias como acierto), las suites contienen solo 10–20 casos con contextos de 1 oración y sin evaluación humana final, y la compuerta RAG (`src/ciryn/rag/retriever.py`) inyecta fichas irrelevantes y omite filtros cuando `total_docs < 20`.
   - `CIRYNSFTTrainer` carece de `resume_from()`, no pondera la acumulación por tokens supervisados (`sup_n`), no protege `sup_n == 0` y puede guardar un checkpoint `best/` inválido.

> **Nota explícita de evaluación honesta (Regla 16):** Al re-evaluar la línea base `CIRYN-1-small-v1.1.0-beta` con la nueva suite ciega `CIRYN-Eval-Blind-v1` (sin matching ingenuo por subcadena `in`, sin almanaque diseñado para las preguntas y con textos multi-oración), **las métricas numéricas obtenidas serán inferiores al `85.0 %` reportado en `v1.1.0-beta`**. Ese resultado más bajo **es el comportamiento esperado, correcto y auditable**, y constituirá la línea base honesta contra la cual se medirá `CIRYN-1-Base-50M`.

---

## 2. Arquitectura de la Extensión Hito 2 (6 Fases: 16 a 21, con Paralelismo 17 ∥ 18)

El camino crítico del Hito 2 separa estrictamente los parches bloqueantes para Kaggle (**Fase 16**), habilita en paralelo el motor `2× T4` + arquitectura `50.68M` (**Fase 17**, Hernán) y el corpus limpio + suite ciega (**Fase 18**, Owen), converge en el preentrenamiento controlado (**Fase 19**), continúa con SFT v3 + compuerta RAG (**Fase 20**) y culmina en la evaluación ciega integral y certificación (**Fase 21**, donde también se agrupan las mejoras no bloqueantes de frontend, documentación y legal):

```mermaid
flowchart LR
    V11["Fases 00–15 (Inmutables)<br/>CIRYN-1-small-v1.1.0-beta"] --> F16["Fase 16 (Camino Critico)<br/>LF/SHA-256, Lazy Imports,<br/>test_environment y CI Basico"]
    F16 --> F17["Fase 17 (Hernan)<br/>Arq CIRYN-1-Base-50M (50.68M) +<br/>Motor Solo 2xT4 DDP FP16 (Kaggle) / CPU"]
    F16 --> F18["Fase 18 (Owen)<br/>Corpus Limpio 55% ES / 45% EN (dataset_v2) +<br/>Suite Ciega Sellada SHA-256"]
    F17 --> F19["Fase 19 (Hernan + Owen)<br/>Pretraining 50M Kaggle Solo 2xT4 +<br/>Respaldo Triple (Kaggle/Drive/HF) + CIRYN-1-Base-50M-v0.2.0-pretrain"]
    F18 --> F19
    F19 --> F20["Fase 20<br/>SFT v3 Robusto (separado de SFT v2) +<br/>Compuerta Anti-Ruido RAG"]
    F18 --> F20
    F20 --> F21["Fase 21<br/>Evaluacion Ciega, Studio,<br/>Backlog No Bloqueante y Certificacion"]
    F21 --> V20["CIRYN-1-Base-50M<br/>v0.2 (rama features + Kaggle/Drive/HF)"]
```

---

## 3. Mapa Consolidado de las Fases 16 a 21

| Fase | Nombre Oficial | Responsable Principal | Carpeta y Plan Individual (18 apartados) | Artefacto / Hito Principal |
| :-: | :--- | :--- | :--- | :--- |
| **16** | Estabilización Multi-OS para Kaggle/Linux y CI Básico *(Camino Crítico)* | Owen | `16_Estabilizacion_MultiOS_Colab_y_CI/PLAN_FASE_16_ESTABILIZACION_MULTIOS_COLAB_CI.md` | Verificación SHA-256 LF/CRLF con `checksums.json` intacto (`ADR-010`), `checkpoint.py` LF, lazy imports, `test_environment.py` portable, `.github/workflows/ci.yml` |
| **17** | Arquitectura `CIRYN-1-Base-50M` y Motor GPU (solo `2× T4` Kaggle / CPU FP32) | Hernán *(paralelo a F18)* | `17_Arquitectura_50M_y_Motor_GPU_Colab/PLAN_FASE_17_ARQUITECTURA_50M_MOTOR_GPU_COLAB.md` | `configs/model/base_50m.yaml` (`50,675,200` params, GQA 4:1, `T=1024`, sin máscara de documento `#7 A`), prueba previa en Kaggle antes de A1/B1 (`#1 A`), DDP `FP16 + GradScaler` (`#4 A`), solo `2× T4` (`#17 A`), mezcla en línea por secuencia (`#5 B`), ensayo B3 corto `1–2 h` (`#12 B`), rotación `/kaggle/working` (`<= 20 GB`), telemetría VRAM |
| **18** | Corpus Limpio `55 % ES / 45 % EN` (`dataset_v2`) y Evaluación Ciega | Owen *(paralelo a F17)* | `18_Corpus_Limpio_50M_y_Evaluacion_Ciega/PLAN_FASE_18_CORPUS_LIMPIO_50M_EVALUACION_CIEGA.md` | `dataset_v2` (`55 % ES / 45 % EN` solo texto limpio `#14 A`, ETL Python+PyArrow `#9 A`, dedup conservar primero + confirmar similitud `#8 A+C`, PII validación+contexto + política por fuente `#10 B+C`, Capa 1: textos originales crudos conservados con plazo de borrado `#3 C`) + suite ciega custodiada por 1 persona y sellada con SHA-256 (`#11 A+B`) + línea base honesta `v1.1.0-beta` |
| **19** | Preentrenamiento Autoregresivo `CIRYN-1-Base-50M` (Kaggle solo `2× T4`) y Puerta `v0.2` | Hernán + Owen | `19_Pretraining_50M_Colab_Alpha/PLAN_FASE_19_PRETRAINING_50M_COLAB_ALPHA.md` | Corrida `EXP-19-PRETRAIN-50M-001` en Kaggle solo `2× T4` (`#17 A`), receta ajustada al tamaño real (`#6 C`), preentrenamiento separado de SFT v2 (`#13 B`), ensayo B3 corto `1–2 h` (`#12 B`), respaldo triple Kaggle + Google Drive + Hugging Face privado (`#2 C`), release base **`CIRYN-1-Base-50M-v0.2.0-pretrain`** en rama `features`. **Estado: CERRADA el 2026-12-29:** entrenamiento completado y evaluación aprobada; release exportado, verificado, copiado en Kaggle, Hugging Face y Google Drive y aprobado por Owen y Hernán. Revisión posterior al cierre con Eduardo el 2026-12-30 |
| **20** | SFT v3 Robusto (Lectura Multi-Oración, Abstención, Multi-Turno) y Compuerta RAG | Owen + Hernán | `20_SFT_v3_y_Endurecimiento_RAG/PLAN_FASE_20_SFT_V3_Y_ENDURECIMIENTO_RAG.md` | `CIRYNSFTTrainer` robusto (`resume`, ponderación por `sup_n`, guarda `sup_n==0`, drift estricto), `sft_v3`, compuerta RAG sin pesos externos (`ADR-009`), corrección `user_docs` (`L-06`) |
| **21** | Evaluación Ciega Integral, Integración Studio, Backlog No Bloqueante y Certificación Hito 2 | Equipo completo | `21_Evaluacion_Ciega_Integracion_y_Certificacion_v2/PLAN_FASE_21_EVALUACION_CIEGA_Y_CERTIFICACION_V2.md` | `EXP-21-EVAL-HITO2-FINAL` (automática + rúbrica humana), integración Studio, backlog no bloqueante (frontend, `LICENSE`/`NOTICE`, limpieza de docs, `npm audit`), respaldo triple (`#2 C`) y cierre Regla 19 |

> **Alcance explícitamente movido fuera del camino crítico de Fase 16 (atendido en Fase 21 o parche independiente sin bloquear el entrenamiento en Kaggle):** correcciones de frontend (`CirynApp.tsx` límite 32 mensajes, `Sidebar.tsx` confirmación al borrar, `InspectorPanel.tsx` `< 1280px`, `npm audit`), creación de `LICENSE`/`NOTICE`, eliminación de rutas personales en docs e inconsistencias documentales menores.

---

## 4. Decisiones Cerradas (17 Acuerdos del Equipo — 2026-12-19) vs. Decisiones Abiertas

### 4.1 Tabla de los 17 acuerdos cerrados y aprobados el 2026-12-19
| # | Opción | Acuerdo cerrado | Fases / ADRs impactados |
| :-: | :-: | :--- | :--- |
| **#1** | **A** | Prueba previa en Kaggle antes de A1 (extracción de datos) y B1 (medición de CIRYN-1) | Fase 17, Fase 18, Fase 19, `ADR-012` |
| **#2** | **C** | Respaldo triple: **Kaggle + Google Drive + Hugging Face privado** | Fases 17–21, `ADR-012` |
| **#3** | **C** | Capa 1: textos originales crudos conservados con plazo de borrado | Fase 18, Fase 19, `ADR-012`, `ADR-013` |
| **#4** | **A** | Precisión GPU **`FP16 + GradScaler`** (`unscale_` antes de `clip_grad_norm_`) | Fase 17, Fase 19, Fase 20, `ADR-012` |
| **#5** | **B** | Mezcla en línea por secuencia durante el muestreo de entrenamiento | Fase 17, Fase 18, Fase 19, `ADR-012`, `ADR-013` |
| **#6** | **C** | Ajustar receta de entrenamiento al tamaño real del corpus obtenido | Fase 18, Fase 19, `ADR-013` |
| **#7** | **A** | **Sin máscara de documento** (atención causal estándar por ventana) | Fase 17, Fase 19, `ADR-011`, `ADR-012` |
| **#8** | **A+C** | Deduplicación: conservar el primer documento + confirmar similitud antes de descartar | Fase 18, `ADR-013` |
| **#9** | **A** | Pipeline ETL en **Python + PyArrow** | Fase 18, `ADR-013` |
| **#10** | **B+C** | PII con validación + contexto y política específica por fuente | Fase 18, `ADR-013` |
| **#11** | **A+B** | Suite ciega bajo custodia de 1 persona + preguntas selladas con SHA-256 | Fase 18, Fase 20, Fase 21, `ADR-014` |
| **#12** | **B** | Ensayo B3 corto de **1–2 h** antes de campaña completa | Fase 17, Fase 19, `ADR-012` |
| **#13** | **B** | Preentrenamiento y SFT v2 estrictamente **por separado** | Fase 19, Fase 20, `ADR-013` |
| **#14** | **A** | Composición del corpus: **`55 %` español / `45 %` inglés, solo texto limpio** | Fase 18, `ADR-013` |
| **#15** | **A** | Tokenizador congelado de **`16,384`** tokens (`CIRYN-Tok-v1`) | Fases 17–21, `ADR-011` |
| **#16** | **A** | Ventana de contexto de **`1,024`** tokens (`max_seq_len = 1024`) | Fases 17, 19, 20, `ADR-011` |
| **#17** | **A** | Entrenamiento GPU configurado **solo para `2× T4`** (manteniendo CPU FP32 local para inferencia/tests) | Fase 17, Fase 19, `ADR-012` |

### 4.2 Resumen ejecutivo de decisiones arquitectónicas y operativas cerradas
1. **Tokenizador y contexto congelados (`#15 A`, `#16 A`):** Se conserva **`CIRYN-Tok-v1`** (`V = 16,384`, Byte-Level BPE, SHA-256 `7ae9dbf6...`) y se fija **`max_seq_len = 1,024`**, garantizando comparabilidad directa de perplejidad (`test_es` / `test_en` PPL) contra `v0.5.0-alpha` y `v1.1.0-beta`.
2. **Perfil arquitectónico aprobado (`ADR-011`, `#7 A`):** **`CIRYN-1-Base-50M`** (`n_layers = 15, d_model = 512, n_heads = 8, n_kv_heads = 2 [GQA 4:1], head_dim = 64, d_ff = 1408, max_seq_len = 1024, vocab_size = 16384, tie_word_embeddings = true, bias = false`) = **`50,675,200` parámetros exactos** (`42,286,592` no-embedding [`83.45 %`, **6.58×** más que `Small`] + `8,388,608` embeddings [`16.55 %`]), **sin máscara de documento** (`#7 A`).
3. **Política RAG sin pesos externos:** Se ratifica **`ADR-009`** — el Mini-RAG permanece 100 % local basado en SQLite FTS5/BM25, sin modelos de embeddings ni pesos preentrenados de terceros.
4. **Hardware, plataforma, precisión y respaldo (`#1 A`, `#2 C`, `#3 C`, `#4 A`, `#12 B`, `#17 A`):**
   - **Entorno GPU cerrado (`#17 A`):** **Solo `2× NVIDIA T4` (Turing `sm_75`) en Kaggle Notebooks** (`GPU T4 x2`, sesiones `<= 12 h` *Save & Run All*), ejecutando primero una **prueba previa en Kaggle antes de A1/B1 (`#1 A`)** y un **ensayo B3 corto de 1–2 h (`#12 B`)**, manteniendo **CPU FP32 local** únicamente para inferencia, pruebas unitarias y desarrollo.
   - **Precisión (`#4 A`):** **`FP16 + torch.amp.GradScaler`** (aplicando estrictamente `scaler.unscale_(optimizer)` antes de `clip_grad_norm_`).
   - **Respaldo triple y Capa 1 (`#2 C`, `#3 C`):** Respaldo coordinado en **Kaggle + Google Drive + Hugging Face privado** (`#2 C`), con **Capa 1: textos originales crudos conservados con plazo de borrado (`#3 C`)** y rotación automática de checkpoints en `/kaggle/working` (`<= 20 GB`).
5. **Corpus, ETL, mezcla y separación de etapas (`#5 B`, `#6 C`, `#8 A+C`, `#9 A`, `#10 B+C`, `#13 B`, `#14 A`):** Composición cerrada **`55 %` español / `45 %` inglés, solo texto limpio (`#14 A`)** procesado con **ETL en Python + PyArrow (`#9 A`)**, deduplicación **conservar primero + confirmar similitud (`#8 A+C`)**, **PII con validación + contexto y política por fuente (`#10 B+C`)**, **mezcla en línea por secuencia (`#5 B`)**, **receta ajustada al tamaño real (`#6 C`)** y **preentrenamiento separado de SFT v2 (`#13 B`)**.
6. **Evaluación ciega y versionado (`#11 A+B`):** Suite ciega `CIRYN-Eval-Blind-v1` bajo **custodia de 1 persona y preguntas selladas con SHA-256 (`#11 A+B`)**. Versión objetivo: **`CIRYN-1-Base-50M`** / **`v0.2` en rama `features`** (Regla 17). Ninguna fase histórica (00–15) ni release previo (`v0.5.0-alpha` a `v1.1.0-beta`) se modifica o sobrescribe.

### 4.3 Decisiones abiertas (`[Pendiente de investigación — Owen y Hernán]`)
1. **Selección concreta de fuentes limpias (`55 % ES / 45 % EN`, `#14 A`) y ajuste final de receta al tamaño real (`#6 C`):**
   - `dataset_v1/train.bin` contiene **`230,015,443` tokens** (`Confirmado`). Para `50,675,200` parámetros, el régimen Chinchilla $20N$ estima **`~1,013.5M` tokens** (`Estimado`). Conforme al **Acuerdo #6 C**, la receta final (pasos, LR y calendario de sesiones) se ajustará al tamaño real limpio obtenido en Fase 18 y al throughput medido en la prueba previa en Kaggle (`#1 A`) y el ensayo B3 corto de 1–2 h (`#12 B`).
   - Listado definitivo de fuentes con licencias verificables (Regla 11) y volumen final resultante: **`[Pendiente de investigación — Owen y Hernán]`**.
2. **Umbrales cuantitativos finales de puerta:** Valores numéricos de corte para PPL, lectura ciega, abstención, multi-turno, compuerta RAG, rúbrica humana y rendimiento/VRAM — **`[Pendiente de investigación — Owen y Hernán]`**.

---

## 5. Restricciones Inmutables de Gobernanza, Arquitectura y Seguridad

1. **Inmutabilidad histórica:** Prohibido alterar archivos de fases cerradas (`Fases 00–15`), incidencias previas (`INC-001` a `INC-022`), experimentos históricos (`EXP-02` a `EXP-15`) o releases certificados (`v0.5.0-alpha` a `v1.1.0-beta`).
2. **Transparencia e integridad (Regla 16):** Prohibido inventar métricas, tiempos de Kaggle, tasas `tok/s` o fuentes. Toda estimación se etiqueta como `Estimado`, toda propuesta como `Propuesto` y toda cifra no investigada como `[Pendiente de investigación — Owen y Hernán]`.
3. **Respaldos externos verificados (Regla 18, `#2 C`, `#3 C`):** Todos los checkpoints de hitos y releases `.safetensors` de `CIRYN-1-Base-50M` se respaldan en **Kaggle + Google Drive (`CIRYN-1-Backups`) + Hugging Face privado (`#2 C`)** con verificación SHA-256 bajo finales LF canónicos, y los datos siguen la **Capa 1: textos originales crudos conservados con plazo de borrado (`#3 C`)**. Nunca subir pesos `.safetensors`, `.bin`, `.sqlite` ni `.pt` a GitHub (Regla 12).
4. **Criterios de Puerta `§30.5` (Hito 2 — estructura de evaluación, umbrales `[Pendiente de investigación — Owen y Hernán]`):**
   - **P1 (Portabilidad y CI):** Suite de pruebas verdes en Linux (Kaggle/CI) y Windows; verificación de checksums independiente de LF/CRLF; compatibilidad CPU FP32 preservada.
   - **P2 (Integridad lingüística `CIRYN-1-Base-50M`):** Mejora verificada de `test_es` y `test_en` PPL respecto a `CIRYN-1-small-v0.5.0-alpha` (`47.43` / `53.58`) sobre el mismo tokenizador `CIRYN-Tok-v1`, con 0 `NaN` no recuperados y trazabilidad completa de commit/datos. Umbral exacto: `[Pendiente de investigación — Owen y Hernán]`.
   - **P3 (Evaluación ciega honesta):** Superación verificada sobre `CIRYN-Eval-Blind-v1` (lectura multi-oración en orden variable, abstención, multi-turno y rúbrica humana, con múltiples semillas e intervalos de Wilson al 95 %) respecto a la línea base honesta re-medida de `v1.1.0-beta`. Umbrales exactos: `[Pendiente de investigación — Owen y Hernán]`.
   - **P4 (Compuerta RAG sin pesos externos):** Reducción verificada de inyecciones irrelevantes sobre la suite de control, preservando `ADR-009` y latencia local acotada. Umbral exacto: `[Pendiente de investigación — Owen y Hernán]`.
   - **P5 (Calidad de software, seguridad y respaldo):** `100 %` pruebas verdes, `0` secretos/binarios en Git, verificación física SHA-256 en Kaggle + Google Drive + Hugging Face privado (`#2 C`), Model Card y documentación actualizados.

---

## 6. Protocolo de Aprobación (Regla 5 y Regla 20)

**APROBADO POR EL EQUIPO EL 2026-12-19.** Este Anexo, las ADRs (`ADR-010` a `ADR-014`) y los planes individuales de las Fases 16 a 21 quedaron aprobados con los 17 acuerdos cerrados para trabajar hacia la versión objetivo **`v0.2` en la rama `features`**. Se mantiene la Regla 5 (cierre y revisión humana entre fases antes de avanzar a la siguiente).

