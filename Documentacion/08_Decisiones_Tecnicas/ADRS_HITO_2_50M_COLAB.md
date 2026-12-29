# REGISTRO DE DECISIONES TÉCNICAS Y ARQUITECTÓNICAS (ADRs) — HITO 2 (`CIRYN-1-Base-50M` / `v0.2` en rama `features`)
## CIRYN-1 — `Documentacion/08_Decisiones_Tecnicas/`

Este documento registra las decisiones técnicas y arquitectónicas aprobadas para las **Fases 16 a 21 (Hito 2: escalado a ~50M en Kaggle solo `2× T4` + CPU FP32 local, versión objetivo `v0.2` en rama `features`)** conforme a las **Reglas 6, 7, 10, 16 y 20** del Reglamento General de Desarrollo.

- **Fecha de elaboración:** 2026-12-17 *(actualizado con los 17 acuerdos del equipo el 2026-12-19)*
- **Estado general:** **APROBADO POR EL EQUIPO EL 2026-12-19 (17 acuerdos cerrados en rama `features` — Reglas 5 y 20)**
- **Referencia del plan maestro:** [ANEXO_HITO_2_ESCALADO_50M_COLAB.md](../../Fases%20de%20implementacion/00_Plan_Maestro/ANEXO_HITO_2_ESCALADO_50M_COLAB.md)
- **ADRs históricas preservadas intactas:** `ADR-001` a `ADR-005` (`ADRS_FASE_00.md`) y `ADR-006` a `ADR-009` (`ADRS_EXTENSION_V1_1.md`)

---

## ADR-010: Verificación SHA-256 Portable Multi-OS con `checksums.json` Histórico Intacto (Fase 16)
- **Estado:** **Aprobada por el equipo el 2026-12-19** *(texto alineado con la implementación del commit `4050659` en `features`)*
- **Contexto:** Las auditorías técnicas (`Lim 1`, `L-01`) y la inspección del código confirmaron que:
  1. `.gitattributes` solo fija `*.bat text eol=crlf`, dejando los archivos JSON/texto sujetos a `core.autocrlf` del sistema operativo.
  2. `src/ciryn/tokenizer/trainer.py:111` escribe `tokenizer_meta.json` sin `newline="\n"`, por lo que `artifacts/tokenizer/ciryn_tok_v1/checksums.json` registró el SHA-256 en CRLF (`cc640732…`) mientras Git entrega el archivo en LF (`e65bcedf…`), rompiendo el arranque y 27 pruebas en macOS/Linux/Kaggle y desde ZIP.
  3. Exactamente el mismo defecto existe en `src/ciryn/training/checkpoint.py:150,159` (`config_resolved.json` y `checksums.json`), lo que rompería la verificación de integridad SHA-256 de checkpoints entrenados en Kaggle (Linux) al restaurarlos o auditarlos en Windows (y viceversa).
- **Alternativas evaluadas:**
  1. Forzar CRLF en `.gitattributes` para los JSON del tokenizador y checkpoints: perpetúa dependencia de Windows y rompe herramientas estándar de Linux/Kaggle.
  2. Normalizar saltos de línea dinámicamente solo al calcular el SHA-256 en lectura: oculta discrepancias entre el hash del archivo real en disco (`sha256sum`) y el declarado en `checksums.json`.
  3. Canonicidad estricta LF (`newline="\n"`) en toda escritura de artefactos JSON/texto + `.gitattributes` fijando `text eol=lf` para artefactos/código/configs + regeneración auditable de `artifacts/tokenizer/ciryn_tok_v1/checksums.json` bajo LF (preservando sin cambios los bytes lógicos de `tokenizer.json` y `special_tokens.json`): haría coincidir `sha256sum` nativo en Windows, macOS y Linux/Kaggle, pero modifica un artefacto histórico de `v1.1.0-beta`.
  4. **`.gitattributes` con `text eol=lf` + verificación SHA-256 tolerante a LF/CRLF solo en archivos de texto, conservando `checksums.json` intacto:** resuelve la portabilidad sin alterar artefactos históricos.
- **Decisión aprobada (`2026-12-19`), implementada en el commit `4050659`:** Adoptar la Alternativa 4 en Fase 16:
  - **Conservar intacto `artifacts/tokenizer/ciryn_tok_v1/checksums.json`**, incluido el hash CRLF `cc640732…` de `tokenizer_meta.json`, para no alterar un artefacto histórico congelado de `v1.1.0-beta` (Regla 17). No se regenera.
  - **Añadir reglas en `.gitattributes`:** `*.json`, `*.md`, `*.yaml` y `*.yml` con `text eol=lf`; `*.safetensors`, `*.pt`, `*.bin` y `*.sqlite` como `binary`; `*.bat` conserva `text eol=crlf`.
  - **Verificar con `verify_file_sha256`** (`src/ciryn/utils/integrity.py`):
    - Archivos de texto (`.json`, `.md`, `.yaml`, `.yml`): el hash registrado es válido si coincide con el contenido en modo raw, normalizado a LF o normalizado a CRLF.
    - Binarios y demás extensiones: raw estricto, sin normalización.
  - **Usar esa función** en la carga del tokenizador (`src/ciryn/tokenizer/wrapper.py`), en la verificación de checkpoints (`src/ciryn/training/checkpoint.py`) y en los scripts de auditoría y release.
  - **Endurecer la escritura con `newline="\n"`** en `src/ciryn/training/checkpoint.py`: integrado en el commit `cc65f38`. `checkpoint.py` v2 (Fase 17) debe conservarlo.
- **Consecuencias:**
  - Desaparecen los fallos falsos de corrupción por LF/CRLF entre Kaggle (Linux), macOS y Windows. Una corrupción real se sigue rechazando, según la prueba de regresión en `tests/test_tokenizer.py`.
  - Un `sha256sum` nativo sobre `tokenizer_meta.json` en LF devuelve `e65bcedf…`, distinto del `cc640732…` registrado. Es una diferencia esperada: la comprobación válida es `verify_file_sha256`.

---

## ADR-011: Perfil Arquitectónico `CIRYN-1-Base-50M` (`50,675,200` Parámetros, GQA 4:1, `T = 1024`, Sin Máscara de Documento) y Conservación de `CIRYN-Tok-v1` (Fase 17)
- **Estado:** **Aprobada por el equipo el 2026-12-19 (`#7 A`, `#15 A`, `#16 A`)**
- **Contexto:** `CIRYN-1-Small` (`10,621,184` parámetros, `T = 512`) dedica `39.49 %` de sus pesos (`4.19M`) a la tabla de embeddings y solo `6.43M` a sus 8 capas Transformer, lo que fija un techo severo en capacidad lingüística y contexto útil. Para el Hito 2 se requiere escalar a **~50M parámetros** manteniendo compatibilidad total con la clase `CIRYNTransformer` (`src/ciryn/model/transformer.py`: RoPE, Pre-RMSNorm, SwiGLU, SDPA MHA/GQA, Weight Tying, `bias=False`) y conservando **`CIRYN-Tok-v1`** (`V = 16,384`) para preservar comparabilidad directa de perplejidad (`test_es` / `test_en` PPL) contra `v0.5.0-alpha` y `v1.1.0-beta`.
- **Alternativas evaluadas (conteo exacto verificado con las ecuaciones de `CIRYNTransformer`, `V = 16,384`, `tie_word_embeddings = true`, `bias = false`, `head_dim = 64`):**

| Perfil | `n_layers` | `d_model` | `n_heads` | `n_kv_heads` | `d_ff` | `max_seq_len` | Embeddings (`%`) | No-Embedding | **Parámetros Totales** | Idoneidad Tensor Cores T4 (`sm_75`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| `CIRYN-1-Small` *(actual)* | 8 | 256 | 4 | 4 | 704 | 512 | `4,194,304` (`39.49 %`) | `6,426,880` | `10,621,184` | Referencia CPU actual |
| `CIRYN-1-Exp` *(existente)* | 12 | 512 | 8 | 2 | 1408 | 1024 | `8,388,608` (`19.87 %`) | `33,829,376` | `42,217,984` | Óptima (múltiplos de 64/128), pero < 50M |
| Candidato `14L` | 14 | 512 | 8 | 2 | 1408 | 1024 | `8,388,608` (`17.53 %`) | `39,467,520` | `47,856,128` | Óptima, pero queda por debajo de 50M (`47.86M`) |
| **Candidato `15L` *(Aprobado)*** | **15** | **512** | **8** | **2** | **1408** | **1024** | **`8,388,608` (`16.55 %`)** | **`42,286,592`** | **`50,675,200`** | **Óptima: `d=512`, `h=8`, `kv=2`, `hd=64`, `d_ff=1408` (`22×64` / `11×128`)** |
| Candidato `16L` | 16 | 512 | 8 | 2 | 1408 | 1024 | `8,388,608` (`15.68 %`) | `45,105,664` | `53,494,272` | Óptima, pero incrementa ~5.6 % FLOPs/tokens Chinchilla sobre `15L` |
| Candidato `12L / d576` | 12 | 576 | 9 | 3 | 1536 | 1024 | `9,437,184` (`18.18 %`) | `42,481,728` | `51,918,912` | **Menos óptima:** `n_heads=9` y `d=576` (`9×64`) rompen alineación de potencias de 2 en SDPA/tiling de T4 y gastan `+1.05M` en embeddings con menos profundidad |

- **Decisión aprobada (`2026-12-19`):**
  1. Adoptar el perfil **`CIRYN-1-Base-50M`** (`configs/model/base_50m.yaml`): `n_layers = 15, d_model = 512, n_heads = 8, n_kv_heads = 2 (GQA 4:1), head_dim = 64, d_ff = 1408, max_seq_len = 1024` (**Acuerdo #16 A**), `rope_theta = 10000.0, rms_norm_eps = 1.0e-6, tie_word_embeddings = true, bias = false, dropout = 0.0` (**`50,675,200` parámetros** exactos; `6.58×` más capacidad no-embedding que `Small`; KV-cache GQA 4:1 de `15.73 MB` en FP32 / `7.86 MB` en FP16 a `T = 1024`), operando **sin máscara de documento** (**Acuerdo #7 A**, atención causal estándar por ventana).
  2. Conservar **`CIRYN-Tok-v1`** (`V = 16,384`, **Acuerdo #15 A**) sin re-entrenar tokenizador en el Hito 2. La deformación observada del nombre `"CIRYN"` (fragmentado en sub-tokens) se abordará en Fase 20 mediante datos SFT balanceados y verificación explícita, sin romper la comparabilidad de PPL.
- **Consecuencias:** Escalado limpio sin cambiar las ecuaciones ni el formato `.safetensors` de `CIRYNTransformer`; alineación total con Tensor Cores FP16 de NVIDIA T4; inferencia local CPU FP32 viable (`~202.7 MB` en pesos FP32 `Estimado` = `50,675,200 × 4 B`).

---

## ADR-012: Motor de Entrenamiento Portátil para Kaggle Solo `2× NVIDIA T4` (`FP16 + GradScaler`) y CPU FP32 Local (Fase 17)
- **Estado:** **Aprobada por el equipo el 2026-12-19 (`#1 A`, `#2 C`, `#3 C`, `#4 A`, `#5 B`, `#7 A`, `#12 B`, `#17 A`)**
- **Contexto:** El código actual (`schema.py:56-57`, `trainer.py`, `sft_trainer.py`, `checkpoint.py`, `dataset.py`, `loader.py`) opera únicamente en CPU FP32. Por acuerdo del equipo (**`#17 A`: solo `2× T4`**), el entorno GPU objetivo de entrenamiento es exclusivamente **Kaggle Notebooks (`GPU T4 x2`, `~30 h/semana` por cuenta, sesiones en segundo plano de hasta `12 h` mediante *Save & Run All*, con tope de `20 GB` persistentes en `/kaggle/working` y datos montados solo lectura en `/kaggle/input/`)**, manteniendo **CPU FP32 local** para inferencia, pruebas unitarias y desarrollo. Las tarjetas **NVIDIA T4 (arquitectura Turing, compute capability `sm_75`, 16 GB VRAM por GPU)** aceleran FP16 con sus Tensor Cores, por lo que se adopta **`FP16 + torch.amp.GradScaler` (`#4 A`)**.
- **Alternativas evaluadas:**
  1. Entrenar en FP32 puro en GPU T4: desperdicia los Tensor Cores FP16 de Turing y duplica el consumo de VRAM en activaciones.
  2. **Descartado:** usar BF16 en T4, sin aceleración nativa en `sm_75`.
  3. **Motor unificado con `FP16 + GradScaler` (`#4 A`) y DDP vía `torchrun` enfocado exclusivamente en `2× T4` (`#17 A`), con prueba previa en Kaggle antes de A1/B1 (`#1 A`), ensayo B3 corto de 1–2 h (`#12 B`), mezcla en línea por secuencia (`#5 B`), sin máscara de documento (`#7 A`), respaldo triple Kaggle + Google Drive + Hugging Face privado (`#2 C`), Capa 1: textos originales crudos conservados con plazo de borrado (`#3 C`) y compatibilidad íntegra en CPU FP32 local.**
- **Decisión aprobada (`2026-12-19`):** Adoptar la Alternativa 3 con los siguientes invariantes de ingeniería obligatorios:
  1. **Orden estricto de actualización `FP16 + GradScaler` (`#4 A`) en `trainer.py` (y `sft_trainer.py`):**
     - `with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp): ...`
     - `scaler.scale(scaled_loss).backward()` (usando `model.no_sync()` en DDP durante los primeros `grad_accum_steps - 1` micro-pasos).
     - **`scaler.unscale_(optimizer)` explícitamente ANTES de `torch.nn.utils.clip_grad_norm_(...)`** para que el recorte de gradiente opere en escala real y detecte `inf`/`NaN` correctamente.
     - `scaler.step(optimizer)` seguido de `scaler.update()`.
  2. **DDP solo `2× T4` (`#17 A`) y validaciones previas (`#1 A`, `#12 B`):**
     - Detección automática de entorno distribuido (`WORLD_SIZE`, `RANK`, `LOCAL_RANK` vía `torchrun`, backend `nccl` en Linux/Kaggle) apuntando a **`2× T4`** (`#17 A`) y manteniendo compatibilidad en CPU FP32 para pruebas e inferencia local.
     - Ejecutar una **prueba previa en Kaggle antes de A1/B1 (`#1 A`)** y un **ensayo B3 corto de 1–2 h (`#12 B`)** antes de comprometer la campaña principal.
     - Escritura atómica de checkpoints y logging de métricas exclusivamente en `rank == 0`, con barrera `dist.barrier()` sincronizada.
  3. **Datos eficientes, mezcla en línea por secuencia (`#5 B`) y conscientes de `rank` en `src/ciryn/training/dataset.py` (`MemmapDataset`):**
     - Recorrido secuencial barajado por época sin reemplazo (corrigiendo `L-13`, cobertura 100 % del corpus) con **mezcla en línea por secuencia (`#5 B`)** y **sin máscara de documento (`#7 A`)**.
     - Particionado determinista por `rank` y `world_size` para garantizar que ambos ranks en `2× T4` **nunca consuman las mismas ventanas**.
     - Uso de `.pin_memory()` en tensores CPU cuando el destino es CUDA y transferencia `.to(device, non_blocking=True)`.
  4. **Checkpoints atómicos GPU/CPU, respaldo triple (`#2 C`), Capa 1: textos originales crudos conservados con plazo de borrado (`#3 C`) y telemetría VRAM:**
     - Guardar en `trainer_state.pt` los estados de `scaler.state_dict()`, RNG CUDA, RNG CPU, época y cursor del sampler determinista, además de pesos `.safetensors` y `config_resolved.json` en LF (`ADR-010`).
     - Separar explícitamente la ruta de lectura en `--resume` (`/kaggle/input/<notebook-output-previo>/` en modo solo lectura) de la ruta de escritura `--checkpoint-root` (`/kaggle/working/checkpoints/`), y aplicar **rotación automática estricta (`keep_last_k = 2..3` + `best/`)** para permanecer siempre por debajo del límite de `20 GB` persistentes de `/kaggle/working`.
     - Mantener **respaldo triple en Kaggle + Google Drive + Hugging Face privado (`#2 C`)** para hitos/releases verificados por SHA-256, y aplicar a los datos la **Capa 1: textos originales crudos conservados con plazo de borrado (`#3 C`)**.
     - Registrar en cada log/eval telemetría real de VRAM (`torch.cuda.memory_allocated`, `torch.cuda.max_memory_allocated`, `torch.cuda.memory_reserved`, `torch.cuda.max_memory_reserved`) junto al RSS del proceso.
- **Consecuencias:** Permite entrenar `CIRYN-1-Base-50M` en **solo `2× T4` en Kaggle (`#17 A`)** con validación previa (`#1 A`, `#12 B`), respaldo triple (`#2 C`) y control de almacenamiento (`#3 C`), manteniendo `100 %` operativa la ruta CPU FP32 en portátiles locales.

### Adenda de Fase 20 (2026-12-29): SFT en FP32 con una T4

Aprobada por Owen y Hernán el 2026-12-29.

- **Alcance:** solo `EXP-20-SFT-V3-*`. Los acuerdos `#4` y `#17` siguen vigentes para el preentrenamiento.
- **Decisión:** FP32 en una sola T4, sin `GradScaler` ni DDP.
- **Motivo:** es más simple y el SFT es corto (`8,510` ejemplos, `2` épocas).
- **Riesgo:** usa más memoria y va más lento que FP16; no se ha medido. Se hace una prueba corta antes de la corrida completa. Si no cabe o no termina en `690` minutos, se vuelve a FP16 + `GradScaler`.

---

## ADR-013: Estrategia de Corpus Limpio `55 % ES / 45 % EN` (`dataset_v2`), ETL Python+PyArrow y Ajuste de Receta al Tamaño Real (Fase 18)
- **Estado:** **Aprobada por el equipo el 2026-12-19 (`#3 C`, `#5 B`, `#6 C`, `#8 A+C`, `#9 A`, `#10 B+C`, `#13 B`, `#14 A`)** *(con listado concreto de fuentes y umbrales marcados `[Pendiente de investigación — Owen y Hernán]`)*
- **Contexto:** `dataset_v1/train.bin` contiene `230,015,443` tokens (`54.86 % ES / 45.14 % EN`). Para `CIRYN-1-Base-50M` (`50,675,200` parámetros), la heurística Chinchilla $20N$ estima `~1,013.5M` tokens (`Estimado`). El equipo aprobó en Hito 2 fijar la composición en **`55 %` español / `45 %` inglés, solo texto limpio (`#14 A`)**, con `revision` Hugging Face fijada para reproducibilidad (`L-16`) y **preentrenamiento y SFT v2 estrictamente separados (`#13 B`)**.
- **Decisiones cerradas del pipeline de datos (`2026-12-19`):**
  1. **Ajuste de receta al tamaño real (`#6 C`):** Construir el corpus limpio auditable y **ajustar la receta de entrenamiento (pasos, LR, sesiones) al tamaño real obtenido** y al throughput real medido en la prueba previa en Kaggle (`#1 A`) y el ensayo B3 corto de 1–2 h (`#12 B`), en lugar de forzar un volumen arbitrario sin medir.
  2. **Proporción y limpieza (`#14 A`):** **`55 %` español / `45 %` inglés, solo texto limpio** (sin mezclar código ni formatos ruidosos).
  3. **ETL (`#9 A`):** Implementación del pipeline ETL en **Python + PyArrow**.
  4. **Deduplicación (`#8 A+C`):** Conservar el primer documento encontrado + **confirmar similitud** antes de descartar candidatos de MinHash LSH.
  5. **PII (`#10 B+C`):** Enmascaramiento de PII con **validación + contexto** y **política específica por fuente**.
  6. **Mezcla y Capa 1 (`#5 B`, `#3 C`):** **Mezcla en línea por secuencia (`#5 B`)** en el entrenamiento y **Capa 1: textos originales crudos conservados con plazo de borrado (`#3 C`)**.
  7. **Separación de etapas (`#13 B`):** **Preentrenamiento y SFT v2 por separado** (no mezclar datos conversacionales SFT dentro del preentrenamiento base).
- **Decisión aprobada (`2026-12-19`):**
  - Mantener el formato `np.uint16` `memmap` tokenizado con `CIRYN-Tok-v1` (`ADR-004`, `ADR-011`, `#15 A`) y fijación obligatoria de `revision` SHA en `src/ciryn/data/ingest.py`, con descontaminación 13-gramas (`0` fuga frente a `val`/`test` y `CIRYN-Eval-Blind-v1`).
  - **Elementos abiertos que se cerrarán mediante adenda tras la investigación de Fase 18:**
    - Listado exacto de fuentes con licencias verificadas (Regla 11) y volumen real resultante para aplicar `#6 C`: **`[Pendiente de investigación — Owen y Hernán]`**.
- **Consecuencias:** Garantiza cero contaminación, trazabilidad completa de licencias/revisiones y un pipeline determinista en Python + PyArrow sin inventar fuentes ni prometer volúmenes antes de medir el throughput real en `2× T4`.

### Adenda de Fase 18 (2026-12-21): fuentes y parámetros finales de `dataset_v2`

- **Fuentes (mezcla 3 ES / 3 EN),** con `revision` fijada en `configs/data/dataset_v2.yaml`:

| Fuente | Repositorio y `revision` | Licencia |
| :--- | :--- | :--- |
| `fineweb2_hq_es` | `epfml/FineWeb2-HQ` `c0c06e94fd3a44ae9e802b2b0fc533817601eb5e` | ODC-By 1.0 |
| `hplt2_es` | `HPLT/HPLT2.0_cleaned` `d1324a5283f762ee62c2a5c81de08fc6450ea540` | CC0 1.0 |
| `wikipedia_es` | `wikimedia/wikipedia` `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | CC BY-SA 3.0 + GFDL |
| `fineweb_edu_en` | `HuggingFaceFW/fineweb-edu` `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` | ODC-By 1.0 |
| `wikipedia_en` | `wikimedia/wikipedia` `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | CC BY-SA 3.0 + GFDL |
| `cosmopedia_v2_en` | `HuggingFaceTB/smollm-corpus` `3ba9d605774198c5868892d7a8deda78031a781f` | ODC-By 1.0 |

- **Retención de la Capa 1:** `raw_retention_days = 30`. El plazo de la corrida oficial vence el 2027-01-20.
- **Balance:** objetivo `55 %` ES con tolerancia de ±3 puntos. Medido en `train`: `54.59 %` ES / `45.41 %` EN.
- **Corrida oficial:** `EXP-03-20261221-v2-official` (commit `1232cd8`): `984,571,366` tokens en `train`, `1,004,900,311` en total y `verified_remaining_overlap = 0`.
- **Receta (acuerdo `#6 C`), aprobada por el equipo el 2026-12-23:** `984,571,366 / 65,536` = `15,023` pasos y `751` de calentamiento (`5 %`), ya aplicados en `configs/train/pretrain_base_50m_gpu.yaml`.

---

## ADR-014: Protocolo de Evaluación Ciega Honesta (`CIRYN-Eval-Blind-v1` Custodiada y Sellada SHA-256) y Ratificación de RAG sin Pesos Externos (Fases 18 y 20)
- **Estado:** **Aprobada por el equipo el 2026-12-19 (`#11 A+B`)**
- **Contexto:** Ambas auditorías demostraron que la evaluación oficial de `v1.1.0-beta` sobrestimó la capacidad real por cuatro razones verificadas: (1) `answer_matches_expected` usa subcadena `in` (`factual_eval.py:122-127`), (2) contextos de 1 sola oración permiten copiar sin leer (`L-03`), (3) el almanaque propio de 230 fichas y el valor `α = 0.70` de Model Soup se ajustaron sobre las suites reportadas (`Lim 11`, `L-04`), y (4) no se evaluó calidad conversacional humana final (`L-05`) ni degradación multi-turno (`L-21`). Por otro lado, se confirmó que la compuerta RAG actual inyecta fichas irrelevantes (`Lim 10`, `L-12`) y omite filtros cuando `total_docs < 20` (`retriever.py:98,114`).
- **Alternativas evaluadas:**
  1. Mantener las suites de `v1.1.0-beta` sin cambios y añadir embeddings neuronales preentrenados de terceros al RAG: conserva métricas artificialmente altas y viola `ADR-009` (soberanía sin pesos externos).
  2. **Crear `CIRYN-Eval-Blind-v1` antes de entrenar `CIRYN-1-Base-50M`, reemplazar el evaluador ingenuo por `in` y endurecer la compuerta léxica/entidad del RAG manteniendo `ADR-009` intacta.**
- **Decisión aprobada (`2026-12-19`):**
  1. Congelar **`CIRYN-Eval-Blind-v1`** en Fase 18 (antes del preentrenamiento y del SFT v3), bajo **custodia exclusiva de 1 persona y preguntas selladas con hash SHA-256 (`#11 A+B`)**, con separación estricta respecto a los datos de entrenamiento y almanaque: casos nuevos (`55 % ES / 45 % EN` en consonancia con `#14 A`), lectura multi-oración en orden variable (2–6 oraciones), control de abstención e irrelevancia RAG, pruebas multi-turno (0, 4, 10 turnos), múltiples semillas con intervalos de Wilson al 95 % y rúbrica humana separando contenido, idioma y formato.
  2. Reemplazar el criterio de acierto por subcadena `in` por coincidencia normalizada estricta que penalice contradicciones o entidades incorrectas en la misma respuesta, y exigir que la selección de hiperparámetros/Model Soup ocurra exclusivamente en splits de validación separados.
  3. **Documentar como norma de transparencia (Regla 16)** que la línea base de `v1.1.0-beta` medida sobre `CIRYN-Eval-Blind-v1` obtendrá puntuaciones inferiores al `85.0 %` histórico, siendo ese descenso esperado y auditable.
  4. **Ratificar `ADR-009`:** el Mini-RAG seguirá operando 100 % con SQLite FTS5/BM25 sin embeddings ni pesos preentrenados de terceros; en Fase 20 se corregirá el bypass `total_docs < 20`, se endurecerá la compuerta de entidad/título y se corregirá la ingesta de `user_docs` (`L-06`).
  5. Umbrales cuantitativos definitivos de aceptación de `CIRYN-Eval-Blind-v1` y de la compuerta RAG: **`[Pendiente de investigación — Owen y Hernán]`**.
- **Consecuencias:** Establece una medición científicamente defendible para `CIRYN-1-Base-50M` y futuros modelos, sin romper el principio de autonomía tecnológica de CIRYN.

### Adenda de Fase 18 (2026-12-23): umbrales de `CIRYN-Eval-Blind-v1`

Acordados por el equipo el 2026-12-23. Cierran la parte del punto 5 que corresponde a la suite ciega; los umbrales de la compuerta RAG siguen pendientes para la Fase 20.

| Medida | Umbral | `v1.1.0-beta` (`EXP-18-BASELINE-BLIND-V1_1`) |
| :--- | :---: | :---: |
| Aciertos totales | `≥ 30 %` | `20.7 %` |
| Aciertos en español | `≥ 25 %` | `13.9 %` |
| Aciertos en inglés | `≥ 35 %` | `28.9 %` |
| Elección entre opciones | `≥ 60 %` | `53.1 %` |
| Idioma correcto | `≥ 95 %` | `99.3 %` |
| Respuestas con bucles | `≤ 3 %` | `1.0 %` |
| Respuestas vacías | `0 %` | `0.0 %` |

- **Uso:** son la meta para `CIRYN-1-Base-50M` en la evaluación final (Fase 21). La línea base de `v1.1.0-beta` (`EXP-18-BASELINE-BLIND-V1_1`) cumple tres de los siete.
- **Criterio de comparación (Owen, 2026-12-27):** cada umbral se compara con el resultado y el margen al 95 % se informa al lado. Con 100 casos, el margen del total es de unos ±9 puntos.

