# AUDITORÍA INTEGRAL Y CERTIFICACIÓN `CIRYN-1 Beta` (`v1.0.0-beta`)
## Documento de Certificación de Fase 11 — `Documentacion/05_Evaluacion/`

- **Fecha:** 2026-12-01
- **Experimento de auditoría:** **`EXP-11-EVAL-BETA-FINAL`** (`scripts/audit_beta_release.py`)
- **Release certificado:** **`CIRYN-1-small-v1.0.0-beta`** (`checkpoints/releases/CIRYN-1-small-v1.0.0-beta/`, SHA-256 `4098affbec386f84f5b843f8561b480611e257a26da048666b71a2fb519d9869`, paridad bit-a-bit de tensores con `CIRYN-1-small-v0.6.1-sft`)
- **Dictamen oficial Puerta Beta (§30.2 del Plan Maestro):** **`BETA_APPROVED` (`4/4` criterios superados)**

---

## 1. Matriz de Auditoría de los 20 Documentos Obligatorios (§29 / Regla 1)

| # | Documento Obligatorio | Ruta Verificada en el Repositorio | Estado Final (`v1.0.0-beta`) |
| :-: | :--- | :--- | :--- |
| 1 | Project Charter | `Documentacion/00_Gobierno_del_Proyecto/PROJECT_CHARTER_Y_VISION.md` | **Presente y cerrado (v1.0.0-beta)** |
| 2 | Documento de Visión | `Documentacion/00_Gobierno_del_Proyecto/PROJECT_CHARTER_Y_VISION.md` | **Presente y cerrado (v1.0.0-beta)** |
| 3 | Requisitos RF y RNF | `Documentacion/00_Gobierno_del_Proyecto/PROJECT_CHARTER_Y_VISION.md` | **Presente y verificado (`10/10 RF`, `7/7 RNF`)** |
| 4 | Estudio de Viabilidad y Hardware | `Documentacion/02_Investigacion/ESTUDIO_DE_VIABILIDAD_Y_HARDWARE.md` | **Presente y calibrado en hardware real** |
| 5 | Arquitectura del Modelo | `Documentacion/01_Arquitectura/ARQUITECTURA_MODELO_CIRYN_1.md` | **Presente y verificado (`CIRYNTransformer`)** |
| 6 | Especificación del Tokenizador | `Documentacion/01_Arquitectura/ESPECIFICACION_TOKENIZADOR.md` | **Presente (`CIRYN-Tok-v1`, SHA-256 congelado)** |
| 7 | Estrategia e Inventario de Datos | `Documentacion/03_Datasets/ESTRATEGIA_Y_INVENTARIO_DATOS.md` | **Presente (`dataset_v1` + `sft_v1` + `sft_v1_stage2`)** |
| 8 | Especificación de Entrenamiento | `Documentacion/04_Entrenamiento/ESPECIFICACION_ENTRENAMIENTO.md` | **Presente (Pretraining + SFT)** |
| 9 | Diseño del Pipeline de Entrenamiento | `Documentacion/04_Entrenamiento/DISENO_PIPELINE_ENTRENAMIENTO.md` | **Presente (Checkpoint atómico + reanudación)** |
| 10 | Estrategia de Experimentación | `Documentacion/06_Registro_de_Experimentos/ESTRATEGIA_EXPERIMENTACION.md` | **Presente** |
| 11 | Protocolo de Evaluación | `Documentacion/05_Evaluacion/PROTOCOLO_EVALUACION.md` | **Presente (Base + `CIRYN-Eval-Chat-v1`)** |
| 12 | Arquitectura de Inferencia | `Documentacion/01_Arquitectura/ARQUITECTURA_INFERENCIA.md` | **Presente (CLI + FastAPI SSE + `KEEP_FP32`)** |
| 13 | Arquitectura de la Aplicación | `Documentacion/01_Arquitectura/ARQUITECTURA_APLICACION.md` | **Presente (`CIRYN-1 Studio` Next.js 15.5)** |
| 14 | Plan de Pruebas | `Documentacion/05_Evaluacion/PLAN_DE_PRUEBAS.md` | **Presente y cerrado (`77/77` Py + `6/6` Front + E2E)** |
| 15 | Gestión de Riesgos | `Documentacion/00_Gobierno_del_Proyecto/GESTION_DE_RIESGOS.md` | **Presente y cerrado (`R-01`..`R-10`)** |
| 16 | Manual de Instalación | `Documentacion/00_Gobierno_del_Proyecto/MANUAL_INSTALACION.md` | **Presente (`v1.0.0-beta` + `start_ciryn.ps1`)** |
| 17 | Manual de Entrenamiento | `Documentacion/04_Entrenamiento/MANUAL_ENTRENAMIENTO.md` | **Presente (Pretraining + SFT Stage-1/2)** |
| 18 | Model Card de CIRYN-1 | `Documentacion/10_Versiones_y_Cambios/MODEL_CARD_CIRYN_1.md` | **Presente — Versión Final `1.0.0-beta`** |
| 19 | Registro de Experimentos | `Documentacion/06_Registro_de_Experimentos/REGISTRO_EXPERIMENTOS.md` | **Presente (`EXP-02`..`EXP-11` completos)** |
| 20 | Registro de Versiones y Cambios | `Documentacion/10_Versiones_y_Cambios/CHANGELOG_Y_VERSIONADO.md` | **Presente (`[1.0.0-beta]` publicado)** |

- **Resultado de cobertura documental (`EXP-11-EVAL-BETA-FINAL`):** **`20 / 20` presentes y no vacíos (`missing_count = 0`)**, más **12 informes de cierre** (`INFORME_CIERRE_FASE_00.md` a `INFORME_CIERRE_FASE_11.md`), **6 registros de incidencias** (`INC-001` a `INC-018`) y **5 ADRs** (`ADRS_FASE_00.md`).

---

## 2. Auditoría de Licencias, Atribución y Propiedad Intelectual (Regla 11)

| Fuente / Artefacto | Etapa | Licencia Verificada | Cumplimiento y Atribución |
| :--- | :--- | :--- | :--- |
| `HuggingFaceFW/fineweb-2` (ES) | Tokenizador + Pretraining (`dataset_v1`) | `ODC-By 1.0` | Verificada y atribuida en `ESTRATEGIA_Y_INVENTARIO_DATOS.md` |
| `wikimedia/wikipedia` (ES y EN) | Tokenizador + Pretraining (`dataset_v1`) | `CC BY-SA 4.0 / GFDL` | Aprobada en Fase 0 (`ADRS_FASE_00.md`); atribuida en Model Card |
| `HuggingFaceFW/fineweb-edu` (EN) | Tokenizador + Pretraining (`dataset_v1`) | `ODC-By 1.0` | Verificada y atribuida |
| `HuggingFaceTB/cosmopedia` (EN) | Pretraining (`dataset_v1`) | `Apache 2.0` | Verificada y atribuida |
| `OpenAssistant/oasst2` (ES/EN) | SFT (`sft_v1` / `sft_v1_stage2`) | `Apache 2.0` | Verificada y atribuida |
| `CohereLabs/aya_dataset` (ES/EN) | SFT (`sft_v1` / `sft_v1_stage2`) | `Apache 2.0` | Verificada y atribuida |
| `databricks/databricks-dolly-15k` (EN) | SFT (`sft_v1` / `sft_v1_stage2`) | `CC BY-SA 3.0` | Aprobada en Fase 0; atribuida explícitamente en Model Card |
| `data_curated/ciryn_identity_es_en.jsonl` | SFT (`320` conv. manuales) | `Proprietary-CIRYN` | Autoría propia 100% CIRYN; cero destilación de terceros |
| **Pesos de terceros / APIs externas** | **Todo el ciclo** | **N/A (0 utilizados)** | **100% inicialización aleatoria y entrenamiento propio desde cero** |

---

## 3. Auditoría de Seguridad e Higiene del Historial Git (Regla 12)

Ejecutada de manera automatizada en `EXP-11-EVAL-BETA-FINAL` sobre el historial completo de `main`:
- **Rutas históricas únicas escaneadas (`git log --all --name-only`):** `322`
- **Archivos rastreados activos (`git ls-files`):** `254`
- **Artefactos prohibidos detectados (`.env`, `.safetensors`, `.bin`, `.pt`, `.venv/`, `node_modules/`, `.next/`, `.jsonl.gz`):** **`0`**
- **Coincidencias de patrones de secretos (`PRIVATE KEY`, `ghp_`, `sk-`, `AIza`, `AKIA`):** **`0`**
- **Archivo más pesado rastreado en Git:** `artifacts/tokenizer/ciryn_tok_v1/tokenizer.json` (`490,916` B ≈ `479 KB`, explícitamente permitido como artefacto congelado del tokenizador).
- **Huella total en disco local (`C:\Projects\CIRYN-1`, RNF-02 ≤ 30 GB):** **`5.40 GB`** (`5,533.40 MB`: `checkpoints` `2.31 GB`, `data` `1.53 GB`, `.venv` `877.7 MB`, `frontend` `678.9 MB`).

---

## 4. Auditoría de Integridad SHA-256 y Respaldo Físico en Google Drive (Reglas 17 y 18)

### 4.1. Integridad local de artefactos congelados (todos los releases previos preservados intactos)
- `artifacts/tokenizer/ciryn_tok_v1/tokenizer.json`: SHA-256 `7ae9dbf6ac511e3b4a996cd05419a745a6873f77d6a3cf504deb95ba9c80ca29` (**Verificado**)
- `CIRYN-1-small-v0.5.0-pretrain/model.safetensors`: SHA-256 `405bc7759795b67d5e7b48f693a3d01beeab588c422ca68396e261ec15236ff4` (**Verificado e intacto**)
- `CIRYN-1-small-v0.5.0-alpha/model.safetensors`: SHA-256 `2fbc89cf65e8d450592cdc5db73ec2915e6af227c25f24046b2462486a1ede67` (**Verificado e intacto**)
- `CIRYN-1-small-v0.6.0-sft/model.safetensors`: SHA-256 `ff43339c1b80cab01116e2c6f88ecfb27981bd8c39d6ef5fa7ca03bae6220886` (**Verificado e intacto**)
- `CIRYN-1-small-v0.6.1-sft/model.safetensors`: SHA-256 `12b864fade8b1c973396f5e53d5fc75513c13be20547dbea39b350cc01914119` (**Verificado e intacto**)
- **`CIRYN-1-small-v1.0.0-beta/model.safetensors`**: `42,492,304` B, SHA-256 **`4098affbec386f84f5b843f8561b480611e257a26da048666b71a2fb519d9869`** (**Verificado; paridad exacta tensor por tensor con `v0.6.1-sft`**; la diferencia de `176` B corresponde exclusivamente a la metadata safetensors `release_version/stage=beta`).

### 4.2. Verificación física en Google Drive (`CIRYN-1-Backups`, `ID: 1H46rb4R5OS96CT1sQU5Qfb5UfU_UmofP`)
Las `6/6` subcarpetas de respaldo están pobladas y **3 descargas físicas de prueba** confirmaron coincidencia **100% bit-a-bit de SHA-256**:

| Artefacto descargado y re-hasheado | Carpeta Google Drive | Drive File ID | SHA-256 Match |
| :--- | :--- | :--- | :---: |
| `tokenizer.json` (`CIRYN-Tok-v1`) | `01_Tokenizer/` (`1cZj7HYN...`) | `1_cDdZGQ5bEUE1g6gcwo8buJkSUlPM0cT` | **`true`** |
| `v0.6.1-sft/model.safetensors` | `04_Checkpoints_SFT/` (`1ggLggbP...`) | `14aDi_YAw5tBGKlG7odE2zZAad8JmekhN` | **`true`** |
| **`v1.0.0-beta/model.safetensors`** | `05_Releases_Safetensors/CIRYN-1-small-v1.0.0-beta/` (`16m6R9kyfU9OUXQXLhOdwxFInqVNO6Etv`) | **`1vXvpeNtQ09na9WSKg6boCe_D7QWxtzKf`** | **`true`** |

Respaldo completo de `CIRYN-1-small-v1.0.0-beta/` en Drive (`5/5` archivos verificados): `model.safetensors` (`1vXvpeNtQ09na9WSKg6boCe_D7QWxtzKf`), `manifest.json` (`1FWuy0WPcPWkZhzOHuiizfi7mDHE5BYHJ`), `config_resolved.json` (`1WuYqIjlnfKE1fLJxLMJ-qR9YjsfpEYab`), `checksums.json` (`1Z67MvceBwj8D399zbsDbna7qpZGhgVFG`) y `EXP-11-EVAL-BETA-FINAL_summary.json` (`1CtSoLAWlqWVXDgm5kGhW2ptdAwJG4QqD`).

---

## 5. Evaluación Consolidada de Producción y Veredicto Puerta Beta (§30.2)

Evaluado mediante el motor real de producción (`CIRYNGenerator`, `torch.inference_mode()`, `KV-cache`, `no_repeat_ngram_size = 4`, `T = 0.7`, `top_k = 40`, `top_p = 0.9`, `repetition_penalty = 1.15`) sobre la suite fija `CIRYN-Eval-Chat-v1` (80 prompts) y splits no vistos `test_es`/`test_en`:

| Métrica de Producción (`EXP-11-EVAL-BETA-FINAL`) | Global (80) | Español (40) | Inglés (40) |
| :--- | :---: | :---: | :---: |
| Perplejidad no vista (`test_es` / `test_en`) | `60.60` / `68.14` | `60.60` (loss `4.1043`) | `68.14` (loss `4.2215`) |
| Drift vs Alpha (`v0.5.0-alpha`) | **`+0.2426` nats** (`<= 0.35`) | `+0.2449` nats | `+0.2403` nats |
| Cierre limpio `<\|im_end\|>` | **`92.50%`** (`>= 90%`) | `92.50%` | `92.50%` |
| Fidelidad de idioma (`language_match`) | **`88.75%`** *(100% en 5/7 monolingües; 30% `language_switch`)* | `90.00%` | `87.50%` |
| Aciertos `keyword_hit` (`identity` + `context_memory`) | **`30.00%`** (`context_memory 40%`, `identity 20%`) | `20.00%` | `40.00%` |
| Repetición `rep-2` / `rep-3` / **`rep-4`** | **`2.96%` / `1.05%` / `0.00%`** | `2.82%` / `1.01%` / **`0.00%`** | `3.10%` / `1.08%` / **`0.00%`** |
| Diversidad `distinct-1` / `distinct-2` | **`88.95%` / `97.04%`** | `88.90%` / `97.18%` | `88.99%` / `96.90%` |
| Latencia TTFT / Velocidad promedio CPU FP32 | **`19.66 ms` / `123.02 tok/s`** | `20.28 ms` / `122.92 tok/s` | `19.04 ms` / `123.11 tok/s` |

### Verificación en vivo de la pila Beta completa (`e2e_beta_verification.json`)
- **CLI (`ciryn-chat`):** Carga verificada de `CIRYN-1-small-v1.0.0-beta` vía `configs/infer/default.yaml`.
- **API FastAPI (`127.0.0.1:8000`) + `CIRYN-1 Studio` (`127.0.0.1:3000`):** SSR `200`, CORS (`localhost:3000` y `127.0.0.1:3000`), `stage: "beta"`, SHA-256 verificado, SSE multi-turno ES (`92.2–105.2 tok/s`) y EN (`117.2 tok/s`), `AbortController` liberando el candado CPU (`lock_released_after_abort: true`) y **RAM combinada real de `571.22 MB`** (`371.36 MB` FastAPI + `199.86 MB` `next start`).
- **Suites automatizadas:** `77/77` `pytest` Python + `0` `ruff` + `0` `mypy` (50 módulos) + `6/6` `node --test` frontend + `0` `tsc` + `0` `eslint` + `next build` (`19.5 kB` / `122 kB` First Load JS) + sintaxis `scripts/start_ciryn.ps1` OK.

### Criterios oficiales de la Puerta `CIRYN-1 Beta` (Plan Maestro §30.2)
| # | Criterio Oficial §30.2 | Evidencia Medida | Veredicto |
| :-: | :--- | :--- | :---: |
| 1 | Pretraining Alpha (`>= 212M` tokens) + SFT validado sin olvido catastrófico | `212.01M` tokens (`v0.5.0-alpha`), SFT `v0.6.1-sft` / `v1.0.0-beta` con drift `+0.2426 <= 0.35` nats | **PASS** |
| 2 | Calidad conversacional (`im_end >= 90%`) y control anti-bucle verificados | `im_end = 92.50%` (`95.0%` sin n-gram filter), **`rep-4 = 0.00%`** en las 8 categorías, `rep-2 = 2.96%` | **PASS** |
| 3 | Inferencia local completa (CLI + API SSE + Web Studio) y resistencia `100/100` | `EXP-09` (`100/100`, `0` fallos, `-2.22 MB` delta) + E2E Beta en vivo (`571.2 MB` combinados) | **PASS** |
| 4 | `20/20` documentos obligatorios, licencias auditadas, `0` secretos y respaldos Drive | `20/20` docs, `0` secretos/binarios en 322 rutas Git, `3/3` descargas físicas Drive SHA-256 OK | **PASS** |

---

## 6. Hoja de Ruta Cuantitativa de Escalamiento (`CIRYN-1-Plus`, `CIRYN-1-Exp` y `CIRYN-2`)

El código modular de `src/ciryn/` (`CIRYNTransformer`, `CIRYNTokenizer`, `MemmapDataset`, `CIRYNTrainer`, `CIRYNSFTTrainer`, `CIRYNGenerator`) es agnóstico de dispositivo (`cpu` / `cuda`) y soporta GQA de forma nativa (`configs/model/plus_19m.yaml` y `exp_42m.yaml` ya validados en `tests/test_model.py`):

| Generación / Perfil | Parámetros | Configuración clave (`L / d / H / KV / T / V`) | Tokens óptimos ($20N$) | Hardware objetivo | Tiempo estimado (estimación, Regla 16) |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **`CIRYN-1-Small` (Actual Beta)** | **`10.62M`** | `8 / 256 / 4 / 4 / 512 / 16,384` | **`212M` (Medido)** | CPU i5-1135G7 FP32 | **`31.59 h` reales medidas** |
| `CIRYN-1-Plus` *(perfil listo)* | `18.88M` | `8 / 384 / 6 / 2 (GQA) / 512 / 16,384` | `378M` | GPU 8–12 GB (`BF16`) o CPU multi-día | ~`1.5 – 2.5 h` en 1× RTX 4060/4070 (`BF16`) |
| `CIRYN-1-Exp` *(perfil listo)* | `42.22M` | `12 / 512 / 8 / 2 (GQA) / 1,024 / 16,384` | `845M` | GPU 12–16 GB (`BF16`, Flash SDPA) | ~`4 – 7 h` en 1× RTX 4070 / L4 |
| `CIRYN-2-Base` *(propuesta futura)* | `~113M – 150M` | `16 / 768 / 12 / 4 (GQA) / 2,048 / 32,768` | `2.3B – 3.0B` | GPU 24 GB (`RTX 3090/4090` o `L4/A10G` cloud) | ~`18 – 30 h` en 1× RTX 4090 (`BF16` + `torch.compile`) |

### Mejoras priorizadas para `CIRYN-2` (requieren nueva Fase 0 / ADR bajo Regla 20)
1. **Entrenamiento en GPU con `BF16` + `torch.amp` + `FlashAttention` SDPA:** Desbloqueará `10× – 40×` más tokens/s y escalado a `100M+` parámetros, superando el techo factual y de razonamiento de `10.62M`.
2. **SFT bilingüe más rico + alineación de preferencias (`DPO` / `ORPO`):** Ampliar pares de cambio de idioma (`language_switch` actual `30%`), memoria multi-turno (`40%`) y calibración de abstención ("no lo sé" ante hechos desconocidos).
3. **Evaluación automatizada ampliada:** Incorporar benchmarks estandarizados bilingües (p. ej. subconjuntos adaptados de `HellaSwag`, `ARC-Easy`, `PAWS-X` ES/EN) una vez que la capacidad supere el umbral de `100M` parámetros.
4. **Empaquetado opcional `GGUF` / `llama.cpp` o `ONNX Runtime`:** Solo si en `CIRYN-2` (>100M params) el ancho de banda de memoria justifica cuantización Q4/Q8 (a diferencia de `10.62M`, donde FP32 AVX-512 superó a INT8 dinámico en `+89.8%` de velocidad).

---

## 7. Extensión CPU y Certificación `CIRYN-1-small-v1.1.0-beta` (Puerta §30.3 — Fase 15)

- **Experimentos de certificación:** **`EXP-15-RAG-INDEX-001`** (`scripts/build_rag_index.py`) y **`EXP-15-EVAL-V1_1-FINAL`** (`scripts/evaluate_v1_1_release.py`)
- **Release promovido:** **`CIRYN-1-small-v1.1.0-beta`** (`42,492,232` B, `SHA-256 451c91e4302b0ac9eb1c47346f7865a6380f513e899e60d174803571c1d646cd`, paridad bit-a-bit tensor a tensor con `CIRYN-1-small-v0.8.3-sft2`; **6/6 releases históricos** — incluidos `v0.5.0-alpha` y `v1.0.0-beta` — verificados bit-a-bit intactos).
- **Respaldo externo verificado (Regla 18):** Google Drive `CIRYN-1-Backups/05_Releases_Safetensors/CIRYN-1-small-v1.1.0-beta/` (`folder_id: 1nz_-oM678t9ElQL9cT-LzOltY4YBerMw`, `model.safetensors ID: 1SvRLmM3kOKdoequH_tI0VKg15hHp0cd6`, **`physical_download_sha256_verified = true`**) y manifiesto KB en `02_Dataset_Manifests/` (`kb_manifest_ciryn_kb_v1.json ID: 1AHscKQT2BJqI7IwkRZ4d3LNQlM00zkTK`).
- **Base de conocimiento local (`data/rag/ciryn_kb_v1.sqlite`, gitignored):** **`25,272` fichas** (`12,500` Wikipedia ES `CC BY-SA 4.0` + `12,500` Wikipedia EN `CC BY-SA 4.0` + `230` `CIRYN Reference` + `42` `CIRYN Docs` + soporte extensible `data/rag/user_docs/`), **`16.41 MB`**, `SHA-256 d2bca1edfc6380a0cdd1c978c5e346f9998e70f7a58bf100d284ea00c9bd03e7`, latencia `p50 = 1.60 ms`, **`p95 = 3.52 ms`** (`40` consultas KB) / `6.24 ms` (`40` prompts factuales).

### 7.1. Comparativa Oficial Cara a Cara (`EXP-15-EVAL-V1_1-FINAL`, decodificación producción Fase 12)

| Métrica | `v1.0.0-beta` (RAG OFF) | `v1.1.0-beta` (RAG OFF) | **`v1.1.0-beta` (RAG ON)** | Umbral §30.3 / Estado |
| :--- | :---: | :---: | :---: | :---: |
| **Precisión factual combinada (`20` prompts)** | `20.0 %` | `50.0 %` | **`85.0 %`** (`17/20`) | `>= 80.0 %` (**PASS**) |
| **Hechos básicos del mundo (`10` prompts)** | `40.0 %` | `10.0 %` | **`80.0 %`** (**`100 %` ES** / `60 %` EN) | `>= 80.0 %` (**PASS**) |
| **Lectura extractiva con contexto (`10` prompts)** | `0.0 %` | `90.0 %` | **`90.0 %`** (`100 %` ES / `80 %` EN) | `>= 70.0 %` (**PASS**) |
| **Cambio estricto de idioma (`10` prompts)** | `10.0 %` | `100.0 %` | **`100.0 %`** (`chat_sw: 90.0 %`) | `>= 55.0 %` (**PASS**) |
| **Cierre `<\|im_end\|>` (`CIRYN-Eval-Chat-v1`, 80)** | `96.25 %` | `100.0 %` | **`100.0 %`** (`80/80`) | `>= 90.0 %` (**PASS**) |
| **Repetición `mean_rep_4` (80 prompts)** | `0.00 %` | `0.00 %` | **`0.00 %`** | `== 0.00 %` (**PASS**) |
| **Falsos rechazos en chat normal (`50` prompts)** | `6.0 %` | `8.0 %` | **`8.0 %`** (`4/50`; `2/80` disparos RAG) | `< 10.0 %` (**PASS**) |
| **Fidelidad de idioma en chat (`80` prompts)** | `92.50 %` | `96.25 %` | **`96.25 %`** (`77/80`) | **PASS** |
| **Perplejidad `test_es` / `test_en` (drift vs Alpha)** | `60.60 / 68.14` (`+0.2426`) | **`56.11 / 63.75` (`+0.1708`)** | Idéntico (pesos iguales) | `<= +0.35` (**PASS, -5.3 PPL**) |
| **Latencia Mini-RAG FTS5 (`p95`)** | N/A | N/A | **`6.24 ms`** (`3.52 ms` bench KB) | `< 15.0 ms` (**PASS**) |
| **Resistencia `100/100` CPU FP32** | `100/100` (`134.4 tok/s`) | — | **`100/100` (`0` fallos, `117.94 tok/s`, TTFT `13.17 ms`)** | `>= 90 tok/s` (**PASS**) |
| **RAM combinada E2E (FastAPI + Next.js Studio)** | `571.22 MB` | — | **`587.05 MB`** (`412.0 + 175.1 MB`) | `<= 700.0 MB` (**PASS**) |
| **Abstención sin RAG (`10` prompts, Regla 16)** | `0.0 %` | `50.0 %` (`5/10`) | **`50.0 %`** (`5/10`; `0` inyecciones ruido) | **Parcial transparente (`50%` vs `60%` nominal)** |

### 7.2. Seguridad, Documentación y Dictamen Final `v1.1.0-beta`
- **Seguridad Git (Regla 12):** `382` rutas históricas únicas escaneadas, **`0`** binarios/bases `.sqlite`/`.safetensors`/`.bin` ni secretos rastreados; huella local **`8.12 GB <= 30 GB`**.
- **Documentación y pruebas:** **`20/20`** documentos obligatorios vigentes + `ADRS_EXTENSION_V1_1.md` (`ADR-006..009`) + `INC-019..022` + `INFORME_CIERRE_FASE_12..15.md`; verificación E2E en vivo (`e2e_v1_1_verification.json`) confirmando SSE `event: sources`, ciclo vivo `ciryn-rag-index` (`"Proyecto Orión-99"` → `"DELTA-7741"`), CLI `ciryn-chat` y `AbortController`.
- **Dictamen oficial Puerta §30.3 (con autorización humana explícita Opción A):** **`V1_1_BETA_CERTIFIED`** — **`CIRYN-1-small-v1.1.0-beta`** activado por defecto en `configs/infer/default.yaml` (`rag_enabled_default: true`), etiquetado con el tag anotado **`v1.1.0-beta`**, preservando intacto `v1.0.0-beta` y documentando con total transparencia el límite físico de `50.0 %` de abstención abierta sin RAG (Regla 16).
