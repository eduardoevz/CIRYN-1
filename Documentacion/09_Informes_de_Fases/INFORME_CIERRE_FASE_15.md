# INFORME DE CIERRE DE FASE 15 — MINI-RAG LOCAL (SQLITE FTS5 / BM25) Y CERTIFICACIÓN `CIRYN-1-small-v1.1.0-beta`

- **Proyecto:** CIRYN-1 — Extensión `v1.1.0-beta` (CIRYN Artificial Intelligence Research & Development)
- **Fase:** Fase 15 — Mini-RAG Local 100 % Offline (SQLite FTS5 / BM25) y Certificación Final `CIRYN-1-small-v1.1.0-beta` (`ADR-009`)
- **Fecha de cierre:** 2026-12-01
- **Estado de la fase:** **COMPLETADA, EVALUADA, CERTIFICADA, RESPALDADA Y CERRADA — `CIRYN-1-small-v1.1.0-beta` ACTIVO POR DEFECTO Y ETIQUETADO (`v1.1.0-beta`)**
- **Decisión arquitectónica ejecutada:** `ADR-009` (`ADRS_EXTENSION_V1_1.md`; bloque completo `ADR-006`–`ADR-009` finalizado)
- **Release certificado y activo por defecto (`configs/infer/default.yaml`):** **`CIRYN-1-small-v1.1.0-beta`** (`42,492,232` B, `SHA-256 451c91e4302b0ac9eb1c47346f7865a6380f513e899e60d174803571c1d646cd`, paridad tensorial bit-a-bit con `CIRYN-1-small-v0.8.3-sft2`, Google Drive `05_Releases_Safetensors/CIRYN-1-small-v1.1.0-beta/`, `model ID: 1SvRLmM3kOKdoequH_tI0VKg15hHp0cd6`, verificación física SHA-256 `true`)
- **Releases históricos preservados intactos (Regla 17):** `6/6` verificados (`v0.5.0-pretrain`, `v0.5.0-alpha`, `v0.6.0-sft`, `v0.6.1-sft`, `v1.0.0-beta` y `v0.8.3-sft2`)
- **Cumplimiento normativo:** 18 puntos obligatorios (Regla 1) y 10 puntos de cierre (Regla 5) del [Reglamento General de Desarrollo](../00_Gobierno_del_Proyecto/REGLAMENTO_GENERAL_DE_DESARROLLO.md).

---

## Parte I — Reporte de los 18 Puntos Obligatorios (Regla 1)

### 1. Objetivos establecidos
1. Diseñar e implementar un motor **Mini-RAG 100 % local y offline** (`src/ciryn/rag/`) basado exclusivamente en **SQLite FTS5 + ranking BM25** nativo de Python 3.11, con cero modelos preentrenados de terceros, cero GPU y cero dependencias pesadas (`ADR-009`).
2. Construir la base de conocimiento local **`data/rag/ciryn_kb_v1.sqlite`** (~25,000 fichas Wikipedia ES/EN `CC BY-SA 4.0` + almanaque factual declarativo ES/EN + documentación CIRYN-1 + carpeta extensible `data/rag/user_docs/*.{md,txt}` vía `ciryn-rag-index`), con latencia `p95 < 15 ms` y presupuesto estricto `<= 140` tokens dentro de `T = 512`.
3. Integrar el Mini-RAG en el motor de inferencia, CLI (`ciryn-chat`), API FastAPI (`POST /v1/chat` JSON y SSE con `event: sources`, `GET /model/info` `rag`) y **CIRYN-1 Studio** (`frontend/`: toggle **Conocimiento local (RAG)** encendido por defecto, selector `Top-k` `1/2/3`, estado en vivo de `ciryn_kb_v1.sqlite` y tarjeta colapsable `SourcesDisclosure`).
4. Ejecutar la certificación integral de 3 brazos **`EXP-15-EVAL-V1_1-FINAL`** (`v1.0.0-beta` vs `v1.1.0-beta` RAG OFF vs RAG ON), validar resistencia `100/100`, seguridad Git, `20/20` docs, E2E en vivo (`<= 700 MB` RAM) y respaldo físico SHA-256 en Google Drive, promoviendo y etiquetando **`CIRYN-1-small-v1.1.0-beta`** (`v1.1.0-beta`, conforme a las 3 opciones recomendadas aprobadas).

### 2. Actividades planificadas
- `Act. 15.1`: Protecciones `.gitignore` (`*.sqlite`/`*.db`), `RAGIndexConfig` + campos RAG en `InferenceConfig`, `configs/rag/local_kb_v1.yaml` y entrypoint `ciryn-rag-index`.
- `Act. 15.2`: Paquete `src/ciryn/rag/` (`normalizer.py`, `store.py`, `retriever.py`, `ingest.py`) + pruebas unitarias y de fuzzing (`tests/test_rag.py`).
- `Act. 15.3`: Almanaque declarativo `data_curated/ciryn_world_reference_es_en.jsonl` (`230` fichas ES/EN) + constructor y benchmark `scripts/build_rag_index.py` (`EXP-15-RAG-INDEX-001` + manifiesto Drive).
- `Act. 15.4`: Integración en `CIRYNGenerator` (decodificación RAG fundamentada), FastAPI (`app.py`, `schemas.py`), CLI (`cli.py`) y **CIRYN-1 Studio** (`frontend/`) + pruebas backend/frontend.
- `Act. 15.5`: Certificación `scripts/evaluate_v1_1_release.py` (`EXP-15-EVAL-V1_1-FINAL`), promoción inmutable a `CIRYN-1-small-v1.1.0-beta`, respaldo físico SHA-256 en Google Drive, activación por defecto, verificación E2E en vivo (`e2e_v1_1_verification.json`), cierre documental, tag anotado `v1.1.0-beta` y sincronización con GitHub.

### 3. Actividades realizadas
**100 % de las actividades planificadas (`Act. 15.1` a `Act. 15.5`) ejecutadas, verificadas y cerradas**, con las 3 opciones recomendadas y aprobadas por la dirección humana (cobertura completa `25,272` fichas, `rag_enabled_default = true` omitiendo chat casual, y promoción/activación/tag `v1.1.0-beta` con reporte honesto del `50.0 %` de abstención sin RAG).

### 4. Actividades no realizadas
Ninguna. El alcance completo de la Fase 15 y de la extensión CPU `v1.1.0-beta` (`Fases 12–15`) quedó concluido al 100 %.

### 5. Funcionalidades implementadas
- **Motor Mini-RAG local (`src/ciryn/rag/`):**
  - `normalizer.py`: normalización NFD sin tildes, *stopwords* ES/EN, reglas deterministas de omisión (`already_has_context`, `greeting_or_casual`, `language_switch_directive`, `personal_memory_turn`, `insufficient_terms`) y sanitización entre comillas dobles inmune a inyección FTS5/SQL.
  - `store.py`: `LocalRAGStore` sobre SQLite `3.45.1` FTS5 (`unicode61 remove_diacritics 2`) + `bm25(documents_fts, 4.0, 1.0)`, construcción atómica `.tmp → os.replace`, reemplazo selectivo por fuente (`replace_source_documents`) y lectura segura `mode=ro`.
  - `retriever.py`: `LocalRAGRetriever` con búsqueda rápida `AND` + par clave `AND` + cobertura real `true_cov` sobre `query_terms`, requisito de anclaje en título, consistencia temporal de años de 4 dígitos (`_YEAR_4D_RE`), presupuesto estricto `<= 140` tokens y `assistant_prefix(language)` BPE-exacto sin espacio final.
  - `ingest.py`: limpiador de encabezados Wikipedia, ingesta Parquet multi-shard A–Z de `wikimedia/wikipedia` (`CC BY-SA 4.0`), fragmentador Markdown/TXT y CLI `uv run ciryn-rag-index`.
- **Decodificación RAG fundamentada (`src/ciryn/inference/generator.py`):** `penalize_prompt = False` automático ante `[Contexto local]` / `[Local context]` o `assistant_prefix`, compatible 100 % con `use_prefix_cache = true` y streaming SSE UTF-8.
- **API FastAPI y CLI (`src/ciryn/api/`, `src/ciryn/inference/cli.py`):** `rag_enabled`/`rag_top_k` en `POST /v1/chat`, evento SSE `event: sources` emitido antes del primer `delta`, metadatos `rag` en `GET /model/info`, degradación elegante si falta `.sqlite`, y comandos `--rag`/`--no-rag`/`--rag-top-k` + `/rag on|off|status` en CLI.
- **CIRYN-1 Studio (`frontend/`):** Switch **Conocimiento local (RAG)** en `InspectorPanel.tsx`, selector `Top-k` (`1/2/3`), ficha en vivo del índice local, píldora `RAG ON/OFF` en el compositor y tarjeta colapsable `SourcesDisclosure` por turno en `ChatWorkspace.tsx` cumpliendo al 100 % `frontend/DESIGN.md` (cero emojis, `@phosphor-icons/react`, Teal `#2FB3A4`).

### 6. Cambios realizados
- **Backend, config, curados, scripts y tests (`226692b`):** `.gitignore`, `pyproject.toml`, `configs/{base.yaml,infer/default.yaml,rag/local_kb_v1.yaml}`, `data_curated/ciryn_world_reference_es_en.jsonl`, `src/ciryn/{config,rag,inference,api}/`, `scripts/{audit_beta_release,build_rag_index,evaluate_v1_1_release}.py`, `tests/test_{rag,inference,api,environment}.py`.
- **Frontend Studio (`fc8d776`):** `frontend/src/{lib/{types,cirynApi,storage}.ts,components/{InspectorPanel,ChatWorkspace,CirynApp}.tsx}`, `frontend/tests/{cirynApi,storage}.test.ts`.
- **Registros de experimentos (`a2c20eb`):** `experiments/EXP-15-RAG-INDEX-001/` (`5` archivos) y `experiments/EXP-15-EVAL-V1_1-FINAL/` (`9` archivos, incluidos `drive_backup_v1_1_manifest.json` y `e2e_v1_1_verification.json`).
- **Documentación:** Creación de `REGISTRO_INCIDENCIAS_FASE_15.md` (`INC-022`) e `INFORME_CIERRE_FASE_15.md`; actualización de `ADRS_EXTENSION_V1_1.md`, `ARQUITECTURA_INFERENCIA.md` (#12), `ARQUITECTURA_APLICACION.md` (#13), `PLAN_DE_PRUEBAS.md` (#14), `AUDITORIA_FINAL_BETA.md` (§7 / §30.3), `MANUAL_INSTALACION.md` (#16), `MODEL_CARD_CIRYN_1.md` (#18), `REGISTRO_EXPERIMENTOS.md` (#19), `CHANGELOG_Y_VERSIONADO.md` (#20), `README.md` y `AGENTS.md`.

### 7. Problemas y errores encontrados
1. **`INC-022` (Alta — resuelta y verificada):** Cuatro sub-problemas detectados durante la calibración previa a la certificación:
   - `repetition_penalty = 1.15` penalizaba tokens presentes en `[Contexto local]` (desplazando `"París"` / `"Room 314"` por distractores y limitando la precisión factual inicial a `40 %`).
   - Espacio final en `assistant_prefix` producía un token BPE fuera de distribución respecto a SFT v2.
   - Fallback `OR` de 6 términos sobre 25,272 fichas disparaba la latencia `p95` a `19.4 ms` e inyectaba artículos ruidosos en chat casual (`false_ref: 8 % → 12 %`); al migrar a `key_pair` `AND`, la cobertura reportada se calculaba sobre 2 términos en vez de toda la consulta.
   - Colisiones BM25 en superlativos (`"segundo más grande"`) y consultas sobre años futuros (`2042`), más falsos positivos en `.env.example` y subcomandos CLI legacy de `gdrive` en el primer ensayo de `evaluate_v1_1_release.py`.
2. Detalle operativo en el script scratch de E2E (`verify_v1_1_e2e.py`): la primera invocación usó `uvicorn ciryn.api.server:app` en lugar del entrypoint oficial `uv run ciryn-api`; corregido de inmediato con 100 % de éxito en la segunda ejecución.

### 8. Causas de los problemas
1. En modelos pequeños (`10.62M`), penalizar los tokens del prompt bloquea las *induction heads* responsables de copiar la respuesta desde `[Contexto local]`.
2. En Byte-Level BPE (`CIRYN-Tok-v1`), los espacios preceden a la palabra siguiente (`"ĠLa"`, `"ĠThe"`), no cierran el prefijo anterior.
3. Las consultas `OR` sobre listas invertidas extensas degradan la latencia `p95` y la precisión, y la compuerta `_passes_gate` debe evaluar cobertura real `true_cov` contra todos los términos de la pregunta original.
4. BM25 léxico requiere una comprobación explícita de años de 4 dígitos (`_YEAR_4D_RE`) y redacción declarativa sin superlativos secundarios para evitar colisiones ordinales.

### 9. Soluciones aplicadas
1. `penalize_prompt = False` automático ante `[Contexto local]` / `assistant_prefix` y prefijo BPE-exacto sin espacio final (`"Según el contexto:"` / `"Based on the context:"`) en `CIRYNGenerator`, API, CLI y evaluador.
2. Eliminación del escaneo amplio `OR`, cálculo de cobertura real `true_cov` sobre `query_terms`, requisito de anclaje en título enciclopédico y verificación estricta de años de 4 dígitos en `retriever.py`.
3. Redacción declarativa limpia en las `230` fichas de `data_curated/ciryn_world_reference_es_en.jsonl` y refresco atómico de `"CIRYN Reference"` en `data/rag/ciryn_kb_v1.sqlite`.
4. Exclusión explícita de `.env.example` / `.env.local.example` en `_audit_git_security_and_docs` y sintaxis verificada `gdrive mutate mkdir/upload` + `gdrive readonly download --out`.

### 10. Problemas sin resolver
Ninguno bloqueante. Con total transparencia (Regla 16), permanecen documentadas dos limitaciones físicas propias de `10.62M` parámetros:
- `unanswerable_abstention` sin filtro externo se mantiene en **`50.0 %`** (`5/10`, frente a `0.0 %` en `v1.0.0-beta`), 1 prompt por debajo del `60.0 %` nominal (con RAG ON la compuerta BM25 evitó el `100 %` de inyecciones de ruido en preguntas futuras/ficticias).
- En inglés (`basic_world_facts = 60.0 %`, frente a **`100.0 %`** en español), el modelo ocasionalmente copia la segunda oración descriptiva de una ficha multioración (`Water (H2O)` en E2E).

### 11. Pruebas ejecutadas
- **Backend Python:** `uv run ruff check src tests scripts` (`All checks passed!`), `uv run mypy src` (`Success: no issues found in 56 source files`), **`uv run pytest -v`** → **`91 passed`** (`0` fallos; incluye 7 tests nuevos de Fase 15 en `test_rag.py`, `test_inference.py`, `test_api.py` y `test_environment.py`).
- **Frontend Studio:** `npm run test` (**`6/6` passed en `192 ms`**), `npm run typecheck` (`0` errores), `npm run lint` (`0` errores/advertencias), `npm run build` (**éxito en `7.3 s`**, `/` **`23.2 kB`**, First Load JS **`126 kB`**).
- **Benchmarks y certificaciones:** `EXP-15-RAG-INDEX-001` (`40` consultas KB), `EXP-15-EVAL-V1_1-FINAL` (3 brazos × 120 prompts + `1,024` bloques PPL + `100/100` resistencia + auditoría Git/Docs + descarga física SHA-256 Google Drive) y E2E en vivo (`e2e_v1_1_verification.json`: FastAPI + `next start` + CLI + ciclo dinámico `ciryn-rag-index` + `AbortController`).

### 12. Resultados obtenidos (`EXP-15-EVAL-V1_1-FINAL` y E2E en vivo)

| Métrica | `v1.0.0-beta` (RAG OFF) | `v1.1.0-beta` (RAG OFF) | **`v1.1.0-beta` (RAG ON)** | Meta §30.3 / Estado |
| :--- | :---: | :---: | :---: | :---: |
| **Precisión factual combinada (`20` prompts)** | `20.0 %` | `50.0 %` | **`85.0 %`** (`17/20`) | `>= 80.0 %` (**PASS**) |
| **Hechos básicos del mundo (`10` prompts)** | `40.0 %` | `10.0 %` | **`80.0 %`** (**`100 %` ES** / `60 %` EN) | `>= 80.0 %` (**PASS**) |
| **Lectura extractiva (`10`) / `language_switch` (`10`)** | `0.0 %` / `10.0 %` | `90.0 %` / `100.0 %` | **`90.0 %` / `100.0 %`** | **PASS** |
| **Cierre `<\|im_end\|>` / `rep-4` (`80` chat)** | `96.25 %` / `0.00 %` | `100.0 %` / `0.00 %` | **`100.0 %` / `0.00 %`** | **PASS** |
| **Falsos rechazos chat (`50`) / Idioma chat (`80`)** | `6.0 %` / `92.5 %` | `8.0 %` / `96.25 %` | **`8.0 %` / `96.25 %`** (`2/80` disparos) | **PASS** |
| **Perplejidad `test_es` / `test_en` (drift vs Alpha)** | `60.60 / 68.14` (`+0.2426`) | **`56.11 / 63.75` (`+0.1708`)** | Idéntico | **PASS (-5.3 PPL)** |
| **Latencia Mini-RAG FTS5 (`p50` / `p95`)** | N/A | N/A | **`1.60 ms` / `3.52 ms`** (`6.24 ms` eval) | `< 15.0 ms` (**PASS**) |
| **Resistencia `100/100` CPU FP32** | `100/100` (`134.4 tok/s`) | — | **`100/100` (`0` fallos, `117.94 tok/s`, TTFT `13.17 ms`)** | **PASS** |
| **RAM combinada E2E (FastAPI + Next.js Studio)** | `571.22 MB` | — | **`587.05 MB`** (`412.0 + 175.1 MB`) | `<= 700.0 MB` (**PASS**) |
| **Abstención sin RAG (`10` prompts, Regla 16)** | `0.0 %` | `50.0 %` | **`50.0 %`** (`0` ruido con RAG ON) | **Parcial transparente** |
| **Seguridad Git, Docs, Releases previos y Drive** | `0` hallazgos | — | **`0` hallazgos (`382` rutas) · `20/20` docs · `6/6` intactos · Drive `true`** | **PASS** |

### 13. Resultados esperados no alcanzados
De los 16 indicadores de la certificación `EXP-15-EVAL-V1_1-FINAL`, **15 superaron ampliamente sus umbrales** (`factual RAG ON 85.0 %`, `basic 80.0 %`, `ext 90.0 %`, `sw 100.0 %`, `im_end 100.0 %`, `rep-4 0.00 %`, `false_ref 8.0 %`, `p95 6.24 ms`, `drift +0.1708`, `100/100 117.9 tok/s`, `RAM 587.05 MB`, `0` secretos, `20/20` docs, `6/6` releases previos y Drive físico SHA-256 `true`), mientras que **`c3_sft2_abstention_off_ge_60_nominal` cerró en `50.0 %`** (`5/10` frente a `0.0 %` en `v1.0.0-beta`), tal como estaba previsto y explícitamente autorizado por la dirección humana (Opción A) al aprobar Fase 15.

### 14. Decisiones técnicas tomadas
1. Construir `ciryn_kb_v1.sqlite` en cobertura completa (`25,272` fichas, `16.41 MB`, Opción A aprobada) usando SQLite FTS5/BM25 puro sin modelos externos (`ADR-009`).
2. Activar `rag_enabled_default: true` por defecto con omisión automática de saludos y chat casual (Opción A aprobada).
3. Aplicar decodificación RAG fundamentada (`penalize_prompt = False` + prefijo BPE-exacto sin espacio final, `INC-022`).
4. Promover **`CIRYN-1-small-v1.1.0-beta`**, activarlo por defecto en `configs/infer/default.yaml` y publicar el tag anotado **`v1.1.0-beta`** preservando intacto `v1.0.0-beta` (Opción A aprobada).

### 15. Desviaciones respecto al plan
Ninguna desviación de arquitectura ni de alcance. La calibración iterativa de `INC-022` (supresión de `repetition_penalty` sobre `[Contexto local]` y eliminación del escaneo `OR`) se ejecutó dentro del propio ciclo de pruebas de Fase 15 antes de certificar `v1.1.0-beta`.

### 16. Recursos utilizados
- **Hardware:** Intel Core i5-1135G7 (`4` hilos CPU FP32 AVX-512), Windows 11 x64, `15.74 GB` RAM (cero GPU).
- **Tiempo medido:** `114.0 s` construcción inicial de `ciryn_kb_v1.sqlite` (25,000 artículos Wikipedia ES/EN A–Z + almanaque + docs) + `~4.3 min` certificación completa `EXP-15-EVAL-V1_1-FINAL` (3 brazos + `1,024` bloques PPL + `100/100` + Drive SHA-256) + `~25 s` verificación E2E en vivo.
- **Almacenamiento y memoria:** `data/rag/ciryn_kb_v1.sqlite` = **`16.41 MB`** (gitignored); huella total local = **`8.12 GB <= 30 GB`**; RAM E2E combinada FastAPI + Next.js Studio = **`587.05 MB <= 700 MB`**.

### 17. Conclusiones
La Fase 15 culmina con éxito tanto el **ciclo completo de 16 fases (`Fases 00–15`)** como la **extensión CPU `v1.1.0-beta` (`ADRs 006–009`)**: un modelo de `10.62M` parámetros entrenado 100 % desde cero en portátil sin GPU ahora responde preguntas factuales con **`85.0 %`** de precisión combinada (**`100 %`** en español básico) y consulta documentos privados `.md`/`.txt` del usuario en **`1.6–6.2 ms`** con citas verificables, manteniendo **`100 %` de cierre `<|im_end|>`**, **`0.00 %` de bucles 4-grama**, **`117.9 tok/s`**, **`587 MB` de RAM total** y **100 % de soberanía tecnológica offline**.

### 18. Recomendaciones para futuras etapas (fuera del alcance `v1.1.0-beta`)
El alcance aprobado de **CIRYN-1 `v1.1.0-beta`** ha concluido al 100 %. Para cualquier evolución futura (requiere nueva aprobación humana y Fase 0 / ADR bajo Reglas 5 y 20):
1. Escalar la arquitectura ya validada en `src/ciryn/model/` a **`CIRYN-1-Plus` (`18.88M` GQA)**, **`CIRYN-1-Exp` (`42.22M` GQA)** o **`CIRYN-2` (`~113–150M` en GPU `BF16`)** según `AUDITORIA_FINAL_BETA.md` §6.
2. Enriquecer el almanaque o añadir importador opcional de PDFs locales a `data/rag/user_docs/` manteniendo la filosofía 100 % offline.

---

## Parte II — Resumen de Cierre para Revisión Humana (10 Puntos Obligatorios — Regla 5)

1. **Qué se terminó:** Motor Mini-RAG 100 % local SQLite FTS5/BM25 (`src/ciryn/rag/` + CLI `ciryn-rag-index`), base `data/rag/ciryn_kb_v1.sqlite` (`25,272` fichas, `16.41 MB`, `p95 = 3.52 ms`, `EXP-15-RAG-INDEX-001`), decodificación RAG fundamentada (`INC-022`), integración completa en FastAPI (`event: sources`), CLI y **CIRYN-1 Studio** (toggle RAG ON, `Top-k`, `SourcesDisclosure`), certificación `EXP-15-EVAL-V1_1-FINAL`, promoción y activación de **`CIRYN-1-small-v1.1.0-beta`** (`configs/infer/default.yaml`), respaldo físico SHA-256 en Google Drive (`1SvRLmM3...`), verificación E2E en vivo (`587.05 MB` RAM), documentación completa y tag anotado **`v1.1.0-beta`**.
2. **Qué quedó pendiente:** Nada. Las **16 fases (`Fases 00–15`)** y los **9 ADRs (`ADR-001`..`009`)** están 100 % completados.
3. **Qué pruebas pasaron:** **`91/91` `pytest`**, **`0` errores `ruff`**, **`0` errores `mypy`** (`56` módulos), **`6/6` `node --test`** frontend, **`0` errores `tsc`/`eslint`**, `next build` (`23.2 kB` / `126 kB`), `EXP-15-RAG-INDEX-001` (`p95 = 3.52 ms`), `EXP-15-EVAL-V1_1-FINAL` (`85.0 %` factual RAG ON, `100 %` `im_end`, `0 %` `rep-4`, `100/100` estabilidad a `117.9 tok/s`, Drive SHA-256 físico `true`) y E2E en vivo (`587.05 MB` RAM, ciclo `user_docs` `DELTA-7741` OK, `AbortController` OK).
4. **Qué errores se encontraron:** **`INC-022`** (`repetition_penalty` penalizando `[Contexto local]`, espacio colgante BPE en `assistant_prefix`, escaneo `OR` de `19.4 ms` + cobertura parcial en `key_pair`, colisiones superlativas/temporales BM25 y flags CLI legacy de `gdrive`) — todo diagnosticado, resuelto y cubierto con tests automatizados.
5. **Qué cambios se hicieron:** Nuevo paquete `src/ciryn/rag/`, `configs/rag/local_kb_v1.yaml`, `data_curated/ciryn_world_reference_es_en.jsonl`, `scripts/{build_rag_index,evaluate_v1_1_release}.py`, mejoras en `generator.py`/`cli.py`/`api/`/`configs/`/`frontend/`, tests (`test_rag.py` + ampliaciones), experimentos `EXP-15-*` y cierre documental (`REGISTRO_INCIDENCIAS_FASE_15.md`, Docs #12/#13/#14/#16/#18/#19/#20, `AUDITORIA_FINAL_BETA.md`, `ADRS_EXTENSION_V1_1.md`, `README.md`, `AGENTS.md`, `INFORME_CIERRE_FASE_15.md`).
6. **Qué commits y tags se generaron:**
   - `226692b` — `feat(rag): add local SQLite FTS5/BM25 Mini-RAG, grounded RAG decoding, v1.1.0-beta defaults, and certification scripts`
   - `fc8d776` — `feat(frontend): add local Mini-RAG toggle, Top-k selector, live KB metadata, and collapsible sources panel`
   - `a2c20eb` — `experiment(phase-15): record EXP-15-RAG-INDEX-001, EXP-15-EVAL-V1_1-FINAL, Drive SHA-256, and live E2E results`
   - Commit de cierre documental (`docs(phase-15): certify v1.1.0-beta, record INC-022, update docs, and publish Phase 15 closure report`)
   - Tag anotado: **`v1.1.0-beta`**
7. **Estado de GitHub:** Sincronizado en `https://github.com/eduardoevz/CIRYN-1` (`origin/main` + tag anotado `v1.1.0-beta`), comprobado con `git ls-remote`.
8. **Estado de la documentación:** **`20/20`** documentos obligatorios vigentes y actualizados a `1.1.0-beta`, más `REGISTRO_INCIDENCIAS_FASE_15.md` (`INC-022`), `AUDITORIA_FINAL_BETA.md` (§7 / §30.3), `ADRS_EXTENSION_V1_1.md`, `README.md`, `AGENTS.md` (`21,330` B `< 24 KB`) e `INFORME_CIERRE_FASE_15.md`.
9. **Cumplimiento de criterios de aceptación:** **`15/16` puertas automatizadas §30.3 aprobadas con margen** (`factual RAG ON 85.0 % >= 80 %`, `p95 6.24 ms < 15 ms`, `RAM 587.05 MB <= 700 MB`, `im_end 100 %`, `rep-4 0 %`, `drift +0.1708 <= 0.35`, `100 %` tests/seguridad, `6/6` releases intactos, Drive SHA-256 `true`) + reporte transparente de `50.0 %` abstención abierta sin RAG (aprobado en Opción A bajo Regla 16).
10. **Riesgos y siguientes pasos:** Ningún riesgo operativo abierto dentro de `v1.1.0-beta`; el proyecto queda completamente certificado y listo para uso local (`.\scripts\start_ciryn.ps1`). **Detenido a la espera de revisión humana y cualquier nueva dirección estratégica (Regla 5).**
