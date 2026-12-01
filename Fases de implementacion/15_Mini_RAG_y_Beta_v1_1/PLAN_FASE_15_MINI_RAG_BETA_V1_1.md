# PLAN DE IMPLEMENTACIÓN — FASE 15: MINI-RAG LOCAL (SQLITE FTS5/BM25) Y CERTIFICACIÓN `v1.1.0-beta`
## CIRYN-1 (`v1.1.0-beta`) — `Fases de implementacion/15_Mini_RAG_y_Beta_v1_1/`

- **Estado:** Plan formal elaborado en ciclo de extensión `v1.1.0-beta` (**NO iniciar sin aprobación humana — Regla 5 y Regla 20**)
- **Referencia arquitectónica:** `ANEXO_V1_1_MEJORAS_CPU.md` y `ADR-009` (`Documentacion/08_Decisiones_Tecnicas/ADRS_EXTENSION_V1_1.md`)

---

## 1. Identificación y Nombre de la Fase
**FASE 15 — Motor Mini-RAG 100 % Local (SQLite FTS5/BM25), Integración en API + CIRYN-1 Studio y Certificación Final `CIRYN-1-small-v1.1.0-beta`.**

## 2. Objetivo General
Dotar a **CIRYN-1** de una memoria externa factual y documental **100 % local, offline y sin modelos de terceros ni GPU** mediante un motor **SQLite FTS5 / BM25** ultrarrápido (`< 10 ms`), integrarlo limpiamente en la CLI, API FastAPI y **CIRYN-1 Studio** (con toggle ON/OFF y citas verificables), y certificar la versión **`CIRYN-1-small-v1.1.0-beta`** superando los `5/5` criterios oficiales de la Puerta `v1.1.0-beta` (§30.3).

## 3. Objetivos Específicos
1. Implementar el paquete modular **`src/ciryn/rag/`** basado en `sqlite3` + FTS5 (`bm25()`) nativo de Python 3.11 (cero dependencias pesadas, cero embeddings de terceros) con normalización bilingüe ES/EN (insensible a tildes y puntuación), *chunking* acotado (`60–90` tokens por ficha) y umbral mínimo de relevancia anti-ruido.
2. Construir la base de conocimiento local auditable **`data/rag/ciryn_kb_v1.sqlite`** (`scripts/build_rag_index.py`) con fichas enciclopédicas breves ES/EN extraídas con atribución `CC BY-SA 4.0` de Wikipedia ES/EN (países/capitales, geografía, ciencia básica, historia, tecnología) + fichas de documentación CIRYN-1 + soporte automático para indexar archivos `.md`/`.txt` del usuario en `data/rag/user_docs/`.
3. Integrar la recuperación presupuestada en tokens (`<= 140` tokens, respetando siempre `T = 512`) en `ChatContextManager`, CLI (`--rag` / `/rag`), y FastAPI (`POST /v1/chat`: campos opcionales `rag_enabled`, `rag_top_k`, respuesta JSON `sources[]` y evento SSE `sources`), manteniendo `100 %` retrocompatibilidad.
4. Extender **CIRYN-1 Studio (`frontend/`)** siguiendo `frontend/DESIGN.md`: conmutador **"Conocimiento local (RAG)"** en el Inspector, indicador de fuente en el composer y panel discreto/colapsable de **Fuentes citadas** bajo cada respuesta asistida por RAG.
5. Ejecutar la auditoría integral **`EXP-15-EVAL-V1_1-FINAL`** comparando **`v1.0.0-beta` vs `v1.1.0-beta` (RAG OFF) vs `v1.1.0-beta` (RAG ON)**, promover y respaldar físicamente **`CIRYN-1-small-v1.1.0-beta`** en Google Drive, actualizar la documentación completa (`MODEL_CARD_CIRYN_1.md` `1.1.0-beta`, `README.md`, `CHANGELOG_Y_VERSIONADO.md`, `AGENTS.md`) y publicar el tag Git anotado **`v1.1.0-beta`**.

## 4. Alcance
- **Obligatorio:** `src/ciryn/rag/` (`normalizer.py`, `store.py`, `retriever.py`, `ingest.py`), `configs/rag/local_kb_v1.yaml`, `scripts/build_rag_index.py`, integración en CLI + API + `CIRYN-1 Studio`, suite de pruebas unitarias/integración/E2E, auditoría final `EXP-15-EVAL-V1_1-FINAL`, promoción + respaldo Drive de `CIRYN-1-small-v1.1.0-beta`, tag `v1.1.0-beta` (tras superar 5/5 criterios §30.3 y aprobación humana) e `INFORME_CIERRE_FASE_15.md`.
- **Opcional:** Comando CLI `uv run ciryn-rag-index --docs-dir <ruta>` para que el usuario re-indexe en segundos sus propios archivos Markdown o TXT sin tocar código.
- **Fuera de alcance:** Modelos de embeddings neuronales preentrenados de terceros, bases vectoriales externas en servidor (Qdrant/Milvus/Chroma), búsqueda en Internet o modificación/borrado de `CIRYN-1-small-v1.0.0-beta`.

## 5. Actividades, 6. Tareas y 7. Subtareas
- **Act. 15.1 — Motor Mini-RAG SQLite FTS5/BM25 (`src/ciryn/rag/`) (Obligatoria)**
  - **T15.1.1:** Implementar normalizador léxico ES/EN (`normalizer.py`: remoción de diacríticos, minúsculas, stopwords ES/EN ligeras para queries, extracción de términos clave) y base FTS5 (`store.py` con `tokenize="unicode61 remove_diacritics 2"` y ranking `bm25()`).
  - **T15.1.2:** Implementar `LocalRAGRetriever` (`retriever.py`) con filtro por idioma preferido + fallback bilingüe, umbral mínimo de puntaje BM25 (`min_score`, evitando inyectar contexto irrelevante en saludos o preguntas sin coincidencia) y formateo exacto con la plantilla canónica de Fase 14 acotada a `<= 140` tokens.
- **Act. 15.2 — Base de conocimiento local `ciryn_kb_v1.sqlite` (Obligatoria)**
  - **T15.2.1:** Implementar `scripts/build_rag_index.py` + `configs/rag/local_kb_v1.yaml` para indexar: (a) fichas breves de Wikipedia ES/EN (~`15,000 – 30,000` entradas concisas de 2–3 frases, licencia `CC BY-SA 4.0` atribuida, `< 40 MB` SQLite), (b) documentación clave de CIRYN-1 y (c) carpeta opcional `data/rag/user_docs/*.{md,txt}`.
  - **T15.2.2:** Medir tamaño en disco, tiempo de construcción, latencia p50/p95 de consulta (`< 15 ms`) y generar manifiesto `experiments/EXP-15-RAG-INDEX-001/` (base `.sqlite` gitignored + respaldo en Google Drive `02_Dataset_Manifests/` o `05_Releases_Safetensors/`).
- **Act. 15.3 — Integración en CLI, FastAPI y `CIRYN-1 Studio` (Obligatoria)**
  - **T15.3.1:** Extender `InferenceConfig` (`rag_enabled_default`, `rag_db_path`, `rag_top_k`, `rag_max_context_tokens`), `ChatRequest`/`ChatResponse` (`rag_enabled`, `rag_top_k`, `sources: list[RAGSource]`) y `POST /v1/chat` (emitiendo evento SSE `sources` antes de los `delta` si se recuperaron citas relevantes).
  - **T15.3.2:** Integrar en `frontend/` (`types.ts`, `cirynApi.ts`, `storage.ts`, `InspectorPanel.tsx`, `ChatWorkspace.tsx`) el toggle **"Conocimiento local (RAG)"**, el soporte del evento SSE `sources` y un bloque discreto y colapsable de fuentes citadas (título, extracto y licencia/origen).
- **Act. 15.4 — Auditoría integral `EXP-15-EVAL-V1_1-FINAL` y certificación `v1.1.0-beta` (Obligatoria)**
  - **T15.4.1:** Ejecutar comparativa completa **`v1.0.0-beta` vs `v1.1.0-beta` (RAG OFF) vs `v1.1.0-beta` (RAG ON)** sobre `CIRYN-Eval-Chat-v1` (80), `CIRYN-Eval-Factual-RAG-v1` (40, incluyendo *"¿Cuál es la capital de Francia?"*), `test_es`/`test_en`, resistencia `100/100` y E2E en vivo (FastAPI + SQLite FTS5 + Next.js, RAM combinada `<= 700 MB`).
  - **T15.4.2:** Verificar los `5/5` criterios de la Puerta `v1.1.0-beta` (§30.3), promover `CIRYN-1-small-v1.1.0-beta` (preservando intacto `v1.0.0-beta`), respaldar con descarga física SHA-256 en Google Drive, actualizar `configs/infer/default.yaml`, `MODEL_CARD_CIRYN_1.md` (`1.1.0-beta`), `AUDITORIA_FINAL_BETA.md`, `README.md`, `CHANGELOG_Y_VERSIONADO.md`, `AGENTS.md`, crear el tag `v1.1.0-beta` y entregar `INFORME_CIERRE_FASE_15.md`.

## 8. Dependencias
- Cierre aprobado de **Fase 12** (`min_p` + caché KV), **Fase 13** (*annealing*) y **Fase 14** (`CIRYN-1-small-v0.8.0-sft2` + plantilla extractiva + suite `CIRYN-Eval-Factual-RAG-v1`).

## 9. Orden de Ejecución
`Act. 15.1 (Motor src/ciryn/rag/ + tests) → Act. 15.2 (Índice ciryn_kb_v1.sqlite + bench latencia) → Act. 15.3 (Integración CLI, FastAPI SSE y Studio UI) → Act. 15.4 (EXP-15-EVAL-V1_1-FINAL, promoción v1.1.0-beta, Drive, tag y cierre Regla 19)`.

## 10. Tecnologías y Herramientas
Python `3.11.9` (`sqlite3` FTS5 nativo), PyTorch `2.9.1+cpu`, FastAPI SSE, Next.js `15.5`, React `19`, TypeScript `strict`, Tailwind CSS v4, `gdrive` CLI, `pytest`, `ruff`, `mypy`, `node --test`.

## 11. Archivos y Módulos Involucrados
- Nuevo paquete RAG: `src/ciryn/rag/{__init__,normalizer,store,retriever,ingest}.py`, `configs/rag/local_kb_v1.yaml`, `scripts/build_rag_index.py`, `tests/test_rag.py`.
- Backend/Inferencia: `src/ciryn/config/schema.py`, `src/ciryn/inference/{chat_manager,generator,cli}.py`, `src/ciryn/api/{schemas,app}.py`, `configs/infer/default.yaml`.
- Frontend: `frontend/src/lib/{types,cirynApi,storage}.ts`, `frontend/src/components/{InspectorPanel,ChatWorkspace,CirynApp}.tsx`, `frontend/tests/{cirynApi,storage}.test.ts`.
- Documentación y Auditoría: `scripts/audit_beta_release.py` (extendido para §30.3), `ARQUITECTURA_INFERENCIA.md`, `ARQUITECTURA_APLICACION.md`, `MODEL_CARD_CIRYN_1.md`, `AUDITORIA_FINAL_BETA.md`, `MANUAL_INSTALACION.md`, `PLAN_DE_PRUEBAS.md`, `REGISTRO_EXPERIMENTOS.md`, `CHANGELOG_Y_VERSIONADO.md`, `README.md`, `AGENTS.md`, `INFORME_CIERRE_FASE_15.md`.

## 12. Estrategia de Implementación
Desacoplamiento total: el motor `CIRYNGenerator` sigue funcionando sin RAG si la base `.sqlite` no existe o si `rag_enabled = false` (degradación elegante sin romper nunca el arranque). Cada consulta FTS5 se ejecuta en modo solo lectura (`mode=ro`) y se limita estrictamente en tokens antes de construir el prompt final.

## 13. Pruebas Previstas
1. `tests/test_rag.py`: normalización de tildes ES/EN, ranking BM25 exacto (*"¿Cuál es la capital de Francia?" → ficha Francia/París en top-1*), rechazo por umbral en saludos (*"Hola, ¿cómo estás?" → `sources = []`*), presupuesto de tokens `<= 140`, ingesta de `.md`/`.txt` locales y ausencia de SQL injection en queries con comillas o caracteres especiales FTS5.
2. `tests/test_api.py`: `POST /v1/chat` con `rag_enabled=true/false`, evento SSE `sources` + `delta` + `done`, degradación limpia si falta `.sqlite`.
3. `frontend/tests/`: parseo SSE con evento `sources`, persistencia del toggle RAG en `localStorage`, `tsc`, `eslint`, `next build`.
4. E2E en vivo de `CIRYN-1-small-v1.1.0-beta` (RAG ON y RAG OFF) + auditoría de seguridad Git (`0` `.sqlite`/`.safetensors`/secretos) + descarga física SHA-256 Drive.

## 14. Criterios de Aceptación
1. Cumplimiento verificado del **100 % (`5/5`) de los criterios oficiales de la Puerta `CIRYN-1 v1.1.0-beta`** (`ANEXO_V1_1_MEJORAS_CPU.md` §5):
   - Precisión factual con **RAG ON `>= 80 %`** en `CIRYN-Eval-Factual-RAG-v1` (incluyendo capitales y hechos básicos),
   - Latencia de recuperación FTS5 `< 15 ms` y RAM combinada API + SQLite + Web `<= 700 MB`,
   - `im_end >= 90 %`, `rep-4 == 0.00 %` y `drift <= +0.35` nats.
2. `100 %` pruebas Python (`pytest`) y Frontend (`node --test`, `tsc`, `lint`, `build`) en verde, `0` errores `ruff`/`mypy`.
3. `v1.0.0-beta` preservado bit-a-bit intacto; `v1.1.0-beta` respaldado con SHA-256 físico verificado en Google Drive.
4. `0` binarios prohibidos (`.sqlite`, `.safetensors`, `.bin`) ni secretos en Git; documentación final actualizada y tag `v1.1.0-beta` sincronizado en GitHub.

## 15. Riesgos
- **R15.1:** Sintaxis especial de FTS5 (signos `¿?`, comillas, guiones, operadores `OR`/`NOT`) causando errores de consulta SQL si no se sanitizan las queries del usuario.
- **R15.2:** Inyección de fichas irrelevantes en conversaciones casuales degradando la naturalidad del chat.
- **R15.3:** Desbordamiento de la ventana `T = 512` en conversaciones multi-turno con RAG activo.

## 16. Plan de Contingencia
- **Ante R15.1:** Tokenizar y escapar cada término de consulta en `normalizer.py` envolviendo términos válidos entre comillas dobles seguras o usando cláusulas sanitizadas parametrizadas (cubierto por pruebas de fuzzing en `tests/test_rag.py`).
- **Ante R15.2:** Calibrar el umbral `min_score` BM25 y activar una heurística ligera que omita recuperación en saludos triviales (`< 2` palabras de contenido); además el usuario puede alternar `RAG ON/OFF` al instante en el Inspector.
- **Ante R15.3:** Reservar presupuesto fijo (`<= 140` tokens para RAG) dentro de `ChatContextManager`, priorizando: `system_prompt` + bloque RAG + último turno del usuario + turnos previos recientes que quepan en `512 - max_new_tokens`.

## 17. Entregables
Paquete `src/ciryn/rag/`, índice local `data/rag/ciryn_kb_v1.sqlite` (gitignored + manifiestos), API y **CIRYN-1 Studio** con soporte RAG + citas, `EXP-15-EVAL-V1_1-FINAL`, release certificado **`CIRYN-1-small-v1.1.0-beta`** (local + Drive), `MODEL_CARD_CIRYN_1.md` `1.1.0-beta`, tag `v1.1.0-beta` e `INFORME_CIERRE_FASE_15.md`.

## 18. Condiciones para Considerar Terminada la Fase
Cumplimiento íntegro de los 13 pasos de la **Regla 19**, validación positiva de los `5/5` criterios de la Puerta `v1.1.0-beta` (Regla 17), verificación remota en GitHub y **aprobación humana final de liberación**.
