# REGISTRO DE INCIDENCIAS — FASE 15 (MINI-RAG LOCAL SQLITE FTS5/BM25 Y CERTIFICACIÓN `v1.1.0-beta`)
## CIRYN-1 — `Documentacion/07_Registro_de_Incidencias/`

Registro auditable conforme a la **Regla 15** del Reglamento General de Desarrollo. Ninguna incidencia resuelta se oculta ni se elimina.

---

## INC-022: Penalización de tokens de contexto RAG, desajuste BPE en prefijo de apertura, latencia `OR` sobre 25k fichas y colisiones BM25

- **ID:** `INC-022`
- **Fecha:** 2026-12-01
- **Contexto:** Calibración del motor Mini-RAG (`src/ciryn/rag/retriever.py`), el almanaque de referencia (`data_curated/ciryn_world_reference_es_en.jsonl`), el decodificador autoregresivo (`src/ciryn/inference/generator.py`) y los scripts de respaldo Drive (`scripts/build_rag_index.py`, `scripts/evaluate_v1_1_release.py`) durante la integración de Fase 15 previa a `EXP-15-EVAL-V1_1-FINAL`.
- **Gravedad:** Alta (en el diagnóstico inicial la precisión factual RAG ON se ubicó en `40 %` frente a la meta `>= 80 %`, la latencia `p95` de FTS5 alcanzó `19.4 ms` frente a `< 15 ms`, y los falsos rechazos en chat casual subieron de `8 %` a `12 %`).
- **Descripción de los cuatro sub-problemas detectados:**
  1. **`repetition_penalty` castigando tokens del pasaje recuperado (`generator.py`):** `CIRYNGenerator._select_next_token` aplicaba la penalización CTRL (`1.15`) sobre `context_ids = prompt_ids + generated_ids`, reduciendo los logits de las propias entidades presentes en `[Contexto local]` (p. ej. `"París"`, `"Room 314"`), lo que permitía que respuestas distractoras (`"Londres"`, `"Room 315"`) desplazaran a la respuesta fundamentada.
  2. **Desajuste BPE por espacio final en `assistant_prefix`:** En Byte-Level BPE (`CIRYN-Tok-v1`), los espacios pertenecen al inicio del token siguiente (`"ĠLa"`, `"ĠThe"`). Un prefijo con espacio final (`"Según el contexto: "`) introducía un token fuera de distribución respecto al entrenamiento SFT v2 de Fase 14.
  3. **Escaneo amplio `OR` sobre 25,272 fichas y cobertura relativa al par reducido (`retriever.py`):** Un fallback `OR` de 6 términos elevaba la latencia `p95` a `19.4 ms` en preguntas sin respuesta e inyectaba artículos ruidosos de Wikipedia en turnos casuales (`false_ref: 8 % → 12 %`). Además, al cambiar al fallback `AND` de los 2 términos más largos (`key_pair`), `store.search(key_pair)` devolvía `term_coverage = 1.0` relativo a 2 términos en vez de la consulta completa, permitiendo un falso positivo de Wikipedia ante una pregunta de lotería.
  4. **Colisiones superlativas/temporales y sintaxis CLI de `gdrive` / plantillas `.env.example`:** Fichas secundarias con `"segundo más grande"` / `"second largest"` competían en BM25 con las respuestas superlativas (`Júpiter`, `Océano Pacífico`), y consultas sobre años futuros (`2042`) podían recuperar fichas históricas sin ese año. En el primer ensayo de `evaluate_v1_1_release.py`, la regex de auditoría marcó las plantillas obligatorias `.env.example` / `.env.local.example` y la llamada a `gdrive` usó subcomandos legacy (`ls --parent` / `upload`) en lugar de la sintaxis oficial del plugin (`mutate mkdir` / `mutate upload` / `readonly download --out`).
- **Causas raíz comprobadas:**
  1. En modelos pequeños (`10.62M`), penalizar tokens del prompt inhibe directamente las *induction heads* de copia extractiva sobre `[Contexto local]`.
  2. En BPE a nivel de bytes, el prefijo de guía debe terminar exactamente en `":"` (sin espacio) para preservar la tokenización exacta de SFT v2.
  3. El costo de escaneo de listas invertidas FTS5 en consultas `OR` crece linealmente con el número de términos frecuentes en 25,000 artículos, y la compuerta `_passes_gate` debe evaluar cobertura real sobre el conjunto completo de `query_terms`.
  4. BM25 puro no distingue años de 4 dígitos ni relaciones ordinales ("segundo más grande") sin una regla de consistencia temporal y redacción declarativa no ambigua.
- **Soluciones aplicadas:**
  1. Añadir `penalize_prompt: bool = True` (desactivado automáticamente ante `[Contexto local]` / `[Local context]` o `assistant_prefix`) y `assistant_prefix: str = ""` en `CIRYNGenerator` (`src/ciryn/inference/generator.py`), acoplado a `RAGRetrievalResult.assistant_prefix(language)` (`"Según el contexto:"` / `"Based on the context:"`, sin espacio final) en API (`app.py`), CLI (`cli.py`) y evaluador (`evaluate_v1_1_release.py`).
  2. Eliminar el fallback `OR` masivo en `src/ciryn/rag/retriever.py`, evaluar cobertura real `true_cov` contra `query_terms` completos en `_passes_gate`, exigir anclaje en título para fuentes enciclopédicas y añadir validación de consistencia de años de 4 dígitos (`_YEAR_4D_RE`).
  3. Reformular las `230` fichas declarativas de `data_curated/ciryn_world_reference_es_en.jsonl` eliminando colisiones superlativas y refrescar `"CIRYN Reference"` en `data/rag/ciryn_kb_v1.sqlite`.
  4. Excluir `.env.example` / `.env.local.example` en `_audit_git_security_and_docs` (paridad con `audit_beta_release.py`) y estandarizar `gdrive mutate mkdir`, `gdrive mutate upload` y `gdrive readonly download --out` en `scripts/evaluate_v1_1_release.py` y `scripts/build_rag_index.py`.
- **Archivos afectados:** `src/ciryn/inference/generator.py`, `src/ciryn/rag/retriever.py`, `src/ciryn/api/app.py`, `src/ciryn/inference/cli.py`, `data_curated/ciryn_world_reference_es_en.jsonl`, `scripts/build_rag_index.py`, `scripts/evaluate_v1_1_release.py`, `tests/test_inference.py`, `tests/test_rag.py`.
- **Pruebas posteriores:**
  - `EXP-15-RAG-INDEX-001` (`40` consultas): latencia `p50 = 1.60 ms`, **`p95 = 3.52 ms`** (bajada desde `19.4 ms`), `40/40` comportamiento limpio (incluyendo `Océano Pacífico` en `1.25 ms` y rechazo limpio de lotería y `2042`).
  - `EXP-15-EVAL-V1_1-FINAL`: precisión factual combinada RAG ON **`85.0 %`** (`basic_world_facts = 80.0 %` con **`100 %` en español**, `extractive = 90.0 %`), latencia `p95 = 6.24 ms`, `im_end = 100.0 %`, `rep-4 = 0.00 %`, `false_ref = 8.0 % < 10.0 %` (`2/80` disparos RAG en chat casual), `0` hallazgos de seguridad y respaldo físico SHA-256 en Google Drive **`true`**.
  - Pruebas unitarias dedicadas añadidas en `tests/test_inference.py` (`test_grounded_rag_decoding_prefix_and_no_prompt_penalty`) y `tests/test_rag.py` (`assistant_prefix` + consistencia de años `2042`), todas en verde.
- **Estado:** **Resuelta y verificada.**
