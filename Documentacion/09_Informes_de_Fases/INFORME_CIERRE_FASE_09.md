# INFORME DE CIERRE DE FASE 09 — MOTOR DE INFERENCIA LOCAL (CLI + API FASTAPI SSE)
## `Documentacion/09_Informes_de_Fases/` — Regla 1 (18 puntos) y Regla 5 (10 puntos)

- **Proyecto:** CIRYN-1 (CIRYN Artificial Intelligence Research & Development)
- **Fase:** **Fase 09 — Motor de Inferencia Local Optimizado (KV-Cache, Samplers, CLI y API FastAPI)**
- **Estado de cierre:** **COMPLETADA, VERIFICADA EN VIVO Y SINCRONIZADA** *(Pendiente de revisión humana y autorización explícita para iniciar Fase 10 — Regla 5)*
- **Fecha de cierre:** 2026-12-01 (UTC)
- **Release por defecto servido:** **`CIRYN-1-small-v0.6.1-sft`** (`40.52 MB`, SHA-256 `12b864fade8b1c973396f5e53d5fc75513c13be20547dbea39b350cc01914119`)

---

## I. Checklist de 18 Puntos Obligatorios (Regla 1)

### 1. Objetivos establecidos
Construir un motor de inferencia local en CPU rápido, seguro (exclusivamente `.safetensors` + verificación SHA-256, cero pickle) y desacoplado en `src/ciryn/inference/`, equipado con KV-cache bajo `torch.inference_mode()`, decodificación incremental UTF-8 segura, samplers completos (`greedy`, `temperature`, `top_k`, `top_p`, `repetition_penalty` CTRL y `no_repeat_ngram_size = 4`), recorte inteligente de historial multi-turno (`<= 512` tokens), interfaz CLI interactiva (`ciryn-chat`), servidor API local FastAPI (`127.0.0.1:8000`) con streaming SSE y control de concurrencia listo para Fase 10, pruebas automatizadas, resistencia de 100 generaciones, comparativa controlada FP32 vs INT8 dinámico y Documento Obligatorio #12 (`ARQUITECTURA_INFERENCIA.md`).

### 2. Actividades planificadas
1. Instalar extra `api` (`fastapi`, `uvicorn[standard]`, `sse-starlette`, `httpx`), configurar `InferenceConfig` + `configs/infer/default.yaml` y entrypoints `ciryn-chat` / `ciryn-api`.
2. Implementar `src/ciryn/inference/` (`sampling.py`, `loader.py`, `chat_manager.py`, `generator.py`, `cli.py`) y `scripts/chat_cli.py`, eliminando duplicación de samplers con `generation_metrics.py`.
3. Implementar `src/ciryn/api/` (`schemas.py`, `app.py`, `server.py`) y `scripts/run_api.py` con `/health`, `/model/info`, `/v1/chat` (JSON + SSE no bloqueante), CORS `localhost:3000` y protección `429`.
4. Implementar `tests/test_inference.py`, `tests/test_api.py` y `scripts/benchmark_inference.py` (`EXP-09-INFER-BENCH-001`), ejecutar verificación en vivo CLI + API, redactar `ARQUITECTURA_INFERENCIA.md` (#12), actualizar docs y sincronizar GitHub.

### 3. Actividades realizadas
**100% de las actividades obligatorias + comparativa opcional FP32 vs INT8 dinámico:**
- Instalados `fastapi==0.165.0`, `uvicorn==0.54.0`, `sse-starlette==3.7.1`, `httpx==0.29.0` en `.venv` y `uv.lock`; añadidos entrypoints `ciryn-chat` y `ciryn-api` en `pyproject.toml`.
- Añadido `InferenceConfig` en `src/ciryn/config/schema.py` y perfil congelado `configs/infer/default.yaml` (`no_repeat_ngram_size = 4`).
- Implementados todos los módulos de `src/ciryn/inference/`, `src/ciryn/api/`, `scripts/chat_cli.py`, `scripts/run_api.py` y `scripts/benchmark_inference.py`.
- Ejecutadas y aprobadas **`77/77`** pruebas `pytest`, `ruff` (`0` errores) y `mypy` (`0` errores en 50 archivos).
- Ejecutado `EXP-09-INFER-BENCH-001` (TTFT, paridad KV-cache, efecto `no_repeat_ngram_size=4`, resistencia `100/100` y comparativa FP32 vs INT8) + verificación en vivo de CLI ES/EN y servidor FastAPI en `127.0.0.1:8000`.
- Redactado `ARQUITECTURA_INFERENCIA.md` (#12), actualizados #14, #16, #19, #20, `AGENTS.md` e `INFORME_CIERRE_FASE_09.md`.

### 4. Actividades no realizadas
Ninguna actividad planificada quedó pendiente.

### 5. Funcionalidades implementadas
- **Motor agnóstico (`src/ciryn/inference/`):** `load_inference_bundle` (zero-pickle + SHA-256), `sampling.py` (fuente única de verdad CTRL + `no_repeat_ngram_size` + top-k/nucleus), `ChatContextManager` (ChatML v1 con recorte de turnos antiguos y protección del mensaje actual `<= 512` sin romper etiquetas), `CIRYNGenerator` (`torch.inference_mode()`, KV-cache, `_IncrementalUTF8Decoder` libre de `\ufffd`, parada `<|im_end|>`/`<|eos|>`/`length`/`aborted`), y CLI `ciryn-chat` (`/help`, `/info`, `/lang`, `/params`, `/set`, `/reset`, `/exit`, `--once`).
- **API Local FastAPI (`src/ciryn/api/`):** `GET /health`, `GET /model/info`, `POST /v1/chat` en modo JSON completo y streaming SSE (`event: delta` + `event: done`, `Cache-Control: no-cache`, `X-Accel-Buffering: no`), ejecución en hilo trabajador + `asyncio.Queue` sin bloquear el *event loop*, cancelación cooperativa `request.is_disconnected()` y candado `asyncio.Lock` devolviendo `429 Too Many Requests` ante peticiones simultáneas.

### 6. Cambios realizados
- **Modificados:** `pyproject.toml`, `uv.lock`, `src/ciryn/config/schema.py`, `src/ciryn/config/__init__.py`, `src/ciryn/evaluation/generation_metrics.py`, `src/ciryn/inference/__init__.py`, `src/ciryn/api/__init__.py`, `AGENTS.md` y Docs #14, #16, #19, #20.
- **Creados:** `configs/infer/default.yaml`, `src/ciryn/inference/{sampling,loader,chat_manager,generator,cli}.py`, `src/ciryn/api/{schemas,app,server}.py`, `scripts/{chat_cli,run_api,benchmark_inference}.py`, `tests/{test_inference,test_api}.py`, `experiments/EXP-09-INFER-BENCH-001/`, `Documentacion/01_Arquitectura/ARQUITECTURA_INFERENCIA.md` (#12) e `INFORME_CIERRE_FASE_09.md`.

### 7–9. Problemas, causas y soluciones aplicadas
1. **`mypy` detectó 3 errores de tipado iniciales:** `model.load_safetensors()` retorna `None` (no el hash) y `runtime.generator` necesitaba narrowing antes de leer `.info` en `/health` → corregidos inmediatamente en `loader.py` y `app.py` (`0` errores en 50 archivos).
2. **`ruff` detectó 6 líneas >100 chars / orden de imports:** resueltos en `api/__init__.py`, `cli.py`, `test_api.py` y `benchmark_inference.py`.
3. **Advertencia informativa de `starlette.testclient` en `pytest`:** `StarletteDeprecationWarning` de Starlette 1.10 sugiriendo `httpx2` únicamente en entorno de pruebas (`TestClient`); sin impacto funcional ni en producción.

### 10. Problemas sin resolver (no bloqueantes)
Ningún bloqueo técnico. Persisten las limitaciones intrínsecas de capacidad factual de `10.62M` parámetros (comunicadas explícitamente en `/model/info` y en el banner de la CLI).

### 11. Pruebas ejecutadas y resultados
- `uv run ruff check src tests scripts`: **0 errores**.
- `uv run mypy src`: **0 errores en 50 archivos fuente**.
- `uv run pytest -v`: **`77 / 77` pruebas aprobadas (100%)** (`tests/test_inference.py`: `8/8`, `tests/test_api.py`: `6/6`, más las `63` pruebas de Fases 01–08 sin regresiones).
- Prueba en vivo CLI (`uv run ciryn-chat --once` ES + `scripts/chat_cli.py --once` EN): **`113.5–122.3 tok/s`**, TTFT `19.0–21.1 ms`, cierre `im_end`.
- Prueba en vivo servidor FastAPI (`127.0.0.1:8000`): `GET /health` `200` (`364.5 MB` RSS), `GET /model/info` `200`, `POST /v1/chat` JSON `200` (`108.3 tok/s`) y SSE `200` (`20` líneas, `event: done`).

### 12. Resultados obtenidos (`EXP-09-INFER-BENCH-001` — medidos)
- Carga fría `.safetensors` + SHA-256: **`0.363 s`**.
- TTFT (`32 / 128 / 256` tokens): **`12.39 ms` / `25.13 ms` / `41.49 ms`**.
- KV-cache vs sin cache (`64` tok): **`165.86 tok/s`** vs `69.91 tok/s` (**`2.37×`**, `exact_token_parity = true`).
- Impacto `no_repeat_ngram_size = 4`: redujo `rep-4` en casos borde de **`0.1161 → 0.0000`** (`non_en_03`: `58.06% → 0.00%`, cerrando con `im_end`).
- Resistencia `100` generaciones: **`100/100` (`0` fallos)**, media **`231.2 ms`**, p95 **`386.3 ms`**, **`134.35 tok/s`**, pico **`408.62 MB` RSS**, delta **`-2.22 MB`** (`0` fugas).
- Comparativa FP32 vs INT8 dinámico: FP32 **`152.50 tok/s`** (`PPL 60.37`) vs INT8 `80.35 tok/s` (`-47.31%`, `PPL 65.07`, `+7.79%`) → decisión **`KEEP_FP32`**.

### 13. Resultados esperados no alcanzados
La cuantización dinámica INT8 no cumplió el criterio de adopción (`>= +15%` velocidad y `<= 3%` drift PPL), descartándose de forma trazable a favor de FP32 nativo AVX-512 (resultado esperado y previsto en §4 del plan).

### 14. Decisiones técnicas relevantes
1. Centralizar samplers en `src/ciryn/inference/sampling.py` y re-exportarlos desde `ciryn.evaluation.generation_metrics` (cero duplicación, Regla 7).
2. Activar `no_repeat_ngram_size = 4` por defecto en `configs/infer/default.yaml` (desactivable por petición con `0`).
3. Mantener **FP32 nativo** (`KEEP_FP32`) tras demostrar empíricamente que INT8 dinámico es `47.3%` más lento en CPU para `d_model = 256`.
4. Proteger la CPU con `asyncio.Lock` devolviendo `429 Too Many Requests` + `Retry-After: 2`, y streaming SSE en hilo dedicado con cancelación cooperativa `threading.Event`.

### 15. Desviaciones del plan original
Ninguna desviación negativa; se añadieron además entrypoints instalables `ciryn-chat` y `ciryn-api` en `pyproject.toml` y la opción `--once` en la CLI para pruebas rápidas y automatizables.

### 16. Recursos utilizados
CPU Intel Core i5-1135G7 (`4` hilos FP32), `~408.6 MB` RAM pico en benchmark de resistencia y `364.5 MB` en servidor FastAPI vivo (`< 14%` del presupuesto de `3.0 GB`); ~`15 min` de cómputo total entre pruebas y benchmarks.

### 17. Conclusiones
El motor de inferencia local y la API FastAPI de CIRYN-1 están listos para producción local: rápidos (`134–166 tok/s`, TTFT `12–41 ms`), ligeros (`365–409 MB` RSS), seguros (`zero-pickle` + SHA-256 + `127.0.0.1`), estables (`100/100` sin fugas) y con contrato JSON/SSE congelado para la Fase 10.

### 18. Recomendaciones para Fase 10 (Aplicación Web Local Next.js)
1. Conectar `frontend/src/lib/cirynApi.ts` directamente a `http://127.0.0.1:8000` consumiendo `GET /health`, `GET /model/info` y `POST /v1/chat` (`stream: true`) con `AbortController` para el botón de detener generación.
2. Renderizar el aviso transparente `disclaimer_es` / `disclaimer_en` y los metadatos (`release_version`, `parameters`, `tok/s`, `ttft_ms`) recibidos desde `/model/info` y `event: done`.
3. Manejar explícitamente los códigos `429` ("CIRYN-1 está ocupado generando otra respuesta") y `503`/desconexión del backend local.

---

## II. Resumen Ejecutivo de 10 Puntos para Aprobación Humana (Regla 5)

1. **Qué se terminó:** Paquetes completos `src/ciryn/inference/` y `src/ciryn/api/`, `configs/infer/default.yaml`, CLI `ciryn-chat`, servidor `ciryn-api` en `127.0.0.1:8000`, `tests/test_inference.py`, `tests/test_api.py`, benchmark `EXP-09-INFER-BENCH-001` (100 generaciones + FP32 vs INT8), verificación en vivo y Documento Obligatorio #12 (`ARQUITECTURA_INFERENCIA.md`).
2. **Qué quedó pendiente:** Cero entregables obligatorios de Fase 09 pendientes. Fase 10 (`frontend/` Next.js) bloqueada hasta aprobación humana explícita.
3. **Pruebas superadas:** `ruff` (`0` errores), `mypy` (`0` errores en 50 archivos), `pytest` (**`77/77`** verdes), resistencia **`100/100`** sin fugas y verificación en vivo CLI + API FastAPI.
4. **Errores encontrados:** 3 errores de tipado `mypy` y 6 detalles `ruff` corregidos antes del cierre; advertencia menor de `TestClient` en Starlette 1.10 sin impacto funcional.
5. **Cambios hechos:** Extra `api` en `.venv`/`uv.lock`, entrypoints CLI/API, `InferenceConfig`, motor de inferencia + servidor FastAPI SSE, tests, benchmark y documentación oficial.
6. **Commits generados:**
   - `a6779b4` — `feat(inference): implement local KV-cache inference engine, UTF-8 streaming, samplers, and CLI`
   - `bfaa361` — `feat(api): add local FastAPI server with SSE streaming and CPU concurrency protection`
   - `55fb2ae` — `test(phase-09): add inference/API test suites and record EXP-09-INFER-BENCH-001`
   - Commit final de documentación `docs(phase-09)` que incorpora `ARQUITECTURA_INFERENCIA.md` (#12), este informe y actualiza Docs #14, #16, #19, #20 y `AGENTS.md`.
7. **Estado de GitHub:** Sincronizado en `https://github.com/eduardoevz/CIRYN-1` rama `main` (verificado con `git ls-remote origin heads/main`).
8. **Estado de documentación:** Creado `ARQUITECTURA_INFERENCIA.md` (#12) e `INFORME_CIERRE_FASE_09.md`; actualizados #14, #16, #19, #20 y `AGENTS.md`.
9. **Cumplimiento de criterios de aceptación:** **100% cumplidos** (`77/77` tests, CLI y API 100% locales zero-pickle `.safetensors`, `100/100` generaciones sin fugas con métricas medidas y #12 publicado).
10. **Riesgos para Fase 10:** Consumo combinado de RAM al ejecutar `next dev` + navegador + API Python (~`1.5–2.5 GB` total; preferir `next start` en producción local según `R10.1`) y pruebas cuidadosas de cancelación `AbortController` sobre SSE en navegador.
