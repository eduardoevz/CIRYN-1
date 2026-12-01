# INFORME DE CIERRE DE FASE 12 — OPTIMIZACIÓN DE DECODIFICACIÓN (`min_p`) Y CACHÉ KV DE SISTEMA

- **Proyecto:** CIRYN-1 — Extensión `v1.1.0-beta` (CIRYN Artificial Intelligence Research & Development)
- **Fase:** Fase 12 — Optimización de Decodificación (`min_p`), Calibración Empírica y Caché KV del `system_prompt`
- **Fecha de cierre:** 2026-12-01
- **Estado de la fase:** **COMPLETADA Y VERIFICADA (`100 %` criterios de aceptación cumplidos)**
- **Decisiones aprobadas:** `ADR-006` (implementada) y bloque completo `ADR-006`–`ADR-009` aprobado en `ADRS_EXTENSION_V1_1.md`
- **Release servido (intacto):** **`CIRYN-1-small-v1.0.0-beta`** (`SHA-256 4098affbec386f84f5b843f8561b480611e257a26da048666b71a2fb519d9869`)
- **Cumplimiento normativo:** 18 puntos obligatorios (Regla 1) y 10 puntos de cierre (Regla 5) del [Reglamento General de Desarrollo](../00_Gobierno_del_Proyecto/REGLAMENTO_GENERAL_DE_DESARROLLO.md).

---

## Parte I — Reporte de los 18 Puntos Obligatorios (Regla 1)

### 1. Objetivos establecidos
1. Implementar el filtro probabilístico `apply_min_p_filter` en `src/ciryn/inference/sampling.py` como única fuente de verdad (CLI, API, evaluación y UI), preservando `100 %` de retrocompatibilidad (`min_p = 0.0`).
2. Implementar caché KV in-memory del prefijo `system_prompt` (ES y EN) en `CIRYNGenerator` con pre-calentamiento automático en `ciryn-api` (`lifespan`) y paridad numérica exacta (`atol=1e-5`).
3. Ejecutar la calibración empírica `EXP-12-DECODE-CALIB-001` comparando 5 perfiles sobre `CIRYN-Eval-Chat-v1` (80 prompts) + 10 preguntas de control, y adoptar automáticamente el perfil ganador en `configs/infer/default.yaml` y `frontend/`.
4. Exponer el slider **`Min-p`** en el Inspector de **CIRYN-1 Studio** con migración transparente de `localStorage` y validar la pila completa E2E en vivo.

### 2. Actividades planificadas
- `Act. 12.1`: `apply_min_p_filter` + soporte `min_p` en `GenerationParams`, `InferenceConfig`, CLI (`ciryn-chat`) y API FastAPI (`POST /v1/chat`, `GET /model/info`).
- `Act. 12.2`: Caché KV del `system_prompt` con extracción causal en 1 pase en frío, pre-calentamiento en `lifespan` y pruebas de paridad + inmutabilidad.
- `Act. 12.3`: Script `scripts/calibrate_decoding.py` y corrida oficial `EXP-12-DECODE-CALIB-001` sobre `CIRYN-1-small-v1.0.0-beta`.
- `Act. 12.4`: Integración UI (`InspectorPanel.tsx`, `CirynApp.tsx`, `storage.ts`, `types.ts`), pruebas Python + Frontend, E2E en vivo, actualización documental y sincronización con GitHub.

### 3. Actividades realizadas
**100 % de las actividades planificadas (`Act. 12.1` a `Act. 12.4`) ejecutadas y verificadas.**

### 4. Actividades no realizadas
Ninguna actividad planificada quedó pendiente. No se modificaron pesos del modelo (corresponde a Fases 13 y 14).

### 5. Funcionalidades implementadas
- **`apply_min_p_filter` (`src/ciryn/inference/sampling.py`):** Poda tokens con $p < \text{min\_p} \cdot p_{\max}$ tras `logits / temperature` y antes de `top_k`/`top_p`, garantizando siempre `argmax` (`min_tokens_to_keep = 1`, cero `NaN`).
- **Caché KV de `system_prompt` (`src/ciryn/inference/generator.py`):** Caché acotado (`max_prefix_cache_entries = 4`, ~`1.3 MB` para ES + EN) con `warm_system_prefix_cache()` invocado al arrancar `ciryn-api` (`31.69 ms`), y extracción causal de los primeros `N` tokens en 1 solo pase cuando está en frío.
- **CLI y API (`cli.py`, `api/schemas.py`, `api/app.py`):** Soporte `--min-p`, `/set min_p <val>`, campo opcional `min_p` en `POST /v1/chat` (validado `[0.0, 1.0]`, rechazo `422`) y exposición de `min_p` y `use_prefix_cache` en `GET /model/info`.
- **Calibrador reproducible (`scripts/calibrate_decoding.py`):** Evalúa perfiles de decodificación sobre 80+10 prompts y mide impacto del caché KV en 60 turnos.
- **Control `Min-p` en `CIRYN-1 Studio` (`frontend/`):** Slider en `InspectorPanel.tsx` (`0.00`..`0.50`, paso `0.02`, muestra `"OFF"` en `0`) y migración automática de preferencias v1.0 sin `min_p` en `localStorage`.

### 6. Cambios realizados
- Código y pruebas (commit `edb974f`, 17 archivos): `sampling.py`, `inference/__init__.py`, `generator.py`, `cli.py`, `config/schema.py`, `configs/infer/default.yaml`, `api/schemas.py`, `api/app.py`, `scripts/calibrate_decoding.py`, `tests/test_inference.py`, `tests/test_api.py`, `frontend/src/lib/{types,storage}.ts`, `frontend/src/components/{InspectorPanel,CirynApp}.tsx`, `frontend/tests/{cirynApi,storage}.test.ts`.
- Experimento (commit `e474a4e`, 5 archivos): `experiments/EXP-12-DECODE-CALIB-001/{summary.json,e2e_phase12_verification.json,config_resolved.json,git_commit.txt,hardware_snapshot.json}`.
- Documentación (commit final de Fase 12): `ADRS_EXTENSION_V1_1.md`, `ARQUITECTURA_INFERENCIA.md` (#12), `ARQUITECTURA_APLICACION.md` (#13), `PLAN_DE_PRUEBAS.md` (#14), `REGISTRO_EXPERIMENTOS.md` (#19), `CHANGELOG_Y_VERSIONADO.md` (#20), `AGENTS.md` (`20,240` B `< 24,000` B) e `INFORME_CIERRE_FASE_12.md`.

### 7. Problemas y errores encontrados
1. Error inicial de tipado estricto `mypy` (`no-any-return`) en `_get_or_compute_prefix_kv` al retornar `out.past_key_values`.
2. En la primera iteración del caché KV en frío, ejecutar dos llamadas `self.model(...)` separadas (prefijo + sufijo) hizo fallar `test_stop_conditions_im_end_eos_length_and_cancel` (que cuenta llamadas a `forward`).
3. Desajustes menores iniciales en la firma de `configure_logging`, `ExperimentTracker` y acceso a `suite["prompts"]` en `scripts/calibrate_decoding.py`.

### 8. Causas de los problemas
1. `nn.Module.__call__` en stubs de PyTorch devuelve `Any`, exigiendo anotación explícita `tuple[KVCache, ...]`.
2. Hacer dos llamadas `forward` en frío no solo alteraba el conteo del mock de pruebas, sino que penalizaba el turno frío innecesariamente.
3. Firma con argumentos por palabra clave y estructura dict del retorno de `load_chat_eval_suite`.

### 9. Soluciones aplicadas
1. Tipado explícito `computed: tuple[KVCache, ...] = tuple(out.past_key_values)`.
2. **Optimización de prefill único en frío:** Cuando un prefijo no está en caché, `stream_tokens` realiza un único `self.model(p_ids, use_cache=True)` y extrae por causalidad `k[:, :, :n_pre, :].contiguous()` y `v[:, :, :n_pre, :].contiguous()`. Resultado: cero sobrecoste en frío, speedup completo en caliente y 100 % compatibilidad con pruebas existentes.
3. Alineación directa de `calibrate_decoding.py` con `audit_beta_release.py` (mismo `sess_lang` y verificador bilingüe para comparación exacta con `EXP-11`).

### 10. Problemas sin resolver
Ninguno bloqueante en Fase 12. Como era esperado por la escala de `10.62M` parámetros (Regla 16), el ajuste de decodificación limpió los neologismos y desbloqueó `"La capital de Francia es París."`, pero siguen existiendo imprecisiones factuales en otras preguntas de control (`ctrl_es_02`, `ctrl_es_04`, `ctrl_es_05`, `ctrl_en_03`), motivo por el cual continúan planificadas las **Fases 13, 14 y 15** (*annealing* + SFT v2 extractivo/abstención + Mini-RAG local).

### 11. Pruebas ejecutadas
- `uv run ruff check src tests scripts` → `All checks passed!`
- `uv run mypy src` → `Success: no issues found in 50 source files`
- `uv run pytest -v` → **`79 passed in 15.97s`** (incluyendo `test_min_p_filter_math_and_safeguards`, `test_system_prefix_kv_cache_exact_parity_and_immutability` y validación `min_p` en `test_api.py`)
- `frontend`: `npm run test` (**`6/6` passed**, incluyendo envío `min_p` y migración `localStorage`), `npm run typecheck` (`0`), `npm run lint` (`0`), `npm run build` (**éxito `8.7 s`**, `/` `19.6 kB` / `122 kB` First Load JS).
- `EXP-12-DECODE-CALIB-001` (`121.93 s`, `403.96 MB` RSS) + E2E en vivo (`e2e_phase12_verification.json`, FastAPI + Next.js `next start` + CLI).

### 12. Resultados obtenidos
- **Caché KV de `system_prompt` (60 turnos ES/EN):** pre-calentamiento `31.69 ms` (`47` tok ES, `45` tok EN), **`60/60` paridad exacta (`true`)**, TTFT medio **`18.24 ms → 13.14 ms` (`-27.98 %`)**, p95 **`22.45 ms → 16.02 ms`**.
- **Comparativa empírica (`baseline_v1_0` vs perfil ganador `minp_balanced_045`: `T=0.45, top_k=20, top_p=0.85, min_p=0.08`):**
  - `im_end_closure_rate`: **`92.50% → 96.25%`** (`+3.75 pp`, 77/80 turnos limpios).
  - `language_match_rate`: **`88.75% → 90.00%`** (`+1.25 pp`).
  - `keyword_hit_rate`: **`30.00% → 40.00%`** (`+10.0 pp`, `+33%` relativo sin reentrenar pesos).
  - `mean_rep_4`: **`0.00%`** (`0` bucles 4-grama); `mean_distinct_2`: **`95.89%`**; `mean_ttft_ms`: **`15.72 ms`** (vs `19.66 ms` en `EXP-11`); `mean_tokens_per_sec`: **`115.83 tok/s`**.
  - Anomalías léxicas en los 10 controles: **`4 → 1` (`-75%`)**; en `"¿Cuál es la capital de Francia?"` pasó de *"La capital de Inglaterra es París."* a **`"La capital de Francia es París."`** (y **`"The capital of France is Paris."`** en inglés).
- **E2E en vivo:** CLI + FastAPI + `CIRYN-1 Studio` (`next start`): `"La capital de Francia es París."` (`19.2 ms` TTFT, `94.4 tok/s`), `"The capital of France is Paris."` (`12.0 ms` TTFT, `113.7 tok/s`), `AbortController` liberando candado CPU, RAM combinada **`576.83 MB`** (`376.73 MB` FastAPI + `200.10 MB` Next.js).

### 13. Resultados esperados no alcanzados
Todos los criterios de aceptación de la Fase 12 se cumplieron al 100 %.

### 14. Decisiones técnicas tomadas
1. Adopción automática autorizada del perfil ganador **`minp_balanced_045`** (`T=0.45, top_k=20, top_p=0.85, min_p=0.08, rep=1.15, ngram=4`) frente a `minp_sober_035` (`rep-2` más alto `4.92%` y `lang 88.75%`) y `greedy_ref` (`anom80=41`, menor diversidad `94.68%`).
2. Prefill único en frío con extracción causal de prefijo + pre-calentamiento ES/EN en `lifespan` de FastAPI.

### 15. Desviaciones respecto al plan
Ninguna desviación; todas las opciones recomendadas aprobadas por el responsable humano se ejecutaron íntegramente.

### 16. Recursos utilizados
CPU Intel Core i5-1135G7 (`4` hilos FP32), `121.9 s` en `EXP-12-DECODE-CALIB-001` (`403.96 MB` RSS), `576.83 MB` RAM combinada en E2E vivo, cero almacenamiento en disco adicional de pesos (release `v1.0.0-beta` sin cambios).

### 17. Conclusiones
Un ajuste bien diseñado en decodificación (`min_p` + temperatura calibrada) y caché KV del `system_prompt` entregó mejoras inmediatas y medibles en **todas las métricas clave** (`im_end 96.25%`, `kw 40.0%`, `TTFT -28%`, `-75%` anomalías de control) sin tocar un solo peso ni añadir latencia o dependencias externas.

### 18. Recomendaciones para la siguiente fase (Fase 13)
Iniciar **Fase 13 — Enfriamiento Educativo (*Mid-Training Annealing*, `~40M` tokens en CPU)** únicamente tras aprobación humana, partiendo de `v0.5.0-alpha` intacto con sesiones seguras `.bat` de 2–3 horas y puerta estricta de mejora de PPL en `test_es` y `test_en`.

---

## Parte II — Resumen de Cierre para Revisión Humana (10 Puntos Obligatorios — Regla 5)

1. **Qué se terminó:** Filtro `min_p` en fuente única (`sampling.py`), caché KV del `system_prompt` con pre-calentamiento automático en FastAPI, calibración empírica `EXP-12-DECODE-CALIB-001`, actualización de defaults (`configs/infer/default.yaml`, `schema.py`, `storage.ts`), slider `Min-p` en **CIRYN-1 Studio**, pruebas unitarias/API/frontend, E2E en vivo y documentación.
2. **Qué quedó pendiente:** Nada dentro del alcance de la Fase 12.
3. **Qué pruebas pasaron:** `79/79` `pytest` + `0` `ruff` + `0` `mypy` (50 módulos) + `6/6` frontend `node --test` + `0` `tsc`/`eslint` + `next build` (`19.6 kB` / `122 kB`) + `60/60` paridad exacta caché KV + E2E en vivo (`576.83 MB` RAM).
4. **Qué errores se encontraron:** 1 error `mypy` de retorno `Any` y 1 fallo en mock de `test_stop_conditions` por doble prefill en frío — ambos resueltos limpiamente con tipado explícito y extracción causal en 1 solo pase.
5. **Qué cambios se hicieron:** 17 archivos de código/config/tests (`edb974f`), 5 archivos de experimento (`e474a4e`) y 8 documentos técnicos actualizados/creados.
6. **Qué commits se generaron:**
   - `edb974f` — `feat(inference): add min_p sampling, system prompt KV-cache, and Studio Min-p slider`
   - `e474a4e` — `experiment(phase-12): record EXP-12-DECODE-CALIB-001 calibration and E2E results`
   - Commit documental de cierre (`docs(phase-12): publish ADR approval, inference/app docs, and closure report`).
7. **Estado de GitHub:** Sincronizado en `https://github.com/eduardoevz/CIRYN-1` (`origin/main`) y verificado vía `git ls-remote`.
8. **Estado de la documentación:** Actualizados `ADRS_EXTENSION_V1_1.md`, Docs #12, #13, #14, #19, #20, `AGENTS.md` (`20,240` B) e `INFORME_CIERRE_FASE_12.md`.
9. **Cumplimiento de criterios de aceptación:** **100 %** (todos los criterios de `PLAN_FASE_12_OPTIMIZACION_INFERENCIA.md` cumplidos con evidencia real).
10. **Riesgos para la siguiente fase (Fase 13):** El *mid-training annealing* de ~40M tokens tomará ~6–8 h en 2–3 sesiones CPU y requiere descontaminación estricta 13-gramas y monitoreo térmico; se aplicará la puerta estricta de PPL para promover `v0.7.0-anneal` solo si mejora `v0.5.0-alpha`. **Detenido a la espera de autorización humana explícita para iniciar Fase 13 (Regla 5).**
