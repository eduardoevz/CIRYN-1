# PLAN DE IMPLEMENTACIÓN — FASE 12: OPTIMIZACIÓN DE DECODIFICACIÓN (`min_p`) Y CACHÉ DE SISTEMA
## CIRYN-1 (`v1.1.0-beta`) — `Fases de implementacion/12_Optimizacion_Inferencia/`

- **Estado:** Plan formal elaborado en ciclo de extensión `v1.1.0-beta` (**NO iniciar sin aprobación humana — Regla 5 y Regla 20**)
- **Referencia arquitectónica:** `ANEXO_V1_1_MEJORAS_CPU.md` y `ADR-006` (`Documentacion/08_Decisiones_Tecnicas/ADRS_EXTENSION_V1_1.md`)

---

## 1. Identificación y Nombre de la Fase
**FASE 12 — Optimización de Decodificación (`min_p`), Calibración Empírica de Hiperparámetros y Caché KV del `system_prompt`.**

## 2. Objetivo General
Eliminar los neologismos y palabras inventadas en el muestreo de `CIRYN-1-Small` (`10.62M`) sin reentrenar pesos, incorporando filtrado dinámico **`min_p`** como única fuente de verdad en el motor de inferencia, reduciendo el TTFT mediante caché KV del prefijo de sistema y calibrando los valores por defecto de producción mediante un barrido cuantitativo reproducible.

## 3. Objetivos Específicos
1. Implementar el filtro probabilístico `apply_min_p_filter` en `src/ciryn/inference/sampling.py` con salvaguarda numérica estricta (nunca deja todos los logits en $-\infty$, sin `NaN`/`Inf`).
2. Integrar el parámetro opcional `min_p` (`0.0 <= min_p <= 1.0`, por defecto calibrado en `configs/infer/default.yaml`) de forma retrocompatible en `InferenceConfig`, `GenerationParams`, CLI (`ciryn-chat`), API FastAPI (`POST /v1/chat`) y el Inspector de **CIRYN-1 Studio** (`frontend/`).
3. Implementar caché in-memory del prefijo KV (`past_key_values`) del `system_prompt` (ES y EN) en `CIRYNGenerator`, verificando paridad exacta de logits (`atol=1e-5`) frente a ejecución sin caché de prefijo.
4. Ejecutar un barrido reproducible (`EXP-12-DECODE-CALIB-001`) comparando los defaults actuales (`T=0.7, k=40, p=0.9, min_p=0.0`) frente a configuraciones sobrias con `min_p` (`T ∈ {0.35, 0.45, 0.55}`, `min_p ∈ {0.06, 0.08, 0.12}`) sobre `CIRYN-Eval-Chat-v1` (80 prompts) + batería de control de neologismos.
5. Mantener `100 %` de retrocompatibilidad y cero degradación de estabilidad (`pytest`, `ruff`, `mypy`, `frontend` tests/build y E2E en vivo).

## 4. Alcance
- **Obligatorio:** `apply_min_p_filter` en `sampling.py`, soporte `min_p` en `schema.py`/`generator.py`/`cli.py`/`api/schemas.py`/`api/app.py`, caché KV de `system_prompt` en `generator.py`, control `Min-P` en `InspectorPanel.tsx`, benchmark calibrado `EXP-12-DECODE-CALIB-001`, actualización de `configs/infer/default.yaml`, documentación (`ARQUITECTURA_INFERENCIA.md`, `PLAN_DE_PRUEBAS.md`, `REGISTRO_EXPERIMENTOS.md`) e informe de cierre.
- **Opcional:** Pre-calentamiento automático de los prefijos KV ES/EN al arrancar `ciryn-api` (`< 40 ms` en startup).
- **Fuera de alcance:** Modificar o reentrenar pesos `.safetensors` (corresponde a Fases 13–14), cuantización INT8 (ya descartada empíricamente en `EXP-09`), o implementación del motor Mini-RAG (corresponde a Fase 15).

## 5. Actividades, 6. Tareas y 7. Subtareas
- **Act. 12.1 — Filtro `min_p` y contrato unificado de muestreo (Obligatoria)**
  - **T12.1.1:** Implementar `apply_min_p_filter(logits, min_p)` en `src/ciryn/inference/sampling.py` asegurando que el token `argmax` siempre sobreviva (mínimo `min_tokens_to_keep = 1`) y ordenándolo correctamente antes de `top_k`/`top_p`.
  - **T12.1.2:** Extender `GenerationParams` (`min_p: float = 0.08`), `InferenceConfig` (`min_p` validado `[0.0, 1.0]`), argumentos CLI (`--min-p` y `/minp` interactivo) y `ChatRequest` en `src/ciryn/api/schemas.py`.
- **Act. 12.2 — Caché KV del `system_prompt` en `CIRYNGenerator` (Obligatoria)**
  - **T12.2.1:** Implementar en `src/ciryn/inference/generator.py` un caché ligero por `(prompt_prefix_tuple)` que precalcula el `past_key_values` del bloque `<|bos|><|im_start|><|system|>\n...<|im_end|>\n` y lo clona/reutiliza de forma segura (solo lectura, sin mutar tensores cacheados entre turnos).
  - **T12.2.2:** Añadir test de paridad numérica exacta (`atol=1e-5`) comparando logits y tokens generados con y sin caché de prefijo KV, y verificar invalidación segura cuando el usuario cambia de `system_prompt` o idioma.
- **Act. 12.3 — Calibración empírica `EXP-12-DECODE-CALIB-001` (Obligatoria)**
  - **T12.3.1:** Crear `scripts/calibrate_decoding.py` que evalúa sistemáticamente al menos 4 perfiles de decodificación sobre `CIRYN-Eval-Chat-v1` (80 prompts) + 10 preguntas factuales cortas de control, midiendo `im_end`, `rep-2`, `rep-4`, `distinct-2`, tasa de sub-tokens anómalos/neologismos y TTFT/tok/s con caché de prefijo.
  - **T12.3.2:** Adoptar empíricamente la combinación ganadora en `configs/infer/default.yaml` y registrar `experiments/EXP-12-DECODE-CALIB-001/`.
- **Act. 12.4 — Exposición en `CIRYN-1 Studio` y verificación E2E (Obligatoria)**
  - **T12.4.1:** Añadir el campo opcional `min_p` a `frontend/src/lib/types.ts`, `cirynApi.ts`, `storage.ts` (con migración transparente de preferencias previas en `localStorage`) y control deslizante `Min-P` en `InspectorPanel.tsx`.
  - **T12.4.2:** Recompilar `frontend/` (`npm run test`, `typecheck`, `lint`, `build`) y ejecutar verificación E2E en vivo de FastAPI + Studio + `pytest`/`ruff`/`mypy`.

## 8. Dependencias
- Cierre certificado de la **Fase 11 (`v1.0.0-beta`)** y **aprobación humana explícita** de `ANEXO_V1_1_MEJORAS_CPU.md`, `ADR-006` y este plan de Fase 12.

## 9. Orden de Ejecución
`Act. 12.1 (min_p en sampling/CLI/API) → Act. 12.2 (Caché KV system_prompt + tests paridad) → Act. 12.3 (EXP-12-DECODE-CALIB-001 y actualización default.yaml) → Act. 12.4 (UI Inspector + regresión completa + cierre Regla 19)`.

## 10. Tecnologías y Herramientas
Python `3.11.9`, `torch==2.9.1+cpu` (FP32 AVX-512), Pydantic v2, FastAPI, Next.js `15.5`, TypeScript `strict`, `pytest`, `ruff`, `mypy`, `node --test`.

## 11. Archivos y Módulos Involucrados
- Backend: `src/ciryn/inference/sampling.py`, `src/ciryn/inference/generator.py`, `src/ciryn/inference/cli.py`, `src/ciryn/config/schema.py`, `src/ciryn/api/schemas.py`, `src/ciryn/api/app.py`, `configs/infer/default.yaml`, `scripts/calibrate_decoding.py`.
- Pruebas: `tests/test_inference.py`, `tests/test_api.py`, `frontend/tests/cirynApi.test.ts`, `frontend/tests/storage.test.ts`.
- Frontend: `frontend/src/lib/{types,cirynApi,storage}.ts`, `frontend/src/components/{InspectorPanel,CirynApp}.tsx`.
- Documentación: `ARQUITECTURA_INFERENCIA.md`, `ARQUITECTURA_APLICACION.md`, `PLAN_DE_PRUEBAS.md`, `REGISTRO_EXPERIMENTOS.md`, `CHANGELOG_Y_VERSIONADO.md`, `AGENTS.md`, `INFORME_CIERRE_FASE_12.md`.

## 12. Estrategia de Implementación
Desarrollo incremental con pruebas primero (TDD): cada filtro matemático (`min_p`) y optimización de caché KV debe probar paridad exacta y ausencia de mutación lateral antes de integrarse en la API y la UI. No se modifican pesos del modelo.

## 13. Pruebas Previstas
1. Unitarias `min_p`: poda exacta relativa a $p_{\max}$, preservación garantizada del `argmax`, inactividad con `min_p=0.0`, cero `NaN` incluso con `min_p=1.0`.
2. Unitarias caché KV de sistema: paridad de logits `< 1e-5` y paridad exacta de tokens generados frente a prefill completo; no-mutación entre llamadas concurrentes/secuenciales.
3. Integración API (`test_api.py`): envío con y sin `min_p` (retrocompatibilidad), validación `422` fuera de rango `[0.0, 1.0]`.
4. Frontend (`node --test` + `tsc` + `lint` + `next build`) y E2E en vivo comprobando TTFT y ausencia de regresión en memoria.

## 14. Criterios de Aceptación
1. `min_p` operativo de extremo a extremo (motor, CLI, API, UI) y `100 %` retrocompatible.
2. Paridad numérica verificada (`atol=1e-5`) en caché KV de `system_prompt` y mejora real medida de TTFT frente a `19.66 ms` de `v1.0.0-beta`.
3. `EXP-12-DECODE-CALIB-001` demuestra `im_end >= 90 %`, `rep-4 == 0.00 %` y reducción cualitativa/cuantitativa de tokens anómalos en preguntas de control.
4. `100 %` pruebas Python y Frontend verdes, `0` errores `ruff`/`mypy`/`tsc`/`eslint`, sincronización con GitHub verificada.

## 15. Riesgos
- **R12.1:** Un `min_p` demasiado alto (`> 0.15`) junto a `T` muy baja puede volver las respuestas excesivamente rígidas o cortas.
- **R12.2:** Mutación accidental de tensores `past_key_values` compartidos en caché entre dos peticiones consecutivas.
- **R12.3:** Preferencias guardadas previamente en `localStorage` sin la clave `min_p` podrían causar `undefined` en el slider.

## 16. Plan de Contingencia
- **Ante R12.1:** Calibrar sobre rejilla empírica (`EXP-12-DECODE-CALIB-001`) y elegir el punto óptimo equilibrado; siempre editable por el usuario en el Inspector o desactivable con `min_p = 0`.
- **Ante R12.2:** Clonar o tratar como estrictamente inmutables los tensores cacheados y verificarlo con una prueba de 20 turnos seguidos comprobando hash/igualdad del tensor cacheado antes y después.
- **Ante R12.3:** Mezclar siempre las preferencias cargadas con `DEFAULT_PREFS` en `storage.ts` y validarlo en `frontend/tests/storage.test.ts`.

## 17. Entregables
Código verificado de `min_p` y caché KV de sistema, `scripts/calibrate_decoding.py`, `experiments/EXP-12-DECODE-CALIB-001/`, `configs/infer/default.yaml` actualizado, UI compilada con control `Min-P`, documentación actualizada e `INFORME_CIERRE_FASE_12.md`.

## 18. Condiciones para Considerar Terminada la Fase
Cumplimiento íntegro de los 13 pasos de la **Regla 19**, verificación remota en GitHub y **aprobación humana explícita** antes de iniciar la Fase 13.
