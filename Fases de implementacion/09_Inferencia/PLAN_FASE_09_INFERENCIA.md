# PLAN DE IMPLEMENTACIÓN — FASE 09: MOTOR DE INFERENCIA LOCAL
## CIRYN-1 — `Fases de implementacion/09_Inferencia/`

- **Estado:** Plan preliminar elaborado en Fase 0 (NO iniciar sin aprobación humana — Regla 5 y Regla 20)

---

## 1. Identificación y Nombre de la Fase
**FASE 09 — Motor de Inferencia Local Optimizado (KV-Cache, Samplers, CLI y API FastAPI).**

## 2. Objetivo General
Construir un motor de inferencia local rápido, seguro y determinista para CIRYN-1 en CPU, capaz de cargar exclusivamente artefactos `.safetensors`, generar texto en streaming sin bucles repetitivos y exponer la inferencia tanto mediante **CLI interactiva** como mediante una **API local FastAPI** lista para la aplicación web.

## 3. Objetivos Específicos
1. Implementar el generador autoregresivo con **KV-cache**, manejo seguro de ventana de contexto (`≤ 512` tokens con truncamiento inteligente por turnos) y carga zero-pickle vía `.safetensors`.
2. Implementar estrategias de decodificación verificadas: Greedy (`T=0`), Temperature, Top-k, Top-p (Nucleus), Repetition Penalty y `no_repeat_ngram_size` opcional.
3. Implementar parada limpia ante `<|im_end|>`, `<|eos|>` o `max_new_tokens` y cancelación segura de generación.
4. Implementar interfaz **CLI interactiva** (`ciryn-chat`) con comandos de inspección de versión y parámetros.
5. Implementar servidor **API local FastAPI** (`127.0.0.1`) con streaming SSE, validación Pydantic, control de concurrencia (1 generación simultánea en CPU) y documentación `ARQUITECTURA_INFERENCIA.md` (#12).

## 4. Alcance
- **Obligatorio:** Paquete `src/ciryn/inference/`, paquete `src/ciryn/api/`, CLI interactiva, servidor FastAPI local, pruebas unitarias/integración/resistencia (100 generaciones) y `ARQUITECTURA_INFERENCIA.md` (#12).
- **Opcional:** Evaluación controlada de cuantización dinámica INT8 en CPU (`torch.ao.quantization`) comparando velocidad vs. calidad de salida (solo se adopta si mejora velocidad sin degradar respuestas).
- **Fuera de alcance:** Frontend web (Fase 10), exposición a Internet pública, autenticación multiusuario o integración con LLMs externos.

## 5. Actividades, 6. Tareas y 7. Subtareas
- **Act. 9.1 — Motor central de generación (`src/ciryn/inference/`) (Obligatoria)**
  - **T9.1.1:** Implementar `loader.py` (carga validada de `model.safetensors`, `tokenizer.json`, `config.yaml` y metadatos de versión del modelo).
  - **T9.1.2:** Implementar `sampling.py` (greedy, temperature, top-k, top-p, repetition penalty, filtro opcional de n-gramas repetidos).
  - **T9.1.3:** Implementar `generator.py` (prefill + bucle incremental con KV-cache, generador Python `yield` para streaming token por token, manejo de `stop_token_ids` y bandera de aborto).
  - **T9.1.4:** Implementar `chat_manager.py` (formateo ChatML multi-turno y política de recorte de historial antiguo para no exceder 512 tokens preservando siempre el mensaje de sistema).
- **Act. 9.2 — Interfaz CLI interactiva (Obligatoria)**
  - **T9.2.1:** Implementar `scripts/chat_cli.py` con soporte de idioma ES/EN, ajuste de parámetros (`--temperature`, `--top-p`, `--top-k`, `--rep-penalty`), comandos `/reset`, `/info`, `/exit` y reporte de `tokens/s`.
- **Act. 9.3 — API Local FastAPI (`src/ciryn/api/`) (Obligatoria)**
  - **T9.3.1:** Instalar grupo de dependencias `api` (`fastapi`, `uvicorn`, `sse-starlette`) en el entorno correspondiente.
  - **T9.3.2:** Implementar endpoints: `GET /health`, `GET /model/info`, `POST /v1/chat` (respuesta completa y modo streaming SSE) con validación estricta Pydantic, CORS acotado a `localhost` y semáforo `asyncio.Lock` para proteger la CPU.
- **Act. 9.4 — Pruebas y benchmarks de inferencia (Obligatoria)**
  - **T9.4.1:** Crear `tests/test_inference.py` y `tests/test_api.py` (paridad exacta KV-cache vs sin cache, determinismo greedy, parada `<|im_end|>`, rechazo de payloads inválidos, prueba de estabilidad de 100 generaciones consecutivas).
  - **T9.4.2:** Medir TTFT (latencia al primer token), tokens/s reales, tiempo de carga y RAM RSS, documentando todo en `ARQUITECTURA_INFERENCIA.md` (#12).

## 8. Dependencias
- Cierre y aprobación de **Fase 08** (checkpoint SFT validado en `.safetensors`), o al menos Fase 07 para desarrollo temprano del contrato.

## 9. Orden de Ejecución
`Act. 9.1 (Motor + KV-cache + samplers) → Act. 9.2 (CLI) → Act. 9.3 (API FastAPI) → Act. 9.4 (Tests, estabilidad 100 runs y cierre Regla 19)`.

## 10. Tecnologías y Herramientas
PyTorch CPU (`torch.inference_mode`), `safetensors`, `CIRYN-Tok-v1`, `fastapi`, `uvicorn`, `sse-starlette`, `pydantic`, `httpx`/`TestClient`, `pytest`, `psutil`.

## 11. Archivos y Módulos Involucrados
`configs/infer/default.yaml`, `src/ciryn/inference/loader.py`, `src/ciryn/inference/sampling.py`, `src/ciryn/inference/generator.py`, `src/ciryn/inference/chat_manager.py`, `src/ciryn/api/app.py`, `src/ciryn/api/schemas.py`, `scripts/chat_cli.py`, `scripts/run_api.py`, `tests/test_inference.py`, `tests/test_api.py`, `Documentacion/01_Arquitectura/ARQUITECTURA_INFERENCIA.md`.

## 12. Estrategia de Implementación
El motor en `src/ciryn/inference/` debe ser 100% agnóstico a FastAPI y CLI para mantener separación limpia de responsabilidades (Regla 7). Usar `torch.inference_mode()` en todo el camino de inferencia para mínima latencia y RAM.

## 13. Pruebas Previstas
- Paridad numérica exacta KV-cache vs forward completo (`atol=1e-5`).
- Determinismo 100% en modo greedy (`T=0`) y con semilla fija en muestreo estocástico.
- Verificación de que `repetition_penalty > 1.0` reduce repeticiones en secuencias degeneradas sintéticas.
- Pruebas API: `/health` 200, `/model/info` retorna versión exacta, `/v1/chat` rechaza prompts vacíos o parámetros fuera de rango (`422`), streaming SSE entrega eventos bien formados.
- Prueba de resistencia: 100 generaciones consecutivas sin fuga de memoria ni caídas.

## 14. Criterios de Aceptación
1. 100% de tests en `tests/test_inference.py` y `tests/test_api.py` aprobados.
2. CLI y API funcionan 100% localmente cargando exclusivamente `.safetensors`.
3. Prueba de estabilidad de 100 generaciones completada sin fugas de RAM ni cuelgues; métricas reales (TTFT, tok/s, RAM) registradas.
4. `ARQUITECTURA_INFERENCIA.md` e informe de cierre completos y sincronizados.

## 15. Riesgos
- **R9.1:** Desincronización de índices posicionales RoPE al truncar historial multi-turno que supera 512 tokens.
- **R9.2:** Bloqueo del event loop de FastAPI durante la generación CPU-bound si se ejecuta síncronamente en el hilo principal.
- **R9.3:** Múltiples peticiones simultáneas saturan CPU y RAM.

## 16. Plan de Contingencia
- **Ante R9.1:** Recalcular prefill desde posición `0` sobre el historial recortado limpio (a `T ≤ 512` el prefill toma milisegundos).
- **Ante R9.2:** Ejecutar el generador en un threadpool controlado (`anyio` / `run_in_threadpool` con cola async para SSE).
- **Ante R9.3:** Semáforo de concurrencia máxima `1` con estado `429 Too Many Requests` o cola acotada con timeout claro.

## 17. Entregables
Paquetes `ciryn.inference` y `ciryn.api`, CLI interactiva, servidor FastAPI, pruebas aprobadas, benchmarks medidos de inferencia, `ARQUITECTURA_INFERENCIA.md` e informe de cierre.

## 18. Condiciones para Considerar Terminada la Fase
Cumplimiento de los 13 pasos de la **Regla 19**, verificación de estabilidad local y **aprobación humana explícita** para iniciar Fase 10 (Aplicación Web).
