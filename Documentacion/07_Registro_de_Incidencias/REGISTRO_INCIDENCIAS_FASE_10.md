# REGISTRO DE INCIDENCIAS Y RESOLUCIONES — FASE 10 (APLICACIÓN WEB LOCAL)
## `Documentacion/07_Registro_de_Incidencias/` — Regla 15

---

### `INC-018` — Candado de concurrencia `runtime.lock` retenido al cancelar un flujo SSE con `AbortController`
- **Fecha:** 2026-12-01
- **Gravedad:** Alta (habría bloqueado las siguientes peticiones con HTTP `429` tras pulsar el botón "Detener" en el frontend)
- **Contexto:** Detectada durante la prueba End-to-End en vivo de Fase 10 al abortar una petición SSE (`POST /v1/chat`, `stream: true`) desde `frontend/src/lib/cirynApi.ts` con `AbortController` tras recibir 3 deltas.
- **Causa raíz:** Al desconectarse el cliente, `sse-starlette` / `anyio` cancela la tarea del generador asíncrono `event_stream()` en `src/ciryn/api/app.py`. Dentro del bloque `finally:`, la llamada `await anyio.to_thread.run_sync(worker_thread.join, 5.0)` recibía `CancelledError` inmediatamente antes de ejecutar `runtime.lock.release()`.
- **Solución aplicada:** Se protegió `worker_thread.join(5.0)` con `with anyio.CancelScope(shield=True):` dentro de un `try ... finally:` interno que garantiza incondicionalmente `if runtime.lock.locked(): runtime.lock.release()`.
- **Archivos afectados:** `src/ciryn/api/app.py`.
- **Verificación posterior:** `ruff`, `mypy` (`0` errores en 50 archivos), `pytest` (`77/77`) y repetición de la prueba E2E en vivo confirmando `abort_cancelled_after_deltas: 3` y **`lock_released_after_abort: true`** en `< 350 ms`.
- **Estado:** **Resuelta**.
