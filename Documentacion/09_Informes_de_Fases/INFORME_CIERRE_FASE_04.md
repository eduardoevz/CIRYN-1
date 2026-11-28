# INFORME DE CIERRE — FASE 04: ARQUITECTURA DEL MODELO (`CIRYNTransformer`)
## CIRYN-1 — `Documentacion/09_Informes_de_Fases/`

- **Fecha:** 2026-11-28
- **Fase:** Fase 04 — Implementación Modular y Verificación Matemática del Transformer `CIRYNTransformer`
- **Experimento registrado:** `EXP-04-20261128-001` (micro-benchmark CPU real)
- **Estado de la fase:** **TERMINADA, VERIFICADA Y SINCRONIZADA EN GITHUB — PENDIENTE DE APROBACIÓN HUMANA PARA FASE 05 (Regla 5)**

---

## Parte A — Registro Obligatorio de Fase (18 puntos, Regla 1)

### 1. Objetivos establecidos
1. Completar los 4 perfiles YAML en `configs/model/` (`Micro 7.41M`, `Small 10.62M`, `Plus 18.88M` GQA, `Exp 42.22M` GQA).
2. Implementar modularmente en PyTorch puro `RMSNorm`, `RotaryEmbedding` (RoPE), `CausalSelfAttention` (MHA/GQA + KV-cache), `SwiGLU`, `TransformerBlock` y `CIRYNTransformer` con `Weight Tying`, inicialización escalada y serialización atómica `.safetensors`.
3. Verificar matemáticamente invarianza causal estricta (`0.0`), paridad KV-cache, conteo exacto de parámetros, pérdida `ignore_index=-100`, gradientes y detección de corrupción SHA-256.
4. Ejecutar el micro-benchmark real en CPU (`EXP-04-20261128-001`) y redactar el Documento Obligatorio #5 (`ARQUITECTURA_MODELO_CIRYN_1.md`).

### 2. Actividades planificadas
- Act. 4.1 (Perfiles YAML), Act. 4.2 (Módulos `src/ciryn/model/*`), Act. 4.3 (Tests matemáticos `tests/test_model.py`), Act. 4.4 (Micro-benchmark CPU real + Documento #5 + cierre Regla 19). *(Exportación ONNX opcional omitida por Regla 14).*

### 3. Actividades realizadas (con evidencia verificada)
- **Perfiles añadidos:** `configs/model/plus_19m.yaml` y `configs/model/exp_42m.yaml` (sumados a `micro_7m.yaml` y `small_10m.yaml`).
- **Paquete `src/ciryn/model/`:** `norm.py`, `rope.py`, `attention.py`, `ffn.py`, `transformer.py`, `__init__.py` (cero dependencias de Hugging Face `transformers`).
- **Tests matemáticos (`tests/test_model.py`):** 11 pruebas parametrizadas cubriendo los 4 perfiles, MHA y GQA, invarianza causal `0.0`, KV-cache incremental y por bloques, Weight Tying + `.safetensors` y gradientes.
- **Micro-benchmark real (`EXP-04-20261128-001`):** ejecutado vía `scripts/benchmark_model.py` sobre `Micro` y `Small` (`B=2` vs `B=4`, `threads=3` vs `4`) y guardado en `experiments/EXP-04-20261128-001/summary.json`.
- **Documentación:** Creado `ARQUITECTURA_MODELO_CIRYN_1.md` (#5), actualizados `PLAN_DE_PRUEBAS.md`, `REGISTRO_EXPERIMENTOS.md`, `CHANGELOG_Y_VERSIONADO.md`, `AGENTS.md` y este informe.

### 4. Actividades que no se realizaron
- Exportación ONNX experimental (opcional en `PLAN_FASE_04`, omitida explícitamente bajo Regla 14 con autorización humana para no agregar dependencias externas innecesarias).

### 5. Funcionalidades implementadas
- `RMSNorm` FP32 estable, `RotaryEmbedding` con buffers no persistentes y guarda de `max_seq_len`, `CausalSelfAttention` con `enable_gqa=True` nativo en CPU y 3 regímenes exactos de máscara causal, `SwiGLU`, `TransformerBlock`, `CIRYNTransformer` con inicialización residual escalada $0.02/\sqrt{2L}$, `count_parameters()`, pérdida Cross-Entropy con `ignore_index=-100`, y `save_safetensors`/`load_safetensors` atómicos con SHA-256 y Weight Tying sin duplicación.

### 6. Cambios realizados
- Creación de `configs/model/plus_19m.yaml`, `exp_42m.yaml`, `src/ciryn/model/*`, `scripts/benchmark_model.py`, `tests/test_model.py`, `experiments/EXP-04-20261128-001/summary.json` y documentación de Fase 04.

### 7. Problemas y errores encontrados
- Ninguna incidencia arquitectónica ni fallo de pruebas matemáticas.
- Dos correcciones menores detectadas por verificación estática antes de tests: 1 línea de 102 chars en docstring de `transformer.py` (`ruff`) y 1 anotación explícita `out: Tensor` en `ffn.py` (`mypy --disallow-untyped-defs`).

### 8. Causas de los problemas
- Reglas estrictas de estilo (`line-length = 100`) y tipado estricto (`no-any-return` de `mypy` con stubs de `nn.Module`).

### 9. Soluciones aplicadas
- Corregidos inmediatamente antes de la ejecución de `pytest` y del micro-benchmark.

### 10. Problemas que permanecen sin resolver
- Ninguno.

### 11. Pruebas ejecutadas
1. `uv run ruff check src tests scripts`: **`All checks passed!`**.
2. `uv run mypy src`: **`Success: no issues found in 30 source files`**.
3. `uv run pytest -v`: **`40 passed in 7.53s`** (`test_config.py`: 5, `test_data_pipeline.py`: 7, `test_environment.py`: 13, `test_model.py`: 11, `test_tokenizer.py`: 4).
4. `uv run python scripts/benchmark_model.py --experiment-id EXP-04-20261128-001`: exit `0`.

### 12. Resultados obtenidos (medidos)
- Conteos exactos verificados: `Micro = 7,407,872`, `Small = 10,621,184`, `Plus = 18,880,896`, `Exp = 42,217,984`.
- **`CIRYN-1-Small` (`B=2, T=512, 4 hilos`):** `517.3 ms/paso`, **`1,979.5 tokens/s`**, **`151.06 GFLOP/s` efectivos**, **`744.9 MB` RSS** (vs `B=4, 4 hilos`: `1,621.4 tok/s` y `1,088.2 MB` RSS).
- **`CIRYN-1-Micro` (`B=4, T=256, 4 hilos`):** `382.0 ms/paso`, **`2,680.3 tokens/s`**, `127.57 GFLOP/s`, `467.8 MB` RSS.

### 13. Resultados esperados que no se alcanzaron
- Ninguno; el rendimiento real medido (`151.06 GFLOP/s` en `Small B=2`) superó incluso el rango conservador inicial estimado en Fase 0 (`45–105 GFLOP/s`).

### 14. Decisiones técnicas tomadas
- Usar `F.scaled_dot_product_attention(..., enable_gqa=...)` nativo de PyTorch `2.9.1+cpu` con 3 regímenes explícitos de máscara causal (`R4.1`).
- Omitir `lm_head.weight` en `.safetensors` cuando `tie_word_embeddings=True` y re-enlazarlo al cargar (`R4.2`).
- Adoptar `micro_batch = 2` (con `grad_accum = 32`) como candidato principal para `CIRYN-1-Small` en Fase 05 basándose en la ventaja medida de +22% velocidad y -343 MB RAM.

### 15. Desviaciones respecto al plan original
- Ninguna desviación negativa; se documentó la omisión deliberada de la tarea opcional ONNX (Regla 14).

### 16. Recursos utilizados
- Ejecución local CPU de `< 1 minuto` para pruebas + micro-benchmark; pico RAM `1,088.2 MB` RSS (en `B=4`) y `744.9 MB` RSS (en `B=2`, muy por debajo del tope de `3.0 GB`); cero descargas adicionales.

### 17. Conclusiones de la fase
- La arquitectura `CIRYNTransformer` está implementada desde cero, matemáticamente verificada en todas sus propiedades críticas (causalidad estricta, KV-cache, GQA, Weight Tying, gradientes, `.safetensors`) y demostró un rendimiento real excelente en el Intel Core i5-1135G7.

### 18. Recomendaciones para la siguiente fase (Fase 05 — Primer Entrenamiento)
- Implementar `src/ciryn/training/` (`MemmapDataset`, `AdamW` con exclusión 1D de `weight_decay`, Cosine Warmup, `grad_accum=32` con `B=2`, checkpointing atómico + reanudación exacta + `SIGINT`), validar overfit y corrida humo `Micro` (5M–10M tokens) y medir el paso completo **con AdamW + `dataset_v1`** en `Small` para calibrar el calendario de sesiones de la Fase 06.

---

## Parte B — Resumen de Cierre para Aprobación Humana (Regla 5)

| Elemento (Regla 5) | Estado verificado |
| :--- | :--- |
| **Qué se terminó** | Perfiles `plus_19m.yaml` y `exp_42m.yaml`, paquete `src/ciryn/model/` completo en PyTorch puro, `tests/test_model.py` (11 pruebas), `scripts/benchmark_model.py`, `EXP-04-20261128-001`, Documento #5 (`ARQUITECTURA_MODELO_CIRYN_1.md`), actualización de docs y `AGENTS.md`. |
| **Qué quedó pendiente** | Nada pendiente de Fase 04. |
| **Qué pruebas se superaron** | `pytest -v` (**`40 passed in 7.53s`**), `ruff check` (`0` errores), `mypy src` (`0` errores en 30 archivos), `benchmark_model.py` (`exit 0`). |
| **Qué errores se encontraron** | 0 incidencias operativas; 2 ajustes menores de estilo/tipado (`ruff`/`mypy`) resueltos antes de ejecutar tests. |
| **Qué cambios se hicieron** | Nuevo paquete `ciryn.model`, 2 perfiles GQA, tests matemáticos, micro-benchmark CPU y docs de Fase 04. |
| **Qué commits se generaron** | Commits atómicos de Fase 04 (`feat(config)`, `feat(model)`, `test(model)`, `experiment(phase-04)`, `docs(phase-04)`) registrados en `git log`. |
| **Estado de GitHub** | **Sincronizado y verificado** en `https://github.com/eduardoevz/CIRYN-1` (rama `main`). |
| **Estado de la documentación** | Actualizada al 100% (`ARQUITECTURA_MODELO_CIRYN_1.md`, `PLAN_DE_PRUEBAS.md`, `REGISTRO_EXPERIMENTOS.md`, `CHANGELOG`, `AGENTS.md` e informe de cierre). |
| **Cumplimiento de criterios de aceptación** | **100% cumplido** (conteo exacto en 4 perfiles, causalidad `0.0`, paridad KV-cache, RAM `744.9 MB <= 3.0 GB`, `40/40` tests). |
| **Riesgos para Fase 05** | Sobrecarga real de `AdamW` en CPU y consistencia exacta de RNG/optimizador al reanudar checkpoints tras pausa `SIGINT` (`R5.2`, `R5.3`). |

---

**Acción actual:** Ejecución detenida conforme a la **Regla 5**. Se espera confirmación y **aprobación humana explícita** para iniciar la **Fase 05 — Primer Entrenamiento y Calibración CPU**.
