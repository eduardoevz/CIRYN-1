# PLAN DE IMPLEMENTACIÓN — FASE 05: PRIMER ENTRENAMIENTO
## CIRYN-1 — `Fases de implementacion/05_Primer_Entrenamiento/`

- **Estado:** Plan preliminar elaborado en Fase 0 (NO iniciar sin aprobación humana — Regla 5 y Regla 20)

---

## 1. Identificación y Nombre de la Fase
**FASE 05 — Motor de Entrenamiento, Pruebas de Humo y Calibración Real en CPU.**

## 2. Objetivo General
Implementar el sistema completo de entrenamiento autoregresivo reproducible con checkpointing atómico, validarlo mediante experimentos pequeños controlados (overfit + corrida de humo en `CIRYN-1-Micro`), y medir el rendimiento real en CPU de `CIRYN-1-Small` para calibrar con precisión el plan de la Fase 06.

## 3. Objetivos Específicos
1. Implementar `src/ciryn/training/` (Dataset `memmap`, `AdamW` con exclusión de weight decay en 1D, Cosine Warmup LR, gradient accumulation, gradient clipping, checkpointing atómico y reanudación exacta).
2. Implementar el registrador de experimentos local (JSONL + `config_resolved.yaml` + snapshot de hardware y commit Git).
3. Validar convergencia real mediante test de sobreajuste (overfit controlado sobre un mini-lote).
4. Ejecutar un primer entrenamiento de humo (`EXP-05-...`) de 5M–10M tokens en `CIRYN-1-Micro` verificando descenso sostenido de pérdida en `val_es` y `val_en`.
5. Ejecutar un benchmark real cronometrado (100–200 pasos) en `CIRYN-1-Small` para actualizar el Estudio de Viabilidad (#4) con mediciones reales y producir los documentos #8, #9, #10, #17 y #19.

## 4. Alcance
- **Obligatorio:** Motor `ciryn.training`, scripts de entrenamiento/reanudación, tests de integración (overfit, resume idéntico, `grad_accum`), experimento humo `Micro`, benchmark medido `Small`, documentación de entrenamiento y experimentos.
- **Opcional:** Exportación ligera de métricas a TensorBoard local (si no incrementa complejidad ni RAM).
- **Fuera de alcance:** Pretraining completo de cientos de millones de tokens (Fase 06) o ajuste conversacional SFT (Fase 08).

## 5. Actividades, 6. Tareas y 7. Subtareas
- **Act. 5.1 — Implementación del motor de entrenamiento (Obligatoria)**
  - **T5.1.1:** Implementar `dataset.py` (lectura aleatoria/secuencial determinista sobre `np.memmap uint16` con ventanas de longitud `T+1`).
  - **T5.1.2:** Implementar `optim.py` (agrupación de parámetros 2D con `weight_decay` vs 1D sin decay; Cosine Warmup scheduler).
  - **T5.1.3:** Implementar `checkpoint.py` (guardado atómico `.tmp → SHA-256 → os.replace` de `model.safetensors`, `trainer_state.pt`, `config.yaml`, `checksums.json`, retención rotativa y detección de corrupción).
  - **T5.1.4:** Implementar `trainer.py` (loop con `grad_accum`, `clip_grad_norm_`, evaluación periódica en `val_es`/`val_en`, control de RAM con `psutil`, manejador `SIGINT` y tope de pasos/minutos por sesión).
- **Act. 5.2 — Pruebas de integración del entrenador (Obligatoria)**
  - **T5.2.1:** Test de overfit en 1–4 batches (`loss` inicial ~9.70 baja a <0.5).
  - **T5.2.2:** Test de equivalencia de `grad_accum` (batch 4×1 == batch 2×2 dentro de tolerancia FP32).
  - **T5.2.3:** Test de **reanudación exacta**: entrenar 10 pasos continuos vs 5 pasos + guardar + recargar + 5 pasos produce pérdidas y pesos idénticos.
  - **T5.2.4:** Test de detección de checkpoint corrupto (alterar 1 byte dispara alerta verificada).
- **Act. 5.3 — Experimento de humo y calibración CPU (Obligatoria)**
  - **T5.3.1:** Correr `EXP-05-HUMO-MICRO` (5M–10M tokens reales en `CIRYN-1-Micro`, ~1–2.5 h) y analizar curvas `train_loss`, `val_es`, `val_en` y muestras de texto crudas.
  - **T5.3.2:** Correr `EXP-05-BENCH-SMALL` (calibración controlada en `CIRYN-1-Small`, probando `threads=3` vs `4`, `B=2` vs `4`, midiendo tokens/s reales, RAM pico y temperatura/estabilidad).
  - **T5.3.3:** Recalibrar la estimación de horas reales para Fase 06 y actualizar `ESTUDIO_DE_VIABILIDAD_Y_HARDWARE.md`.
- **Act. 5.4 — Documentación obligatoria de fase (Obligatoria)**
  - **T5.4.1:** Crear `ESPECIFICACION_ENTRENAMIENTO.md` (#8), `DISENO_PIPELINE_ENTRENAMIENTO.md` (#9), `ESTRATEGIA_EXPERIMENTACION.md` (#10), `MANUAL_ENTRENAMIENTO.md` (#17), `REGISTRO_EXPERIMENTOS.md` (#19) e informe de cierre.

## 8. Dependencias
- Cierre y aprobación de **Fase 03** (`data/tokenized/v1/*.bin`) y **Fase 04** (`CIRYNTransformer` validado).

## 9. Orden de Ejecución
`Act. 5.1 (Motor) → Act. 5.2 (Tests integración) → Act. 5.3 (Humo Micro + Bench Small) → Act. 5.4 (Docs y cierre Regla 19)`.

## 10. Tecnologías y Herramientas
PyTorch CPU, `numpy.memmap`, `safetensors`, `psutil`, `pytest`, JSONL/CSV logging.

## 11. Archivos y Módulos Involucrados
`configs/train/smoke_micro.yaml`, `configs/train/bench_small.yaml`, `src/ciryn/training/dataset.py`, `src/ciryn/training/optim.py`, `src/ciryn/training/checkpoint.py`, `src/ciryn/training/trainer.py`, `src/ciryn/training/tracker.py`, `scripts/train.py`, `tests/test_training.py`, documentos #8, #9, #10, #17, #19.

## 12. Estrategia de Implementación
Priorizar corrección y reanudación impecable antes que velocidad. Nunca correr más de 15 minutos sin validar que `SIGINT` y la rotación de checkpoints funcionan.

## 13. Pruebas Previstas
Tests unitarios e integración de `test_training.py` (overfit, `grad_accum`, resume exacto, detección de corrupción, control de semilla) + observación de curvas reales en `EXP-05-HUMO-MICRO`.

## 14. Criterios de Aceptación
1. Todos los tests de `tests/test_training.py` aprobados (incluyendo paridad exacta de resume).
2. `EXP-05-HUMO-MICRO` completa sin NaN/OOM y muestra descenso medido de `val_es` y `val_en` desde ~9.70.
3. Benchmark real de `CIRYN-1-Small` medido y documentado (tokens/s reales, RAM pico ≤ 3.0 GB, estimación actualizada de horas para Fase 06).
4. Documentos #8, #9, #10, #17, #19 e informe de cierre completos y sincronizados en GitHub.

## 15. Riesgos
- **R5.1:** Rendimiento medido en `Small` inferior al rango estimado (<40 GFLOP/s).
- **R5.2:** Picos de RAM por acumulación del grafo autograd o caché de Python.
- **R5.3:** Divergencia de pérdida por learning rate inicial alto.

## 16. Plan de Contingencia
- **Ante R5.1:** Evaluar en Fase 05 si la Fase 06 debe apuntar a 100M tokens en `Small`, usar `Micro` para el primer ciclo completo o planificar cómputo externo (decisión humana).
- **Ante R5.2:** Verificar uso estricto de `.item()` en logging, `optimizer.zero_grad(set_to_none=True)` y `B=2` con `grad_accum=32`.
- **Ante R5.3:** Reducir `lr_max` (de `6e-4` a `3e-4`) y ampliar warmup al 5%, registrando cada ajuste como experimento independiente (Regla 9).

## 17. Entregables
Paquete `ciryn.training`, `scripts/train.py`, `tests/test_training.py`, resultados registrados de `EXP-05-HUMO-MICRO` y `EXP-05-BENCH-SMALL`, documentos #8, #9, #10, #17, #19, actualización de #4 e informe de cierre.

## 18. Condiciones para Considerar Terminada la Fase
Cumplimiento de los 13 pasos de la **Regla 19**, entrega del pronóstico calibrado de Fase 06 y **aprobación humana explícita** para iniciar el pretraining formal.
