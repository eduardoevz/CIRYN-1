# INFORME DE CIERRE DE FASE — FASE 05: PRIMER ENTRENAMIENTO Y CALIBRACIÓN REAL CPU
## CIRYN-1 — `Documentacion/09_Informes_de_Fases/`

- **Fecha de cierre:** 2026-11-28
- **Versión alcanzada:** `0.5.0-train`
- **Gobernanza:** Cumplimiento estricto de las 20 reglas de `AGENTS.md` (Regla 1: 18 apartados; Regla 4: sincronización GitHub; Regla 5: 10 apartados y parada obligatoria; Regla 16: integridad epistémica; Regla 18: respaldo externo; Regla 19: proceso de cierre de 13 pasos).
- **Estado de autorización:** **PENDIENTE DE APROBACIÓN HUMANA EXPLÍCITA PARA INICIAR FASE 06 (Pretraining del Modelo Base).**

---

## Parte I — Informe Normativo de los 18 Apartados (Regla 1)

### 1. Objetivos establecidos
1. Implementar el paquete completo `src/ciryn/training/` (`MemmapDataset uint16`, `AdamW` con exclusión de `weight_decay` en 1D y deduplicación Weight Tying, Cosine Warmup LR, acumulación de gradientes, recorte L2, checkpointing atómico dual con SHA-256 y rotación, parada segura `SIGINT` y topes de sesión).
2. Implementar el registrador de experimentos reproducible (`ExperimentTracker` en `experiments/<EXP-ID>/`) y las CLIs `scripts/train.py` y `scripts/benchmark_training.py`.
3. Validar el motor mediante pruebas matemáticas y de integración (`tests/test_training.py`: overfit controlado, equivalencia `grad_accum`, reanudación exacta bit-a-bit, detección de corrupción de 1 byte y rotación protegiendo `best/`).
4. Ejecutar el primer entrenamiento de humo real en `CIRYN-1-Micro` (**`EXP-05-HUMO-MICRO`**, volumen aprobado de **5M tokens** sobre `dataset_v1`) verificando descenso sostenido en `val_es` y `val_en` y reanudación en vivo.
5. Ejecutar la calibración real de ciclo completo con `AdamW` + `memmap` + E/S de checkpoint en `CIRYN-1-Small` (**`EXP-05-BENCH-SMALL`**) y actualizar el Estudio de Viabilidad (#4) junto con los documentos obligatorios #8, #9, #10, #17 y #19.

### 2. Actividades planificadas
- **Act. 5.1:** Esquemas `TrainConfig`, perfiles YAML y motor `src/ciryn/training/` + CLIs.
- **Act. 5.2:** Suite de integración `tests/test_training.py`, ampliación de `test_config.py` / `test_environment.py`, verificación `ruff` + `mypy` + `pytest`.
- **Act. 5.3:** Experimentos reales `EXP-05-BENCH-SMALL` (calibración completa CPU + E/S checkpoint) y `EXP-05-HUMO-MICRO` (`5.005M` tokens en 2 sesiones reanudadas).
- **Act. 5.4:** Prueba verificada de respaldo en Google Drive (`06_Experiment_Archives/EXP-05-HUMO-MICRO/`), redacción de documentos #8, #9, #10, #17, actualización de #4, #14, #19, #20, `AGENTS.md`, commits atómicos, push y cierre.

### 3. Actividades realizadas
- **100% de las actividades obligatorias (Act. 5.1, 5.2, 5.3 y 5.4)** completadas y verificadas con evidencia ejecutada.
- Adicionalmente, se ejecutó **`EXP-05-HUMO-MICRO`** dividido intencionalmente en **Sesión 1 (`0 → 150` con `--max-session-steps 150`)** + **Sesión 2 (`150 → 611` con `--resume latest`)** para demostrar en producción la parada segura, verificación SHA-256, reanudación sin pérdida y rotación `keep_last_k=3`.
- Se validó de punta a punta el respaldo de checkpoints en Google Drive subiendo `best/model.safetensors`, `best/checksums.json` y `summary.json` de `EXP-05-HUMO-MICRO` a `CIRYN-1-Backups/06_Experiment_Archives/EXP-05-HUMO-MICRO/`, manteniendo `03_Checkpoints_Pretraining/` limpio para los hitos oficiales de la Fase 06.

### 4. Actividades no realizadas (y justificación)
- **Exportación a TensorBoard (opcional en `PLAN_FASE_05`):** Omitida deliberadamente conforme al plan aprobado y la Regla 14 para evitar dependencias pesadas y consumo extra de RAM; `metrics.jsonl` + `summary.json` cubren toda la observabilidad requerida con sobrecarga casi nula.

### 5. Funcionalidades implementadas
- `TrainConfig` + validación cruzada `training.seq_len <= model.max_seq_len` en `src/ciryn/config/schema.py`.
- `configs/train/smoke_micro.yaml` (`5,005,312` tokens, `Micro`) y `configs/train/bench_small.yaml` (`32,768` tok/paso, `Small`).
- `src/ciryn/training/dataset.py`: `MemmapDataset` (`np.memmap uint16`, lotes contiguos `int64`, iterador determinista de validación y cierre explícito de descriptor `_mmap` en Windows).
- `src/ciryn/training/optim.py`: `collect_unique_trainable_params`, `build_adamw_optimizer` (decay 2D / sin decay 1D `RMSNorm`, deduplicación por `data_ptr()`), `compute_cosine_warmup_lr`, `set_optimizer_lr`.
- `src/ciryn/training/checkpoint.py`: guardado atómico dual (`model.safetensors` + `trainer_state.pt` con momentos `AdamW` y 4 estados RNG + `config_resolved.json` + `checksums.json`), intercambio de directorio seguro para Windows/NTFS, puntero atómico `latest_checkpoint.txt`, `verify_checkpoint_integrity`, `resolve_checkpoint_path` y `prune_old_checkpoints` protegiendo `best/` y `milestone_steps`.
- `src/ciryn/training/tracker.py`: `ExperimentTracker` con `config_resolved.json`, `git_commit.txt`, `hardware_snapshot.json`, `metrics.jsonl` (flush inmediato) y `summary.json` atómico.
- `src/ciryn/training/trainer.py`: `CIRYNTrainer`, `evaluate_split`, `generate_greedy_sample` (con KV-cache), guardas anti-NaN/Inf, monitoreo `psutil` RSS, captura `SIGINT`/`SIGTERM`, recuperación automática de `initial_eval` tras reanudación.
- CLIs `scripts/train.py` y `scripts/benchmark_training.py`.

### 6. Cambios realizados
- **Archivos creados (código y config):** `configs/train/smoke_micro.yaml`, `configs/train/bench_small.yaml`, `src/ciryn/training/{dataset,optim,checkpoint,tracker,trainer}.py`, `scripts/train.py`, `scripts/benchmark_training.py`, `tests/test_training.py`.
- **Archivos modificados (código y tests):** `src/ciryn/config/{schema,__init__}.py`, `src/ciryn/training/__init__.py`, `tests/test_config.py`, `tests/test_environment.py`.
- **Registros de experimentos (Git):** `experiments/EXP-05-BENCH-SMALL/*` (5 archivos) y `experiments/EXP-05-HUMO-MICRO/*` (5 archivos).
- **Documentación creada/actualizada:** `ESPECIFICACION_ENTRENAMIENTO.md` (#8), `DISENO_PIPELINE_ENTRENAMIENTO.md` (#9), `ESTRATEGIA_EXPERIMENTACION.md` (#10), `MANUAL_ENTRENAMIENTO.md` (#17), `ESTUDIO_DE_VIABILIDAD_Y_HARDWARE.md` (#4), `PLAN_DE_PRUEBAS.md` (#14), `REGISTRO_EXPERIMENTOS.md` (#19), `CHANGELOG_Y_VERSIONADO.md` (#20), `AGENTS.md` y este informe.

### 7. Problemas y errores encontrados
1. **Primera corrida de `tests/test_training.py` (desarrollo interno, resuelto antes de experimentos):** 3 tests auxiliares fallaron por pasar `vocab_size=128, max_seq_len=16` al helper `_tiny_model_config()`, incumpliendo los límites mínimos de `ModelConfig` (`vocab_size >= 256, max_seq_len >= 32`), y 1 línea superó 100 caracteres en `ruff`.
2. **Sintaxis de shell PowerShell 5.1:** El operador `&&` no es válido en Windows PowerShell 5.1 al encadenar commits; se reemplazó por `; if ($LASTEXITCODE -ne 0) { exit 1 }`.
3. **Límite momentáneo de tasa (HTTP 403 `rateLimitExceeded`) de Google Drive API:** Tras subir 3 archivos consecutivos en la misma ventana de 1 minuto, `gdrive readonly ls` recibió un 403 transitorio; al reintentar segundos después devolvió el listado íntegro de los 3 archivos subidos.
4. *(Sin incidencias de gravedad media/alta en entrenamiento, datos ni arquitectura; 0 NaN, 0 OOM, 0 corrupción de checkpoints.)*

### 8. Causas
1. Validación estricta de Pydantic v2 en `ModelConfig` funcionando como estaba diseñada.
2. Diferencia entre PowerShell 5.1 (incluido en Windows 11) y PowerShell 7+.
3. Cuota de solicitudes por minuto del cliente OAuth de `drive.googleapis.com` tras ráfaga inmediata de `mkdir` + 3 `upload` + `ls`.

### 9. Soluciones aplicadas
1. Se actualizó `_tiny_model_config(vocab_size=256, max_seq_len=32)` y se partió la línea larga en `tests/test_training.py`; inmediatamente pasaron `49/49` tests, `ruff` (`0`) y `mypy` (`0` en 35 archivos).
2. Se ejecutaron los commits con control explícito de `$LASTEXITCODE` en PowerShell 5.1.
3. Se re-ejecutó `gdrive readonly ls 1BetcjSlr_ssnpdYFjbG24R2H5j3JbBvt` confirmando la presencia e integridad de los 3 archivos (`model.safetensors` 28.3 MB, `checksums.json` 281 B, `summary.json` 2.3 KB).

### 10. Problemas sin resolver
- **Ninguno bloqueante.** Se conserva sin tocar el archivo `Fases de implementacion/00_Plan_Maestro/PLAN_MAESTRO_CIRYN_1.md` (modificación externa previa de formato de tabla del editor del usuario, respetada por Regla 2).

### 11. Pruebas ejecutadas
1. `uv run ruff check src tests scripts` → **`All checks passed!`** (`0` errores).
2. `uv run mypy src` → **`Success: no issues found in 35 source files`** (`0` errores).
3. `uv run pytest -v` → **`49 passed in 9.41s`** (incluyendo los 8 casos nuevos de `tests/test_training.py`, los nuevos casos de `TrainConfig` en `tests/test_config.py` y las nuevas verificaciones `.gitignore` en `tests/test_environment.py`).
4. Verificación real de `.gitignore`: `git check-ignore -v` confirmó exclusión de `/checkpoints/` y `/logs/`.
5. Verificación real en vivo sobre `dataset_v1`: `EXP-05-BENCH-SMALL` (5 configuraciones + E/S de checkpoint `Small`) y `EXP-05-HUMO-MICRO` (2 sesiones con `--max-session-steps 150` y `--resume latest` hasta 611 pasos).
6. Verificación de respaldo externo en Google Drive (`gdrive readonly ls 1BetcjSlr_ssnpdYFjbG24R2H5j3JbBvt`).

### 12. Resultados obtenidos **[HECHO MEDIDO]**
- **`EXP-05-BENCH-SMALL` (`CIRYN-1-Small` 10.62M, `B=2, T=512, grad_accum=32, 4 hilos`, con `AdamW` + `memmap` real):**
  - Throughput: **`1,525.18 tok/s`** (**`116.39 GFLOP/s`** efectivos) — superior tanto a `B=4` (`1,483.07 tok/s`, `1,245.0 MB` RSS) como a `3 hilos` (`1,309.46 tok/s`, `868.3 MB` RSS).
  - Memoria RSS pico: **`977.34 MB`** (< 1 GB frente al límite de `3.0 GB`).
  - Checkpoint real `CIRYN-1-Small`: **`121.63 MB`** (`0.297 s` guardado atómico + SHA-256; `0.440 s` verificación + carga).
  - **Pronóstico calibrado Fase 06 (`CIRYN-1-Small` +5% eval/ckpt):** **`19.12 h`** (100M tokens / Alpha; rango prudente `19.1–22.0 h`), **`40.54 h`** (212M tokens Chinchilla / Beta; rango prudente `40.5–46.0 h`), **`43.99 h`** (230M tokens / 1 época).
- **`EXP-05-HUMO-MICRO` (`CIRYN-1-Micro` 7.41M, `5,005,312` tokens, `611` pasos en 2 sesiones reanudadas):**
  - `val_es`: **`9.7513 → 5.7943`** (PPL **`17,177.2 → 328.4`**, mejora **52.3×**).
  - `val_en`: **`9.7630 → 6.0604`** (PPL **`17,377.9 → 428.6`**, mejora **40.5×**).
  - `val_mean`: **`9.7571 → 5.9274`** (PPL **`17,277.3 → 375.2`**); `train_loss`: `9.7517 → 5.8207`.
  - Velocidad sostenida: **`2,589.14 tok/s`** acumulados (`2,665.90 tok/s` durante los 24.7 min continuos de Sesión 2), **`32.22 min`** de entrenamiento neto (`~33.7 min` reloj), pico **`915.18 MB` RSS**, `0` NaN/Inf.
  - Muestras diagnósticas greedy (Regla 16): palabras válidas, acentos (`años`) y separación idiomática correcta en ES y EN, con repetición léxica propia de un modelo base de solo 5M tokens.

### 13. Resultados esperados no alcanzados
- **Ninguno.** Todas las métricas reales superaron o igualaron los objetivos establecidos (en especial el rendimiento `116.4 GFLOP/s` en `Small` con `AdamW`, por encima del tope teórico estimado inicialmente de `105 GFLOP/s` en Fase 0, y la estabilidad térmica sostenida durante 33+ minutos continuos).

### 14. Decisiones técnicas tomadas
1. **Confirmar `B=2, T=512, grad_accum=32, 4 hilos` (`32,768` tok/paso) como perfil oficial Fase 06 para `CIRYN-1-Small`:** gana en velocidad y ahorra ~268 MB de RAM frente a `B=4`, y amortiza `AdamW.step()` 4× mejor que `accum=8`.
2. **Intercambio atómico de directorios compatible con Windows/NTFS (`_atomic_swap_dir`) + `latest_checkpoint.txt`:** garantiza atomicidad real al sobrescribir `best/` sin `PermissionError` en Windows.
3. **Respaldo de verificación en `06_Experiment_Archives/EXP-05-HUMO-MICRO/`:** valida el flujo Drive de Regla 18 antes de arriesgar entrenamientos de 20–40 h en Fase 06, manteniendo `03_Checkpoints_Pretraining/` reservado exclusivamente para los hitos oficiales de `CIRYN-1-Small`.

### 15. Desviaciones del plan
- **Desviación menor aprobada por el usuario:** Se ejecutó `EXP-05-HUMO-MICRO` con **5.005M tokens** (`611` pasos, extremo inferior aprobado del rango `5M–10M` de `PLAN_FASE_05`) dividido en 2 sesiones consecutivas (`150` + `461` pasos) para validar reanudación en vivo. No impacta negativamente ningún criterio de aceptación.

### 16. Recursos utilizados
- **Hardware:** Dell Inspiron 15 3520 (Intel Core i5-1135G7 4C/8T, 16 GB DDR4-3200, Windows 11 x64, CPU FP32 + AVX-512).
- **Cómputo real empleado:** `~5.6 min` (`EXP-05-BENCH-SMALL`) + `~33.7 min` (`EXP-05-HUMO-MICRO`) + `9.4 s` (`pytest`) ≈ **`~40 minutos`** totales.
- **Disco local (`checkpoints/`, gitignored):** `~339 MB` (`best/` + `step_00000450/600/611` a `84.83 MB` c/u).
- **Google Drive (`06_Experiment_Archives/EXP-05-HUMO-MICRO/`):** `28.3 MB` (`0.0005%` de la cuota de 5 TB).
- **Dependencias nuevas instaladas:** **0** (100% sobre el entorno congelado de Fases 01–02).

### 17. Conclusiones
El motor de entrenamiento propio de **CIRYN-1** está completo, probado matemáticamente y validado en corridas reales sobre `dataset_v1`. Las mediciones demuestran que entrenar **`CIRYN-1-Small` (10.62M)** localmente en CPU hasta el Hito Alpha (**100M tokens**, `~19–22 h`) y hasta el óptimo Chinchilla (**212M tokens**, `~40.5–46 h`) es técnicamente viable, térmicamente estable y seguro en RAM (`< 1 GB` RSS frente al tope de `3 GB`), con reanudación exacta bit-a-bit y respaldo externo comprobado.

### 18. Recomendaciones para la Fase 06 (Pretraining)
1. Crear `configs/train/pretrain_small_v1.yaml` basado en el perfil ganador (`B=2, T=512, grad_accum=32`, `32,768` tok/paso, `4` hilos, `max_steps=6470` para `212.01M` tokens, `lr_max=6e-4`, `lr_min=6e-5`, `warmup_steps=320`).
2. Planificar sesiones cómodas de **2 a 4 horas** (`--max-session-minutes 180` o `240`) con hitos protegidos en `25M` (`step 763`), `50M` (`step 1526`), **`100M` (`step 3052`, puerta Alpha)**, `150M` (`step 4578`) y **`212M` (`step 6470`, óptimo Chinchilla / Beta)**.
3. Respaldar en Google Drive (`03_Checkpoints_Pretraining/`) cada hito principal (`50M`, `100M`, `150M`, `212M` + `best/`) inmediatamente al alcanzarlo (Regla 18).
4. En el plan de Fase 06, confirmar explícitamente con el usuario si el primer objetivo inmediato será alcanzar primero el **Hito Alpha (100M tokens, ~19–22 h)** para evaluarlo formalmente o ir directo a **212M tokens (~41–46 h)** en sesiones consecutivas.

---

## Parte II — Resumen Ejecutivo de los 10 Puntos de Aprobación (Regla 5)

1. **Qué se terminó:** Paquete completo `src/ciryn/training/`, `TrainConfig`, perfiles YAML, `scripts/train.py`, `scripts/benchmark_training.py`, suite `tests/test_training.py`, calibración real `EXP-05-BENCH-SMALL`, corrida real `EXP-05-HUMO-MICRO` (5.005M tokens con reanudación en vivo), respaldo de verificación en Google Drive y toda la documentación obligatoria de Fase 05 (#8, #9, #10, #17, actualización #4, #14, #19, #20, `AGENTS.md`).
2. **Qué quedó pendiente:** Ningún entregable obligatorio de Fase 05. Opcionalmente omitida la exportación a TensorBoard (Regla 14). La Fase 06 (Pretraining formal de `CIRYN-1-Small`) queda pendiente de aprobación humana explícita.
3. **Pruebas superadas:** `uv run pytest -v` = **`49/49 passed (9.41s)`**; `uv run ruff check src tests scripts` = **`0` errores**; `uv run mypy src` = **`0` errores en 35 archivos**; reanudación en vivo paso `150 → 611` y rotación `keep_last_k=3` verificadas en `EXP-05-HUMO-MICRO`.
4. **Errores encontrados:** 3 errores iniciales de test por cotas Pydantic en helper de prueba + 1 línea >100 chars (corregidos antes de correr experimentos), sintaxis `&&` de PowerShell 5.1 (adaptada), y 403 transitorio por tasa en `gdrive ls` (resuelto al reintentar). **0 errores** durante `EXP-05-BENCH-SMALL` y `EXP-05-HUMO-MICRO`.
5. **Cambios hechos:** Motor `ciryn.training` (5 módulos), CLIs de entrenamiento/benchmark, `TrainConfig`, 2 YAMLs, 8 nuevos tests de entrenamiento + 2 ampliaciones de regresión, 2 carpetas en `experiments/` y 10 documentos creados/actualizados.
6. **Commits generados (Conventional Commits atómicos):**
   - `026e9b9` — `feat(training): implement CPU autoregressive trainer, memmap dataset, AdamW optim and atomic checkpointing`
   - `91b7c89` — `test(training): add unit and integration suite for overfit, grad_accum, exact resume and corruption detection`
   - `fcf77b1` — `experiment(phase-05): record EXP-05-BENCH-SMALL full-loop calibration and EXP-05-HUMO-MICRO 5M smoke run`
   - *(Commit final de documentación Fase 05 + este informe, registrado en el push verificado de esta entrega.)*
7. **Estado de GitHub:** Sincronizado en `https://github.com/eduardoevz/CIRYN-1` (`main`), verificado con `git push` y `git ls-remote origin heads/main`; `/checkpoints/`, `/logs/` y `/data/` confirmados 100% excluidos por `.gitignore`.
8. **Estado de documentación:** Completa y consistente (`ESPECIFICACION_ENTRENAMIENTO.md` #8, `DISENO_PIPELINE_ENTRENAMIENTO.md` #9, `ESTRATEGIA_EXPERIMENTACION.md` #10, `MANUAL_ENTRENAMIENTO.md` #17, actualización #4, #14, #19, #20, `AGENTS.md` [`15,721` B < `24,000` B] e `INFORME_CIERRE_FASE_05.md`).
9. **Cumplimiento de criterios de aceptación (`PLAN_FASE_05` §14):** **4/4 cumplidos al 100%** (tests de integración + paridad resume, humo `EXP-05-HUMO-MICRO` sin NaN/OOM con descenso medido en `val_es`/`val_en`, calibración real `CIRYN-1-Small` con RAM ≤ 3.0 GB y recalibración #4, documentación sincronizada en GitHub).
10. **Riesgos para la Fase 06:**
    - Duración acumulada de 19–46 h en CPU portátil (mitigado por sesiones de 2–4 h con `--max-session-minutes`, reanudación exacta `--resume latest` y fallback térmico `--threads 3`).
    - Posible fatiga o pérdida de disco local durante días de pretraining (mitigado por respaldo obligatorio en Google Drive `03_Checkpoints_Pretraining/` en cada hito).
    - Posible estancamiento de pérdida en tramos tardíos de `CIRYN-1-Small` (mitigado por monitoreo cada 250 pasos en `val_es`/`val_en` y registro científico por `EXP-ID`).
