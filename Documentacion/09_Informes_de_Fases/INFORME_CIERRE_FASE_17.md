# INFORME DE CIERRE DE FASE 17 — ARQUITECTURA `CIRYN-1-Base-50M` Y MOTOR GPU (2× T4 EN KAGGLE)

- **Proyecto:** CIRYN-1, Hito 2 (`CIRYN-1-Base-50M`, `v0.2`)
- **Fase:** 17 — Perfil de 50 M, motor GPU con FP16 y DDP, prueba previa en Kaggle y ensayo B3
- **Responsable:** Hernán *(la Fase 18, de Owen, avanzó en paralelo en la misma rama)*
- **Plan:** [`PLAN_FASE_17_ARQUITECTURA_50M_MOTOR_GPU_COLAB.md`](../../Fases%20de%20implementacion/17_Arquitectura_50M_y_Motor_GPU_Colab/PLAN_FASE_17_ARQUITECTURA_50M_MOTOR_GPU_COLAB.md)
- **Fecha del informe:** 2026-12-20
- **Rama:** `features`. Este informe y sus documentos van en el commit `docs(phase-17): close Phase 17 with B3 evidence`.
- **Estado:** **CERRADA el 2026-12-20.** Los 6 criterios de aceptación se cumplen. El equipo aprobó los umbrales del criterio 6 y Hernán, responsable de la fase, autorizó el cierre ese mismo día (Regla 5).
- **Experimentos:** `EXP-17-PREVIA-KAGGLE-001`, `EXP-17-MOTOR-KAGGLE-001` y `EXP-17-BENCH-50M-GPU` ([`REGISTRO_EXPERIMENTOS.md`](../06_Registro_de_Experimentos/REGISTRO_EXPERIMENTOS.md)).
- **Incidencias:** `INC-026` a `INC-029` ([`REGISTRO_INCIDENCIAS_FASE_17.md`](../07_Registro_de_Incidencias/REGISTRO_INCIDENCIAS_FASE_17.md)).

---

## Parte I — Los 18 puntos de la Regla 1

### 1. Objetivos establecidos
Los seis objetivos específicos del plan (sección 3):
1. Perfil `configs/model/base_50m.yaml` con `50,675,200` parámetros exactos (`42,286,592` sin embeddings), `T = 1,024`, sin máscara de documento.
2. Esquema con dispositivo `cpu`/`cuda`/`auto` y precisión `float16` con `GradScaler`, sin romper la instalación local.
3. Entrenador con FP16 y `GradScaler` (`unscale_` antes del recorte), DDP solo en 2× T4 y telemetría de VRAM.
4. `MemmapDataset` con muestreo por época sin repetición, reparto entre GPU sin solapamiento y `pin_memory`.
5. Checkpoints `v2` con estado del `GradScaler`, RNG de CUDA y muestreo; rotación por debajo de `20 GB`; `--resume` desde una carpeta de solo lectura; respaldo triple.
6. Prueba previa en Kaggle (acuerdo 1) y ensayo B3 de 1 a 2 horas (acuerdo 12), midiendo velocidad, VRAM, disco, estabilidad y paridad entre CPU y GPU.

### 2. Actividades planificadas
- **Act. 17.1:** perfil de 50 M y esquema multidispositivo (`T17.1.1` a `T17.1.3`).
- **Act. 17.2:** muestreo por época, reparto entre GPU y `pin_memory` (`T17.2.1` a `T17.2.3`).
- **Act. 17.3:** DDP, FP16 con `GradScaler`, telemetría de VRAM, checkpoints `v2` y cargador de inferencia con CUDA (`T17.3.1` a `T17.3.5`).
- **Act. 17.4:** prueba previa (`T17.4.1`), ensayo B3 (`T17.4.2`) y registro (`T17.4.3`).

### 3. Actividades realizadas

| Tarea | Estado | Evidencia |
| :--- | :--- | :--- |
| `T17.1.1` Perfil de 50 M y sus pruebas | **Hecha** | `configs/model/base_50m.yaml`; `tests/test_model.py` comprueba conteo, causalidad y caché KV a `T = 1,024` (`857514f`) |
| `T17.1.2` Esquema | **Hecha** | `HardwareConfig` y `TrainConfig` en `src/ciryn/config/schema.py` (`da61b94`) |
| `T17.1.3` Instalación local intacta y comando de Kaggle | **Hecha** | `pyproject.toml` sin cambios; comando en la sección 9 de `MANUAL_INSTALACION.md` (`da61b94`, `615d64c`) |
| `T17.2.1` Muestreo por época | **Hecha** | `EpochWindowSampler` en `src/ciryn/training/dataset.py` |
| `T17.2.2` Reparto entre GPU | **Hecha** | Posiciones intercaladas por GPU; prueba de cobertura sin repetición |
| `T17.2.3` `pin_memory` | **Hecha** | `get_windows(..., pin_memory)` y copia `non_blocking` |
| `T17.3.1` DDP | **Hecha** | `src/ciryn/training/runtime.py` (`nccl` en GPU, `gloo` en CPU) |
| `T17.3.2` Bucle FP16 | **Hecha** | `_optimization_step` en `trainer.py`; prueba de orden de `unscale_` |
| `T17.3.3` Telemetría de VRAM | **Hecha** | `vram_per_rank` en `metrics.jsonl` y `summary.json` |
| `T17.3.4` Checkpoints `v2` | **Hecha** | `checkpoint.py`; lectura de `v1`; `--resume` desde carpeta de solo lectura |
| `T17.3.5` Inferencia en CUDA | **Hecha** | `loader.py` y `generator.py` (`4ab4506`) |
| `T17.4.1` Prueba previa en Kaggle | **Hecha** | `EXP-17-PREVIA-KAGGLE-001` y lectura desde `/kaggle/input/` en `EXP-17-MOTOR-KAGGLE-001` |
| `T17.4.2` Ensayo B3 | **Hecho** | `EXP-17-BENCH-50M-GPU`; copias en Kaggle, Hugging Face y Google Drive verificadas |
| `T17.4.3` Registro | **Hecho** | `REGISTRO_EXPERIMENTOS.md` y `experiments/EXP-17-*` |

### 4. Actividades no realizadas
- **Probar con datos reales.** `dataset_v2` todavía no existe (Fase 18), así que todas las corridas usaron textos públicos del repositorio.

### 5. Funcionalidades implementadas
- **Perfil `CIRYN-1-Base-50M`:** 15 capas, `d_model` 512, GQA 8/2, `d_ff` 1,408, `T` 1,024.
- **Atención GQA más rápida en la T4:** K y V se repiten antes de `scaled_dot_product_attention`; la caché guarda las cabezas sin repetir (`INC-026`).
- **`TrainingRuntime`:** dispositivo, FP16, rango y número de GPU; operaciones de suma, media y reunión entre procesos; RNG de CUDA y lectura de VRAM.
- **Entrenador:** FP16 con `GradScaler`, DDP con `no_sync`, decisión de parada común a todas las GPU, guardado solo en la GPU 0, métricas sin NaN y evaluación repartida entre GPU.
- **Datos:** `EpochWindowSampler` con estado serializable y error si se reanuda con otro corpus.
- **Checkpoints `ciryn_ckpt_v2`:** estado del `GradScaler` y del muestreo, pasos saltados y RNG de CUDA por GPU; `--resume` con una carpeta usa el último checkpoint.
- **`scripts/train.py`:** opciones `--checkpoint-root` y `--tokenized-dir`; el bloqueo y el log los maneja solo el proceso principal.
- **Inferencia:** `load_inference_bundle(device=...)`, con CPU por defecto; el generador mantiene los tensores en el dispositivo del modelo.
- **Receta `configs/train/pretrain_base_50m_gpu.yaml`:** decisión del equipo del 2026-12-20, detallada en la sección 7 de `ESPECIFICACION_ENTRENAMIENTO.md`.
- **Notebooks de Kaggle:** prueba previa, entrenador en dos ejecuciones y ensayo B3. El del B3 registra GPU y disco, compara generación en GPU y CPU y hace la copia en Hugging Face privado con verificación SHA-256.

### 6. Cambios realizados (commits en `features`)

| Commit | Mensaje | Archivos principales |
| :--- | :--- | :--- |
| `81fc3c2` | `experiment(kaggle): record 50M preflight on two T4 GPUs` | `experiments/EXP-17-PREVIA-KAGGLE-001/`, registro de experimentos |
| `1ba83fe` | `perf(model): repeat KV heads for faster GQA on T4` | `src/ciryn/model/attention.py`, `tests/test_model.py`, arquitectura |
| `da61b94` | `feat(training): add FP16 and two-GPU DDP training` | `schema.py`, `runtime.py`, `dataset.py`, `checkpoint.py`, `trainer.py`, `scripts/train.py`, `configs/`, `tests/test_training_gpu.py`, manuales, incidencias |
| `40adf20` | `experiment(kaggle): record GPU trainer runs on Kaggle` | `experiments/EXP-17-MOTOR-KAGGLE-001/`, registros |
| `4ab4506` | `feat(inference): load and generate on CUDA` | `loader.py`, `generator.py`, `tests/test_inference.py` |
| `857514f` | `test(model): check 50M causality and KV cache at 1024` | `tests/test_model.py` |
| `615d64c` | `docs(install): pin datasketch below 2.0 for Kaggle` | `MANUAL_INSTALACION.md`, incidencias |
| `56af6e3` | `experiment(kaggle): add B3 rehearsal notebook` | `experiments/EXP-17-BENCH-50M-GPU/ensayo_b3_kaggle.ipynb` |
| `786b442` | `build(training): set the 50M recipe for 1B tokens` | `pretrain_base_50m_gpu.yaml`, `tests/test_training_gpu.py`, `MANUAL_ENTRENAMIENTO.md` |
| `d36a1a0` | `experiment(kaggle): record B3 rehearsal on two T4 GPUs` | `experiments/EXP-17-BENCH-50M-GPU/`, registro de experimentos |

El commit de cierre, `docs(phase-17): close Phase 17 with B3 evidence`, añade este informe, la sección 7 de `ESPECIFICACION_ENTRENAMIENTO.md`, la sección 11 de `MANUAL_ENTRENAMIENTO.md`, la fila de 50 M en `ARQUITECTURA_MODELO_CIRYN_1.md`, el criterio 6 del plan y la actualización de `AGENTS.md`.

### 7. Problemas y errores encontrados
1. **`INC-026`:** con `enable_gqa=True`, la atención usaba en la T4 la implementación más lenta (`9,963` frente a `20,896 tok/s` con lote 4).
2. **`INC-027`:** `tokenizers 1.0.0`, que Kaggle instalaba sin límite de versión, rompe el proyecto.
3. **`INC-028`:** PyTorch `2.9.1` para Windows no tiene `gloo`, así que la prueba de dos procesos no corre en el entorno local.
4. **`INC-029`:** `datasketch 2.0.0` hace fallar 3 pruebas de deduplicación de la Fase 18.
5. **Errores de desarrollo corregidos antes del commit:** un aviso de `mypy` en `_agreed_stop_reason`, una prueba de desbordamiento demasiado corta (4 pasos, pasó a 15), un error de una posición en la prueba de caché a `T = 1,024` y dos líneas largas para `ruff`.
6. **Observaciones del B3, que no son errores:** la pérdida de validación sube desde el paso 500 por memorización; las GPU trabajan limitadas por energía; la primera generación en GPU incluye el arranque de CUDA; el notebook calcula el tiempo con `1,013.5M` tokens, la cifra anterior a la receta.

### 8. Causas
- `INC-026`: con `enable_gqa=True`, la T4 (`sm_75`) no puede usar las implementaciones rápidas de PyTorch `2.11`.
- `INC-027` e `INC-029`: en Kaggle el proyecto se ejecuta sin instalar (`PYTHONPATH=src`), así que los límites de versión de `pyproject.toml` no se aplican solos.
- `INC-028`: compilación de PyTorch `2.9.1` para Windows.
- Memorización en el B3: `974,305` tokens repetidos `182` veces. Era lo esperado con textos del repositorio.

### 9. Soluciones aplicadas
- `INC-026`: repetir K y V antes de la llamada (`1ba83fe`). Pérdida y caché iguales en CPU; `39,234 tok/s` medidos desde `src/`.
- `INC-027` e `INC-029`: el comando de Kaggle fija `tokenizers>=0.20.0,<1.0.0` y `datasketch>=1.6.5,<2.0.0`.
- `INC-028`: la prueba se omite si falta `gloo` y se ejecuta en el CI de Linux. En Windows se comprobó con PyTorch `2.14.1+cpu` en un entorno aparte.
- Cifra de tiempo del notebook: se corrige en la documentación (`7.0 h` para `1,000M` tokens). El notebook no se cambia porque ya se ejecutó así.

### 10. Problemas sin resolver
- `INC-028` sigue abierta como limitación del entorno local.
- No se probó leer un `train.bin` de unos `2 GB` desde `/kaggle/input/` durante horas. Las corridas usaron menos de un millón de tokens.

### 11. Pruebas ejecutadas

| Prueba | Dónde | Resultado |
| :--- | :--- | :--- |
| `pytest` completo | CI Linux, commit `786b442` ([ejecución](https://github.com/eduardoevz/CIRYN-1/actions/runs/50685227781)) | `288 passed` |
| `pytest` completo | CI Windows, mismo commit | `287 passed, 1 skipped` (`INC-028`) |
| `pytest` sin el extra `data` | CI Linux, mismo commit | `271 passed, 17 skipped` |
| `pytest` en Kaggle (Python `3.13.16`, CUDA) | `EXP-17-BENCH-50M-GPU` | `287 passed, 1 skipped` (la prueba de error sin GPU) |
| `pytest` completo antes del cierre | Local, Windows | `287 passed, 1 skipped` (`INC-028`) |
| `ruff check src tests scripts` y `mypy src` | Local y CI | Sin errores |
| Regresión del entrenador en CPU | Local | Pesos idénticos bit a bit entre el entrenador anterior y el nuevo en modo `random` |
| Dos procesos frente a uno | Local con PyTorch `2.14.1+cpu` | Mismos resultados; falla si las dos GPU reciben los mismos datos (control negativo) |
| Prueba previa | Kaggle | Ver punto 12 |
| Entrenador y continuación desde `/kaggle/input/` | Kaggle | Ver punto 12 |
| Ensayo B3 de 75 min | Kaggle | Ver punto 12 |
| Datos de la Fase 18 con el entrenador de la 17 | Local, prueba desechable | El ETL generó un corpus pequeño y `scripts/train.py` entrenó 6 pasos con él, sin errores |
| Copia local del B3 | Local | Los `9` archivos coinciden con su `checksums.json` |
| Copia del B3 en Google Drive | Carpeta privada | `model.safetensors` descargado de Drive: SHA-256 `a9e9636d20fa92a1fa3d1c7b69f7001519783df6ce92210a22b720c477d4e2da`, igual al de Kaggle |

### 12. Resultados obtenidos

| Métrica | Resultado | Experimento |
| :--- | :--- | :--- |
| Parámetros | `50,675,200` (`42,286,592` sin embeddings) | Pruebas |
| Pérdida CPU FP32 frente a GPU FP16 | Diferencia máx. `7e-05` con pesos iniciales y `1e-05` entrenados | `EXP-17-PREVIA-KAGGLE-001` |
| Lote máximo por GPU | `22` en FP16 y `16` en FP32 | `EXP-17-PREVIA-KAGGLE-001` |
| Velocidad sostenida en 75 min | `40,371 tok/s`; por tramos, entre `40,030` y `40,564` | `EXP-17-BENCH-50M-GPU` |
| Velocidad con evaluaciones y guardados | `39,433 tok/s` | `EXP-17-BENCH-50M-GPU` |
| Estabilidad FP16 | `0` pasos saltados y `0` NaN en las tres corridas | Los tres |
| VRAM por GPU | `10.99 GB` asignados y `12.6 GB` reservados de `14.56 GB` | `EXP-17-BENCH-50M-GPU` |
| RAM por proceso | `1.72 GB` | `EXP-17-BENCH-50M-GPU` |
| Checkpoint | `580.07 MB` en `2.2`–`2.5 s`; rotación correcta | `EXP-17-BENCH-50M-GPU` |
| Disco | `2.3 GB` de `20 GB` | `EXP-17-BENCH-50M-GPU` |
| Continuación desde solo lectura | Pérdida con diferencia `1.4e-05`–`2.2e-04`; LR, escala y tokens idénticos; origen intacto | `EXP-17-MOTOR-KAGGLE-001` |
| Generación GPU frente a CPU | Tokens idénticos (`24/24` ES, `48/48` EN) | `EXP-17-BENCH-50M-GPU` |
| Copia en Hugging Face privado | SHA-256 verificado en los 3 archivos | `EXP-17-BENCH-50M-GPU` |
| Copia en Google Drive | SHA-256 de `model.safetensors` verificado tras volver a descargarlo | `EXP-17-BENCH-50M-GPU` |

**Estimado, no medido:** la receta completa (`1,000,013,824` tokens) tardaría unas `7.0 h` a `39,433 tok/s`, dentro del límite de `690 min` por sesión.

### 13. Resultados esperados no alcanzados
- Medir con `dataset_v2`: no existe todavía. Las pérdidas medidas no dicen nada de la calidad del modelo.
- La recuperación del `GradScaler` tras un desbordamiento solo se comprobó en CPU: en GPU no hubo desbordamientos.

### 14. Decisiones técnicas tomadas
**Del equipo (2026-12-20):** `1,000M` tokens de entrenamiento aparte de validación y prueba (`15,259` pasos), calentamiento del `5 %` (`763` pasos) y `lr_max = 6e-4`.

**De implementación (sin cambiar ningún acuerdo):**
1. Repetir K y V en GQA en lugar de `enable_gqa=True` (`INC-026`). La arquitectura de `ADR-011` no cambia.
2. Lote de `16` por GPU con acumulación `2`, porque cabían `22` y así queda margen de VRAM.
3. `keep_last_k = 2` más `best/`, dentro del rango `2..3` del plan.
4. `max_session_minutes = 690`, `30` min antes del límite de Kaggle.
5. En Kaggle el proyecto se ejecuta con `PYTHONPATH=src` y el comando del manual fija las versiones.

**Umbrales del criterio 6, aprobados por el equipo el 2026-12-20:**

| Umbral | Valor aprobado | Base medida |
| :--- | :---: | :--- |
| `micro_batch_size` | `16` por GPU | Cabe hasta `22`; con `16`, `12.6 GB` reservados |
| `tok/s` mínimo, con evaluaciones y guardados | `36,000` | Medido `39,433`; a `36,000` la receta tarda `7.7 h`. Para caber en una sesión hacen falta al menos `24,155` |
| Margen de VRAM por GPU | Al menos `1.5 GB` libres de lo reservado | Hoy quedan `2.3 GB` |

El entrenador no comprueba estos valores por sí solo: hay que mirarlos en `metrics.jsonl`. Recomendación, que no forma parte de lo aprobado: si en la Fase 19 no se cumplen, parar y revisar antes de seguir.

### 15. Desviaciones respecto al plan
1. Se amplió `scripts/train.py` en lugar de crear `scripts/train_pretrain.py`, para tener un único punto de entrada.
2. Los notebooks de Kaggle reemplazan a `scripts/benchmark_gpu_50m.py`. El plan lo permite («o equivalente para Kaggle»).
3. Las pruebas nuevas están en `tests/test_training_gpu.py`, `tests/test_model.py` y `tests/test_inference.py`, no en `test_dataset.py`, `test_checkpoint.py` y `test_training.py`. Cubren lo que pide la sección 13 del plan.
4. Se añadió el módulo `src/ciryn/training/runtime.py`, que no figuraba en el plan, para aislar CUDA, FP16 y DDP.
5. También se adaptó `src/ciryn/inference/generator.py`, además de `loader.py`, para poder generar en CUDA.
6. Las corridas usaron textos del repositorio en lugar de `dataset_v1`, porque el equipo no dispone de los datos originales.
7. La continuación desde `/kaggle/input/` se probó en `EXP-17-MOTOR-KAGGLE-001` y no se repitió en el B3.
8. En el B3, la copia en Drive se hizo a mano, en una carpeta privada de Drive y no en `CIRYN-1-Backups` (Regla 18). Las copias en Kaggle y Hugging Face las hace el notebook. El equipo tiene acceso a esa carpeta y aceptó la copia ahí.

### 16. Recursos utilizados
- **Kaggle:** 2× Tesla T4, Python `3.13.16`, PyTorch `2.11.0+cu130`, `31.35 GB` de RAM. Tiempo medido en las corridas: `25.0 min` (prueba previa), `9.7` y `4.3 min` de entrenamiento (motor) y `77.4 min` (B3), sin contar la preparación de cada sesión.
- **Local:** Windows 11, i5-8250U, Python `3.11.18` con PyTorch `2.9.1+cpu`; entorno aparte con Python `3.13.17` y PyTorch `2.14.1+cpu` para DDP en CPU.
- **CI:** GitHub Actions en Linux y Windows.
- **Hugging Face:** repositorio privado para la copia del B3 (token en Kaggle Secrets).
- **Google Drive:** carpeta privada para la copia del B3 (`step_00002709`, unos `580 MB`).

### 17. Conclusiones
El código está adaptado al modelo de 50 M y probado en las 2× T4 de Kaggle. Entrena en FP16 sin pasos saltados, a unos `40,000 tok/s` estables durante 75 minutos, con margen de VRAM y de disco. Además, continúa desde una carpeta de solo lectura, genera igual en GPU que en CPU y su checkpoint quedó verificado en Kaggle, Hugging Face y Google Drive. A esa velocidad, el preentrenamiento de `1,000M` tokens cabe en una sesión de Kaggle. La fase queda cerrada.

### 18. Recomendaciones para la siguiente fase
1. Antes de la Fase 19, cuando exista `train.bin`, ajustar `max_steps` a sus tokens reales divididos entre `65,536` y `warmup_steps` al `5 %` (acuerdo 6), y definir los hitos de guardado (`T19.1.1`).
2. Hacer una corrida corta con `dataset_v2` desde `/kaggle/input/` para medir la lectura de datos reales antes del entrenamiento completo (riesgo R17.4).
3. Comprobar en los primeros minutos de la Fase 19 los umbrales del punto 14.
4. Si se quiere admitir `datasketch 2.0`, revisar la deduplicación aparte (`INC-029`).

---

## Parte II — Los 10 puntos de la Regla 5

1. **Qué se terminó:** perfil de 50 M, motor GPU con FP16 y DDP, checkpoints `v2`, inferencia en CUDA, receta de `1,000M` tokens, prueba previa, entrenador probado en Kaggle y ensayo B3 de 75 minutos.
2. **Qué quedó pendiente:** nada que impida el cierre. Pasan a la Fase 19 el ajuste de `max_steps` al tamaño real de `train.bin`, los hitos de guardado y la prueba con `dataset_v2`.
3. **Pruebas superadas:** CI en verde en Linux (`288`) y Windows (`287` y `1` omitida), `287` en Kaggle, `ruff` y `mypy` sin errores, y las tres corridas en Kaggle sin fallos.
4. **Errores encontrados:** `INC-026` a `INC-029`; tres resueltas y una abierta como limitación local (`INC-028`).
5. **Cambios hechos:** ver el punto 6.
6. **Commits generados:** `81fc3c2`, `1ba83fe`, `da61b94`, `40adf20`, `4ab4506`, `857514f`, `615d64c`, `56af6e3`, `786b442`, `d36a1a0` y el commit de cierre, `docs(phase-17): close Phase 17 with B3 evidence`.
7. **Estado de GitHub:** todo el código y los resultados están en `origin/features` desde `d36a1a0`, con el [CI en verde](https://github.com/eduardoevz/CIRYN-1/actions/runs/50713871818). El commit de cierre, `041e45e`, solo cambia documentación. Se subió el 2026-12-20: `git ls-remote` coincide con el local y el [CI está en verde](https://github.com/eduardoevz/CIRYN-1/actions/runs/50716592254).
8. **Estado de la documentación:** registro de experimentos, incidencias, manuales de instalación y entrenamiento, especificación de entrenamiento, arquitectura y este informe, actualizados.
9. **Criterios de aceptación:**

| Criterio | Estado |
| :--- | :--- |
| 1. 50 M exactos, causalidad y caché KV | **Cumplido** |
| 2. FP16 con `GradScaler`, `unscale_` antes del recorte, `0` NaN, VRAM registrada | **Cumplido** |
| 3. 2× T4 con DDP y CPU FP32, mezcla por secuencia, reparto sin repetición, sin máscara de documento | **Cumplido** |
| 4. Prueba previa, B3, continuación desde solo lectura, rotación por debajo de `20 GB`, respaldo triple | **Cumplido** |
| 5. `pytest`, `ruff`, `mypy` y CI en verde | **Cumplido** en `d36a1a0` |
| 6. Umbrales de `tok/s`, lote y VRAM | **Cumplido**: aprobados por el equipo el 2026-12-20 (punto 14) |

10. **Riesgos para la siguiente fase:** la lectura de un `train.bin` grande desde `/kaggle/input/` no está medida; la recuperación de desbordamientos FP16 en GPU solo se probó en CPU; la cuota semanal de Kaggle (unas `30 h`) limita los reintentos. **La Fase 19 no se inicia sin la aprobación del equipo.**
