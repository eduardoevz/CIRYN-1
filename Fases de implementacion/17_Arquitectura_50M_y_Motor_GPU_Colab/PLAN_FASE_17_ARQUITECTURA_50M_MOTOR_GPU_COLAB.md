# PLAN DE IMPLEMENTACIÓN — FASE 17: ARQUITECTURA `CIRYN-1-Base-50M` Y MOTOR GPU (SOLO `2× T4` KAGGLE / CPU FP32 LOCAL)
## CIRYN-1 Hito 2 (`CIRYN-1-Base-50M` / `v0.2` en rama `features`) — `Fases de implementacion/17_Arquitectura_50M_y_Motor_GPU_Colab/`

- **Estado:** **Aprobado por el equipo el 2026-12-19 (acuerdos cerrados `#1 A`, `#2 C`, `#4 A`, `#5 B`, `#7 A`, `#12 B`, `#15 A`, `#16 A`, `#17 A` — Reglas 3, 5 y 20)** · **Fase cerrada el 2026-12-20** (`INFORME_CIERRE_FASE_17.md`)
- **Referencia arquitectónica:** [ANEXO_HITO_2_ESCALADO_50M_COLAB.md](../00_Plan_Maestro/ANEXO_HITO_2_ESCALADO_50M_COLAB.md), `ADR-011` y `ADR-012` ([ADRS_HITO_2_50M_COLAB.md](../../Documentacion/08_Decisiones_Tecnicas/ADRS_HITO_2_50M_COLAB.md))
- **Responsable principal:** Hernán *(en paralelo con Fase 18 de Owen; apoyo de Francisco en pruebas multi-OS)*
- **Hallazgos cubiertos:** `Lim 9`, `L-07` (arquitectura), `L-08`, `L-13`, `G-01`, `G-07` (muestreo secuencial y rank-aware DDP).

---

## 1. Identificación y Nombre de la Fase
**FASE 17 — Definición del Perfil `CIRYN-1-Base-50M` (`50.68M` Parámetros, `T = 1,024`, Sin Máscara de Documento), Motor GPU Portátil (Solo `2× T4` DDP `FP16 + GradScaler` en Kaggle + CPU FP32 Local) y Prueba Previa / Ensayo B3.**

## 2. Objetivo General
Incorporar el perfil arquitectónico **`CIRYN-1-Base-50M`** (`50,675,200` parámetros, GQA 4:1, **`T = 1,024` `#16 A`**, conservando **`CIRYN-Tok-v1` `16,384` `#15 A`**, **sin máscara de documento `#7 A`**) y adaptar el motor de entrenamiento, datos, checkpoints y telemetría de **CIRYN-1** para operar en **solo `2× NVIDIA T4` (`sm_75`, `#17 A`) con DDP + `FP16 + GradScaler` (`#4 A`)** en **Kaggle Notebooks (`GPU T4 x2`, sesiones `<= 12 h` *Save & Run All*)** con **mezcla en línea por secuencia (`#5 B`)**, **respaldo triple Kaggle + Google Drive + Hugging Face privado (`#2 C`)** y compatibilidad intacta en **CPU FP32 local** para inferencia/tests, validado mediante **prueba previa en Kaggle antes de A1/B1 (`#1 A`)** y **ensayo B3 corto de 1–2 h (`#12 B`)** (`EXP-17-*`, Regla 10).

## 3. Objetivos Específicos
1. Crear y validar `configs/model/base_50m.yaml` con el perfil aprobado en `ADR-011` (`n_layers = 15, d_model = 512, n_heads = 8, n_kv_heads = 2, d_ff = 1408, max_seq_len = 1024 [#16 A], vocab_size = 16384 [#15 A], tie_word_embeddings = true, bias = false` → **`50,675,200` parámetros exactos**; `42,286,592` no-embedding), **sin máscara de documento (`#7 A`)**.
2. Extender `src/ciryn/config/schema.py` y `pyproject.toml` para soportar dispositivos `cpu` / `cuda` / `auto`, precisión **`float16` + `GradScaler` (`#4 A`)** para `2× T4` y `float32` en CPU local sin romper la instalación local.
3. Actualizar `src/ciryn/training/trainer.py` con soporte completo de:
   - **`FP16 + torch.amp.GradScaler` (`#4 A`)** para NVIDIA T4 (`sm_75`), ejecutando obligatoriamente `scaler.unscale_(optimizer)` **antes** de `torch.nn.utils.clip_grad_norm_(...)`, seguido de `scaler.step(optimizer)` y `scaler.update()`.
   - **DDP (`torchrun`, `nccl`) enfocado en solo `2× T4` (`#17 A`)** con `model.no_sync()` durante acumulación de gradientes, sincronización de métricas de validación vía `all_reduce`, guardado exclusivo en `rank == 0` y compatibilidad CPU FP32 para pruebas/inferencia local.
   - **Telemetría de VRAM** (`torch.cuda.memory_allocated`, `torch.cuda.max_memory_allocated`, `torch.cuda.memory_reserved`, `torch.cuda.max_memory_reserved`) registrada junto al RSS del proceso.
4. Actualizar `src/ciryn/training/dataset.py` (`MemmapDataset`) para incorporar muestreo **secuencial/barajado por época sin reemplazo** (corrigiendo `L-13`), **mezcla en línea por secuencia (`#5 B`)**, particionado **consciente de `rank` y `world_size`** en DDP (`2× T4` sin solapamiento de ventanas) y soporte de **`pin_memory()` + transferencia `non_blocking=True`** hacia CUDA.
5. Extender `src/ciryn/training/checkpoint.py` para persistir y restaurar `scaler.state_dict()`, estados RNG CUDA por rank y estado del cursor/época del sampler en `trainer_state.pt`, manteniendo escritura atómica `.tmp → SHA-256 → os.replace` en LF canónico, **rotación automática estricta (`keep_last_k = 2..3` + `best/`) para respetar el tope de `20 GB` persistentes de `/kaggle/working`**, desacoplamiento entre ruta `--resume` de solo lectura (`/kaggle/input/<output-previo>/`) y ruta de escritura (`/kaggle/working/checkpoints/`), y flujo de **respaldo triple en Kaggle + Google Drive + Hugging Face privado (`#2 C`)**.
6. Ejecutar la **prueba previa en Kaggle antes de A1/B1 (`#1 A`)** y el **ensayo B3 corto de 1–2 h (`#12 B`)** en **solo `2× T4` (`#17 A`)** (`EXP-17-BENCH-50M-GPU`), midiendo `tok/s`, VRAM pico, consumo de disco en `/kaggle/working`, estabilidad `FP16 + GradScaler` (`0` `NaN` sin recuperación) y paridad de pérdida CPU vs GPU para ajustar la receta al tamaño real (`#6 C`, Regla 10).

## 4. Alcance
- **Obligatorio:** `configs/model/base_50m.yaml` (`T=1024`, `V=16384`, sin máscara de documento `#7 A`), actualización de `schema.py`, `trainer.py` (`FP16 + GradScaler` `#4 A`, solo `2× T4` `#17 A`), `dataset.py` (mezcla en línea por secuencia `#5 B`, rank-aware, `pin_memory`), `checkpoint.py` (rotación `<= 20 GB`, `--resume` solo lectura, soporte de respaldo triple `#2 C`), `scripts/train_pretrain.py`, `inference/loader.py` (CPU FP32 por defecto, CUDA opcional), notebooks/scripts reproducibles para **Kaggle solo `2× T4`**, pruebas unitarias/integración, **prueba previa en Kaggle antes de A1/B1 (`#1 A`)** y **ensayo B3 corto de 1–2 h (`#12 B`)** (`EXP-17-BENCH-50M-GPU`).
- **Descartado por acuerdo de equipo (`2026-12-19`):** Máscara de atención por documento (`<|eos|>`, descartada por **Acuerdo #7 A: sin máscara de documento**) y rutas GPU dedicadas a `1× T4` (cerrado por **Acuerdo #17 A: solo `2× T4`**).
- **Fuera de alcance:** Entrenamiento completo del modelo `CIRYN-1-Base-50M` (pertenece a Fase 19), re-entrenamiento del tokenizador (se conserva `CIRYN-Tok-v1` `16,384`, `#15 A`), adaptación de `CIRYNSFTTrainer` (pertenece a Fase 20) y cambios de frontend/UI.

## 5. Actividades, 6. Tareas y 7. Subtareas
- **Act. 17.1 — Perfil `CIRYN-1-Base-50M` y Esquema Multi-Dispositivo (Obligatoria)**
  - **T17.1.1:** Crear `configs/model/base_50m.yaml` (`n_layers=15, d_model=512, n_heads=8, n_kv_heads=2, d_ff=1408, max_seq_len=1024`) y añadir prueba unitaria verificando exactamente `50,675,200` parámetros (`42,286,592` no-embedding), causalidad estricta, GQA y equivalencia KV-cache.
  - **T17.1.2:** Extender `HardwareConfig` y `TrainingConfig` en `src/ciryn/config/schema.py` para aceptar `device: Literal["cpu", "cuda", "auto"]`, `dtype: Literal["float32", "float16"]`, `use_grad_scaler: bool`, `ddp_enabled: bool`, `pin_memory: bool`, `sampler_mode: Literal["sequential_epoch", "random"]` y `target_effective_batch_tokens: int | None` (para calcular `grad_accum_steps` según el batch efectivo en `2× T4`).
  - **T17.1.3:** Verificar que `pyproject.toml` mantenga intacta la instalación local CPU y documente el comando exacto de instalación en Kaggle reutilizando el PyTorch CUDA preinstalado en el entorno.
- **Act. 17.2 — `MemmapDataset` Rank-Aware, Secuencial y `pin_memory` (Obligatoria)**
  - **T17.2.1:** Implementar en `src/ciryn/training/dataset.py` un iterador/sampler determinista por época que baraje índices de ventana no solapados (100 % cobertura del corpus por época, resolviendo `L-13`) con estado serializable (`epoch`, `cursor`, `permutation_seed`).
  - **T17.2.2:** Implementar particionado estricto por `(rank, world_size)` (e.g., `indices[rank::world_size]`) garantizando `0` solapamiento de ventanas entre ranks en `2× T4` DDP.
  - **T17.2.3:** Añadir soporte opcional `pin_memory=True` en `get_batch_at_starts()` y transferencia `.to(device, non_blocking=True)` en el bucle de entrenamiento cuando el dispositivo es CUDA.
- **Act. 17.3 — Motor `CIRYNTrainer` DDP FP16 + `GradScaler`, Checkpoints y Telemetría VRAM (Obligatoria)**
  - **T17.3.1:** Integrar detección de `DDP` (`torch.distributed.init_process_group("nccl")` cuando `WORLD_SIZE > 1`) para entrenar solo en `2× T4` (`#17 A`), conservando CPU FP32 local para pruebas e inferencia.
  - **T17.3.2:** Implementar el bucle AMP FP16 en `trainer.py` con el orden exacto obligatorio:
    1. `autocast("cuda", dtype=torch.float16)` en forward,
    2. `scaler.scale(out.loss / grad_accum_steps).backward()` bajo `model.no_sync()` en los primeros `grad_accum_steps - 1` micro-pasos,
    3. **`scaler.unscale_(self.optimizer)` ANTES de `self._compute_grad_norm()` (`clip_grad_norm_`)**,
    4. `scaler.step(self.optimizer)` y `scaler.update()`.
  - **T17.3.3:** Añadir telemetría VRAM en `trainer.py` (`vram_allocated_mb`, `vram_max_allocated_mb`, `vram_reserved_mb`, `vram_max_reserved_mb` usando `torch.cuda.max_memory_allocated()` y `max_memory_reserved()`), registrada en `metrics.jsonl`, logs de consola y resumen final junto a `peak_rss_mb`.
  - **T17.3.4:** Actualizar `src/ciryn/training/checkpoint.py` (`format_version = "ciryn_ckpt_v2"` retrocompatible en lectura con `v1`) para guardar/restaurar `scaler_state_dict`, `cuda_rng_state` y estado del sampler secuencial, ejecutando guardado atómico exclusivamente en `rank == 0`, imponiendo rotación automática (`keep_last_k = 2..3` + `best/`) para no exceder los `20 GB` de `/kaggle/working`, y permitiendo `--resume` desde un directorio de **solo lectura** (e.g. `/kaggle/input/<notebook-output-previo>/`) mientras se escribe en `/kaggle/working/checkpoints/`.
  - **T17.3.5:** Actualizar `src/ciryn/inference/loader.py` para aceptar `device` configurable (`cpu` por defecto, `cuda` opcional) sin romper pruebas existentes.
- **Act. 17.4 — Prueba Previa en Kaggle (`#1 A`) y Ensayo B3 Corto de 1–2 h (`#12 B`) en Solo `2× T4` (`EXP-17-BENCH-50M-GPU`) (Obligatoria)**
  - **T17.4.1:** Ejecutar **prueba previa en Kaggle antes de A1/B1 (`#1 A`)** verificando entorno `2× T4`, lectura en `/kaggle/input/`, paridad numérica CPU FP32 vs GPU `FP16 + GradScaler` (`#4 A`) y ausencia de divergencias.
  - **T17.4.2:** Ejecutar **ensayo B3 corto de 1–2 h (`#12 B`)** en **solo `2× T4` (`#17 A`)** con mezcla en línea por secuencia (`#5 B`) y sin máscara de documento (`#7 A`), midiendo `tok/s` sostenido, VRAM pico, tamaño real de checkpoint + margen de los `20 GB` en `/kaggle/working`, `--resume` desde directorio de solo lectura y sincronización hacia respaldo triple (**Kaggle + Google Drive + Hugging Face privado**, `#2 C`).
  - **T17.4.3:** Registrar resultados medidos en `experiments/EXP-17-BENCH-50M-GPU/` y `Documentacion/06_Registro_de_Experimentos/REGISTRO_EXPERIMENTOS.md` (sin proyectar ni inventar métricas antes de medirlas).

## 8. Dependencias
- Cierre aprobado de **Fase 16** (canonicidad LF en `checkpoint.py`, `checksums.json`, `test_environment.py` portable y CI).
- Aprobación del equipo el `2026-12-19` de `ADR-011`, `ADR-012` y este `PLAN_FASE_17` (versión objetivo `v0.2` en rama `features`).
- **Nota de paralelismo:** No depende de Fase 18; la prueba previa `#1 A` se ejecuta primero, con `dataset_v1` o un split de verificación, y el benchmark `EXP-17-*` puede usar esos mismos datos mientras Owen construye `dataset_v2` en Fase 18.

## 9. Orden de Ejecución
`T17.4.1 (Prueba previa Kaggle #1 A, con una adaptación mínima del código) → Act. 17.1 (base_50m.yaml + schema) → Act. 17.2 (MemmapDataset mezcla en línea #5 B + rank-aware/pin_memory) → Act. 17.3 (CIRYNTrainer solo 2× T4 #17 A + FP16 GradScaler #4 A + VRAM + checkpoint v2 + respaldo triple #2 C) → Pruebas CPU locales y CI → T17.4.2 y T17.4.3 (Ensayo B3 corto 1–2 h #12 B + registro) → Cierre Regla 19`.

## 10. Tecnologías y Herramientas
PyTorch (CUDA en **Kaggle Notebooks solo `GPU T4 x2` `#17 A`** sobre `NVIDIA T4 sm_75` + CPU FP32 local para inferencia/tests), `torch.amp.autocast`, `torch.amp.GradScaler` (`#4 A`), `torch.distributed` (`torchrun`, `nccl`), `safetensors`, `numpy` (`memmap` solo lectura en `/kaggle/input/`), `psutil`, respaldo triple **Kaggle + Google Drive + Hugging Face privado (`#2 C`)**, `pytest`, `ruff`, `mypy`.

## 11. Archivos y Módulos Involucrados
- Nuevo perfil: `configs/model/base_50m.yaml`, `configs/train/pretrain_base_50m_gpu.yaml` *(configuración base ajustable tras `EXP-17-*`)*.
- Código fuente: `src/ciryn/config/schema.py`, `src/ciryn/training/{dataset,trainer,checkpoint,optim}.py`, `src/ciryn/inference/loader.py`, `scripts/train_pretrain.py`, `scripts/benchmark_gpu_50m.py` (o equivalente para Kaggle).
- Pruebas y documentación: `tests/test_model.py`, `tests/test_training.py`, `tests/test_checkpoint.py`, `tests/test_dataset.py`, `Documentacion/01_Arquitectura/ARQUITECTURA_MODELO_CIRYN_1.md`, `Documentacion/04_Entrenamiento/ESPECIFICACION_ENTRENAMIENTO.md`, `Documentacion/06_Registro_de_Experimentos/REGISTRO_EXPERIMENTOS.md`, `INFORME_CIERRE_FASE_17.md`.

## 12. Estrategia de Implementación
Diseño estrictamente portable y retrocompatible: todas las configuraciones de `CIRYN-1-Small` en CPU FP32 continúan funcionando sin cambios. Las rutas CUDA/FP16/DDP se aíslan tras comprobaciones explícitas de dispositivo y `world_size`, con tests unitarios en CPU que validan la lógica de particionado `rank`, el cálculo de `grad_accum_steps` y la serialización de checkpoints `v2`, complementados con pruebas reales en Kaggle `2× T4`.

## 13. Pruebas Previstas
1. `tests/test_model.py`: conteo exacto `50,675,200` parámetros (`42,286,592` no-embedding), causalidad estricta a `T = 1024`, GQA 4:1, paridad con/sin KV-cache.
2. `tests/test_dataset.py`: cobertura del 100 % de ventanas en una época sin repetición, intersección vacía entre ventanas asignadas a `rank=0` y `rank=1` en `world_size=2`, y reanudación exacta del cursor tras serialización.
3. `tests/test_training.py` y `tests/test_checkpoint.py`: verificación de orden `unscale_` antes de `clip_grad_norm_` (mediante *spy/mock* en CPU y prueba real en T4), cálculo de `grad_accum_steps` según `target_effective_batch_tokens`, guardado/carga `ciryn_ckpt_v2` (con `scaler_state_dict`, LF canónico, SHA-256, rotación `keep_last_k` y `--resume` desde ruta de solo lectura a ruta de escritura distinta), y lectura retrocompatible de checkpoints `v1`.
4. Ejecución real en GPU T4 (`EXP-17-BENCH-50M-GPU`): humo en Kaggle `2× T4`, registro real de VRAM (`max_memory_allocated` / `reserved`), verificación de uso de disco `< 20 GB` en `/kaggle/working` y reanudación desde output previo de solo lectura.

## 14. Criterios de Aceptación
1. `CIRYN-1-Base-50M` instanciado y verificado con `50,675,200` parámetros exactos y `0` errores en pruebas de causalidad/KV-cache.
2. Entrenamiento FP16 + `GradScaler` funcionando en T4 con `scaler.unscale_(optimizer)` ejecutado antes de `clip_grad_norm_`, `0` `NaN` sin recuperación y telemetría de VRAM registrada.
3. Operación verificada en **solo `2× T4` DDP (`#17 A`)** en Kaggle + compatibilidad CPU FP32 en local, con **mezcla en línea por secuencia (`#5 B`)**, muestreo `rank`-aware sin duplicación de ventanas y **sin máscara de documento (`#7 A`)**.
4. Prueba previa en Kaggle antes de A1/B1 (`#1 A`), ensayo B3 corto de 1–2 h (`#12 B`), reanudación `--resume` desde directorio de solo lectura (`/kaggle/input/<output-previo>/`) con rotación automática (`keep_last_k = 2..3` + `best/`) `< 20 GB` en `/kaggle/working`, y verificación del flujo de respaldo triple (**Kaggle + Google Drive + Hugging Face privado**, `#2 C`).
5. `100 %` pruebas `pytest`, `ruff`, `mypy` y CI verdes.
6. Umbrales definitivos en T4, aprobados por el equipo el 2026-12-20 con la evidencia de `EXP-17-BENCH-50M-GPU`: **`micro_batch_size = 16` por GPU, al menos `36,000 tok/s` con evaluaciones y guardados, y al menos `1.5 GB` de VRAM libres por GPU**.

## 15. Riesgos
- **R17.1 (OOM en 16 GB VRAM de T4):** A `T = 1024` y `50.68M` parámetros, un `micro_batch_size` excesivo puede agotar los 16 GB VRAM (especialmente en las activaciones de `lm_head` `[B, T, 16384]`).
- **R17.2 (Inestabilidad numérica FP16 en Turing `sm_75`):** Overflow de gradientes en pasos iniciales o en `RMSNorm`/SDPA si no se mantiene precisión FP32 interna donde corresponde.
- **R17.3 (Agotamiento de los `20 GB` persistentes en `/kaggle/working` o cuota semanal `~30 h` en Kaggle):** Acumular checkpoints sin rotación llena `/kaggle/working` y aborta el *Save & Run All*.
- **R17.4 (Indisponibilidad de `2× T4` o cuello de botella I/O en Kaggle):** Kaggle puede tardar en asignar `GPU T4 x2`, y una lectura lenta de `train.bin` dejaría las GPU en espera.

## 16. Plan de Contingencia
- **Ante R17.1:** Escalar `micro_batch_size` de forma progresiva desde `1` o `2` en `EXP-17-*`, activar *gradient checkpointing* opcional por bloque si se requiere, y mantener `lm_head` / `cross_entropy` bajo control de VRAM monitorizado.
- **Ante R17.2:** Verificar que `RMSNorm` ya opera en FP32 interno (`src/ciryn/model/norm.py:21`), mantener `GradScaler` con `unscale_` previo al clipping y probar un *warmup* más largo o una tasa de aprendizaje menor si el factor de escala colapsa repetidamente. Cambiar la precisión acordada (`#4 A`) requiere decisión del equipo.
- **Ante R17.3:** Imponer rotación automática obligatoria (`keep_last_k = 2..3` + `best/`) en `/kaggle/working`, detener la sesión limpiamente antes del límite de `12 h` (`max_session_minutes`, e.g. margen de seguridad para cierre/guardado), y, si se agota la cuota semanal de Kaggle, esperar a su renovación o continuar con una segunda cuenta autorizada, siempre en `2× T4`.
- **Ante R17.4:** En Kaggle leer directamente vía `np.memmap(..., mode="r")` desde el Kaggle Dataset privado montado en `/kaggle/input/`. Si `GPU T4 x2` no está disponible, reprogramar la sesión sin cambiar de hardware (`#17 A`).

## 17. Entregables
`configs/model/base_50m.yaml`, motor `CIRYNTrainer` + `MemmapDataset` + `checkpoint.py` v2 con soporte `2× T4` DDP FP16 en Kaggle / CPU FP32 local, rotación `<= 20 GB`, `--resume` desde solo lectura y telemetría VRAM, notebooks/scripts reproducibles para Kaggle, pruebas unitarias/integración verdes, reporte de calibración `EXP-17-BENCH-50M-GPU` e `INFORME_CIERRE_FASE_17.md`.

## 18. Condiciones para Considerar Terminada la Fase
Cumplimiento íntegro de los 13 pasos de la **Regla 19**, evidencia real medida en `EXP-17-BENCH-50M-GPU` sin métricas inventadas (Regla 10 y Regla 16), CI en verde tras `git push` y **aprobación humana explícita** antes de lanzar el preentrenamiento de Fase 19.

