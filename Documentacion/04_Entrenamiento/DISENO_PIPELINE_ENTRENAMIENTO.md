# DISEÑO DEL PIPELINE DE ENTRENAMIENTO — CIRYN-1
## Documento Obligatorio #9 — `Documentacion/04_Entrenamiento/`

- **Versión:** `1.0.0` (Implementado y verificado en Fase 05)
- **Gobernanza:** `ADR-001`, `ADR-003`, `ADR-004`, Regla 7, Regla 8, Regla 10 y Regla 12
- **Código fuente:** `src/ciryn/training/` (`dataset.py`, `optim.py`, `checkpoint.py`, `tracker.py`, `trainer.py`) y `scripts/train.py`

---

## 1. Arquitectura de Alto Nivel del Pipeline

El pipeline de entrenamiento de **CIRYN-1** está diseñado específicamente para operar de forma determinista, auditable y térmicamente segura en CPU local (Intel Core i5-1135G7, 16 GB RAM, Windows 11, FP32 eager), manteniendo al mismo tiempo total portabilidad hacia GPUs futuras sin reescribir el motor.

```mermaid
flowchart TD
    CFG["YAML Config (base.yaml + model/*.yaml + train/*.yaml)"] --> VAL["Pydantic v2 ProjectConfig + TrainConfig"]
    VAL --> DATA["MemmapDataset (np.memmap uint16 solo lectura, num_workers=0)"]
    DATA --> SAMP["np.random.Generator serializable (ventanas T+1 -> x, y int64)"]
    SAMP --> ACC["Bucle grad_accum_steps (micro-batches FP32)"]
    ACC --> FWD["CIRYNTransformer.forward(x, targets=y) -> CrossEntropy"]
    FWD --> BWD["(loss / grad_accum).backward() + guarda finitud"]
    BWD --> CLIP["clip_grad_norm_(unique_params, 1.0)"]
    CLIP --> OPT["AdamW (2D decay / 1D RMSNorm sin decay) + Cosine Warmup LR"]
    OPT --> EVAL["Evaluación periódica determinista (val_es / val_en)"]
    EVAL --> BEST{"val_mean_loss < best_val_loss?"}
    BEST -- Sí --> SAVEB["Checkpoint atómico best/ (.safetensors + SHA-256)"]
    BEST -- No --> CKPT{"Paso de checkpoint / hito / parada?"}
    SAVEB --> CKPT
    CKPT -- Sí --> SAVES["Checkpoint atómico step_XXXXXXXX/ + latest_checkpoint.txt + rotación"]
    CKPT -- No --> GUARD{"SIGINT / max_session_steps / max_session_minutes / RAM?"}
    SAVES --> GUARD
    GUARD -- Continuar --> SAMP
    GUARD -- Detener --> END["Guardado limpio final + muestras diagnósticas + summary.json"]
```

---

## 2. Diseño Modular y Responsabilidades

| Módulo | Responsabilidad exacta | Contrato clave |
| :--- | :--- | :--- |
| `src/ciryn/config/schema.py` | Validación tipada inmutable `TrainConfig` y validación cruzada `training.seq_len <= model.max_seq_len`. | Falla en arranque ante hiperparámetros inválidos (`lr_min > lr_max`, `beta1 >= beta2`, `warmup > max_steps`). |
| `src/ciryn/training/dataset.py` | `MemmapDataset` sobre archivos `.bin` `np.uint16`. | `sample_batch(B, rng)` con `np.ascontiguousarray` (evita errores de stride); `iter_eval_batches(B, max_batches)` determinista y equiespaciado; cierre explícito `_mmap.close()` mediante context manager (`ExitStack`) para evitar bloqueos de archivo en Windows. |
| `src/ciryn/training/optim.py` | `collect_unique_trainable_params`, `build_adamw_optimizer`, `compute_cosine_warmup_lr`, `set_optimizer_lr`. | Deduplica parámetros mediante `data_ptr()` (evita doble conteo o doble actualización por Weight Tying); excluye de `weight_decay` todos los tensores con `ndim < 2` (todos los pesos 1D de `RMSNorm`). |
| `src/ciryn/training/checkpoint.py` | Guardado atómico dual, verificación SHA-256, resolución `latest`/`best` y rotación segura. | Escribe en `.tmp.<pid>.<uuid>`, genera `checksums.json`, realiza intercambio atómico compatible con Windows/NTFS (`_atomic_swap_dir`) y actualiza `latest_checkpoint.txt` mediante `.tmp -> os.replace`. |
| `src/ciryn/training/tracker.py` | `ExperimentTracker` sobre `experiments/<EXP-ID>/`. | Guarda `config_resolved.json`, `git_commit.txt`, `hardware_snapshot.json`, stream append-only con `flush()` en `metrics.jsonl` y escritura atómica de `summary.json`. |
| `src/ciryn/training/trainer.py` | Orquestador `CIRYNTrainer`, `evaluate_split` y `generate_greedy_sample`. | Control de acumulación de gradientes, verificación anti-NaN/Inf en pérdida y gradiente, evaluación determinista sin alterar RNGs, captura segura de `SIGINT`/`SIGTERM`, monitoreo continuo `psutil` RSS y muestras diagnósticas greedy con KV-cache. |
| `scripts/train.py` | Interfaz CLI reproducible para arrancar y reanudar entrenamientos. | Resuelve rutas relativas respecto a la raíz del repo, valida integridad del tokenizador, carga checkpoints vía `--resume latest|best|<ruta>` y aplica topes térmicos por sesión. |

---

## 3. Formato y Seguridad del Sistema de Checkpointing (`ADR-004` y Regla 12)

Cada directorio de checkpoint (`checkpoints/<EXP-ID>/step_XXXXXXXX/` o `best/`) contiene exactamente cuatro archivos:

1. **`model.safetensors`** (~28.3 MB en `Micro`, ~40.5 MB en `Small`):
   - Formato binario seguro sin ejecución de código (`safetensors`), omitiendo la copia redundante de `lm_head.weight` cuando `tie_word_embeddings=True` (se re-enlaza automáticamente en `CIRYNTransformer.load_safetensors()`).
   - Incluye metadatos incrustados (`model_name`, `vocab_size`, `n_layers`, `d_model`, `global_step`, `tokens_seen`, `experiment_id`).
2. **`trainer_state.pt`** (~56.5 MB en `Micro`, ~81.1 MB en `Small`):
   - Exclusivamente para **reanudación local confiable** (nunca se distribuye como artefacto de inferencia ni se carga desde terceros sin verificación).
   - Contiene: `format_version="ciryn_ckpt_v1"`, `global_step`, `tokens_seen`, `best_val_loss`, `elapsed_train_seconds`, `optimizer_state_dict` (momentos $m_t, v_t$ y contadores de `AdamW`) y los **4 estados RNG completos**:
     - `random.getstate()` (Python estándar)
     - `np.random.get_state()` (NumPy legacy)
     - `torch.get_rng_state()` (PyTorch CPU)
     - `sampler_rng.bit_generator.state` (`np.random.Generator` de `MemmapDataset`)
3. **`config_resolved.json`**: fotografía íntegra de la configuración efectiva y parámetros de ejecución.
4. **`checksums.json`**: hashes SHA-256 de los tres archivos anteriores.

### Garantías operativas verificadas
- **Tolerancia a cortes de energía / `Ctrl+C`:** Un directorio final nunca existe a medias; si el proceso muere durante la escritura, solo queda un directorio temporal `.tmp.*` y el puntero `latest_checkpoint.txt` permanece apuntando al último checkpoint íntegro.
- **Detección de corrupción de 1 byte:** `verify_checkpoint_integrity()` valida el SHA-256 de todos los archivos antes de invocar `torch.load` o `load_safetensors`, lanzando `ValueError("Corrupción detectada ...")` ante cualquier alteración mínima.
- **Reanudación exacta bit-a-bit:** Verificada mediante `tests/test_training.py::test_exact_bit_for_bit_resume` (`atol=1e-6` sobre cada tensor de pesos, pérdidas de entrenamiento y validación tras detener y reconstruir desde cero modelo + optimizador + sampler).
- **Política de rotación (`prune_old_checkpoints`):** Conserva los últimos `keep_last_k` checkpoints `step_*`, pero **protege permanentemente** `best/` y cualquier paso listado en `milestone_steps`.

---

## 4. Gestión de Memoria RAM y Estabilidad en Windows CPU (Regla 10)

- **`num_workers = 0` con `np.memmap`:** En Windows, `DataLoader` con múltiples procesos utiliza `spawn`, duplicando el consumo de Python + PyTorch por proceso y añadiendo latencia IPC. La lectura directa sobre `np.memmap` de solo lectura desde SSD NVMe tiene latencia de microsegundos y consumo de RAM prácticamente nulo.
- **Prevención de fugas de grafo autograd:**
  - Todas las métricas registradas convierten tensores a escalares Python mediante `.item()` antes de acumular o escribir logs.
  - Se utiliza `optimizer.zero_grad(set_to_none=True)` al inicio y al cierre de cada paso de optimización.
  - La evaluación periódica y generación diagnóstica se ejecutan bajo `@torch.no_grad()` y restauran el estado `model.train()` en un bloque `finally`.
- **Guardia activa de RAM:** En cada paso se consulta `psutil.Process().memory_info().rss`; si supera `hardware.max_ram_gb * 1024`, el entrenador solicita parada ordenada y guarda el checkpoint vigente antes de terminar.
- **Control térmico de portátil:** Los flags `--max-session-steps` y `--max-session-minutes` permiten fragmentar entrenamientos largos (Fase 06) en sesiones cómodas de 2–4 horas sin pérdida de progreso.
