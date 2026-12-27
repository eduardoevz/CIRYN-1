# MANUAL DE ENTRENAMIENTO Y REANUDACIÓN — CIRYN-1
## Documento Obligatorio #17 — `Documentacion/04_Entrenamiento/`

- **Versión:** `1.1.0-beta` *(Creado en Fase 05; actualizado con comandos SFT v1/v2, reconstrucción de datasets y certificación `v1.1.0-beta` — 2026-12-03)*
- **Audiencia:** Operación reproducible en Windows 11 CPU local (`C:\Projects\CIRYN-1`)
- **Prerrequisitos:** Entorno instalado ([MANUAL_INSTALACION.md](file:///C:/Projects/CIRYN-1/Documentacion/00_Gobierno_del_Proyecto/MANUAL_INSTALACION.md)), tokenizador `artifacts/tokenizer/ciryn_tok_v1/` y corpus `data/tokenized/v1/*.bin`.

---

## 1. Lista de Verificación Previa al Entrenamiento

Antes de iniciar cualquier corrida de entrenamiento:

```powershell
Set-Location "C:\Projects\CIRYN-1"

# 1. Confirmar entorno Python 3.11 + PyTorch CPU AVX-512
uv run python scripts/check_env.py

# 2. Confirmar que el código y los tests del entrenador están en verde
uv run pytest tests/test_training.py -v

# 3. Verificar que los splits binarios dataset_v1 existen
Get-ChildItem data\tokenized\v1\*.bin | Select-Object Name, Length
```

**Recomendaciones de estabilidad térmica en portátil (Regla 10):**
- Conectar el equipo a corriente eléctrica y mantener ventilación despejada.
- Cerrar aplicaciones pesadas innecesarias para conservar ≥ 4 GB de RAM libre.
- Usar `--max-session-minutes 120` (o `180`) en sesiones largas de Fase 06 para pausar limpiamente y dejar descansar el equipo.

---

## 2. Iniciar una Nueva Corrida de Entrenamiento

### 2.1. Corrida de humo en `CIRYN-1-Micro` (5M tokens, ~35–45 min)
```powershell
uv run python scripts/train.py `
  --model-config configs/model/micro_7m.yaml `
  --config configs/train/smoke_micro.yaml `
  --experiment-id EXP-05-HUMO-MICRO
```

### 2.2. Corrida fraccionada por límite de pasos o minutos (recomendado en sesiones largas)
```powershell
uv run python scripts/train.py `
  --model-config configs/model/micro_7m.yaml `
  --config configs/train/smoke_micro.yaml `
  --experiment-id EXP-05-HUMO-MICRO `
  --max-session-steps 150
```
Al llegar a los `150` pasos (o al agotarse `--max-session-minutes`), el entrenador completa el paso vigente, guarda atómicamente `step_00000150/`, actualiza `latest_checkpoint.txt` y finaliza con `stop_reason: "max_session_steps"`.

---

## 3. Detener y Reanudar de Forma Segura

### 3.1. Parada manual segura (`Ctrl+C`)
Si necesitas detener un entrenamiento en curso, presiona **`Ctrl+C` una sola vez**. El manejador `SIGINT` captura la señal, espera unos segundos a que concluya el paso de optimización actual, guarda un checkpoint atómico completo y escribe `summary.json` sin corromper ningún archivo.

### 3.2. Reanudación exacta (`--resume latest`)
Para continuar exactamente en el mismo paso, con los mismos momentos de `AdamW` y la misma secuencia aleatoria de lotes:

```powershell
uv run python scripts/train.py `
  --model-config configs/model/micro_7m.yaml `
  --config configs/train/smoke_micro.yaml `
  --experiment-id EXP-05-HUMO-MICRO `
  --resume latest
```

Otras opciones válidas para `--resume`:
- `--resume best`: reanuda desde el mejor checkpoint de validación (`checkpoints/<EXP-ID>/best/`).
- `--resume checkpoints/<EXP-ID>/step_00000300`: reanuda desde un paso concreto.

Al reanudar, el sistema **siempre verifica los SHA-256 de `checksums.json`** antes de cargar los pesos o el estado del optimizador. Si algún archivo sufrió corrupción, aborta con `ValueError("Corrupción detectada ...")` protegiendo el experimento.

---

## 4. Operación Simplificada con Lanzadores de 1 Clic (Fase 06 — 212M tokens)

Para ejecutar el pretraining largo de **`CIRYN-1-Small`** (`EXP-06-PRETRAIN-SMALL-001`, `6,470` pasos = `212,008,960` tokens) en sesiones cómodas de **2 a 4 horas** sin escribir comandos, usa la carpeta dedicada `control_entrenamiento\`:

1. **`control_entrenamiento\INICIAR_ENTRENAMIENTO_FASE06.bat`:**
   - Verifica que no haya otra sesión activa (`TRAINING_ACTIVE.lock`), muestra el avance actual y permite elegir bloques de `2h`, `3h` *(defecto automático en 10 s)*, `4h` o `3h` silencioso (`3` hilos).
   - Detecta automáticamente si existe checkpoint previo y reanuda bit-a-bit con `--resume latest` + verificación SHA-256.
   - Activa protección anti-suspensión en Windows (`SetThreadExecutionState`) durante el bloque y guarda checkpoints automáticos cada `100` pasos (~36 min).
2. **`control_entrenamiento\DETENER_ENTRENAMIENTO_FASE06.bat`:**
   - Crea el archivo bandera `STOP_REQUESTED.flag`, espera ~20–30 s a que concluya limpiamente el paso actual, guarda el checkpoint atómico, verifica su SHA-256 y confirma en pantalla que **ya es seguro apagar la computadora**.
3. **`control_entrenamiento\VER_PROGRESO_FASE06.bat`:**
   - Muestra en modo solo lectura la barra de progreso (`paso / 6,470`, `tokens / 212M`), estado `ACTIVO/DETENIDO`, últimas métricas `val_es`/`val_en`, hitos alcanzados (`50M`, `100M`, `150M`, `212M`) y horas restantes estimadas.

Para respaldar un hito alcanzado (`step_00001526`, `step_00003052`, `step_00004578`, `step_00006470` o `best`) en Google Drive (`03_Checkpoints_Pretraining/`):

```powershell
uv run python scripts/phase06_control.py backup-milestone --milestone best
```

---

## 5. Calibrar Rendimiento en CPU Local

Para medir rendimiento real con `AdamW`, lectura `memmap` de `dataset_v1/train.bin` y tiempos reales de guardado/carga de checkpoint:

```powershell
uv run python scripts/benchmark_training.py --experiment-id EXP-05-BENCH-SMALL
```

El reporte completo queda en `experiments/EXP-05-BENCH-SMALL/summary.json`. Si el equipo presenta ruido térmico elevado durante sesiones largas, se puede reducir a 3 hilos pasando `--threads 3` a `scripts/train.py`.

---

## 6. Inspección de Métricas y Salidas

Cada corrida genera:
- `experiments/<EXP-ID>/metrics.jsonl`: métricas paso a paso y evaluaciones `val_es` / `val_en`.
- `experiments/<EXP-ID>/summary.json`: resumen consolidado, pico RAM RSS y muestras diagnósticas.
- `logs/<EXP-ID>.jsonl`: log estructurado completo (ignorado por Git).
- `checkpoints/<EXP-ID>/`:
  - `step_XXXXXXXX/`: checkpoints rotativos (se conservan los últimos `keep_last_k` + `milestone_steps`).
  - `best/`: mejor modelo según pérdida media de validación `(val_es + val_en) / 2`.
  - `latest_checkpoint.txt`: puntero atómico al paso más reciente.

Ejemplo rápido en PowerShell para consultar las últimas 10 líneas de métricas de una corrida en curso:

```powershell
Get-Content experiments\EXP-05-HUMO-MICRO\metrics.jsonl -Tail 10
```

---

## 7. Respaldo Externo de Checkpoints (Regla 18)

Los checkpoints en `checkpoints/` están **estrictamente excluidos de GitHub** (`.gitignore`, Regla 12). Para respaldar un hito en Google Drive mediante el CLI `gdrive`:

```powershell
# Verificar conexión del plugin oficial
gdrive.cmd --version

# Subir pesos .safetensors, checksums.json y summary.json a la subcarpeta correspondiente
gdrive mutate upload checkpoints\<EXP-ID>\best\model.safetensors --parent <DRIVE_FOLDER_ID>
gdrive mutate upload checkpoints\<EXP-ID>\best\checksums.json --parent <DRIVE_FOLDER_ID>
gdrive mutate upload experiments\<EXP-ID>\summary.json --parent <DRIVE_FOLDER_ID>
```

IDs oficiales de carpetas en `CIRYN-1-Backups`:
- `03_Checkpoints_Pretraining`: `1WKevenCkflVnJskAsnFTiIFTGg639Avs` *(hitos de Fase 06)*.
- `04_Checkpoints_SFT`: `1ggLggbP7z417VVZGsW--s4kZ1HMV2p47` *(hitos de Fase 08)*.
- `05_Releases_Safetensors`: `1pGyGIJequhujXkHZuQUCSphsI6wlcMEF` *(releases Alpha, Beta `v1.0.0-beta` y `v1.1.0-beta`)*.
- `06_Experiment_Archives`: `1ULIx4C2ubfKqQoRP8dcuuA6zB1Opq4T2` *(archivos de experimentos exploratorios/humo)*.
- `07_Proyecto_Completo_ZIP`: `1U7zLZce4bGNsy6GxDuCFz6WpiQ15AFvN` *(respaldo portátil completo `CIRYN-1_v1.1.0-beta_PROYECTO_COMPLETO.zip` + `.sha256.txt`)*.

---

## 8. Solución de Problemas Frecuentes

| Síntoma | Causa probable | Acción recomendada |
| :--- | :--- | :--- |
| `ValueError: Corrupción detectada en checkpoint` | Archivo truncado o disco alterado. | No usar ese directorio; reanudar desde el checkpoint anterior válido (`--resume checkpoints/<EXP-ID>/step_XXXXXXXX`) o `best`. |
| `RuntimeError: Pérdida no finita detectada` | `lr_max` excesivo o inestabilidad numérica. | Registrar incidencia (Regla 15), reducir `lr_max` (ej. `6e-4 -> 3e-4`) y ampliar `warmup_steps` en un nuevo `EXP-ID`. |
| `stop_reason: "max_ram_exceeded"` | Consumo RSS superior a `hardware.max_ram_gb` (`3.0 GB`). | Cerrar aplicaciones externas, confirmar `micro_batch_size=2` en `Small`, y reanudar con `--resume latest`. |
| Caída notable de `tokens/s` tras >30 min | Estrangulamiento térmico del CPU portátil. | Reducir a `--threads 3` o dividir en sesiones más cortas con `--max-session-minutes 60`. |

---

## 9. Ajuste Conversacional Supervisado (SFT — Fase 08) y Auditoría Beta (Fase 11)

Para reproducir la curaduría y el entrenamiento SFT en dos etapas que produjeron `CIRYN-1-small-v0.6.1-sft` y el release certificado **`CIRYN-1-small-v1.0.0-beta`**:

```powershell
# 1. Preparar corpus sft_v1 (Stage-1) y sft_v1_stage2 (Stage-2 conciso, 0 fuga)
uv run python scripts/prepare_sft_data.py --config configs/sft/sft_small_v1.yaml --experiment-id EXP-08-SFT-DATA-001
uv run python scripts/prepare_sft_stage2.py --config configs/sft/sft_small_v1_stage2.yaml --experiment-id EXP-08-SFT-DATA-002

# 2. Entrenar SFT Stage-1 (3 épocas desde v0.5.0-alpha) y Stage-2 (+ 15% replay de pretraining)
uv run python scripts/train_sft.py --config configs/sft/sft_small_v1.yaml --experiment-id EXP-08-SFT-SMALL-001
uv run python scripts/train_sft.py --config configs/sft/sft_small_v1_stage2.yaml --experiment-id EXP-08-SFT-SMALL-002

# 3. Evaluar suite fija CIRYN-Eval-Chat-v1 (80 prompts ES/EN) y ejecutar auditoría Beta
uv run python scripts/evaluate_chat.py --release-dir checkpoints/releases/CIRYN-1-small-v1.0.0-beta --experiment-id EXP-08-EVAL-CHAT-002
uv run python scripts/audit_beta_release.py --experiment-id EXP-11-EVAL-BETA-FINAL
```

---

## 10. Reconstrucción Completa de Datasets y Pipeline `v1.1.0-beta` (Fases 02–15)

Los datasets públicos pesados (`data/raw/`, `data/processed/`, `data/tokenized/`) no se suben a GitHub ni a Google Drive (Regla 12). **Solo** si deseas volver a descargar y construir los datos para reentrenar desde cero en otro equipo, ejecuta los scripts reproducibles correspondientes (los 4 micro-corpora propios en `data_curated/*.jsonl` y el tokenizador `artifacts/tokenizer/ciryn_tok_v1/` ya vienen versionados en Git):

```powershell
# A) (Opcional) Reentrenar tokenizador CIRYN-Tok-v1 desde cero
uv run python scripts/train_tokenizer.py

# B) Descargar, limpiar, deduplicar y tokenizar el corpus base de pretraining (dataset_v1, 250.5M tok)
uv run python scripts/build_dataset.py

# C) (Opcional — experimento Fase 13) Construir corpus fresco de annealing educativo (anneal_v1, 43.8M tok)
uv run python scripts/build_anneal_dataset.py

# D) Construir SFT v2 extractivo + abstención + language_switch (desde fuentes Parquet abiertas + data_curated/)
uv run python scripts/prepare_sft_v2.py --profile full --experiment-id EXP-14-SFT-DATA-002
uv run python scripts/prepare_sft_v2.py --profile polish --experiment-id EXP-14-SFT-DATA-003

# E) Entrenar SFT v2 (base + pulido Stage-2) desde CIRYN-1-small-v0.5.0-alpha y combinar con Model Soup
uv run python scripts/train_sft.py --config configs/sft/sft_small_v2_c2.yaml --experiment-id EXP-14-SFT-V2-002
uv run python scripts/train_sft.py --config configs/sft/sft_small_v2_c3.yaml --experiment-id EXP-14-SFT-V2-003
uv run python scripts/merge_sft2_soup.py

# F) Reconstruir base Mini-RAG SQLite FTS5/BM25 (25,272 fichas) y certificar v1.1.0-beta
uv run python scripts/build_rag_index.py --experiment-id EXP-15-RAG-INDEX-001
uv run python scripts/evaluate_v1_1_release.py --experiment-id EXP-15-EVAL-V1_1-FINAL --promote-v1-1
```

> **Nota:** Si tu equipo **solo quiere usar CIRYN-1 sin reentrenar**, NO ejecute nada de esta sección; basta con ejecutar `uv run python scripts/fetch_release_assets.py --tag v1.1.0-beta` (descarga pesos + Mini-RAG ya entrenados desde GitHub Releases con verificación `SHA-256`).

---

## 11. Entrenar en Kaggle con 2× T4 (Hito 2, `ADR-012`)

Prepara el entorno como indica la sección 9 de `MANUAL_INSTALACION.md`. Desde la raíz del repositorio:

```bash
PYTHONPATH=src torchrun --standalone --nproc_per_node=2 scripts/train.py \
  --model-config configs/model/base_50m.yaml \
  --config configs/train/pretrain_base_50m_gpu.yaml \
  --experiment-id <EXP-ID> \
  --tokenized-dir /kaggle/input/<datos> \
  --checkpoint-root /kaggle/working/checkpoints
```

Para continuar en otra sesión, añade `--resume /kaggle/input/<salida-previa>/checkpoints/<EXP-ID>`. Usa el último checkpoint de esa carpeta, solo lee de ella y escribe en `--checkpoint-root`.

- **Configuración:** `pretrain_base_50m_gpu.yaml` tiene 15,023 pasos de 65,536 tokens: una pasada por los 984,571,366 tokens de entrenamiento de `dataset_v2`, sin contar validación y prueba. Tiene una rampa inicial de 751 pasos (5 %) y una tasa de aprendizaje máxima de `6e-4`, que baja hasta `6e-5`. Son decisiones del equipo del 2026-12-20 y del 2026-12-23 (acuerdo 6). Evalúa cada 250 pasos y guarda un checkpoint cada 750 (confirmado el 2026-12-26). Los hitos son los pasos `3750`, `7500`, `11250` y `15023` (Owen y Hernán, 2026-12-27). Con la velocidad medida en el ensayo B3, la corrida tardaría unas 6.9 horas (estimado).
- **Una sola pasada:** con `require_single_pass: true`, el entrenamiento no arranca si los 15,023 pasos no recorren exactamente una vez el `train.bin` cargado; por ejemplo, si se montó `dataset_v1`. Para repetir el ensayo B3, que usa datos sintéticos, hace falta una configuración con `require_single_pass: false`.
- **Precisión:** FP16 con `GradScaler`. Si un gradiente no es finito, ese paso se salta y se cuenta en `skipped_steps`. Tras 20 saltos seguidos, el entrenamiento se detiene con un error.
- **Datos:** `sampler_mode: sequential_epoch` recorre todas las ventanas barajadas, sin repetir ninguna dentro de la época ni entre las dos GPU.
- **Lote:** `target_effective_batch_tokens` fija los tokens por paso; la acumulación se calcula según el número de GPU.
- **Checkpoints (`ciryn_ckpt_v2`):** añaden el estado de `GradScaler`, la posición en los datos y el estado aleatorio de cada GPU. Los `v1` se siguen leyendo, salvo con `sequential_epoch`, porque no guardan la posición.
- **`best/`:** se escribe en la sesión que mejora la validación. Si una sesión no mejora, el mejor modelo sigue en la salida de la anterior.

### Comprobaciones antes de entrenar

1. **Datos:** en el panel *Input* de Kaggle tiene que estar `owensang/ciryn-dataset-v2-1b`, no el de `v1`. Confirma la ruta con `ls /kaggle/input/` y úsala en `--tokenized-dir`.
2. **Integridad:** compara la huella y el tamaño de los cinco `.bin` con los que guarda `meta.json`. `train.bin` tiene que pesar `1,969,142,732` bytes. Tienen que salir `True True` en los cinco:

   ```python
   import hashlib, json, pathlib
   d = pathlib.Path("/kaggle/input/<datos>")
   meta = json.loads((d / "meta.json").read_text())
   for nombre, info in meta["splits"].items():
       h = hashlib.sha256()
       with open(d / f"{nombre}.bin", "rb") as f:
           for bloque in iter(lambda: f.read(1 << 24), b""):
               h.update(bloque)
       ruta = d / f"{nombre}.bin"
       print(nombre, h.hexdigest() == info["sha256"], ruta.stat().st_size == info["bytes_on_disk"])
   ```

3. **Código:** el notebook clona la punta de `features`, así que antes de lanzar GitHub tiene que tener los commits definitivos. Con `--require-clean-git`, el entrenamiento no arranca si el clon tiene cambios, y el commit usado queda en `metadata.json`.
4. **GPU:** dos T4, que el notebook comprueba con `nvidia-smi`, y al menos 8 horas libres de la cuota semanal de Kaggle.
5. **Al arrancar:** el log muestra primero una línea como esta, y después `step=1/15023`:

   ```text
   Plan | datos=/kaggle/input/<datos> | train=984,571,366 tokens | max_steps=15023 (una pasada: 15023) | warmup=751 | 65,536 tokens por paso | eval cada 250 | checkpoint cada 750
   ```

   Si el dataset no es el correcto, el entrenamiento se detiene con el error «no es una pasada».
6. **Hitos:** `milestone_steps: [3750, 7500, 11250, 15023]`, aproximadamente cada cuarto del entrenamiento (Owen y Hernán, 2026-12-27). Se guardan aunque no coincidan con los 750 y no se borran; cada uno ocupa unos 580 MB. Además se conservan los dos últimos checkpoints y `best/`.

El tokenizador no hace falta comprobarlo: viene en el repositorio y el preentrenamiento no lo usa, porque los datos ya están tokenizados.

**Verificado en CPU:** FP16 emulado, pasos saltados, reanudación exacta y dos procesos con `gloo`, que dan los mismos pesos que uno solo. **Verificado en Kaggle (`EXP-17-MOTOR-KAGGLE-001`):** dos T4 con `nccl`, `39,234 tok/s`, `12.6 GB` por GPU y continuación desde `/kaggle/input/`. **Ensayo de 75 minutos (`EXP-17-BENCH-50M-GPU`):** `40,371 tok/s` estables y `0` pasos saltados. Los umbrales aprobados están en la sección 7.4 de `ESPECIFICACION_ENTRENAMIENTO.md`.
