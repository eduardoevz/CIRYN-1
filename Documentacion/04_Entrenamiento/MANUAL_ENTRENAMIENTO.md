# MANUAL DE ENTRENAMIENTO Y REANUDACIÓN — CIRYN-1
## Documento Obligatorio #17 — `Documentacion/04_Entrenamiento/`

- **Versión:** `1.0.0` (Creado y verificado en Fase 05)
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

## 4. Calibrar Rendimiento en CPU Local

Para medir rendimiento real con `AdamW`, lectura `memmap` de `dataset_v1/train.bin` y tiempos reales de guardado/carga de checkpoint:

```powershell
uv run python scripts/benchmark_training.py --experiment-id EXP-05-BENCH-SMALL
```

El reporte completo queda en `experiments/EXP-05-BENCH-SMALL/summary.json`. Si el equipo presenta ruido térmico elevado durante sesiones largas, se puede reducir a 3 hilos pasando `--threads 3` a `scripts/train.py`.

---

## 5. Inspección de Métricas y Salidas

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

## 6. Respaldo Externo de Checkpoints (Regla 18)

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
- `05_Releases_Safetensors`: `1pGyGIJequhujXkHZuQUCSphsI6wlcMEF` *(releases Alpha/Beta)*.
- `06_Experiment_Archives`: `1ULIx4C2ubfKqQoRP8dcuuA6zB1Opq4T2` *(archivos de experimentos exploratorios/humo)*.

---

## 7. Solución de Problemas Frecuentes

| Síntoma | Causa probable | Acción recomendada |
| :--- | :--- | :--- |
| `ValueError: Corrupción detectada en checkpoint` | Archivo truncado o disco alterado. | No usar ese directorio; reanudar desde el checkpoint anterior válido (`--resume checkpoints/<EXP-ID>/step_XXXXXXXX`) o `best`. |
| `RuntimeError: Pérdida no finita detectada` | `lr_max` excesivo o inestabilidad numérica. | Registrar incidencia (Regla 15), reducir `lr_max` (ej. `6e-4 -> 3e-4`) y ampliar `warmup_steps` en un nuevo `EXP-ID`. |
| `stop_reason: "max_ram_exceeded"` | Consumo RSS superior a `hardware.max_ram_gb` (`3.0 GB`). | Cerrar aplicaciones externas, confirmar `micro_batch_size=2` en `Small`, y reanudar con `--resume latest`. |
| Caída notable de `tokens/s` tras >30 min | Estrangulamiento térmico del CPU portátil. | Reducir a `--threads 3` o dividir en sesiones más cortas con `--max-session-minutes 60`. |
