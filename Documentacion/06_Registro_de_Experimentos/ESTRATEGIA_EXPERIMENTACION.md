# ESTRATEGIA DE EXPERIMENTACIÓN Y TRAZABILIDAD — CIRYN-1
## Documento Obligatorio #10 — `Documentacion/06_Registro_de_Experimentos/`

- **Versión:** `1.0.0` (Creado en Fase 05)
- **Gobernanza:** Regla 8, Regla 9, Regla 14, Regla 16, Regla 17 y Regla 18

---

## 1. Propósito

Garantizar que todo avance de **CIRYN-1** se base en evidencia empírica reproducible, comparable y libre de sesgos o métricas inventadas. Ningún cambio de hiperparámetros, arquitectura o mezcla de datos se promueve a la línea principal sin un experimento registrado con resultados medidos.

---

## 2. Convención Oficial de Identificadores (`EXP-ID`)

Todo experimento significativo recibe un identificador inmutable con uno de los siguientes formatos aprobados:

- **Estándar cronológico:** `EXP-<FASE>-<YYYYMMDD>-<NNN>` (ej. `EXP-02-20261128-001`, `EXP-04-20261128-001`).
- **Hito nombrado único de fase:** `EXP-<FASE>-<ETIQUETA>` cuando identifica un hito único inequívoco del plan de fase (ej. `EXP-03-MINI-CHECK`, `EXP-05-BENCH-SMALL`, `EXP-05-HUMO-MICRO`).

**Prohibiciones (Regla 9):**
- Nunca reutilizar un `EXP-ID` para configuraciones incompatibles ni sobrescribir resultados de una corrida previa exitosa.
- Si una corrida es reanudada legítimamente con `--resume` bajo la misma configuración inmutable, continúa añadiendo eventos a su `metrics.jsonl` y actualiza su `summary.json` acumulativo conservando la evaluación inicial de paso 0.

---

## 3. Estructura de Artefactos por Experimento

Cada experimento produce dos capas claramente separadas (Regla 12):

### 3.1. Capa ligera y auditable — **Trackeada en GitHub** (`experiments/<EXP-ID>/`)
- `config_resolved.json`: configuración exacta fusionada (`base.yaml` + `model/*.yaml` + `train/*.yaml` + overrides CLI).
- `git_commit.txt`: hash SHA-1 completo del commit Git activo al iniciar.
- `hardware_snapshot.json`: SO, versión Python/PyTorch, núcleos físicos/lógicos, hilos activos y memoria RAM disponible.
- `metrics.jsonl`: serie temporal append-only con un objeto JSON por evento (`train_step`, `eval`, `checkpoint`, `benchmark_case`).
- `summary.json`: resumen consolidado del experimento (pasos, tokens, tiempos, pérdidas/PPL inicial y final, mejor validación, pico RSS, muestras diagnósticas y motivo de cierre).

### 3.2. Capa pesada local — **Excluida de Git** (`.gitignore`) y **respaldada externamente en Drive** según criterio
- `checkpoints/<EXP-ID>/step_XXXXXXXX/` y `checkpoints/<EXP-ID>/best/`: pesos `.safetensors` + `trainer_state.pt` + `checksums.json`.
- `logs/<EXP-ID>.jsonl`: registro detallado estructurado de ejecución.
- **Política de respaldo en Google Drive (`CIRYN-1-Backups`, Regla 18):**
  - `01_Tokenizer/`: artefacto congelado `CIRYN-Tok-v1` *(ya respaldado en Fase 02)*.
  - `02_Dataset_Manifests/`: manifiestos y auditorías de `dataset_v1` *(ya respaldado en Fase 03)*.
  - `03_Checkpoints_Pretraining/`: reservado exclusivamente para los hitos oficiales de pretraining de la Fase 06 (`25M`, `50M`, `100M`, `150M`, `212M` tokens y `best/`).
  - `04_Checkpoints_SFT/`: checkpoints y evaluaciones de Fase 08.
  - `05_Releases_Safetensors/`: versiones empaquetadas Alpha/Beta listas para inferencia.
  - `06_Experiment_Archives/`: pruebas de verificación de respaldo y archivos históricos de experimentos exploratorios o de humo.

---

## 4. Protocolo Científico de Cambios (Una Variable a la Vez)

1. **Establecer línea base (Baseline):** Registrar la corrida de referencia con semilla fija (`seed = 42`), misma partición de validación (`val_es.bin`, `val_en.bin`) y mismas ventanas deterministas (`iter_eval_batches`).
2. **Hipótesis explícita:** Antes de lanzar una variante (`exp`), formular qué métrica debe mejorar y qué costo computacional o de memoria implica.
3. **Cambio aislado:** Modificar **una sola variable principal** por corrida (por ejemplo, `lr_max`, `grad_accum_steps`, `num_threads` o `micro_batch_size`).
4. **Criterio objetivo de promoción:** Un cambio se adopta únicamente si:
   - Mejora la pérdida/PPL media en validación (`0.5 * (val_es + val_en)`) sin degradar severamente el español ni el inglés, **o**
   - Aumenta `tokens/s` reales o reduce RAM pico sin empeorar convergencia, **y**
   - Mantiene 100% estabilidad numérica (0 NaN/Inf) y RSS ≤ `3.0 GB`.
5. **Registro obligatorio:** Toda corrida —exitosa, fallida o cancelada— se anota en [REGISTRO_EXPERIMENTOS.md](file:///C:/Projects/CIRYN-1/Documentacion/06_Registro_de_Experimentos/REGISTRO_EXPERIMENTOS.md) (#19). Los fallos relevantes generan además entrada en `Documentacion/07_Registro_de_Incidencias/` (Regla 15).

---

## 5. Estrategia de Escalamiento Progresivo (Regla 10)

| Escalón | Objetivo | Escala típica | Duración objetivo | Criterio de avance |
| :---: | :--- | :--- | :---: | :--- |
| **Nivel 0** | Tests matemáticos (`pytest`) | Modelo tiny (~30K params), 2–6 pasos | `< 10 s` | Overfit `< 0.25`, `grad_accum` equivalente, resume exacto, detección de corrupción. |
| **Nivel 1** | Calibración hardware (`EXP-05-BENCH-*`) | `Micro` y `Small` sobre `dataset_v1` real | `3–6 min` | Medir `tok/s` reales con `AdamW`, pico RSS `< 3 GB`, E/S checkpoint. |
| **Nivel 2** | Prueba de humo (`EXP-05-HUMO-MICRO`) | `CIRYN-1-Micro`, `5M` tokens (`611` pasos) | `~35–45 min` | Descenso claro de `val_es`/`val_en` desde `~9.75`, reanudación en vivo sin pérdida, 0 NaN. |
| **Nivel 3** | Pretraining Alpha (`Fase 06`, Hito 100M) | `CIRYN-1-Small`, `100M` tokens | Sesiones de `2–4 h` | Superar criterios Alpha (Plan Maestro §30.1) y evaluación en `test_es`/`test_en` (Fase 07). |
| **Nivel 4** | Pretraining Beta (`Fase 06`, 212M) | `CIRYN-1-Small`, `212M` tokens ($20N$) | Sesiones de `2–4 h` | Base óptima Chinchilla lista para SFT (Fase 08). |

---

## 6. Métricas Primarias y Diagnósticos Obligatorios

- **Convergencia:** `train_loss`, `val_es_loss`, `val_es_ppl`, `val_en_loss`, `val_en_ppl`, `val_mean_loss`.
- **Estabilidad numérica:** `grad_norm` (antes/después de clipping a `1.0`), tasa de `lr`, conteo de eventos no finitos (`0` exigido).
- **Eficiencia real en hardware:** `tokens_per_sec` (instantáneo, por sesión y acumulado), `effective_gflops`, `step_ms`, `peak_rss_mb`.
- **Muestras cualitativas diagnósticas:** 2 prompts fijos (1 ES + 1 EN) con decodificación determinista `greedy` al cierre de cada corrida para inspeccionar visualmente evolución léxica/sintáctica, siempre bajo la advertencia de Regla 16 (una corrida de 5M tokens no produce todavía un asistente coherente).
