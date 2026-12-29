# INFORME DE CIERRE DE FASE 19 — PREENTRENAMIENTO `CIRYN-1-Base-50M`

- **Proyecto:** CIRYN-1, Hito 2 (`CIRYN-1-Base-50M`, `v0.2`)
- **Fase:** 19 — Preentrenamiento autoregresivo en Kaggle `2× T4` y puerta `v0.2`
- **Responsables:** Hernán y Owen
- **Plan:** [`PLAN_FASE_19_PRETRAINING_50M_COLAB_ALPHA.md`](../../Fases%20de%20implementacion/19_Pretraining_50M_Colab_Alpha/PLAN_FASE_19_PRETRAINING_50M_COLAB_ALPHA.md)
- **Fecha del informe:** 2026-12-28
- **Rama:** `features`
- **Estado:** **En cierre — pendiente confirmar la copia en Kaggle y la aprobación humana del release (revisión con Eduardo, 2026-12-30).**
- **Experimentos:** `EXP-19-PRETRAIN-50M-001` y `EXP-19-EVAL-ALPHA-50M` ([`REGISTRO_EXPERIMENTOS.md`](../06_Registro_de_Experimentos/REGISTRO_EXPERIMENTOS.md)).
- **Incidencias:** ninguna registrada en esta fase.

## Resumen ejecutivo
El preentrenamiento completó `15,023` pasos (`984,547,328` tokens) en una sesión. La evaluación base pasa los `11` chequeos automáticos del Criterio 4 y la revisión humana aprobó la coherencia con observaciones. El release `CIRYN-1-Base-50M-v0.2.0-pretrain` está exportado, verificado y copiado en Hugging Face y Google Drive. Faltan confirmar la copia en Kaggle y la aprobación humana.

**Fuentes de las cifras:** `experiments/EXP-19-PRETRAIN-50M-001/` y `experiments/EXP-19-EVAL-ALPHA-50M/`, salvo donde se indica otra fuente.

## Parte I — Los 18 puntos de la Regla 1

### 1. Objetivos establecidos
Los cuatro del plan (sección 3): configuración congelada, campaña de preentrenamiento, monitorización, y export, respaldo y evaluación del modelo base.

### 2. Actividades planificadas
Act. 19.1 (configuración y dataset en Kaggle), Act. 19.2 (entrenamiento) y Act. 19.3 (evaluación y release).

### 3. Actividades realizadas
- Criterio 4 congelado antes de evaluar (`6975768`).
- `EXP-19-PRETRAIN-50M-001` completado.
- `EXP-19-EVAL-ALPHA-50M` ejecutado.
- Revisión humana de coherencia (Owen, 2026-12-28).
- Export de `CIRYN-1-Base-50M-v0.2.0-pretrain` desde el checkpoint `step_00015023` con `scripts/export_release.py` (`ec2f0e6`): `model.safetensors`, `config_resolved.json`, `manifest.json` y `checksums.json`, sin `trainer_state.pt`. `model.safetensors`: `202,714,328` bytes, SHA-256 `236c7afcd6e27b3fb5bb3bc880f171b9554bb49c96b3b68d7a54ea81fbf1c10e`, el mismo evaluado en `EXP-19-EVAL-ALPHA-50M`.
- Copias: Hugging Face privado `Gabo79/ciryn-respaldos` (release en el commit `ced60db`; hitos en `570dbb0`) y Google Drive `CIRYN-2-Backups/Releases_Safetensors` (difiere de la planeada `CIRYN-1-Backups/05_Releases_Safetensors`).

### 4. Actividades no realizadas
- **[Pendiente de confirmación — Hernán]:** copia en Kaggle.
- **[Pendiente — equipo]:** aprobación humana de `CIRYN-1-Base-50M-v0.2.0-pretrain` (revisión con Eduardo, 2026-12-30).

### 5. Funcionalidades implementadas
`scripts/evaluate_base_50m.py`: perplejidad en `v1` y `v2`, 20 muestras, chequeos del Criterio 4 y resumen para la revisión humana.

`scripts/export_release.py` y `src/ciryn/training/release.py`: export y verificación de releases.

### 6. Cambios realizados (commits en `features`)
`6975768` (Criterio 4), `c6dbdb8` (métricas del entrenamiento) y `e3a860e` (evaluación y pruebas). `58f5891` (hitos) pertenece al cierre de la Fase 18. `5412d43` (revisión humana y bloque de 4 comillas en las muestras), `6c5e1d4` (documentación) y `ec2f0e6` (release).

### 7. Problemas y errores encontrados
- `3` pasos saltados por gradiente no finito (`skipped_steps: 3`): pasos `9432`, `12737` y `15018`. En cada uno la escala del `GradScaler` bajó de `1,048,576` a `524,288`, y el entrenamiento continuó.
  - **Fuente de los números de paso:** registrados en `logs/EXP-19-PRETRAIN-50M-001.jsonl` de la salida de Kaggle (fuera de Git, líneas `1034`, `1395` y `1648`); en `metrics.jsonl` versionado se reflejan en los registros de los pasos `9440`, `12740` y `15020`.
- La muestra 18 contiene tres comillas invertidas y rompía el Markdown de `summary.md`.

### 8. Causas
Pasos saltados: gradiente no finito en FP16; la causa de fondo no se investigó. Markdown: el bloque de cada muestra usaba tres comillas invertidas.

### 9. Soluciones aplicadas
Pasos saltados: el `GradScaler` omite el paso y reduce la escala. Markdown: bloques de cuatro comillas invertidas, con una prueba.

### 10. Problemas sin resolver
Los pendientes del punto 4.

### 11. Pruebas ejecutadas

| Prueba | Resultado |
| :--- | :--- |
| Chequeos automáticos del Criterio 4 | `11/11` PASA |
| `uv run pytest` (local, macOS, 2026-12-28) | `393 passed` |
| `uv run ruff check .` | `40` errores, todos en `experiments/` (archivos no tocados); `ruff check src tests scripts` sin errores |
| `uv run mypy` sobre el script y su prueba | Sin errores |
| SHA-256 de `v1.1.0-beta` local | `451c91e4...`, sin cambios |
| Carga de `CIRYN-1-Base-50M-v0.2.0-pretrain` (`export_release.py --verify-only`) | PASA en CPU FP32 y GPU (tabla en el punto 12) |

### 12. Resultados obtenidos

**Entrenamiento**

| Métrica | Resultado |
| :--- | :--- |
| Parámetros | `50,675,200` |
| Pasos / tokens | `15,023` / `984,547,328` |
| Tiempo de entrenamiento / sesión | `21,651.72 s` / `22,195.63 s` |
| Velocidad media | `45,472.02 tok/s` |
| PPL de validación final ES / EN | `21.758` / `23.5084` |
| VRAM máxima reservada por GPU / RAM máxima | `12,596 MB` / `3,653.09 MB` |

**Perplejidad en test**

| Split | Idioma | PPL | IC 95 % |
| :--- | :---: | ---: | :--- |
| `v1` | ES | `25.0501` | `24.2492`–`25.8775` |
| `v1` | EN | `26.5877` | `25.8087`–`27.3903` |
| `v2` | ES | `22.4564` | `22.2589`–`22.6557` |
| `v2` | EN | `24.3319` | `24.0968`–`24.5692` |

**Comparación contra `v0.5.0-alpha` (`dataset_v1`, mismo tokenizador)**

| Idioma | `v0.5.0-alpha` (IC 95 %) | `Base-50M` (IC 95 %) |
| :---: | :--- | :--- |
| ES | `47.43` [`46.00`, `48.92`] | `25.0501` [`24.2492`, `25.8775`] |
| EN | `53.58` [`52.08`, `55.13`] | `26.5877` [`25.8087`, `27.3903`] |

La línea base sale de [`REPORTE_EVALUACION_BASE.md`](../05_Evaluacion/REPORTE_EVALUACION_BASE.md). Los intervalos no se solapan.

**Generación y revisión de coherencia**
Idioma correcto `20/20`, `0` respuestas vacías, `rep-4 0.0008` y `distinct-2 0.9825`. Coherencia **aprobada con observaciones** (Owen, 2026-12-28):

> Gramática fluida y en el idioma correcto en 20/20; se mantiene en el tema al inicio. Errores factuales frecuentes y desvíos de tema a mitad de la continuación (p. ej. muestras 10, 14, 19), esperados en un modelo base de 50M sin SFT. En inglés se perciben más desvíos, en línea con su PPL ligeramente mayor. Cortes a mitad de frase por max_new_tokens=64 del protocolo.

Las `2` muestras de diagnóstico de `summary.json` (fuera del protocolo del Criterio 4) repiten frases en bucle.

**Release `CIRYN-1-Base-50M-v0.2.0-pretrain`**

Prueba de carga con `export_release.py --verify-only` y prompts de fotosíntesis ES/EN:

| Dispositivo | torch | Carga | Forward | `all_finite` | Pérdida ES / EN |
| :--- | :--- | ---: | ---: | :---: | :--- |
| CPU FP32, 4 hilos (PC de Hernán) | `2.9.1+cpu` | `2.13 s` | `1.13 s` | `true` | `2.621254` / `3.672777` |
| GPU Tesla T4 (Kaggle) | `2.11.0+cu130` | `2.35 s` | `0.80 s` | `true` | `2.621258` / `3.672779` |
| CPU FP32, Mac M5 (Owen) | `2.9.1` | `0.72 s` | `0.258 s` | `true` | `2.621251` / `3.672776` |

Continuación greedy idéntica en los tres: «se transforman en energía...» / «produce energy. This process is called photosynthesis...».

Integración local verificada: CIRYN-1 Studio + `ciryn-api --release` con este release en la Mac M5 (`161.8 tok/s`). Es un modelo base sin SFT: en formato chat responde de forma incoherente; es lo esperado y se trata en la Fase 20.

### 13. Resultados esperados no alcanzados
Ninguno en las métricas del Criterio 4. Falta confirmar la copia del release en Kaggle.

### 14. Decisiones técnicas tomadas
Umbrales del Criterio 4, acordados por Owen y Hernán el 2026-12-28 antes de la evaluación (plan, sección 14).

### 15. Desviaciones respecto al plan
- La corrida terminó en una sola sesión (`~6.2 h`) sin necesitar `--resume` (T19.2.2).
- No hubo telemetría directa del disco de `/kaggle/working`.
- La copia en Google Drive quedó en `CIRYN-2-Backups/Releases_Safetensors`, no en la planeada `CIRYN-1-Backups/05_Releases_Safetensors`.
- **[Pendiente]:** copia en Kaggle y aprobación (punto 4).

### 16. Recursos utilizados
Entrenamiento: Kaggle, 2× Tesla T4. Evaluación: CPU en macOS arm64, `16 GB` de RAM.

### 17. Conclusiones
El modelo base mejora con claridad la perplejidad de `v0.5.0-alpha` y pasa el Criterio 4. Es un modelo base sin SFT, con errores factuales y desvíos de tema. La fase no está cerrada.

### 18. Recomendaciones para la siguiente fase
1. Confirmar la copia en Kaggle y aprobar `CIRYN-1-Base-50M-v0.2.0-pretrain` antes de iniciar la Fase 20.
2. Tratar en la Fase 20 los errores factuales y desvíos de tema observados.

## Parte II — Los 10 puntos de la Regla 5

1. **Qué se terminó:** entrenamiento, evaluación base y revisión de coherencia.
2. **Qué quedó pendiente:** punto 4.
3. **Pruebas superadas:** las del punto 11.
4. **Errores encontrados:** los del punto 7.
5. **Cambios hechos:** punto 6.
6. **Commits generados:** `6975768`, `c6dbdb8`, `e3a860e`, `5412d43`, `6c5e1d4` y `ec2f0e6` (`58f5891` pertenece al cierre de la Fase 18).
7. **Estado de GitHub:** `origin/features` sincronizado hasta `ec2f0e6`; pendiente el commit y push de estos cambios y del cierre definitivo.
8. **Estado de la documentación:** informe, registro de experimentos, `AGENTS.md` y anexo del Hito 2 actualizados; pendiente de commit la actualización del release.
9. **Criterios de aceptación:**

| Criterio | Estado |
| :--- | :--- |
| 1. Campaña completa, árbol limpio, sin divergencias y `/kaggle/working < 20 GB` | **Cumplido salvo medición de disco:** `15,023` pasos, `git_dirty: false`, `3` pasos saltados recuperados. **No hay medición directa del disco.** Evidencia indirecta: `keep_last_k = 2` + `best/` + hitos `3750`/`7500`/`11250` → `6` checkpoints, `~3.65 GB` en total, muy por debajo de `20 GB` |
| 2. Release `CIRYN-1-Base-50M-v0.2.0-pretrain` exportado, cargado y respaldado | **Parcial:** exportado, cargado y copiado en Hugging Face y Google Drive; Kaggle **[Pendiente de confirmación — Hernán]** |
| 3. Mejora de PPL sobre `v0.5.0-alpha` | **Cumplido:** `25.0501 < 47.43` y `26.5877 < 53.58` |
| 4. Presupuesto y umbrales finales | **Cumplido:** `11/11` y revisión humana |
| 5. Releases históricos intactos y sin pesos en Git | **Parcial:** `v1.1.0-beta` verificado por SHA-256; los demás no están en este equipo. Sin `.bin`, `.safetensors` ni `.pt` en Git |

10. **Riesgos para la siguiente fase:** la copia de `CIRYN-1-Base-50M-v0.2.0-pretrain` en Kaggle está sin confirmar. La Fase 20 necesita la aprobación humana de `CIRYN-1-Base-50M-v0.2.0-pretrain`.
