# PLAN DE IMPLEMENTACIÓN — FASE 13: ENFRIAMIENTO EDUCATIVO (*MID-TRAINING ANNEALING*)
## CIRYN-1 (`v1.1.0-beta`) — `Fases de implementacion/13_Annealing_Educativo/`

- **Estado:** Plan formal elaborado en ciclo de extensión `v1.1.0-beta` (**NO iniciar sin aprobación humana — Regla 5 y Regla 20**)
- **Referencia arquitectónica:** `ANEXO_V1_1_MEJORAS_CPU.md` y `ADR-007` (`Documentacion/08_Decisiones_Tecnicas/ADRS_EXTENSION_V1_1.md`)

---

## 1. Identificación y Nombre de la Fase
**FASE 13 — Curaduría de Corpus Educativo de Alta Densidad y Enfriamiento (*Mid-Training Annealing*) en CPU (`~35M–45M` tokens).**

## 2. Objetivo General
Refinar los pesos base de **`CIRYN-1-small-v0.5.0-alpha`** (`10.62M` parámetros) mediante una fase controlada de enfriamiento (*mid-training annealing*) de `~40M` tokens sobre texto educativo y enciclopédico ultra-limpio en español e inglés (`55 % ES / 45 % EN`), buscando reducir la perplejidad real en `test_es` y `test_en` y mejorar la coherencia lingüística general antes del SFT v2 de la Fase 14.

## 3. Objetivos Específicos
1. Construir y congelar el corpus `anneal_v1` (`~40M` tokens `np.uint16`, `55 % ES / 45 % EN`) a partir exclusivamente de fuentes auditadas de máxima calidad pedagógica/enciclopédica (`Wikipedia ES/EN`, `Cosmopedia`, `FineWeb-Edu` y subconjunto estricto de `FineWeb-2` ES) con `0` solapamiento 13-gramas frente a `val_es`, `val_en`, `test_es`, `test_en` y `CIRYN-Eval-Chat-v1`.
2. Reutilizar `CIRYNTrainer` y el esquema de sesiones acotadas (`2–3` bloques de ~`2.5–3 h` con lanzadores `.bat` y parada segura `STOP_REQUESTED.flag`) partiendo de una copia inmutable de `CIRYN-1-small-v0.5.0-alpha` (`2fbc89cf...`), aplicando decaimiento suave `lr: 1.5e-4 → 1.0e-5` (warmup corto + decay coseno/lineal).
3. Evaluar formalmente `CIRYN-1-small-v0.7.0-anneal` frente a `CIRYN-1-small-v0.5.0-alpha` sobre los mismos `512` bloques no solapados de `test_es.bin` y `test_en.bin` (`EXP-13-ANNEAL-EVAL-001`) y las 20 muestras base sin *cherry-picking*.
4. Aplicar una **puerta cuantitativa estricta (Regla 16):** promover `v0.7.0-anneal` como base para Fase 14 únicamente si supera a `v0.5.0-alpha` en perplejidad de prueba real; respaldar el release y manifiestos en Google Drive (`03_Checkpoints_Pretraining/` y `05_Releases_Safetensors/`).

## 4. Alcance
- **Obligatorio:** `configs/data/anneal_v1.yaml`, `configs/train/anneal_small_v1.yaml`, script `scripts/build_anneal_dataset.py`, soporte `--init-from-release` en `scripts/train.py` (si no existe ya) para inicializar pesos desde `.safetensors` con optimizador limpio, entrenamiento reanudable `EXP-13-ANNEAL-SMALL-001` (`~1,220` pasos × `32,768` tok/paso ≈ `40.0M` tokens), evaluación `EXP-13-ANNEAL-EVAL-001`, exportación de `CIRYN-1-small-v0.7.0-anneal`, respaldo en Google Drive y documentación de cierre.
- **Opcional:** Lanzador `.bat` dedicado en `control_entrenamiento/` para pausar/reanudar cómodamente las 2–3 sesiones del *annealing*.
- **Fuera de alcance:** Modificar el tokenizador `CIRYN-Tok-v1`, cambiar la arquitectura `CIRYN-1-Small`, sobrescribir `v0.5.0-alpha` o ejecutar SFT conversacional (Fase 14).

## 5. Actividades, 6. Tareas y 7. Subtareas
- **Act. 13.1 — Curaduría y descontaminación de `anneal_v1` (Obligatoria)**
  - **T13.1.1:** Definir `configs/data/anneal_v1.yaml` con umbrales de calidad más estrictos que `pretrain_v1` (mayor densidad alfabética, menor ratio de símbolos, prioridad a artículos completos de Wikipedia ES/EN y `Cosmopedia` educativa; ~`22M` tok ES + ~`18M` tok EN = `~40M` tok).
  - **T13.1.2:** Implementar y ejecutar `scripts/build_anneal_dataset.py` reutilizando `src/ciryn/data/` (limpieza NFC, filtro idioma, MinHash LSH, PII y descontaminación 13-gramas obligatoria contra `val_es/en`, `test_es/en` y `CIRYN-Eval-Chat-v1`), verificando `remaining_overlap == 0` y generando `data/tokenized/anneal_v1/train.bin`.
- **Act. 13.2 — Preparación de inicialización desde `v0.5.0-alpha` y sesiones seguras (Obligatoria)**
  - **T13.2.1:** Añadir soporte auditado `--init-from-release <dir>` en `src/ciryn/training/trainer.py` / `scripts/train.py` que verifica SHA-256 del `.safetensors` origen, carga pesos en memoria sin tocar el directorio fuente, y crea un experimento independiente `EXP-13-ANNEAL-SMALL-001` con `AdamW` y scheduler nuevos.
  - **T13.2.2:** Escribir `configs/train/anneal_small_v1.yaml` (`B=2, T=512, grad_accum=32`, `max_steps=1,220` ≈ `39.98M` tok, `lr_max=1.5e-4`, `lr_min=1.0e-5`, `warmup_steps=60`, `eval_interval=100`, `checkpoint_interval=100`, `max_session_minutes=180`) y prueba unitaria de inicialización + no-mutación de origen.
- **Act. 13.3 — Ejecución del enfriamiento en CPU (`2–3` sesiones) (Obligatoria)**
  - **T13.3.1:** Ejecutar `EXP-13-ANNEAL-SMALL-001` en sesiones térmicamente seguras (~`6–8 h` totales estimadas a `~1,500–1,800 tok/s`, RAM `< 1.3 GB`), monitoreando `val_es` y `val_en` cada 100 pasos para detectar cualquier sobreajuste temprano.
  - **T13.3.2:** Exportar el mejor checkpoint (`best/`) como release inmutable `checkpoints/releases/CIRYN-1-small-v0.7.0-anneal/` con SHA-256 y `manifest.json`.
- **Act. 13.4 — Evaluación comparativa y puerta de promoción (Obligatoria)**
  - **T13.4.1:** Ejecutar `scripts/evaluate_base.py` (`EXP-13-ANNEAL-EVAL-001`) comparando cara a cara `v0.5.0-alpha` vs `v0.7.0-anneal` en `test_es.bin`, `test_en.bin` y la suite de 20 prompts con `min_p` de Fase 12.
  - **T13.4.2:** Respaldar `CIRYN-1-small-v0.7.0-anneal` en Google Drive (`03_Checkpoints_Pretraining/EXP-13-ANNEAL-SMALL-001/`), registrar métricas en `REGISTRO_EXPERIMENTOS.md` y emitir veredicto (`PROMOTE_TO_FASE_14` o `KEEP_V0_5_0_ALPHA`).

## 8. Dependencias
- Cierre aprobado de **Fase 12** (y existencia intacta de `v0.5.0-alpha`, `CIRYN-Tok-v1` y splits `val`/`test` de `dataset_v1`).

## 9. Orden de Ejecución
`Act. 13.1 (Corpus anneal_v1 sin fuga) → Act. 13.2 (Init-from-release + config + tests) → Act. 13.3 (Entrenamiento 2–3 sesiones CPU) → Act. 13.4 (Eval comparativa, respaldo Drive y cierre Regla 19)`.

## 10. Tecnologías y Herramientas
Python `3.11.9`, PyTorch `2.9.1+cpu` (FP32 AVX-512), `datasets`, `datasketch`, `fast-langdetect`, `safetensors`, `CIRYNTrainer`, `gdrive` CLI, `pytest`, `ruff`, `mypy`.

## 11. Archivos y Módulos Involucrados
- Configs: `configs/data/anneal_v1.yaml`, `configs/train/anneal_small_v1.yaml`.
- Código: `src/ciryn/training/trainer.py`, `scripts/train.py`, `scripts/build_anneal_dataset.py`, `tests/test_training.py`.
- Experimentos y Docs: `experiments/EXP-13-ANNEAL-DATA-001/`, `experiments/EXP-13-ANNEAL-SMALL-001/`, `experiments/EXP-13-ANNEAL-EVAL-001/`, `ESTRATEGIA_Y_INVENTARIO_DATOS.md`, `REGISTRO_EXPERIMENTOS.md`, `CHANGELOG_Y_VERSIONADO.md`, `AGENTS.md`, `INFORME_CIERRE_FASE_13.md`.

## 12. Estrategia de Implementación
Reutilización estricta de la infraestructura probada en Fases 03, 05, 06 y 07 (cero duplicación de código). Toda la experimentación se gobierna por YAML congelado, semillas fijas (`seed=1342`), verificación SHA-256 antes y después y pausa segura ante calor o `Ctrl+C`.

## 13. Pruebas Previstas
1. `tests/test_training.py`: prueba unitaria de `--init-from-release` verificando carga exacta de pesos, optimizador limpio, paso inicial `0` y que el SHA-256 del release origen (`v0.5.0-alpha`) no cambia.
2. Verificación automática de `0` solapamiento 13-gramas en `anneal_v1` frente a `val`/`test`/`CIRYN-Eval-Chat-v1`.
3. Regresión completa `pytest`, `ruff`, `mypy` y auditoría de `EXP-13-ANNEAL-EVAL-001`.

## 14. Criterios de Aceptación
1. `anneal_v1` (`~40M` tok, balance ES/EN ~55/45) construido con licencias auditadas y `0` contaminación verificada.
2. `EXP-13-ANNEAL-SMALL-001` completado con `0` NaN/Inf, RAM pico `<= 2.5 GB` y `v0.5.0-alpha` 100 % intacto.
3. Evaluación objetiva `EXP-13-ANNEAL-EVAL-001` ejecutada sobre `test_es`/`test_en`; solo se promueve `v0.7.0-anneal` a Fase 14 si mejora PPL real frente a `v0.5.0-alpha` (`47.43` / `53.58`).
4. Respaldo verificado en Google Drive, documentación actualizada y sincronización completa en GitHub.

## 15. Riesgos
- **R13.1:** Que un `lr_max` alto (`1.5e-4`) desestabilice la representación ya aprendida en `v0.5.0-alpha` y empeore `test_en` o `test_es`.
- **R13.2:** Repetición excesiva de los mismos documentos de `dataset_v1` provocando sobreajuste en `val`.
- **R13.3:** Fatiga térmica durante sesiones largas en portátil.

## 16. Plan de Contingencia
- **Ante R13.1:** Si en el paso `200` `val_mean` sube > `+0.08` nats respecto a `3.9020`, detener y relanzar con `lr_max = 8.0e-5` (o conservar `best/` si mejora antes de subir). Si al final no supera a `v0.5.0-alpha`, Fase 14 arranca automáticamente desde `v0.5.0-alpha` (cero retroceso).
- **Ante R13.2:** Aplicar deduplicación exacta + MinHash LSH y evaluar `val_es`/`val_en` cada 100 pasos con *early stopping* de selección por `best/`.
- **Ante R13.3:** Sesiones de `2–3 h`, opción `--threads 3` y paradas limpias `STOP_REQUESTED.flag`.

## 17. Entregables
Corpus local `anneal_v1` (gitignored) + manifiestos, `CIRYN-1-small-v0.7.0-anneal` (local + respaldo Drive), `EXP-13-ANNEAL-SMALL-001` y `EXP-13-ANNEAL-EVAL-001`, pruebas verdes, docs actualizados e `INFORME_CIERRE_FASE_13.md`.

## 18. Condiciones para Considerar Terminada la Fase
Cumplimiento íntegro de los 13 pasos de la **Regla 19**, verificación remota en GitHub y **aprobación humana explícita** antes de iniciar la Fase 14.
