# PLAN DE IMPLEMENTACIÓN — FASE 19: PREENTRENAMIENTO AUTOREGRESIVO `CIRYN-1-Base-50M` (KAGGLE SOLO `2× T4`) Y PUERTA `v0.2`
## CIRYN-1 Hito 2 (`CIRYN-1-Base-50M` / `v0.2` en rama `features`) — `Fases de implementacion/19_Pretraining_50M_Colab_Alpha/`

- **Estado:** **Aprobado por el equipo el 2026-12-19 (acuerdos cerrados `#1 A`, `#2 C`, `#3 C`, `#4 A`, `#5 B`, `#6 C`, `#7 A`, `#12 B`, `#13 B`, `#15 A`, `#16 A`, `#17 A` — Reglas 3, 5, 10 y 20)**
- **Referencia arquitectónica:** [ANEXO_HITO_2_ESCALADO_50M_COLAB.md](../00_Plan_Maestro/ANEXO_HITO_2_ESCALADO_50M_COLAB.md), `ADR-011`, `ADR-012` y `ADR-013` ([ADRS_HITO_2_50M_COLAB.md](../../Documentacion/08_Decisiones_Tecnicas/ADRS_HITO_2_50M_COLAB.md))
- **Responsables:** Hernán (ejecución Kaggle solo `2× T4` y gestión de checkpoints/respaldo triple) + Owen (seguimiento de curvas, validación y puerta `v0.2`)
- **Hallazgos cubiertos:** `Lim 9`, `Lim 12`, `L-07`, `L-13`, `L-16`, `G-01`, `G-07`.

---

## 1. Identificación y Nombre de la Fase
**FASE 19 — Preentrenamiento Autoregresivo Controlado de `CIRYN-1-Base-50M` (`50.68M` Parámetros, `T = 1,024`) en Kaggle Solo `2× T4` (`FP16 + GradScaler`) y Certificación Base `v0.2` en Rama `features`.**

## 2. Objetivo General
Ejecutar el preentrenamiento autoregresivo desde cero de **`CIRYN-1-Base-50M`** (`50,675,200` parámetros, **`T = 1,024` `#16 A`**, **`CIRYN-Tok-v1` `16,384` `#15 A`**, **sin máscara de documento `#7 A`**) sobre `dataset_v2` (**separado estrictamente de SFT v2, `#13 B`**, con **mezcla en línea por secuencia `#5 B`** y **receta ajustada al tamaño real `#6 C`**) usando **Kaggle Notebooks en solo `2× NVIDIA T4` (`sm_75`, `#17 A`) con DDP `FP16 + GradScaler` (`#4 A`)**, precedido por la **prueba previa en Kaggle antes de A1/B1 (`#1 A`)** y el **ensayo B3 corto de 1–2 h (`#12 B`)**, respetando el límite de `20 GB` persistentes en `/kaggle/working`, manteniendo la **Capa 1: textos originales crudos conservados con plazo de borrado (`#3 C`)**, respaldando hitos en **Kaggle + Google Drive + Hugging Face privado (`#2 C`)** y certificando el modelo base **`CIRYN-1-Base-50M-v0.2`** (rama `features`).

## 3. Objetivos Específicos
1. Congelar la configuración definitiva `configs/train/pretrain_base_50m_gpu.yaml` con hiperparámetros calibrados a partir de la **prueba previa en Kaggle (`#1 A`)**, el **ensayo B3 corto de 1–2 h (`#12 B`)** (`EXP-17-BENCH-50M-GPU`) y **ajustando la receta al tamaño real del corpus limpio obtenido (`#6 C`)**: `15,023` pasos × `65,536` tokens/paso = `984,547,328` tokens (una pasada completa sobre `train.bin` de `dataset_v2`).
2. Ejecutar la campaña **`EXP-19-PRETRAIN-50M-001`** por sesiones controladas en **Kaggle solo `2× T4` (`#17 A`)** (corridas en segundo plano `<= 12 h` con *Save & Run All* y parada limpia mediante `max_session_minutes` con margen de cierre), manteniendo el **preentrenamiento separado de SFT v2 (`#13 B`)**:
   - Montar `dataset_v2` (`train.bin`, `val_es.bin`, `val_en.bin`, `test_*.bin`) como **Kaggle Dataset privado de solo lectura en `/kaggle/input/`** y operar con **mezcla en línea por secuencia (`#5 B`)** y **sin máscara de documento (`#7 A`)**.
   - Mantener **rotación automática estricta en `/kaggle/working/checkpoints/`** (`keep_last_k = 2..3` + `best/`) para permanecer por debajo del tope de **`20 GB` persistentes** y aplicar a los datos la **Capa 1: textos originales crudos conservados con plazo de borrado (`#3 C`)**.
   - Reanudar cada nueva corrida de `12 h` leyendo el último checkpoint desde el **output de la versión anterior del Notebook** (`/kaggle/input/<notebook-output-previo>/`) o desde el **respaldo triple Kaggle + Google Drive + Hugging Face privado (`#2 C`)**.
3. Monitorizar en cada sesión la estabilidad numérica (`0` `NaN` sin recuperación), escala de `GradScaler` (`#4 A`), norma de gradientes (tras `scaler.unscale_`), telemetría real de VRAM (`max_memory_allocated` / `max_memory_reserved`), uso de disco en `/kaggle/working` y RSS, además de las curvas de validación `val_es` y `val_en` sin solapamiento entre ranks DDP.
4. Exportar, verificar físicamente por SHA-256 en el **respaldo triple Kaggle + Google Drive (`05_Releases_Safetensors/`) + Hugging Face privado (`#2 C`)** y evaluar sobre `test_es` y `test_en` el modelo base **`CIRYN-1-Base-50M-v0.2`**, comparando su perplejidad directamente contra `CIRYN-1-small-v0.5.0-alpha` (`47.43 / 53.58`) al conservar el mismo tokenizador `CIRYN-Tok-v1` (`16,384`, `#15 A`).

## 4. Alcance
- **Obligatorio:** Configuración congelada `configs/train/pretrain_base_50m_gpu.yaml` (receta ajustada al tamaño real `#6 C`), publicación de `dataset_v2` como Kaggle Dataset privado (solo lectura en `/kaggle/input/`), ejecución trazada `EXP-19-PRETRAIN-50M-001` en **solo `2× T4` (`#17 A`)** con commit limpio (`git_dirty == false`), rotación de checkpoints `<= 20 GB` en `/kaggle/working`, **Capa 1: textos originales crudos conservados con plazo de borrado (`#3 C`)**, **respaldo triple Kaggle + Google Drive + Hugging Face privado (`#2 C`)**, evaluación de perplejidad base `EXP-19-EVAL-ALPHA-50M`, exportación inmutable del release base **`CIRYN-1-Base-50M-v0.2`** (rama `features`) e `INFORME_CIERRE_FASE_19.md`.
- **Opcional:** Continuación planificada vía `--resume` en sesiones adicionales de `12 h` post-hito en Kaggle `2× T4`.
- **Fuera de alcance:** Ajuste conversacional SFT v2/v3 (separado estrictamente por `#13 B`, pertenece a Fase 20), máscara de documento (descartada por `#7 A`), rutas GPU `1× T4` (cerrado por `#17 A`), modificaciones al Mini-RAG (Fase 20), cambios de frontend (Fase 21) o sobrescritura de `CIRYN-1-small-v0.5.0-alpha` / `v1.1.0-beta`.

## 5. Actividades, 6. Tareas y 7. Subtareas
- **Act. 19.1 — Congelación de Configuración y Preparación de Kaggle Dataset Privado (Obligatoria)**
  - **T19.1.1:** Fijar en `configs/train/pretrain_base_50m_gpu.yaml` los parámetros exactos de optimizador (`AdamW`, `betas=(0.9, 0.95)`, `weight_decay=0.1` en 2D), programa LR (*warmup* + coseno), `micro_batch_size`, `grad_accum_steps`, `target_effective_batch_tokens`, `keep_last_k` (`2` o `3`), `max_session_minutes` (con margen antes de las `12 h` de Kaggle), hitos `[3750, 7500, 11250, 15023]` y `15,023` pasos (`984,547,328` tokens) según la decisión cerrada de `ADR-013`.
  - **T19.1.2:** Subir `dataset_v2` (`train.bin`, `val_*.bin`, `test_*.bin` + manifiesto SHA-256 LF) como **Kaggle Dataset privado** montado en `/kaggle/input/<slug>/` y verificar antes de la sesión 1: `git status` limpio, verificación SHA-256 de los binarios en `/kaggle/input/`, acelerador `GPU T4 x2` activo y cuota semanal disponible.
- **Act. 19.2 — Ejecución Sesionada de `EXP-19-PRETRAIN-50M-001` en Kaggle `T4 x2` (Obligatoria)**
  - **T19.2.1:** Lanzar sesiones en segundo plano (*Save & Run All*, `<= 12 h`) con guardado periódico de checkpoints atómicos `ciryn_ckpt_v2` en `/kaggle/working/checkpoints/` (rank 0) y **rotación automática (`keep_last_k = 2..3` + `best/`)** verificando que el uso total de `/kaggle/working` se mantenga muy por debajo de `20 GB`, registrando `loss`, `val_es`, `val_en`, `grad_norm`, `scaler_scale`, `tok/s`, `vram_max_allocated_mb`, `vram_max_reserved_mb` y `rss_mb`.
  - **T19.2.2:** Reanudar cada sesión siguiente estrictamente mediante `--resume` apuntando al último checkpoint del **output de la versión anterior del Notebook** (`/kaggle/input/<notebook-output-previo>/checkpoints/...`) o respaldo externo, escribiendo los nuevos checkpoints en `/kaggle/working/checkpoints/` y comprobando SHA-256, continuidad exacta de `global_step`, `tokens_seen`, `lr`, estado del sampler secuencial y `scaler_state_dict` (sin modificar silenciosamente hiperparámetros — Regla 9).
  - **T19.2.3:** Al cerrar cada sesión o alcanzar un hito intermedio, respaldar el checkpoint de hito en el **respaldo triple Kaggle + Google Drive (`03_Checkpoints_Pretraining/EXP-19-PRETRAIN-50M-001/`) + Hugging Face privado (`#2 C`)** antes de que sea rotado en `/kaggle/working`, y comprobar el estado de la Capa 1: textos originales crudos conservados con plazo de borrado (`#3 C`).
- **Act. 19.3 — Evaluación Base y Puerta `CIRYN-1-Base-50M-v0.2` (Obligatoria)**
  - **T19.3.1:** Ejecutar `EXP-19-EVAL-ALPHA-50M` evaluando `test_es` y `test_en` (tanto splits `v1` para comparación directa contra `v0.5.0-alpha` `47.43 / 53.58`, como splits `v2` de Fase 18) con intervalos de confianza, además de pruebas de generación libre base (coherencia ES/EN, sin colapsos repetitivos extremos).
  - **T19.3.2:** Exportar `checkpoints/releases/CIRYN-1-Base-50M-v0.2/model.safetensors` + manifiesto SHA-256 LF, respaldar en **Kaggle + Google Drive (`05_Releases_Safetensors/CIRYN-1-Base-50M-v0.2/`) + Hugging Face privado (`#2 C`)** y confirmar integridad física mediante re-lectura del hash.

## 8. Dependencias
- Cierre y aprobación humana de **Fase 17** (motor GPU solo `2× T4` calibrado en `EXP-17-BENCH-50M-GPU`, prueba previa `#1 A`, ensayo B3 corto `#12 B`, rotación `<= 20 GB` y `--resume` desde solo lectura) y **Fase 18** (`dataset_v2` limpio `55 % ES / 45 % EN` y descontaminado con `CIRYN-Tok-v1`).
- Aprobación del equipo el `2026-12-19` de este `PLAN_FASE_19` y de `ADR-013` (versión objetivo `v0.2` en rama `features`).

## 9. Orden de Ejecución
`Act. 19.1 (Config congelada ajustada al tamaño real #6 C + Kaggle Dataset privado + verificación SHA-256) → Act. 19.2 (Sesiones <= 12 h EXP-19-PRETRAIN-50M-001 en Kaggle solo 2× T4 #17 A con rotación 20 GB, Capa 1 #3 C, --resume desde output previo y respaldo triple #2 C) → Act. 19.3 (EXP-19-EVAL-ALPHA-50M, exportación y verificación triple de CIRYN-1-Base-50M-v0.2) → Cierre Regla 19`.

## 10. Tecnologías y Herramientas
**Kaggle Notebooks solo `GPU T4 x2` (`#17 A`, `~30 h/semana`, *Save & Run All* `<= 12 h`, `/kaggle/input/` solo lectura, `/kaggle/working/` `<= 20 GB`)**, PyTorch CUDA `FP16 + GradScaler` (`#4 A`), `torchrun` DDP `nccl`, respaldo triple **Kaggle + Google Drive (`CIRYN-1-Backups`) + Hugging Face privado (`#2 C`)**, `safetensors`, `numpy` (`memmap`), `CIRYN-Tok-v1` (`16,384`), `pytest`, `ruff`, `mypy`.

## 11. Archivos y Módulos Involucrados
- Configuraciones: `configs/model/base_50m.yaml`, `configs/train/pretrain_base_50m_gpu.yaml`, `configs/eval/base_eval.yaml`.
- Evaluación: `scripts/evaluate_base_50m.py`, `tests/test_evaluate_base_50m.py`.
- Artefactos de experimento (solo metadatos/resúmenes en Git; binarios y pesos gitignored, en el respaldo triple Kaggle + Google Drive + Hugging Face privado `#2 C`): `experiments/EXP-19-PRETRAIN-50M-001/`, `experiments/EXP-19-EVAL-ALPHA-50M/`.
- Documentación: `Documentacion/06_Registro_de_Experimentos/REGISTRO_EXPERIMENTOS.md`, `Documentacion/07_Registro_de_Incidencias/` (si ocurren eventos), `Documentacion/09_Informes_de_Fases/INFORME_CIERRE_FASE_19.md`.

## 12. Estrategia de Implementación
Entrenamiento estrictamente determinista y reanudable en sesiones acotadas (`<= 12 h` con parada limpia antes del timeout de Kaggle) que absorben límites de sesión sin pérdida de progreso. El corpus se lee directamente en modo solo lectura desde `/kaggle/input/`, `/kaggle/working/` conserva únicamente los últimos `2–3` checkpoints + `best/` (`< 20 GB`), y cada hito se respalda en Kaggle + Google Drive + Hugging Face privado (`#2 C`) tras verificar su SHA-256. No se modifica ningún parámetro del experimento en curso (cualquier cambio mayor abre un nuevo ID `EXP-19-PRETRAIN-50M-002`, Regla 9).

## 13. Pruebas Previstas
1. Verificación previa de integridad SHA-256 de `dataset_v2` en `/kaggle/input/` y de `CIRYN-Tok-v1` en el entorno Kaggle.
2. Verificación de continuidad exacta de pérdida, `lr` y `tokens_seen` en la primera reanudación real `--resume` entre la versión 1 y la versión 2 del Notebook de Kaggle (lectura desde output previo en `/kaggle/input/` y escritura rotada en `/kaggle/working/`).
3. Evaluación determinista `EXP-19-EVAL-ALPHA-50M` sobre `test_es` y `test_en` + prueba de carga del release `.safetensors` resultante tanto en GPU (Kaggle) como en **CPU FP32** en equipo local.

## 14. Criterios de Aceptación
1. Campaña `EXP-19-PRETRAIN-50M-001` completada hasta el hito de tokens definido al ajustar la receta al tamaño real (`#6 C`) con `git_dirty == false`, `0` divergencias no recuperadas, `/kaggle/working` siempre `< 20 GB` y trazabilidad completa de sesiones/VRAM/RSS.
2. Release base **`CIRYN-1-Base-50M-v0.2`** (rama `features`) exportado en `.safetensors`, validado en carga CPU FP32 y GPU, y respaldado con verificación física SHA-256 en **Kaggle + Google Drive + Hugging Face privado (`#2 C`)**.
3. Mejora verificada de perplejidad sobre `test_es` y `test_en` respecto a `CIRYN-1-small-v0.5.0-alpha` (`47.43 / 53.58`) usando `CIRYN-Tok-v1` (`16,384`, `#15 A`).
4. Presupuesto y umbrales finales (acordados por Owen y Hernán el 2026-12-28, antes de ejecutar `EXP-19-EVAL-ALPHA-50M`):
   - **Tokens entrenados:** exactamente `984,547,328` (`15,023` pasos × `65,536` tokens/paso, una pasada completa sobre `train.bin` de `dataset_v2`).
   - **Perplejidad en `dataset_v1`** (`test_es.bin` y `test_en.bin`, contexto `512` tokens, `512` bloques por idioma, `CIRYN-Tok-v1`): valor medido `<= 35.0` en español y `<= 40.0` en inglés, con el límite superior de su intervalo de confianza del 95 % por debajo de `46.00` (ES) y `52.08` (EN), que son los límites inferiores de la línea base `v0.5.0-alpha` (`47.43 [46.00, 48.92]` y `53.58 [52.08, 55.13]`).
   - **Perplejidad en `dataset_v2`** (`test_es.bin` y `test_en.bin`, contexto `1,024` tokens, todas las ventanas no solapadas, checkpoint del paso `15,023`): dentro de `±10 %` respecto a la validación final (`21.758` ES / `23.508` EN), es decir `19.6–23.9` en español y `21.2–25.9` en inglés, con los extremos incluidos.
   - **Generación libre base** (protocolo `v0.5.0-alpha`: 20 prompts de `configs/eval/base_eval.yaml`, muestreo controlado `T=0.8, top_k=40, top_p=0.9, repetition_penalty=1.15`, `max_new_tokens=64`): idioma correcto `>= 19/20`, `0` respuestas vacías, `rep-4 <= 1 %`, `distinct-2 >= 0.90` y coherencia documentada mediante revisión humana de las muestras.
5. Todos los releases históricos (`v0.5.0-alpha` a `v1.1.0-beta`) intactos y `0` pesos/binarios en Git.

## 15. Riesgos
- **R19.1 (Tope de `12 h` por corrida o cuota semanal `~30 h` en Kaggle antes del 2026-12-23):** Corte abrupto del *Save & Run All* si no se programa parada limpia, o agotamiento de cuota semanal antes de completar el presupuesto planificado.
- **R19.2 (Saturación del límite de `20 GB` en `/kaggle/working`):** Pérdida de output de la versión si el disco se llena durante un guardado.
- **R19.3 (Picos de pérdida o *overflow* persistente en FP16):** Inestabilidad de gradientes en etapas intermedias del entrenamiento en Turing `sm_75`.
- **R19.4 (Pérdida o corrupción de un checkpoint al transferir al respaldo triple):** Error de descarga/subida entre Kaggle, Google Drive y Hugging Face privado.

## 16. Plan de Contingencia
- **Ante R19.1:** Configurar `max_session_minutes` con margen de seguridad (`<= 11 h` o según tiempo de guardado medido en Fase 17) para que el Notebook guarde el último checkpoint atómico y cierre limpio antes de las `12 h`; ajustar la receta al tamaño real y presupuesto de sesiones disponible (`#6 C`) cerrando un hito limpio auditable documentando los tokens realmente entrenados (Regla 16).
- **Ante R19.2:** Rotación automática estricta (`keep_last_k = 2..3` + `best/`) verificada en Fase 17, **Capa 1: textos originales crudos conservados con plazo de borrado (`#3 C`)** y verificación de espacio libre en `/kaggle/working` antes de escribir cada checkpoint.
- **Ante R19.3:** Retroceder al último checkpoint sano anterior al pico, reducir LR o aumentar *warmup* registrando una incidencia formal (`INC-*`) y un nuevo ID de experimento si se cambian hiperparámetros (Reglas 9 y 15).
- **Ante R19.4:** Verificar siempre `verify_checkpoint_integrity()` tras descargar/subir y mantener sincronizado el **respaldo triple Kaggle + Google Drive + Hugging Face privado (`#2 C`)**.

## 17. Entregables
`configs/train/pretrain_base_50m_gpu.yaml`, Kaggle Dataset privado de `dataset_v2`, telemetría y registros `experiments/EXP-19-PRETRAIN-50M-001/` y `EXP-19-EVAL-ALPHA-50M/`, checkpoints de hitos + release base **`CIRYN-1-Base-50M-v0.2`** verificados por SHA-256 en el respaldo triple (`#2 C`), registro actualizado en `REGISTRO_EXPERIMENTOS.md` e `INFORME_CIERRE_FASE_19.md`.

## 18. Condiciones para Considerar Terminada la Fase
Cumplimiento íntegro de los 13 pasos de la **Regla 19**, verificación física SHA-256 en Kaggle + Google Drive + Hugging Face privado (`#2 C`), validación de carga en CPU FP32, `git push` verificado y **aprobación humana explícita** de la puerta **`v0.2`** antes de iniciar la Fase 20.

