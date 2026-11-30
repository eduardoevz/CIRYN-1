# INFORME DE CIERRE DE FASE — FASE 06: PRETRAINING AUTOREGRESIVO (`CIRYN-1-Small`, 212M TOKENS)
## CIRYN-1 — `Documentacion/09_Informes_de_Fases/`

- **Fecha de cierre:** 2026-11-30
- **Versión alcanzada:** `0.6.0-pretrain` / modelo exportado **`CIRYN-1-small-v0.5.0-pretrain`**
- **Gobernanza:** Cumplimiento estricto de las 20 reglas de `AGENTS.md` (Regla 1: 18 apartados; Regla 4: sincronización GitHub; Regla 5: 10 apartados y parada obligatoria; Regla 9: reproducibilidad; Regla 12: cero pesos en Git; Regla 15: registro de incidencias; Regla 16: integridad epistémica; Regla 17: versionado; Regla 18: respaldo externo en Google Drive; Regla 19: cierre en 13 pasos).
- **Estado de autorización:** **PENDIENTE DE APROBACIÓN HUMANA EXPLÍCITA PARA INICIAR FASE 07 (Evaluación del Modelo Base y Puerta Alpha).**

---

## Parte I — Informe Normativo de los 18 Apartados (Regla 1)

### 1. Objetivos establecidos
1. Congelar la configuración oficial de pretraining `configs/train/pretrain_small_v1.yaml` para **`CIRYN-1-Small` (`10,621,184` parámetros)** calibrada en Fase 05 hasta el régimen óptimo **Chinchilla $20N$ (`212M` tokens)**.
2. Construir un sistema operativo seguro de lanzadores de 1 clic en Windows (`control_entrenamiento\*.bat`) con arranque/reanudación automática, parada limpia por archivo bandera (`STOP_REQUESTED.flag`), protección anti-duplicado (`TRAINING_ACTIVE.lock`) y prevención de suspensión de Windows.
3. Ejecutar el pretraining desde pesos aleatorios (**`EXP-06-PRETRAIN-SMALL-001`**) superando progresivamente los hitos `50M`, `100M` (Alpha), `150M` y `212M` tokens sin NaN ni corrupción de checkpoints.
4. Respaldar externamente todos los hitos y el modelo base limpio exportado en Google Drive (`CIRYN-1-Backups/03_Checkpoints_Pretraining/`, Regla 18).
5. Exportar el artefacto base limpio `.safetensors` (**`CIRYN-1-small-v0.5.0-pretrain`**) verificado por SHA-256 y carga limpia `eval()`, listo para evaluación exhaustiva sobre `test_es` y `test_en` en Fase 07.

### 2. Actividades planificadas
- **Act. 6.1:** Congelación de `pretrain_small_v1.yaml`, implementación de `session_control.py`, `scripts/phase06_control.py`, lanzadores `.bat`, pruebas automatizadas y verificación en `cmd.exe`.
- **Act. 6.2:** Ejecución progresiva de `EXP-06-PRETRAIN-SMALL-001` en sesiones controladas de 2–4 horas hasta alcanzar `6,470` pasos (`212,008,960` tokens) pasando por los hitos `1526` (50M), `3052` (100M), `4578` (150M) y `6470` (212M).
- **Act. 6.3:** Auditoría SHA-256 de todos los checkpoints, prueba de carga limpia en `eval()`, exportación de `CIRYN-1-small-v0.5.0-pretrain`, respaldo verificado en Google Drive, actualización documental y sincronización en GitHub.

### 3. Actividades realizadas
- **100% de las actividades obligatorias (Act. 6.1, 6.2 y 6.3)** completadas y verificadas empíricamente.
- El usuario ejecutó **`12` sesiones** operadas con los lanzadores `.bat` entre el `2026-11-28` y el `2026-11-30`, completando **`6,470 / 6,470` pasos (`212,008,960` tokens)** con **`11` reanudaciones exactas** (`--resume latest`) y **`5` paradas seguras** mediante `DETENER_ENTRENAMIENTO_FASE06.bat`.
- Todos los checkpoints en disco (`7/7`: `best`, `step_00001526`, `step_00003052`, `step_00004578`, `step_00006300`, `step_00006400`, `step_00006470`) superaron verificación criptográfica SHA-256 y se exportó y respaldó **`CIRYN-1-small-v0.5.0-pretrain`** junto a los hitos `50M`, `100M` y `150M` en Google Drive.

### 4. Actividades no realizadas (y justificación)
- **Corrida exploratoria opcional `CIRYN-1-Plus` (18.88M):** Omitida conforme a `PLAN_FASE_06` §4 (opcional) y Regla 14; el perfil oficial de CIRYN-1 Alpha/Beta es `CIRYN-1-Small` (10.62M), ahora entrenado al 100% Chinchilla $20N$.

### 5. Funcionalidades implementadas
- `configs/train/pretrain_small_v1.yaml` (perfil congelado `212,008,960` tokens, checkpoints cada 100 pasos / ~36 min, eval cada 200 pasos, hitos protegidos `[1526, 3052, 4578, 6470]`).
- `src/ciryn/training/session_control.py`: `SessionLock` (bloqueo PID vivo + recuperación automática de lock huérfano), `StopFlagController` (`STOP_REQUESTED.flag`) y `WindowsSleepInhibitor` (`SetThreadExecutionState`).
- Integración de `--stop-file`, lock de sesión y anti-suspensión en `src/ciryn/training/trainer.py` y `scripts/train.py`.
- `scripts/phase06_control.py` (`preflight`, `start`, `stop`, `status`, `backup-milestone`) y carpeta dedicada `control_entrenamiento\` con `INICIAR_ENTRENAMIENTO_FASE06.bat`, `DETENER_ENTRENAMIENTO_FASE06.bat`, `VER_PROGRESO_FASE06.bat` y `LEEME.txt`, más `.gitattributes` (`*.bat text eol=crlf`).
- Exportación limpia `checkpoints/releases/CIRYN-1-small-v0.5.0-pretrain/` (gitignored) + manifiesto ligero `experiments/EXP-06-PRETRAIN-SMALL-001/release_manifest_CIRYN-1-small-v0.5.0-pretrain.json` (versionado en Git).

### 6. Cambios realizados
- **Código y lanzadores:** `.gitattributes`, `configs/train/pretrain_small_v1.yaml`, `src/ciryn/training/{session_control.py,trainer.py,__init__.py}`, `scripts/{train.py,phase06_control.py}`, `control_entrenamiento/{INICIAR_ENTRENAMIENTO_FASE06.bat,DETENER_ENTRENAMIENTO_FASE06.bat,VER_PROGRESO_FASE06.bat,LEEME.txt}`.
- **Pruebas:** `tests/test_training.py`, `tests/test_config.py`, `tests/test_environment.py`.
- **Resultados y manifiestos:** `experiments/EXP-06-PRETRAIN-SMALL-001/*` (6 archivos ligeros).
- **Documentación:** `MANUAL_ENTRENAMIENTO.md`, `ESTUDIO_DE_VIABILIDAD_Y_HARDWARE.md`, `REGISTRO_EXPERIMENTOS.md`, `REGISTRO_INCIDENCIAS_FASE_06.md`, `CHANGELOG_Y_VERSIONADO.md`, `AGENTS.md` e `INFORME_CIERRE_FASE_06.md`.

### 7. Problemas y errores encontrados
1. **`INC-011` (pre-ejecución):** Los archivos `.bat` con LF + em-dash UTF-8 provocaron truncamiento de comandos (`tlocal`/`cp`) en `cmd.exe` durante la prueba previa.
2. **`INC-012` (cierre/backup):** `subprocess.run(["gdrive", ...])` arrojó `FileNotFoundError (WinError 2)` en Windows porque `gdrive` es un wrapper `.cmd`.
3. **Durante el pretraining real de 212M tokens:** **0 errores**, **0 NaN/Inf**, **0 caídas**, **0 corrupciones**.

### 8. Causas
1. `INC-011`: Exigencia de finales `CRLF` y ASCII puro para comandos del intérprete `cmd.exe` en Windows.
2. `INC-012`: `CreateProcess` con `shell=False` en Windows no busca `.cmd` automáticamente sin ruta resuelta.

### 9. Soluciones aplicadas
1. `INC-011`: Reescritura de los 3 `.bat` en ASCII + `CRLF`, protección en `.gitattributes` y validación directa en `cmd.exe` (0 advertencias; usados exitosamente durante las 12 sesiones).
2. `INC-012`: Resolución explícita mediante `shutil.which("gdrive") or shutil.which("gdrive.cmd")` en `scripts/phase06_control.py` (`commit 0da3c84`).

### 10. Problemas sin resolver
- **Ninguno bloqueante.** Se respeta sin tocar la modificación externa previa en `Fases de implementacion/00_Plan_Maestro/PLAN_MAESTRO_CIRYN_1.md` (Regla 2).

### 11. Pruebas ejecutadas
1. `uv run ruff check src tests scripts` → **`All checks passed!`** (`0` errores).
2. `uv run mypy src` → **`Success: no issues found in 36 source files`** (`0` errores).
3. `uv run pytest -v` → **`51 passed in 10.84s`** (incluye parada por `STOP_REQUESTED.flag` + reanudación bit-a-bit y lock PID).
4. Auditoría criptográfica SHA-256 sobre los **7/7** directorios de checkpoint (`best`, `step_00001526`, `step_00003052`, `step_00004578`, `step_00006300`, `step_00006400`, `step_00006470`) → **7/7 OK**.
5. Verificación bit-a-bit (`torch.equal`) entre `best/`, `step_00006470/` y el artefacto exportado `CIRYN-1-small-v0.5.0-pretrain/model.safetensors` → **100% idénticos**.
6. Prueba de carga limpia en `eval()` + paridad KV-cache con pesos entrenados → `params=10,621,184`, `tied=True`, logits 100% finitos, `kv_cache_max_diff=3.81e-06`.
7. Verificación remota de respaldo en Google Drive (`gdrive readonly ls`) → **100% confirmado** (4 carpetas + `summary.json` + `metrics.jsonl`).
8. Verificación `.gitignore` (`git check-ignore -v`) → `/checkpoints/` (incl. `releases/`) y `/logs/` 100% bloqueados.

### 12. Resultados obtenidos **[HECHO MEDIDO]**
- **Volumen entrenado:** **`6,470 / 6,470` pasos = `212,008,960` tokens** (`stop_reason = "completed"`, `finished_target_steps = true`).
- **Tiempo real neto acumulado:** **`113,731.13 s` (`31.59 horas`)** en **12 sesiones** (`11` reanudaciones), velocidad sostenida media **`1,864.12 tok/s`** (~22% más rápido que la proyección conservadora de `40.5 h`).
- **Memoria RAM y disco:** Pico máximo histórico RSS en las 12 sesiones **`1,106.77 MB`** (< 1.1 GB vs tope `3.0 GB`); huella total en `checkpoints/EXP-06-PRETRAIN-SMALL-001/` = **`851.42 MB`**.
- **Curva de convergencia (`val_es` / `val_en` — 34/34 evaluaciones estrictamente monótonas):**
  - **Inicio (paso `0`):** `val_es = 9.7549` (`PPL 17,238.1`) | `val_en = 9.7569` (`PPL 17,273.4`) | `mean = 9.7559`
  - **~50M (paso `1,600`):** `val_es = 4.3039` (`PPL 73.98`) | `val_en = 4.5523` (`PPL 94.85`) | `mean = 4.4281`
  - **~100M Alpha (paso `3,000`):** `val_es = 4.0225` (`PPL 55.84`) | `val_en = 4.2367` (`PPL 69.18`) | `mean = 4.1296`
  - **~150M (paso `4,600`):** `val_es = 3.8849` (`PPL 48.66`) | `val_en = 4.0686` (`PPL 58.48`) | `mean = 3.9768`
  - **Final 212M (paso `6,470` / `best/`):** **`val_es = 3.8136` (`PPL 45.32`, mejora 380×)** | **`val_en = 3.9904` (`PPL 54.08`, mejora 319×)** | **`mean = 3.9020` (`PPL 49.50`)** | `train_loss` final = **`3.7566`**.
- **Artefacto exportado:** `CIRYN-1-small-v0.5.0-pretrain/model.safetensors` (`40.5 MB`, SHA-256 `405bc7759795b67d5e7b48f693a3d01beeab588c422ca68396e261ec15236ff4`).
- **Respaldo externo en Google Drive:** `CIRYN-1-Backups/03_Checkpoints_Pretraining/EXP-06-PRETRAIN-SMALL-001/` (`ID: 1ZlzGuu3so9ZDB-1tigrFrH9u-eWUcNPC`) con `CIRYN-1-small-v0.5.0-pretrain` (`1yIKFOr6ekCe2SGAn3-yjLQavjLA3-7q4`), `50M` (`1ZDdTdoWE9cQLWdy232JuttrE9nrhM0u7`), `100M` (`1mW8f_brj6nUxlIpdb-xES-pGzoVNAUnC`) y `150M` (`1NOLDFmleWrEJZS2ksjptKumGF8Uy0KIE`).

### 13. Resultados esperados no alcanzados
- **Ninguno.** Se alcanzaron los `212M` tokens completos, superando tanto el mínimo Alpha (`100M`) como el objetivo Chinchilla (`212M`), en `31.59 h` frente a las `40.5–46 h` proyectadas y logrando perplejidad media sub-50 (`49.50`) en validación bilingüe.

### 14. Decisiones técnicas tomadas
1. Mantener sin alterar el schedule Cosine completo hasta `6,470` pasos (`lr` final exacto `6.0e-5`), logrando mejoras hasta la última evaluación (`step 6470 = best`).
2. Exportar el modelo base limpio `CIRYN-1-small-v0.5.0-pretrain` con metadatos completos incrustados en `.safetensors` y manifiesto ligero versionado en Git para trazabilidad inmutable de Regla 17.
3. Respaldar en Google Drive no solo el release `212M` sino también los 3 hitos intermedios (`50M`, `100M`, `150M`) para habilitar análisis comparativos de escalamiento en Fase 07.

### 15. Desviaciones del plan
- **Ninguna desviación negativa.** La única adición aprobada respecto al plan preliminar de Fase 0 fue la creación de los lanzadores de 1 clic en `control_entrenamiento\` + control de sesiones `session_control.py`, que demostraron su valor operando las 12 sesiones reales sin una sola falla.

### 16. Recursos utilizados
- **Hardware:** Dell Inspiron 15 3520 (Intel Core i5-1135G7 4C/8T, 16 GB RAM, CPU FP32 + AVX-512).
- **Cómputo real:** `31.59 h` netas de entrenamiento repartidas en 12 sesiones entre el 28 y el 30 de noviembre de 2026.
- **Disco local (gitignored):** `851.42 MB` (`checkpoints/EXP-06-PRETRAIN-SMALL-001/`) + `40.5 MB` (`checkpoints/releases/CIRYN-1-small-v0.5.0-pretrain/`).
- **Google Drive:** `~162.3 MB` (`4 × 40.5 MB` pesos + manifiestos/métricas, `0.003%` de la cuota de 5 TB).

### 17. Conclusiones
**CIRYN-1** cuenta ahora con su **primer modelo base bilingüe propio de 10.62M parámetros entrenado 100% desde pesos aleatorios hasta régimen óptimo Chinchilla (212M tokens)** en hardware local, con `val_es PPL = 45.32`, `val_en PPL = 54.08`, integridad criptográfica verificada y respaldo externo completo.

### 18. Recomendaciones para la Fase 07 (Evaluación del Modelo Base)
1. Implementar `src/ciryn/evaluation/` (cálculo exacto de PPL sobre los splits **`test_es.bin`** y **`test_en.bin`** nunca vistos durante entrenamiento ni selección de hiperparámetros, `rep-n`, `distinct-n`, comparación progresiva `50M vs 100M vs 150M vs 212M`, y evaluación cualitativa estructurada con *decoding* muestreado + `repetition_penalty` vs *greedy*).
2. Verificar formalmente la **Puerta Alpha** (Plan Maestro §30.1) y emitir `INFORME_EVALUACION_MODELO_BASE.md` (#11) antes de pasar al ajuste conversacional SFT (Fase 08).

---

## Parte II — Resumen Ejecutivo de los 10 Puntos de Aprobación (Regla 5)

1. **Qué se terminó:** Pretraining completo al 100% de **`CIRYN-1-Small`** (`212,008,960` tokens / `6,470` pasos en 12 sesiones), lanzadores `.bat` de 1 clic en `control_entrenamiento\`, auditoría SHA-256 de 7/7 checkpoints, exportación verificada **`CIRYN-1-small-v0.5.0-pretrain`**, respaldo en Google Drive de los 4 hitos (`50M`, `100M`, `150M`, `212M`) y actualización documental completa.
2. **Qué quedó pendiente:** Ningún entregable obligatorio de Fase 06. La evaluación sobre `test_es`/`test_en` y promoción formal a etiqueta **Alpha** corresponden a la **Fase 07** (pendiente de aprobación humana).
3. **Pruebas superadas:** `ruff` (`0`), `mypy` (`0` en 36 archivos), `pytest` (**`51/51 passed`**), verificación SHA-256 de **7/7 checkpoints**, igualdad bit-a-bit `best == step_00006470 == release`, carga limpia `eval()` + paridad KV-cache (`3.81e-6`), y listado remoto verificado en Google Drive.
4. **Errores encontrados:** `INC-011` (`.bat` LF/UTF-8 en `cmd.exe`) e `INC-012` (`gdrive.cmd` en `subprocess.run`), ambas resueltas, probadas y documentadas en `REGISTRO_INCIDENCIAS_FASE_06.md`. **0 errores** durante las 12 sesiones de entrenamiento.
5. **Cambios hechos:** Infraestructura de sesión + lanzadores `.bat`, corrección `INC-012`, registros `experiments/EXP-06-PRETRAIN-SMALL-001/` (6 archivos), exportación local `CIRYN-1-small-v0.5.0-pretrain` y actualización de 6 documentos + `AGENTS.md`.
6. **Commits generados (Conventional Commits atómicos):**
   - `5ae420e` — `feat(phase-06): add 212M pretrain config, safe Windows session control and one-click .bat launchers`
   - `8b7be53` — `test(phase-06): verify stop-flag graceful shutdown, exact resume, PID lock recovery and 212M config`
   - `1398884` — `docs(phase-06): document one-click .bat training workflow and update AGENTS.md`
   - `0da3c84` — `fix(phase-06): resolve gdrive.cmd via shutil.which on Windows (INC-012)`
   - `6283f56` — `experiment(phase-06): record EXP-06-PRETRAIN-SMALL-001 212M pretraining metrics and release manifest`
   - *(Commit final de documentación de cierre Fase 06 + este informe, sincronizado en este cierre.)*
7. **Estado de GitHub:** Sincronizado en `https://github.com/eduardoevz/CIRYN-1` (`main`), verificado con `git push` y `git ls-remote origin heads/main`; `/checkpoints/`, `checkpoints/releases/` y `/logs/` confirmados 100% excluidos por `.gitignore`.
8. **Estado de documentación:** Actualizados `REGISTRO_EXPERIMENTOS.md` (#19), `ESTUDIO_DE_VIABILIDAD_Y_HARDWARE.md` (#4), `MANUAL_ENTRENAMIENTO.md` (#17), `CHANGELOG_Y_VERSIONADO.md` (#20), `REGISTRO_INCIDENCIAS_FASE_06.md`, `AGENTS.md` (`16,524` B < `24,000` B) e `INFORME_CIERRE_FASE_06.md`.
9. **Cumplimiento de criterios de aceptación (`PLAN_FASE_06` §14):** **4/4 cumplidos al 100%** (`212M` tokens sin NaN ni corrupción, descenso sostenido y documentado en `val_es`/`val_en`, `.safetensors` verificado con SHA-256 y respaldo externo confirmado en Drive, registro completo Regla 9 sincronizado en GitHub sin pesos).
10. **Riesgos para la Fase 07:**
    - La decodificación *greedy* pura en un modelo base de 10.62M antes de SFT tiende a bucles repetitivos (como se observó en las muestras diagnósticas); la Fase 07 debe evaluar cuantitativamente `rep-n`/`distinct-n` tanto en *greedy* como en muestreo controlado (`temperature`, `top-p`, `repetition_penalty`) para separar calidad del modelo base de artefactos del decodificador.
    - Mantener disciplina estricta de Regla 11 y 16: los splits `test_es.bin` y `test_en.bin` deben leerse exclusivamente en evaluación final, nunca usarse para ajustar hiperparámetros.
