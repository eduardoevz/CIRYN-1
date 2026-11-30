# INFORME DE CIERRE DE FASE — FASE 07: EVALUACIÓN DEL MODELO BASE Y PUERTA `CIRYN-1 Alpha`
## CIRYN-1 — `Documentacion/09_Informes_de_Fases/`

- **Fecha de cierre:** 2026-11-30
- **Versión certificada alcanzada:** **`CIRYN-1-small-v0.5.0-alpha`** (`4/4` criterios oficiales de Plan Maestro §30.1 superados)
- **Dictamen para Fase 08 (SFT):** **`GO`**
- **Gobernanza:** Cumplimiento estricto de las 20 reglas de `AGENTS.md` (Regla 1: 18 apartados; Regla 4: sincronización GitHub; Regla 5: 10 apartados y parada obligatoria; Regla 8: pruebas matemáticas; Regla 16: integridad epistémica y cero *cherry-picking*; Regla 17: versionado Alpha; Regla 18: respaldo externo en Drive; Regla 19: proceso de cierre de 13 pasos).
- **Estado de autorización:** **PENDIENTE DE APROBACIÓN HUMANA EXPLÍCITA PARA INICIAR FASE 08 (Ajuste Conversacional SFT).**

---

## Parte I — Informe Normativo de los 18 Apartados (Regla 1)

### 1. Objetivos establecidos
1. Implementar el paquete `src/ciryn/evaluation/` para calcular Cross-Entropy, PPL e IC 95% sobre los splits estrictamente nunca vistos **`test_es.bin`** y **`test_en.bin`**, métricas de degeneración/diversidad (`rep-2/3/4`, `distinct-1/2`, detección de idioma) y benchmarks técnicos de inferencia en la laptop real.
2. Validar matemáticamente las métricas mediante `tests/test_evaluation.py` (distribución uniforme $\ln(V)$, `rep-n`/`distinct-n` exactos, modo `eval()` determinista sin gradientes y paridad KV-cache).
3. Ejecutar **`EXP-07-EVAL-BASE-001`** midiendo la progresión completa `0M → 50M → 100M → 150M → 212M`, 20 muestras bilingües sin editar (Greedy vs Muestreo Controlado) y 100 generaciones consecutivas de resistencia.
4. Emitir `PROTOCOLO_EVALUACION.md` (#11), `REPORTE_EVALUACION_BASE.md` y el borrador inicial de `MODEL_CARD_CIRYN_1.md` (#18), verificar la **Puerta `CIRYN-1 Alpha`** y, si se aprueba, promover y respaldar **`CIRYN-1-small-v0.5.0-alpha`** en Google Drive (`05_Releases_Safetensors/`).

### 2. Actividades planificadas
- **Act. 7.1:** `EvalConfig`, `configs/eval/base_eval.yaml` y módulos `perplexity.py`, `generation_metrics.py`, `tech_bench.py`.
- **Act. 7.2:** Suite `tests/test_evaluation.py` + validaciones `ruff`, `mypy` y `pytest`.
- **Act. 7.3:** Ejecución oficial `EXP-07-EVAL-BASE-001` sobre `test_es.bin`, `test_en.bin`, 20 prompts fijos y benchmarks técnicos CPU.
- **Act. 7.4:** Promoción y respaldo en Drive de `CIRYN-1-small-v0.5.0-alpha`, documentos #11, #18, reporte base, actualizaciones de registros/changelog/`AGENTS.md`, commits atómicos, push y cierre.

### 3. Actividades realizadas
- **100% de las actividades obligatorias (Act. 7.1, 7.2, 7.3 y 7.4)** + el baseline opcional de inicialización aleatoria (`0M_random_init`) fueron ejecutadas y verificadas con evidencia real.
- Se promovió oficialmente **`CIRYN-1-small-v0.5.0-alpha`** tras comprobar el cumplimiento de `4/4` criterios de la Puerta Alpha y se respaldó con verificación remota en Google Drive (`CIRYN-1-Backups/05_Releases_Safetensors/CIRYN-1-small-v0.5.0-alpha/`, `ID: 1h-aQ3MYiiknWcbo30LbC-bDzLBejZYNE`).

### 4. Actividades no realizadas (y justificación)
- **Pasada 100% exhaustiva sobre los 10.36M tokens completos de `test_es + test_en`:** Omitida por decisión técnica aprobada en favor de **`512` bloques no solapados equiespaciados por idioma** (`524,288` tokens por checkpoint), que arrojó un error estándar mínimo (`SE <= 0.0157` nats, IC95% `±1.5` PPL) permitiendo evaluar de forma exactamente comparable los 5 hitos (`0M/50M/100M/150M/212M`) en `~9.4 min`.

### 5. Funcionalidades implementadas
- `EvalConfig` + validación cruzada `evaluation.seq_len <= model.max_seq_len` en `src/ciryn/config/schema.py` y perfil `configs/eval/base_eval.yaml`.
- `src/ciryn/evaluation/perplexity.py`: `compute_logits_cross_entropy`, `compute_perplexity_from_loss`, `evaluate_memmap_perplexity` (con error estándar e IC95% por bloque no solapado) y `compute_bilingual_gap`.
- `src/ciryn/evaluation/generation_metrics.py`: `apply_repetition_penalty`, `sample_next_token` (greedy + top-k + top-p nucleus), `compute_ngram_repetition`, `compute_distinct_n`, `generate_text` (con KV-cache y `torch.Generator` aislado) y `evaluate_prompt_suite` (con `fast-langdetect`).
- `src/ciryn/evaluation/tech_bench.py`: `run_technical_benchmarks` (carga+SHA-256, TTFT 32/128/256, velocidad y paridad exacta con/sin KV-cache, RAM RSS pico, CPU % y prueba de resistencia de 100 generaciones consecutivas).
- `scripts/evaluate_base.py` y `tests/test_evaluation.py`.

### 6. Cambios realizados
- **Código y configuración:** `configs/eval/base_eval.yaml`, `src/ciryn/config/{schema,__init__}.py`, `src/ciryn/evaluation/{__init__,perplexity,generation_metrics,tech_bench}.py`, `scripts/evaluate_base.py`.
- **Pruebas:** `tests/test_evaluation.py`, `tests/test_config.py`, `tests/test_environment.py`.
- **Resultados y manifiesto Alpha (Git):** `experiments/EXP-07-EVAL-BASE-001/*` (9 archivos ligeros).
- **Release Alpha (gitignored local + Google Drive):** `checkpoints/releases/CIRYN-1-small-v0.5.0-alpha/*`.
- **Documentación:** `PROTOCOLO_EVALUACION.md` (#11), `REPORTE_EVALUACION_BASE.md`, `MODEL_CARD_CIRYN_1.md` (#18), `PLAN_DE_PRUEBAS.md` (#14), `REGISTRO_EXPERIMENTOS.md` (#19), `CHANGELOG_Y_VERSIONADO.md` (#20), `AGENTS.md` e `INFORME_CIERRE_FASE_07.md`.

### 7. Problemas y errores encontrados
- **Primera corrida de calidad estática (desarrollo interno, resuelta antes de `EXP-07`):** 3 líneas >100 caracteres (`E501`) en `evaluate_base.py` / `test_evaluation.py` y 1 incompatibilidad de anotación de forma NumPy en `perplexity.py:98` reportada por `mypy`.
- **Durante `EXP-07-EVAL-BASE-001` y la promoción Alpha en Drive:** **0 errores**, **0 fallos** en las 100 generaciones consecutivas, **0 discrepancias** de paridad KV-cache.

### 8. Causas
- `np.arange` y `np.linspace` exponen stubs con tuplas de forma distintas (`tuple[int]` vs `tuple[int, ...]`) en `numpy 2.2` bajo `mypy` estricto.

### 9. Soluciones aplicadas
- Anotación explícita `block_indices: np.ndarray[Any, np.dtype[np.int64]]` en `perplexity.py` y ajuste de longitud de línea; de inmediato pasaron `ruff=0`, `mypy=0` (39 archivos) y `pytest=57/57`.

### 10. Problemas sin resolver
- **Ninguno bloqueante.** Se mantiene intacta la modificación externa previa del editor en `Fases de implementacion/00_Plan_Maestro/PLAN_MAESTRO_CIRYN_1.md` (Regla 2).

### 11. Pruebas ejecutadas
1. `uv run ruff check src tests scripts` → **`All checks passed!`** (`0` errores).
2. `uv run mypy src` → **`Success: no issues found in 39 source files`** (`0` errores).
3. `uv run pytest -v` → **`57 passed in 11.16s`** (incluyendo los 6 tests nuevos de `tests/test_evaluation.py`).
4. Verificación SHA-256 previa a la carga de los 4 checkpoints entrenados (`50M`, `100M`, `150M`, `212M`) y verificación `torch.equal` al promover `CIRYN-1-small-v0.5.0-alpha`.
5. Prueba de paridad exacta KV-cache vs sin KV-cache (`exact_token_parity = true`) y prueba de resistencia **`100 / 100`** generaciones consecutivas (`0` fallos).
6. Verificación remota del backup Alpha en Google Drive (`gdrive readonly ls 1h-aQ3MYiiknWcbo30LbC-bDzLBejZYNE`) y verificación `.gitignore` (`git check-ignore -v`).

### 12. Resultados obtenidos **[HECHO MEDIDO]**
- **Progresión en `test_es` / `test_en` (nunca vistos, `512` bloques/idioma):**
  - `0M` (aleatorio): `test_es PPL = 17,208.85` | `test_en PPL = 17,276.83` (`ratio = 0.9961`)
  - `50M`: `test_es PPL = 80.22` | `test_en PPL = 95.31` (`ratio = 0.8416`)
  - `100M`: `test_es PPL = 58.84` | `test_en PPL = 67.51` (`ratio = 0.8714`)
  - `150M`: `test_es PPL = 51.14` | `test_en PPL = 58.07` (`ratio = 0.8807`)
  - **`212M` (`v0.5.0-alpha`):** **`test_es = 3.8594` (PPL `47.43` [46.00, 48.92], mejora `362.8×`)** | **`test_en = 3.9812` (PPL `53.58` [52.08, 55.13], mejora `322.4×`)** | **`ratio = 0.8853`**.
- **Suite de 20 prompts (10 ES + 10 EN, sin editar):**
  - **Greedy:** `rep-2 = 68.65%`, `distinct-2 = 31.35%`, idioma correcto **`100.0%`**, `150.3 tok/s`.
  - **Muestreo Controlado (`T=0.8, k=40, p=0.9, rep=1.15`):** **`rep-2 = 3.10%`**, **`rep-3 = 0.89%`**, **`rep-4 = 0.41%`**, **`distinct-1 = 81.28%`**, **`distinct-2 = 96.91%`**, idioma correcto **`100.0%`**, `119.3 tok/s`.
- **Benchmarks técnicos CPU real:** Carga+SHA-256 **`0.285 s`** (`40.52 MB`), TTFT **`11.2 / 24.2 / 43.5 ms`** (`32 / 128 / 256` tok), KV-cache **`143.8 tok/s`** (**`2.69×`** vs sin cache `53.5 tok/s`, paridad exacta `True`), pico **`448.8 MB` RSS**, resistencia **`100/100`** (`mean 251.9 ms`, `p95 290.4 ms`, `rss_delta = -13.23 MB`, `0` fallos).
- **Puerta `CIRYN-1 Alpha`:** **`4/4` criterios APROBADOS → Dictamen `GO` para Fase 08 (SFT).**
- **Respaldo Alpha en Drive:** `CIRYN-1-Backups/05_Releases_Safetensors/CIRYN-1-small-v0.5.0-alpha/` (`ID: 1h-aQ3MYiiknWcbo30LbC-bDzLBejZYNE`, `model.safetensors` ID `1mhHYFgj1ZxWpn9bweRDRhRQefSIG9Wa0`, SHA-256 `2fbc89cf65e8d450592cdc5db73ec2915e6af227c25f24046b2462486a1ede67`).

### 13. Resultados esperados no alcanzados
- **Ninguno.** Todas las métricas superaron holgadamente los requisitos de la Puerta Alpha y confirmaron excelente fluidez en inferencia CPU (`143.8 tok/s`, `< 450 MB` RAM).

### 14. Decisiones técnicas tomadas
1. Evaluar ambos regímenes (Greedy y Muestreo Controlado) sobre los 20 prompts fijos, demostrando que `repetition_penalty = 1.15` + top-k/top-p elimina la repetición (`68.7% → 3.1%`) y fijando este estándar para Fase 09.
2. Promover y respaldar `CIRYN-1-small-v0.5.0-alpha` en `05_Releases_Safetensors/` con trazabilidad completa en manifiesto ligero versionado en Git.

### 15. Desviaciones del plan
- **Ninguna desviación negativa.** Se incluyó además el baseline opcional `0M_random_init` para cuantificar la ganancia real (`362.8×` ES / `322.4×` EN).

### 16. Recursos utilizados
- **Hardware:** Dell Inspiron 15 3520 (Intel Core i5-1135G7, 4 hilos CPU, 16 GB RAM).
- **Tiempo real de evaluación:** `~9.4 minutos` totales (`EXP-07-EVAL-BASE-001`) + `~20 s` exportación/subida Drive.
- **Almacenamiento adicional:** `40.5 MB` locales (gitignored) + `40.5 MB` en Google Drive `05_Releases_Safetensors/`.
- **Dependencias nuevas:** **0**.

### 17. Conclusiones
**`CIRYN-1-small-v0.5.0-alpha`** supera formalmente los 4 criterios de la **Puerta Alpha** con evidencia rigurosa sobre datos nunca vistos, paridad ES/EN equilibrada (`0.885`), velocidad de inferencia excepcional en CPU local (`119–144 tok/s`, `< 450 MB` RAM) y estabilidad verificada en 100 generaciones seguidas. El modelo base está en condiciones óptimas (**GO**) para recibir ajuste conversacional supervisado en **Fase 08 (SFT)**.

### 18. Recomendaciones para la Fase 08 (Ajuste Conversacional SFT)
1. Curar un dataset conversacional bilingüe auditable (`sft_v1`, ~55% ES / 45% EN) combinando fuentes aprobadas (`OASST2`, `Aya`, `Dolly-15k` con atribución `CC BY-SA`) más un conjunto curado de identidad **CIRYN-1** y casos de borde (turnos breves, cambio de idioma, rechazo honesto de entradas sin sentido).
2. Aplicar estrictamente **`CIRYN ChatML v1`** (`<|im_start|><|role|>\n...<|im_end|>\n`) con **`loss_mask` (`ignore_index = -100`)** sobre todos los tokens de sistema y usuario para entrenar pérdida únicamente sobre respuestas de `<|assistant|>` + `<|im_end|>`.
3. Usar un learning rate conservador (p. ej. `lr_max = 5e-5` a `1e-4`, `2–3` épocas) monitoreando periódicamente la perplejidad sobre `val_es`/`val_en` de pretraining para prevenir olvido catastrófico, y construir la suite fija `CIRYN-Eval-Chat-v1` (60–100 prompts ES/EN).

---

## Parte II — Resumen Ejecutivo de los 10 Puntos de Aprobación (Regla 5)

1. **Qué se terminó:** Paquete completo `src/ciryn/evaluation/`, `EvalConfig`, `configs/eval/base_eval.yaml`, `scripts/evaluate_base.py`, `tests/test_evaluation.py`, ejecución oficial `EXP-07-EVAL-BASE-001` sobre `test_es`/`test_en` nunca vistos, promoción y respaldo en Google Drive de **`CIRYN-1-small-v0.5.0-alpha`**, `PROTOCOLO_EVALUACION.md` (#11), `REPORTE_EVALUACION_BASE.md` (con las 20 muestras sin editar), borrador `MODEL_CARD_CIRYN_1.md` (#18) y cierre de Fase 07.
2. **Qué quedó pendiente:** Ningún entregable obligatorio de Fase 07. La Fase 08 (Ajuste Conversacional SFT) queda pendiente de aprobación humana explícita.
3. **Pruebas superadas:** `uv run ruff check` (`0`), `uv run mypy src` (`0` en 39 archivos), **`uv run pytest -v` (`57/57 passed in 11.16s`)**, paridad exacta KV-cache (`True`), **`100/100`** generaciones seguidas (`0` fallos) y verificación remota del respaldo Alpha en Drive.
4. **Errores encontrados:** 3 líneas largas y 1 anotación NumPy en desarrollo interno (corregidas antes de `EXP-07`). **0 errores** durante la evaluación oficial y la promoción Alpha.
5. **Cambios hechos:** Módulo `ciryn.evaluation` (3 archivos), CLI `evaluate_base.py`, `EvalConfig` + `base_eval.yaml`, 6 tests matemáticos nuevos, 9 artefactos ligeros en `experiments/EXP-07-EVAL-BASE-001/`, release local+Drive `v0.5.0-alpha` y 8 documentos creados/actualizados.
6. **Commits generados (Conventional Commits atómicos):**
   - `75fc52f` — `feat(evaluation): implement perplexity, generation metrics, CPU tech bench and base evaluation CLI`
   - `29f862e` — `test(evaluation): verify exact PPL math, rep-n/distinct-n, eval mode no-grad and KV-cache parity`
   - `4fc8efc` — `experiment(phase-07): record EXP-07-EVAL-BASE-001 unseen test metrics, 20 raw samples and Alpha manifest`
   - *(Commit final de documentación Fase 07 + este informe, sincronizado en este cierre.)*
7. **Estado de GitHub:** Sincronizado en `https://github.com/eduardoevz/CIRYN-1` (`main`), verificado con `git push` y `git ls-remote origin heads/main`; `/checkpoints/` (incluido `releases/CIRYN-1-small-v0.5.0-alpha/`) y `/logs/` confirmados 100% excluidos por `.gitignore`.
8. **Estado de documentación:** Completa y consistente (`PROTOCOLO_EVALUACION.md` #11, `REPORTE_EVALUACION_BASE.md`, `MODEL_CARD_CIRYN_1.md` #18, actualización #14, #19, #20, `AGENTS.md` [`16,934` B < `24,000` B] e `INFORME_CIERRE_FASE_07.md`).
9. **Cumplimiento de criterios de aceptación (`PLAN_FASE_07` §14 y Puerta Alpha §30.1):** **4/4 criterios de fase y 4/4 criterios de Puerta Alpha cumplidos al 100% → Dictamen `GO` Fase 08.**
10. **Riesgos para la Fase 08 (SFT):**
    - Olvido catastrófico o degradación de la fluidez bilingüe si el learning rate de SFT es excesivo o el corpus SFT está desbalanceado hacia inglés (mitigado manteniendo balance ~55% ES / 45% EN, `lr` conservador y monitoreo continuo sobre `val_es`/`val_en` de pretraining).
    - Fallo en el cierre de turno `<|im_end|>` si el enmascaramiento `loss_mask = -100` excluye accidentalmente el token `<|im_end|>` final (mitigado con tests obligatorios en `tests/test_sft.py` verificando gradiente activo sobre `<|im_end|>`).
