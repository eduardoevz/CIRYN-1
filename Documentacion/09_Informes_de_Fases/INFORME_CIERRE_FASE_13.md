# INFORME DE CIERRE DE FASE 13 — ENFRIAMIENTO EDUCATIVO (*MID-TRAINING ANNEALING*) EN CPU

- **Proyecto:** CIRYN-1 — Extensión `v1.1.0-beta` (CIRYN Artificial Intelligence Research & Development)
- **Fase:** Fase 13 — Enfriamiento Educativo (*Mid-Training Annealing*, `~40M` tokens frescos en CPU)
- **Fecha de cierre:** 2026-12-01
- **Estado de la fase:** **COMPLETADA, AUDITADA Y CERRADA — PUERTA DE PROMOCIÓN EJECUTADA (`KEEP_V0_5_0_ALPHA`)**
- **Decisión arquitectónica ejecutada:** `ADR-007` (`ADRS_EXTENSION_V1_1.md`)
- **Base recomendada para Fase 14:** **`CIRYN-1-small-v0.5.0-alpha`** (`SHA-256 2fbc89cf65e8d450592cdc5db73ec2915e6af227c25f24046b2462486a1ede67`, preservado bit-a-bit intacto)
- **Release experimental archivado y respaldado:** `CIRYN-1-small-v0.7.0-anneal` (`42,492,040` B, `SHA-256 50a329fd5ad59ea7e9200c5a1a91fe8eba99768c8c7cb6cbed8db6388e5c6d5f`, Google Drive `03_Checkpoints_Pretraining/EXP-13-ANNEAL-SMALL-001/`, verificación física SHA-256 `true`)
- **Cumplimiento normativo:** 18 puntos obligatorios (Regla 1) y 10 puntos de cierre (Regla 5) del [Reglamento General de Desarrollo](../00_Gobierno_del_Proyecto/REGLAMENTO_GENERAL_DE_DESARROLLO.md).

---

## Parte I — Reporte de los 18 Puntos Obligatorios (Regla 1)

### 1. Objetivos establecidos
1. Construir el corpus educativo fresco **`anneal_v1`** (`~40M` tokens limpios ES/EN, ~65 % Wikipedia + Cosmopedia OpenStax) con **cero duplicados** frente a `dataset_v1` y **cero contaminación** de 13-gramas frente a los splits congelados `val_es/val_en/test_es/test_en` y `CIRYN-Eval-Chat-v1`.
2. Extender retrocompatiblemente el motor `CIRYNTrainer` / `scripts/train.py` con inicialización inmutable `--init-from-release` (verificación SHA-256) y validación sobre `eval_tokenized_dir` congelado, más lanzadores seguros `.bat` de 1 clic (`control_entrenamiento/*FASE13.bat`).
3. Ejecutar **`EXP-13-ANNEAL-SMALL-001`** (`1,220` pasos = `39,976,960` tokens, `lr: 1.0e-4 → 5.0e-6`) partiendo de `CIRYN-1-small-v0.5.0-alpha` intacto en sesiones seguras de CPU.
4. Ejecutar **`EXP-13-ANNEAL-EVAL-001`** aplicando la **puerta cuantitativa estricta de `ADR-007`**: promover `CIRYN-1-small-v0.7.0-anneal` como base de Fase 14 únicamente si reduce la perplejidad real en **ambos** splits `test_es` (`< 47.43`) y `test_en` (`< 53.58`); de lo contrario emitir `KEEP_V0_5_0_ALPHA` sin regresiones, archivando el artefacto con respaldo físico SHA-256 en Google Drive.

### 2. Actividades planificadas
- `Act. 13.1`: Extensión del esquema (`shard_num`, `shard_index`, `skip_rows`, `eval_tokenized_dir`, `init_from_release`) y pipeline de ingesta disjunta (`ingest.py`, `anneal_v1.yaml`, `build_anneal_dataset.py`).
- `Act. 13.2`: Construcción auditable y descontaminación de `anneal_v1` (`EXP-13-ANNEAL-DATA-001`).
- `Act. 13.3`: Inicialización segura `--init-from-release` en `train.py`, perfil `anneal_small_v1.yaml`, controlador `phase13_control.py`, lanzadores `.bat` y prueba aislada de arranque de 1 paso.
- `Act. 13.4`: Ejecución completa en CPU de `EXP-13-ANNEAL-SMALL-001` (`1,220` pasos = `39.98M` tokens en 3 sesiones).
- `Act. 13.5`: Evaluación comparativa estricta `EXP-13-ANNEAL-EVAL-001` (`scripts/evaluate_anneal.py --backup-drive`), verificación física Drive, pruebas de regresión, actualización documental y sincronización GitHub.

### 3. Actividades realizadas
**100 % de las actividades planificadas (`Act. 13.1` a `Act. 13.5`) ejecutadas, verificadas y auditadas.**

### 4. Actividades no realizadas
Ninguna actividad planificada quedó pendiente. Conforme a la puerta estricta de `ADR-007` y la Regla 16, **no** se promovió `v0.7.0-anneal` a base de producción ni se modificó `configs/infer/default.yaml` (`CIRYN-1-small-v1.0.0-beta` sigue activo e intacto).

### 5. Funcionalidades implementadas
- **Selección nativa de shards y salto exacto (`src/ciryn/config/schema.py`, `src/ciryn/data/ingest.py`):** Soporte `shard_num` / `shard_index` (`stream.shard(...)`) y reemplazo de `stream.skip()` por `itertools.islice(stream, skip_offset, None)`.
- **Constructor auditable `anneal_v1` (`scripts/build_anneal_dataset.py`, `configs/data/anneal_v1.yaml`):** Limpieza estricta (`min_chars=450`, `alpha>=0.72`, `lang_conf>=0.88`, `max_pii<=3`), MinHash LSH `0.80` y triple descontaminación (`dataset_v1` SHA-256 + `val`/`test` 13-gramas + `chat_eval_v1`).
- **Inicialización desde release inmutable y evaluación congelada (`scripts/train.py`, `configs/train/anneal_small_v1.yaml`):** `_load_verified_release_weights` verifica todos los checksums de `checksums.json` en paso `0` (ignorado automáticamente al reanudar con `--resume latest`) y `eval_tokenized_dir` evalúa siempre sobre `data/tokenized/v1/`.
- **Control operativo de sesiones Fase 13 (`scripts/phase13_control.py` + `control_entrenamiento/{INICIAR,DETENER,VER_PROGRESO}_ENTRENAMIENTO_FASE13.bat`):** `SessionLock`, `STOP_REQUESTED.flag`, `WindowsSleepInhibitor` y panel en vivo con referencia Alpha.
- **Evaluador comparativo y respaldo Drive (`scripts/evaluate_anneal.py`):** Exportación atómica `.safetensors` con paridad tensorial, evaluación idéntica de `512` bloques `test_es`/`test_en` + `20` prompts, veredicto automático de puerta de promoción y respaldo Drive con descarga física SHA-256.

### 6. Cambios realizados
- Código, configuración, lanzadores y pruebas (commit `aa12106`, 14 archivos): `schema.py`, `ingest.py`, `scripts/train.py`, `scripts/build_anneal_dataset.py`, `scripts/phase13_control.py`, `scripts/evaluate_anneal.py`, `configs/data/anneal_v1.yaml`, `configs/train/anneal_small_v1.yaml`, `control_entrenamiento/{INICIAR,DETENER,VER_PROGRESO}_ENTRENAMIENTO_FASE13.bat`, `control_entrenamiento/LEEME.txt`, `tests/test_training.py`, `tests/test_data_pipeline.py`.
- Registros de datos e incidencia (commit `bd4d49d`, 6 archivos): `experiments/EXP-13-ANNEAL-DATA-001/*` y `Documentacion/07_Registro_de_Incidencias/REGISTRO_INCIDENCIAS_FASE_13.md` (`INC-019`).
- Experimentos de entrenamiento, evaluación y cierre documental (commits finales de Fase 13): `experiments/EXP-13-ANNEAL-SMALL-001/*`, `experiments/EXP-13-ANNEAL-EVAL-001/*`, Docs #7, #14, #19, #20, `ADRS_EXTENSION_V1_1.md`, `AGENTS.md` e `INFORME_CIERRE_FASE_13.md`.

### 7. Problemas y errores encontrados
1. **`INC-019` (Alta — detectada y resuelta):** En la primera corrida de `scripts/build_anneal_dataset.py`, `27,170 / 27,173` documentos fueron rechazados como duplicados exactos de `data/processed/v1/`, dejando únicamente `6,286` tokens.
2. **Desajuste menor CLI en prueba de humo:** `--experiment-id` en `phase13_control.py` es argumento del parser raíz (previo al subcomando `start`).
3. **Finales de línea LF en lanzadores `.bat` recién creados:** Detectados antes de entrega y normalizados a CRLF nativo de Windows (`cmd.exe`).

### 8. Causas de los problemas
1. **`INC-019`:** Bug/limitación confirmada en `datasets==4.8.5` donde `IterableDataset.skip(N)` sobre lectores Parquet por lotes de `1,000` filas solo omitía el primer lote (`1,000` filas) independientemente de `N`.
2. **Resultado empírico `KEEP_V0_5_0_ALPHA` en `EXP-13-ANNEAL-EVAL-001` (análisis científico de causa raíz):**
   - **Re-heating con `AdamW` frío (`lr_max = 1.0e-4` > `6.0e-5` final de Fase 06):** Al reiniciar momentos $m_t, v_t$ sobre un modelo de `10.62M` ya convergido tras `212M` tokens Chinchilla ($20N$), `val_mean` subió `3.9020 → 3.9331` entre pasos `0` y `500`; aunque descendió de forma monótona hasta el final (`3.9331 → 3.9192` en pasos `500 → 1,220`), no superó el mínimo original.
   - **Desplazamiento de distribución (*Domain Shift*) asimétrico ES vs EN:** En español la proporción Wikipedia saltó bruscamente de `30.4 %` (`dataset_v1`) a `64.4 %` (`anneal_v1`), introduciendo sesgo hacia artículos cortos/plantillas repetitivas de Wikipedia ES (`test_es` `+0.0266` nats / `+1.28` PPL; muestreo `rep-2` `7.64 % → 12.86 %`), mientras en inglés (donde `dataset_v1` ya contenía `FineWeb-Edu + Wikipedia + OpenStax`) la variación fue mínima (`+0.0056` nats / `+0.30` PPL, dentro del IC95).
   - **Techo paramétrico de `10.62M`:** Comprimir más enciclopedia en los mismos `10.62M` pesos ya saturados a $20N$ desplaza capacidad previa sin ampliar la memoria factual utilizable.

### 9. Soluciones aplicadas
1. **`INC-019`:** Implementación de `shard_num: 2, shard_index: 1` (lectura directa de shards Parquet impares `{1, 3, 5, ...}`, 100 % disjuntos del shard `0` de `dataset_v1`, con `0` duplicados exactos verificados) + `itertools.islice` para saltos exactos.
2. **Protección anti-regresión (Regla 16 y `ADR-007`):** Aplicación estricta e íntegra del dictamen objetivo `KEEP_V0_5_0_ALPHA`, manteniendo `CIRYN-1-small-v0.5.0-alpha` como base oficial de la Fase 14 y archivando `v0.7.0-anneal` en local y Google Drive para trazabilidad completa.

### 10. Problemas sin resolver
Ninguno bloqueante. Queda empíricamente confirmado (no como defecto sino como límite físico del modelo de `10.62M` parámetros) que un *mid-training annealing* con `AdamW` frío y cambio brusco de proporción web/Wikipedia no reduce la perplejidad general respecto a `v0.5.0-alpha`. La mejora práctica en precisión factual y eliminación de alucinaciones recae por diseño en **Fase 14 (`SFT v2` extractivo + abstención)** y **Fase 15 (`Mini-RAG` local SQLite FTS5/BM25)**.

### 11. Pruebas ejecutadas
- `uv run ruff check src tests scripts` → `All checks passed!`
- `uv run mypy src` → `Success: no issues found in 50 source files`
- `uv run pytest -v` → **`81 passed`** (incluyendo `test_anneal_v1_config_and_skip_rows_contract` sobre el `meta.json` real de `43.77M` tokens y `test_anneal_config_and_init_from_release_verifies_sha256` verificando carga y rechazo de corrupción de 1 byte).
- Prueba en vivo de consola `cmd /c control_entrenamiento\VER_PROGRESO_FASE13.bat` y prueba aislada de arranque real de 1 paso (`EXP-13-SMOKE-CHECK`, limpiada al finalizar): reprodujo `val_es=3.8136` / `val_en=3.9904` exactos en paso 0.
- Corrida completa `EXP-13-ANNEAL-SMALL-001` (`1,220/1,220` pasos, 3 sesiones `.bat`, `0` NaN/Inf) + evaluación oficial `EXP-13-ANNEAL-EVAL-001` + verificación física SHA-256 de descarga desde Google Drive (`true`).

### 12. Resultados obtenidos

| Métrica | `v0.5.0-alpha` (Base Intacta) | `v0.7.0-anneal` (`+39.98M` tok) | Delta |
| :--- | :---: | :---: | :---: |
| **`test_es` Loss / PPL (512 bloques)** | **`3.8594` / `47.43`** `[46.00, 48.92]` | `3.8860` / `48.71` `[47.22, 50.26]` | `+0.0266` / `+1.28` |
| **`test_en` Loss / PPL (512 bloques)** | **`3.9812` / `53.58`** `[52.08, 55.13]` | `3.9868` / `53.88` `[52.36, 55.46]` | `+0.0056` / `+0.30` |
| **Media bilingüe PPL (`mean_ppl`)** | **`50.41`** | `51.23` | `+0.82` |
| **Muestreo controlado (`20` prompts): `rep-2` / `rep-4`** | **`7.64 %` / `1.15 %`** | `12.86 %` / `4.92 %` | `+5.22 pp` / `+3.77 pp` |
| **Diversidad `distinct-2` / Idioma (`20` prompts)** | **`92.36 %` / `100 %`** | `87.14 %` / `100 %` | `-5.22 pp` / `0 pp` |
| **Integridad `v0.5.0-alpha` y Drive SHA-256** | Intacto (`2fbc89cf...`) | Respaldado (`50a329fd...`, físico `true`) | **Veredicto: `KEEP_V0_5_0_ALPHA`** |

### 13. Resultados esperados no alcanzados
El objetivo científico deseado —que `v0.7.0-anneal` redujera la perplejidad por debajo de `47.43` (ES) y `53.58` (EN) para reemplazar a `v0.5.0-alpha`— **no se alcanzó** (`+1.28` PPL ES, `+0.30` PPL EN). Sin embargo, el **protocolo de ingeniería y puerta de calidad sí funcionó al 100 %**: detectó objetivamente la ausencia de ganancia y activó la contingencia pre-diseñada `KEEP_V0_5_0_ALPHA` protegiendo la integridad del modelo base y evitando arrastrar una regresión a Fase 14.

### 14. Decisiones técnicas tomadas
1. **Selección por shards impares (`shard_num=2, shard_index=1`)** en lugar de `IterableDataset.skip(N)` tras comprobar `INC-019`.
2. **Activación oficial de contingencia `KEEP_V0_5_0_ALPHA` (`ADR-007`):** La **Fase 14 (`SFT v2`)** partirá directamente de **`CIRYN-1-small-v0.5.0-alpha`**, evitando cualquier pérdida de diversidad (`distinct-2`) o aumento de repetición.
3. **Conservación estratégica de `anneal_v1` (`43.77M` tokens):** Queda disponible en disco local (gitignored) como reserva limpia para experimentos futuros o mezcla de replay si fuera necesario.

### 15. Desviaciones respecto al plan
- Sustitución de `skip_rows` por `shard_num=2, shard_index=1` en `configs/data/anneal_v1.yaml` para resolver `INC-019` con `0.0 s` de latencia de salto y `0` duplicados exactos (mejorando incluso el plan original).
- Activación de la rama de contingencia **`KEEP_V0_5_0_ALPHA`** ya prevista en `PLAN_FASE_13_ANNEALING_EDUCATIVO.md` y `ADR-007`.

### 16. Recursos utilizados
- **Hardware:** Intel Core i5-1135G7 (`3–4` hilos CPU FP32 AVX-512), Windows 11 x64, `15.74 GB` RAM.
- **Tiempo real:** `9.9 min` construcción `anneal_v1` (`EXP-13-ANNEAL-DATA-001`) + **`6.40 h` netas** en 3 sesiones `.bat` (`EXP-13-ANNEAL-SMALL-001`, promedio `1,735.0 tok/s`) + `~5.2 min` evaluación y respaldo Drive (`EXP-13-ANNEAL-EVAL-001`).
- **Memoria y disco:** Pico global **`1,022.62 MB` RSS** (`<= 3.0 GB`); `294.2 MB` en `data/*/anneal_v1/`, `42.5 MB` en `checkpoints/releases/CIRYN-1-small-v0.7.0-anneal/` + 4 checkpoints en `checkpoints/EXP-13-ANNEAL-SMALL-001/`.

### 17. Conclusiones
La Fase 13 aporta **dos logros de alto valor**:
1. **Infraestructura robusta y reutilizable:** Ingesta multi-shard disjunta, carga verificada desde releases inmutables, validación congelada desacoplada y control de sesiones `.bat` sin un solo error ni `NaN` en `6.40 h` de CPU.
2. **Evidencia empírica concluyente sobre modelos de `10.62M` en CPU:** Intentar comprimir más texto enciclopédico mediante *annealing* con `AdamW` frío sobre un modelo ya convergido a Chinchilla $20N$ no supera a `v0.5.0-alpha`. Esto valida plenamente la estrategia de **no perseguir memorización paramétrica en `10.62M`**, sino atacar las alucinaciones mediante **lectura extractiva + abstención honesta (Fase 14)** y **recuperación local SQLite FTS5/BM25 (Fase 15)**.

### 18. Recomendaciones para la siguiente fase (Fase 14)
Iniciar **Fase 14 — SFT v2 Extractivo, Abstención Honesta y `language_switch` (`ADR-008`)** partiendo directamente de **`CIRYN-1-small-v0.5.0-alpha`**, construyendo `sft_v2` con `SQuAD v2` / `MLQA` / `XQuAD` + abstenciones curadas + `language_switch` + `15 %` replay (`dataset_v1`), y evaluando sobre `CIRYN-Eval-Chat-v1` (80 prompts) y la nueva suite fija **`CIRYN-Eval-Factual-RAG-v1`** (~1.5–2.5 h totales en CPU).

---

## Parte II — Resumen de Cierre para Revisión Humana (10 Puntos Obligatorios — Regla 5)

1. **Qué se terminó:** Corpus fresco `anneal_v1` (`43.77M` tokens, `0` duplicados vs `v1`, `0` contaminación), soporte multi-shard + `--init-from-release` + `eval_tokenized_dir`, lanzadores `.bat` de Fase 13, corrida completa `EXP-13-ANNEAL-SMALL-001` (`1,220/1,220` pasos = `39.98M` tokens en `6.40 h`), evaluación comparativa oficial `EXP-13-ANNEAL-EVAL-001`, respaldo físico SHA-256 en Google Drive de `v0.7.0-anneal` y cierre documental completo.
2. **Qué quedó pendiente:** Nada dentro del alcance de la Fase 13.
3. **Qué pruebas pasaron:** `81/81` `pytest` + `0` errores `ruff` + `0` errores `mypy` (`50` archivos) + arranque 1 paso + `VER_PROGRESO_FASE13.bat` en `cmd.exe` + `0` NaN en `1,220` pasos + descarga física SHA-256 en Google Drive `true`.
4. **Qué errores se encontraron:** `INC-019` (`datasets==4.8.5` truncaba `skip(N)` a 1,000 filas), resuelto definitivamente con `shard_num=2, shard_index=1` e `itertools.islice` y auditado en `REGISTRO_INCIDENCIAS_FASE_13.md`; normalización CRLF de los 3 `.bat`.
5. **Qué cambios se hicieron:** 14 archivos de código/config/lanzadores/tests (`aa12106`), 6 archivos de `EXP-13-ANNEAL-DATA-001` + `INC-019` (`bd4d49d`), registros `EXP-13-ANNEAL-SMALL-001` y `EXP-13-ANNEAL-EVAL-001`, y actualización de `ADRS_EXTENSION_V1_1.md`, Docs #7, #14, #19, #20, `AGENTS.md` e `INFORME_CIERRE_FASE_13.md`.
6. **Qué commits se generaron:**
   - `aa12106` — `feat(anneal): add shard selection, init-from-release, anneal configs, and Phase 13 launchers`
   - `bd4d49d` — `experiment(phase-13): record EXP-13-ANNEAL-DATA-001 manifests and INC-019`
   - Commit de resultados experimentales (`experiment(phase-13): record EXP-13-ANNEAL-SMALL-001 and EXP-13-ANNEAL-EVAL-001`)
   - Commit de documentación de cierre (`docs(phase-13): update dataset/test/experiment/changelog docs and publish Phase 13 closure report`)
7. **Estado de GitHub:** Sincronizado en `https://github.com/eduardoevz/CIRYN-1` (`origin/main`) y verificado vía `git ls-remote`.
8. **Estado de la documentación:** Actualizados `ESTRATEGIA_Y_INVENTARIO_DATOS.md` (#7), `PLAN_DE_PRUEBAS.md` (#14), `REGISTRO_EXPERIMENTOS.md` (#19), `CHANGELOG_Y_VERSIONADO.md` (#20), `ADRS_EXTENSION_V1_1.md`, `REGISTRO_INCIDENCIAS_FASE_13.md`, `AGENTS.md` e `INFORME_CIERRE_FASE_13.md`.
9. **Cumplimiento de criterios de aceptación:** **100 % de los criterios de ingeniería, descontaminación, estabilidad, respaldo y gobernanza cumplidos**, activándose conforme a diseño la puerta de contingencia **`KEEP_V0_5_0_ALPHA`** para garantizar cero regresiones.
10. **Riesgos para la siguiente fase (Fase 14):** Equilibrar `sft_v2` para que el modelo aprenda a extraer hechos del contexto y abstenerse sin volverse excesivamente reacio a contestar preguntas válidas ni olvidar el español/inglés conversacional (mitigado con `15 %` replay + evaluación simultánea en `CIRYN-Eval-Chat-v1` y `CIRYN-Eval-Factual-RAG-v1`). **Detenido a la espera de autorización humana explícita para iniciar la Fase 14 (Regla 5).**
