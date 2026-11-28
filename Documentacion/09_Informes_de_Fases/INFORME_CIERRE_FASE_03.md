# INFORME DE CIERRE — FASE 03: PIPELINE DE DATOS (`dataset_v1`, `uint16 memmap`)
## CIRYN-1 — `Documentacion/09_Informes_de_Fases/`

- **Fecha:** 2026-11-28
- **Fase:** Fase 03 — Pipeline Auditable de Ingesta, Limpieza, Deduplicación, PII y Tokenización `np.uint16`
- **Experimentos registrados:** `EXP-03-MINI-CHECK` (piloto de calidad) y `EXP-03-20261128-001` (oficial `dataset_v1`)
- **Artefactos locales (gitignored):** `data/raw/v1/`, `data/processed/v1/`, `data/tokenized/v1/*.bin` (`1.44 GB` totales)
- **Respaldo externo (Regla 18):** Google Drive `CIRYN-1-Backups/02_Dataset_Manifests/` (5 archivos verificados)
- **Estado de la fase:** **TERMINADA, VERIFICADA, RESPALDADA Y SINCRONIZADA EN GITHUB — PENDIENTE DE APROBACIÓN HUMANA PARA FASE 04 (Regla 5)**

---

## Parte A — Registro Obligatorio de Fase (18 puntos, Regla 1)

### 1. Objetivos establecidos
1. Auditar y documentar formalmente todas las fuentes y licencias antes de ingestar datos (`ESTRATEGIA_Y_INVENTARIO_DATOS.md`, Documento #7).
2. Implementar ingesta streaming reanudable e inmutable (`data/raw/v1/`), limpieza NFC/anti-OCR, filtro `fast-langdetect` (ventana 300 chars), enmascaramiento/filtrado PII (con validación Luhn), deduplicación exacta SHA-256 + aproximada MinHash LSH por idioma y empaquetado `np.uint16` `memmap`.
3. Validar calidad real con una corrida piloto (`--mini-mb 6`) antes de la ingesta completa.
4. Construir `dataset_v1` oficial (~`250M` tokens, `>= 220M` en `train`, balance `~55% ES / ~45% EN`, splits `val_es`, `val_en`, `test_es`, `test_en` aislados y descontaminados).
5. Respaldar manifiestos en Google Drive (`02_Dataset_Manifests/`), ejecutar suite QA (`pytest`, `ruff`, `mypy`) y sincronizar con GitHub.

### 2. Actividades planificadas
- Act. 3.1 (Gobierno de fuentes/licencias + `configs/data/pretrain_v1.yaml`), Act. 3.2 (Módulos `src/ciryn/data/*` + tests sintéticos), Act. 3.3 (Piloto `--mini-mb 6` + construcción oficial `dataset_v1` `uint16`), Act. 3.4 (Auditoría estadística, respaldo Drive, docs y cierre Regla 19).

### 3. Actividades realizadas (con evidencia verificada)
- **Manifiesto previo de licencias (Regla 11):** Creado y completado en `ESTRATEGIA_Y_INVENTARIO_DATOS.md` (#7).
- **Implementación completa `src/ciryn/data/`:** `ingest.py`, `cleaning.py`, `language.py`, `pii.py`, `dedup.py`, `pack.py`, `scripts/build_dataset.py` y `tests/test_data_pipeline.py`.
- **Piloto de calidad (`EXP-03-MINI-CHECK`, `44.7 s`):** Detectó corrupción OCR severa en `PleIAs/Spanish-PD-Books` (`INC-008`), aplicando Contingencia `R3.3` antes de la ingesta masiva.
- **Construcción oficial `dataset_v1` (`EXP-03-20261128-001`):**
  - `250,530,899` tokens totales (`np.uint16` `memmap`) en **`1,472.04 MB` (`1.44 GB`)** de disco (`raw + processed + tokenized`).
  - `train.bin`: **`230,015,443`** tokens (`186,586` docs barajados, **`54.86% ES` / `45.14% EN`**).
  - Splits aislados: `val_es` (`5,055,421`), `test_es` (`5,278,448`), `val_en` (`5,101,981`), `test_en` (`5,079,606`).
  - Descontaminación: `11,734` docs de `train` eliminados por solapamiento 13-gramas con `val`/`test` $\implies$ **`verified_remaining_overlap = 0`**.
- **Respaldo externo:** Manifiestos (`raw_manifest.json`, `processed_manifest.json`, `meta.json`, `summary.json`, `quality_samples.md`) subidos a Google Drive `CIRYN-1-Backups/02_Dataset_Manifests/`.

### 4. Actividades que no se realizaron
- Ninguna actividad obligatoria quedó pendiente. `PleIAs/Spanish-PD-Books` fue excluida deliberadamente tras evidencia empírica de corrupción OCR (`INC-008`, Contingencia `R3.3`).

### 5. Funcionalidades implementadas
- Esquemas Pydantic `DataPipelineConfig`, `DataSourceConfig`, `DataQualityConfig` y `DataDedupConfig`.
- Ingesta streaming reanudable con reintentos exponenciales y SHA-256 por fuente (`data/raw/v1/*.jsonl.gz`).
- Limpieza NFC + normalización `\u2028`/`\u2029`/`\x85` + anti-HTML + segmentación de documentos largos + filtros anti-OCR.
- Detección de idioma `fast-langdetect` silenciosa (ventana `300` chars).
- Enmascaramiento auditable PII (`<EMAIL>`, `<PHONE>`, `<IP>`, `<CARD>` Luhn) y descarte >5 coincidencias.
- Deduplicación 2 niveles (exacta blake2b + MinHash LSH vectorizado por idioma) y reutilización SHA-256 de `processed/v1`.
- Descontaminación cruzada SHA-256 + 13-gramas (stride `6`), barajado por 16 buckets en RAM acotada y empaquetado atómico `np.uint16` con verificación `np.memmap`.

### 6. Cambios realizados
- Creación de `configs/data/pretrain_v1.yaml`, `src/ciryn/data/*`, `scripts/build_dataset.py`, `tests/test_data_pipeline.py`, registros `experiments/EXP-03-MINI-CHECK/` y `experiments/EXP-03-20261128-001/`, y actualización de `pyproject.toml`, `ciryn.config`, documentación y `AGENTS.md`.

### 7. Problemas y errores encontrados
Registrados íntegramente en [REGISTRO_INCIDENCIAS_FASE_03.md](../07_Registro_de_Incidencias/REGISTRO_INCIDENCIAS_FASE_03.md):
- `INC-008`: Corrupción OCR severa en `PleIAs/Spanish-PD-Books` detectada en piloto `EXP-03-MINI-CHECK`.
- `INC-009`: `JSONDecodeError` en `pack.py` por `str.splitlines()` partiendo líneas JSONL en caracteres Unicode `\u2028`/`\u2029`.
- `INC-010`: Regla `data/` sin anclaje en `.gitignore` bloqueó inicialmente `src/ciryn/data/` y `configs/data/`; corregida anclando `/data/`, `/checkpoints/` y `/logs/` a la raíz y verificada por test de regresión.
- Ajustes menores durante desarrollo: tipado `Literal["at", "wt"]` en `gzip.open` (`mypy`), silenciado del logger interno de `fast_langdetect` y variación de fixtures sintéticos en tests.

### 8. Causas de los problemas
- Escaneos históricos sin post-corrección OCR en `Spanish-PD-Books` (`INC-008`) y comportamiento estándar de `str.splitlines()` con separadores Unicode (`INC-009`).

### 9. Soluciones aplicadas
- Ejecución de Contingencia `R3.3` reasignando `48 MB` ES a `fineweb2_es`/`wikipedia_es` + regla anti-OCR `slash_ratio <= 0.05` (`INC-008`).
- Sustitución de `.splitlines()` por `open(..., newline="\n")`, normalización de `\u2028`/`\u2029`/`\x85` en `clean_text()`, reutilización verificada de `processed/v1` y prueba de regresión (`INC-009`).

### 10. Problemas que permanecen sin resolver
- Ninguno. Todas las incidencias de Fase 03 quedaron resueltas y cubiertas con pruebas.

### 11. Pruebas ejecutadas
1. `uv run pytest -v`: **`29 passed in 4.62s`** (incluyendo `test_built_dataset_v1_meets_phase_03_contract` verificando `dataset_v1` real en disco).
2. `uv run ruff check src tests scripts`: **`All checks passed!`**.
3. `uv run mypy src`: **`Success: no issues found in 25 source files`**.
4. Verificación `.gitignore`: `data/` (1.44 GB) permanece 100% ignorado por Git.

### 12. Resultados obtenidos (medidos)
- **`250,530,899` tokens** totales (`train`: `230,015,443` en `54.86% ES / 45.14% EN`; `val/test`: ~`5.1M` por split e idioma).
- **`10,179` entidades PII enmascaradas** y `367` documentos con alta densidad PII descartados.
- **`11,734` documentos descontaminados** por 13-gramas (`0` solapamiento restante verificado).
- **Disco:** `1,472.04 MB` (`1.44 GB`); **RAM final:** `431.04 MB` RSS (`5.03 GB` libres); **Tiempo acumulado:** `~20.7 min`.

### 13. Resultados esperados que no se alcanzaron
- Inclusión de literatura histórica de dominio público (`Spanish-PD-Books`) descartada por baja calidad OCR (`INC-008`); la meta de volumen, balance ES/EN y calidad limpia se cumplió al 100%.

### 14. Decisiones técnicas tomadas
- Descarte fundamentado de `PleIAs/Spanish-PD-Books` en favor de fuentes limpias verificadas (`INC-008`).
- Descontaminación cruzada con 13-gramas indexados a stride `6` (garantiza detección de pasajes compartidos ≥18 palabras en <200 MB RAM) y barajado en 16 buckets en disco para mezclar ES/EN en memoria constante.

### 15. Desviaciones respecto al plan original
- Reducción de 6 a 5 fuentes limpias tras aplicar Contingencia `R3.3` (`INC-008`), manteniendo exacto el balance `55% ES / 45% EN` y el objetivo de `~250M` tokens.

### 16. Recursos utilizados
- Red: `~1.21 GB` texto streaming (`534.7 MB` comprimidos en `raw/v1`). Disco total `data/`: `1.44 GB` (<0.5% libre en NVMe). CPU: ~20.7 min acumulados con RAM bajo control (`< 1.5 GB` pico, `431 MB` final).

### 17. Conclusiones de la fase
- `dataset_v1` es un corpus bilingüe limpio, licenciado, deduplicado, protegido contra PII, descontaminado y listo en `np.uint16` `memmap` para entrenar `CIRYN-1-Micro` y `CIRYN-1-Small` sin cuello de botella de memoria ni disco.

### 18. Recomendaciones para la siguiente fase (Fase 04 — Arquitectura del Modelo)
- Implementar `CIRYNTransformer` modular (`RMSNorm`, `RoPE`, `CausalSelfAttention` MHA/GQA + KV-cache, `SwiGLU`, `Weight Tying`) y verificar matemáticamente invarianza causal estricta (`0.0`), conteo exacto (`7,407,872` Micro y `10,621,184` Small) y micro-benchmark CPU real conforme a [PLAN_FASE_04_ARQUITECTURA_MODELO.md](../../Fases%20de%20implementacion/04_Arquitectura_del_Modelo/PLAN_FASE_04_ARQUITECTURA_MODELO.md).

---

## Parte B — Resumen de Cierre para Aprobación Humana (Regla 5)

| Elemento (Regla 5) | Estado verificado |
| :--- | :--- |
| **Qué se terminó** | Paquete `src/ciryn/data/`, `configs/data/pretrain_v1.yaml`, `scripts/build_dataset.py`, `tests/test_data_pipeline.py`, piloto `EXP-03-MINI-CHECK`, corpus oficial `dataset_v1` (`250.53M` tokens `uint16`), respaldo Drive (`02_Dataset_Manifests/`), Documento #7, Registro de Experimentos, Incidencias y `AGENTS.md`. |
| **Qué quedó pendiente** | Nada pendiente de Fase 03. |
| **Qué pruebas se superaron** | `pytest -v` (`29 passed`, incluyendo contrato real de `dataset_v1`), `ruff check` (`0` errores), `mypy src` (`0` errores en 25 archivos). |
| **Qué errores se encontraron** | `INC-008` (OCR roto en `Spanish-PD-Books`, excluida por Contingencia R3.3) e `INC-009` (`\u2028`/`\u2029` en `.splitlines()`, corregida y cubierta por test de regresión). |
| **Qué cambios se hicieron** | Nuevo paquete `ciryn.data`, CLI `build_dataset.py`, esquemas `DataPipelineConfig`, tests, manifiestos `experiments/EXP-03-*` y docs de Fase 03. |
| **Qué commits se generaron** | Commits atómicos de Fase 03 (`build`, `feat(config)`, `feat(data)`, `test(data)`, `experiment(phase-03)`, `docs(phase-03)`) registrados en `git log`. |
| **Estado de GitHub** | **Sincronizado y verificado** en `https://github.com/eduardoevz/CIRYN-1` (rama `main`, `data/` 100% excluido). |
| **Estado de la documentación** | Actualizada al 100% (`ESTRATEGIA_Y_INVENTARIO_DATOS.md`, `PLAN_DE_PRUEBAS.md`, `REGISTRO_EXPERIMENTOS.md`, `REGISTRO_INCIDENCIAS_FASE_03.md`, `CHANGELOG`, `AGENTS.md` e informe de cierre). |
| **Cumplimiento de criterios de aceptación** | **100% cumplido** (`train=230.02M >= 220M`, `54.86% ES / 45.14% EN`, `0` contaminación, `1.44 GB <= 15 GB`, `29/29` tests). |
| **Riesgos para Fase 04** | Precisión de máscara causal con KV-cache (`R4.1`) y serialización `safetensors` preservando `Weight Tying` sin duplicar memoria (`R4.2`). |

---

**Acción actual:** Ejecución detenida conforme a la **Regla 5**. Se espera confirmación y **aprobación humana explícita** para iniciar la **Fase 04 — Arquitectura del Modelo Transformer (`CIRYNTransformer`)**.
