# INFORME DE CIERRE DE FASE 18 — CORPUS LIMPIO `dataset_v2` Y EVALUACIÓN CIEGA SELLADA

- **Proyecto:** CIRYN-1, Hito 2 (`CIRYN-1-Base-50M`, `v0.2`)
- **Fase:** 18 — Corpus `55 % ES / 45 % EN` y suite `CIRYN-Eval-Blind-v1`
- **Responsable:** Owen
- **Plan:** [`PLAN_FASE_18_CORPUS_LIMPIO_50M_EVALUACION_CIEGA.md`](../../Fases%20de%20implementacion/18_Corpus_Limpio_50M_y_Evaluacion_Ciega/PLAN_FASE_18_CORPUS_LIMPIO_50M_EVALUACION_CIEGA.md)
- **Fecha del informe:** 2026-12-21; actualizado el 2026-12-22 y el 2026-12-23
- **Rama:** `features`
- **Estado:** **PARCIAL: pendiente de subir las carpetas de los experimentos y de la aprobación del cierre** (ver punto 10).
- **Experimentos:** `EXP-03-20261221-001` (piloto), `EXP-03-20261221-v2-official`, `EXP-18-BENCH-V1-SMALL` y `EXP-18-BASELINE-BLIND-V1_1` ([`REGISTRO_EXPERIMENTOS.md`](../06_Registro_de_Experimentos/REGISTRO_EXPERIMENTOS.md)).
- **Incidencias:** `INC-030` ([`REGISTRO_INCIDENCIAS_FASE_18.md`](../07_Registro_de_Incidencias/REGISTRO_INCIDENCIAS_FASE_18.md)).

## Resumen ejecutivo
`dataset_v2` está construido: `1,004,900,311` tokens en total, con `train` en `54.59 %` ES / `45.41 %` EN, dentro de la tolerancia de ±3 puntos sobre `55 %`. La corrida tardó `3,412 s` (unos `57 min`) en una MacBook Air M5.

El 2026-12-22 se ejecutó la línea base sobre la suite ciega (`20.7 %` de aciertos en 100 casos) y el corpus quedó respaldado en Google Drive privado (tamaños verificados al byte) y en Kaggle privado.

El 2026-12-23 el equipo acordó los umbrales de la suite ciega y aprobó la receta de `15,023` pasos y `751` de calentamiento; Hernán confirmó que las tres copias del acuerdo 2 están guardadas y se corrigió `INC-030`.

**Fuentes de las cifras:** tokens, splits y descontaminación salen de `data/tokenized/v2/meta.json`; tiempos, balance y fuentes, de `experiments/EXP-03-20261221-v2-official/`; retención y tolerancia, de `configs/data/dataset_v2.yaml` y `summary.json`.

### Splits
| Split | Documentos | Tokens | Bytes | SHA-256 |
| :--- | ---: | ---: | ---: | :--- |
| `train` | `992,981` | `984,571,366` | `1,969,142,732` | `a4786bbd32ff1d7fad42c47aa56930e064c995cba99f08aa3a5181ea0e127c8c` |
| `val_es` | `6,144` | `5,036,186` | `10,072,372` | `a0d0045129046dfea8320d6e280b22a76114b00b527f0ba0be9ff6bc80600c3e` |
| `test_es` | `6,272` | `5,055,674` | `10,111,348` | `34110bb9f711dd4be5739d423747c0941f029fdde604cb038ba933a4e339295e` |
| `val_en` | `4,224` | `5,062,520` | `10,125,040` | `f17742670ca101f2c8b7d67d2b6d50e68235117231744cdeaff960c89a18a85c` |
| `test_en` | `4,352` | `5,174,565` | `10,349,130` | `d5bad4bbbe3a8a41d2393735218a681cfcaa30aee89105e98c62d12147732ff0` |

El 2026-12-21 se recalculó el SHA-256 de los cinco `.bin` locales: coinciden con `meta.json`.

### Anti-contaminación

| Medida | Valor |
| :--- | ---: |
| `missing_decontam` | `[]` |
| Descartes de `train` por solapamiento exacto | `4,608` |
| Descartes de `train` por n-gramas | `56,670` |
| `verified_remaining_overlap` | `0` |
| N-gramas de `val`/`test` indexados (13, paso 6) | `3,219,488` |
| Textos de evaluación extra / n-gramas indexados | `8,884` / `1,102,330` |

Archivos extra: `test_es.bin` y `test_en.bin` de `dataset_v1`, `eval_v1_extension.yaml` y la suite ciega.

## Parte I — Los 18 puntos de la Regla 1

### 1. Objetivos establecidos
Los cinco del plan (sección 3): fuentes, `revision` fijada, ETL y empaquetado, suite ciega sellada, y evaluador estricto con línea base.

### 2. Actividades planificadas
Act. 18.1 (fuentes), Act. 18.2 (suite ciega y evaluador) y Act. 18.3 (ETL y `dataset_v2`).

### 3. Actividades realizadas
- Seis fuentes con licencia y `revision` fijada (adenda de `ADR-013`).
- Piloto y corrida oficial del ETL.
- Sello de la suite ciega (`100` casos: `55` ES / `45` EN) en `configs/eval/blind_eval_v1.yaml`.
- Evaluador estricto con intervalos de Wilson.
- Línea base de `v1.1.0-beta` en el benchmark `v1`, con los casos públicos de la fase.
- `EXP-18-BASELINE-BLIND-V1_1`: línea base sobre la suite ciega sellada (2026-12-22). Las respuestas se guardan fuera del repositorio.
- Respaldo en Google Drive privado (`CIRYN-privado/dataset_v2`): 6 archivos con el tamaño verificado al byte el 2026-12-22 (tabla siguiente). Será la vía para compartir el corpus con el equipo, porque Hernán tuvo problemas para descargarlo desde Kaggle.
- Respaldo en Kaggle privado (`owensang/ciryn-dataset-v2-1b`), completado.
- Respaldo triple: Hernán confirmó el 2026-12-23 que las tres copias del acuerdo 2 (Kaggle, Google Drive y Hugging Face privado) están guardadas.
- Umbrales de la suite ciega acordados por el equipo el 2026-12-23 (punto 14).
- `INC-030` corregida: `build_dataset.py --help` vuelve a funcionar.

| Archivo | Bytes en Drive |
| :--- | ---: |
| `train.bin` | `1,969,142,732` |
| `val_es.bin` | `10,072,372` |
| `test_es.bin` | `10,111,348` |
| `val_en.bin` | `10,125,040` |
| `test_en.bin` | `10,349,130` |
| `meta.json` | `3,122` |

La verificación compara tamaños; no se recalculó el SHA-256 sobre las copias. De Kaggle no hay registrada una verificación de integridad.

### 4. Actividades no realizadas
- Subir a GitHub las carpetas `experiments/EXP-03-20261221-001`, `experiments/EXP-03-20261221-v2-official` y `experiments/EXP-18-BASELINE-BLIND-V1_1` (sin datos ni respuestas privadas). El informe y el registro las citan, pero no están en el repositorio.
- Verificar el SHA-256 de las copias externas: solo se compararon los tamaños.

### 5. Funcionalidades implementadas
ETL Python + PyArrow con Parquet, retención de crudos, deduplicación con confirmación de similitud, PII con contexto y política por fuente, descontaminación y evaluador ciego multi-semilla.

### 6. Cambios realizados (commits en `features`)
`c58ef14`, `be02dc3`, `4d01a7e`, `6878416`, `a7e1b62`, `9606efa`, `b285884` y `1232cd8`; del benchmark `v1`, `a59e728` y `677cdb6`.

### 7. Problemas y errores encontrados
`INC-029` (registrada en la Fase 17, resuelta) e `INC-030` (abierta).

### 8. Causas
`INC-030`: un `%` sin escapar en un texto de ayuda de `argparse`.

### 9. Soluciones aplicadas
`INC-030`: el texto de ayuda escribe `%%` y una prueba comprueba que `--help` termina sin error (2026-12-23).

### 10. Problemas sin resolver
Lo que impide el cierre:
1. Carpetas de los experimentos sin subir a GitHub (punto 4).
2. Aprobación del cierre por el equipo (Regla 5).

Resueltos el 2026-12-23: umbrales de la suite ciega, receta, respaldo triple e `INC-030`. No bloquea el cierre, pero conviene registrar el SHA-256 de las copias al descargarlas.

### 11. Pruebas ejecutadas

| Prueba | Resultado |
| :--- | :--- |
| `uv run pytest` (local, macOS, sobre `f4d49ec`) | `370 passed` |
| `ruff check src tests scripts` y `mypy src` | Sin errores |
| CI de `f4d49ec` | En verde ([ejecución](https://github.com/eduardoevz/CIRYN-1/actions/runs/50913218239)) |
| SHA-256 de los 5 `.bin` | Coinciden con `meta.json` |
| Sello de la suite ciega en `EXP-18-BASELINE-BLIND-V1_1` | Verificado (`100` casos) |
| Tamaño de los 6 archivos en Drive | Coincide al byte |
| `build_dataset.py --help` (`INC-030`) | Termina sin error; prueba `test_build_dataset_help_does_not_crash` |

### 12. Resultados obtenidos

| Métrica | Resultado |
| :--- | :--- |
| Documentos crudos / conservados | `1,316,244` / `1,075,251` |
| Texto limpio | `4,095.027 MB` (`55.68 %` ES / `44.32 %` EN en bytes) |
| Tokens de `train` ES / EN | `537,441,118` / `447,130,248` |
| Duplicados exactos / casi duplicados descartados | `182` / `489` |
| Tiempo: ingesta / proceso / empaquetado | `669.78` / `1,058.01` / `1,684.68 s` |
| Disco de `dataset_v2` (crudo, procesado y tokenizado) | `5,778.325 MB` |
| `CIRYN-1-small-v1.1.0-beta` en benchmark `v1` | `30.7 %` de aciertos en 150 casos (no es la suite ciega) |
| `CIRYN-1-small-v1.1.0-beta` en la suite ciega | `20.7 %` de aciertos en 100 casos (EN `28.9 %`, ES `13.9 %`) |
| Elección entre opciones en la suite ciega | `53.1 %` en 81 casos (azar `46.6 %`, dentro del margen `42.3 %` a `63.6 %`) |

### 13. Resultados esperados no alcanzados
`train` queda en `984.57M` tokens, por debajo de los `1,000M` de la receta inicial. Por eso la receta se ajustó a `15,023` pasos (acuerdo 6).

### 14. Decisiones técnicas tomadas
Adenda de `ADR-013`: 3 fuentes ES y 3 EN, `raw_retention_days = 30` y tolerancia de ±3 puntos. El equipo aprobó el 2026-12-23 la receta de `15,023` pasos y `751` de calentamiento, aplicada en `configs/train/pretrain_base_50m_gpu.yaml`.

**Umbrales de `CIRYN-Eval-Blind-v1`, acordados por el equipo el 2026-12-23** (adenda de `ADR-014`). Son la meta para `CIRYN-1-Base-50M` en la evaluación final; la línea base de `v1.1.0-beta` cumple tres:

| Medida | Umbral | `v1.1.0-beta` (`EXP-18-BASELINE-BLIND-V1_1`) |
| :--- | :---: | :---: |
| Aciertos totales | `≥ 30 %` | `20.7 %` |
| Aciertos en español | `≥ 25 %` | `13.9 %` |
| Aciertos en inglés | `≥ 35 %` | `28.9 %` |
| Elección entre opciones | `≥ 60 %` | `53.1 %` |
| Idioma correcto | `≥ 95 %` | `99.3 %` |
| Respuestas con bucles | `≤ 3 %` | `1.0 %` |
| Respuestas vacías | `0 %` | `0.0 %` |

Con 100 casos el margen es de unos ±9 puntos en el total y algo mayor por idioma. **Pendiente de definir:** si cada umbral se compara con el resultado o con el límite inferior del margen. La propuesta es usar el resultado e informar el margen al lado.

### 15. Desviaciones respecto al plan
- La corrida se llama `EXP-03-20261221-v2-official`, no `EXP-18-DATA-V2-001`.
- Se extendió `scripts/build_dataset.py` en lugar de crear `scripts/prepare_dataset_v2.py`.

### 16. Recursos utilizados
MacBook Air M5 (arm64, 10 núcleos, `16 GB` de RAM), macOS `27.3`, Python `3.11.18`, PyTorch `2.9.1`, sin GPU CUDA.

### 17. Conclusiones
El corpus está construido y verificado en local, sin solapamiento detectado con la evaluación, y tiene sus tres copias. La línea base ciega está medida y los umbrales de la suite, acordados. Para cerrar la fase faltan subir las carpetas de los experimentos y la aprobación del equipo.

### 18. Recomendaciones para la siguiente fase
1. Antes de cerrar: subir las carpetas de los experimentos y comprobar el SHA-256 al descargar las copias.
2. Definir los hitos de guardado (`milestone_steps`, `T19.1.1`) antes de la Fase 19; la receta ya está aprobada.
3. Medir la perplejidad con los `test_*.bin` de `dataset_v1` si se quiere comparar con `v0.5.0-alpha`.
4. Borrar los crudos al vencer el plazo (2027-01-20) con `build_dataset.py --purge-expired-raw`.

## Parte II — Los 10 puntos de la Regla 5

1. **Qué se terminó:** fuentes, ETL, `dataset_v2`, sello de la suite ciega, evaluador estricto, línea base ciega, umbrales de la suite, respaldo triple y corrección de `INC-030`.
2. **Qué quedó pendiente:** ver punto 10.
3. **Pruebas superadas:** las del punto 11.
4. **Errores encontrados:** `INC-029` e `INC-030`.
5. **Cambios hechos:** ver punto 6.
6. **Commits generados:** los del punto 6, más `0fff65c` y `630dee0` (documentación del cierre) y los del 2026-12-23 (corrección de `INC-030`, registro de umbrales y respaldos, y receta).
7. **Estado de GitHub:** la documentación del cierre está en `origin/features` desde `630dee0`. Las carpetas `EXP-03-20261221-*` y `EXP-18-BASELINE-BLIND-V1_1` siguen sin subir.
8. **Estado de la documentación:** adenda, informe, incidencias, ficha de datos y registro de experimentos, actualizados.
9. **Criterios de aceptación:**

| Criterio | Estado |
| :--- | :--- |
| 1. Adenda de `ADR-013` con fuentes, licencias y receta | **Cumplido:** receta aprobada el 2026-12-23 |
| 2. `dataset_v2` y respaldo triple | **Cumplido:** construido; tres copias guardadas (confirmado el 2026-12-23), sin huella SHA-256 registrada de las copias |
| 3. Suite sellada, evaluador estricto y línea base ciega | **Cumplido:** `EXP-18-BASELINE-BLIND-V1_1` |
| 4. `pytest`, `ruff`, `mypy`, CI y sin `.bin` en Git | **Cumplido** en `f4d49ec` |
| 5. Tamaños y umbrales de la suite ciega | **Cumplido:** 100 casos (55 ES / 45 EN) y umbrales acordados el 2026-12-23 (punto 14) |

10. **Riesgos para la siguiente fase:** las copias externas no tienen verificación SHA-256 y Hernán no pudo descargar bien desde Kaggle, que es de donde lee el entrenamiento de la Fase 19. **La Fase 19 no se inicia sin la aprobación del equipo.**
