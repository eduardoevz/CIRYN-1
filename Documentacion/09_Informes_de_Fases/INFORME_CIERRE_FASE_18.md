# INFORME DE CIERRE DE FASE 18 — CORPUS LIMPIO `dataset_v2` Y EVALUACIÓN CIEGA SELLADA

- **Proyecto:** CIRYN-1, Hito 2 (`CIRYN-1-Base-50M`, `v0.2`)
- **Fase:** 18 — Corpus `55 % ES / 45 % EN` y suite `CIRYN-Eval-Blind-v1`
- **Responsable:** Owen
- **Plan:** [`PLAN_FASE_18_CORPUS_LIMPIO_50M_EVALUACION_CIEGA.md`](../../Fases%20de%20implementacion/18_Corpus_Limpio_50M_y_Evaluacion_Ciega/PLAN_FASE_18_CORPUS_LIMPIO_50M_EVALUACION_CIEGA.md)
- **Fecha del informe:** 2026-12-21
- **Rama:** `features`
- **Estado:** **PARCIAL: corpus construido, pendiente de cierre** (ver punto 10).
- **Experimentos:** `EXP-03-20261221-001` (piloto), `EXP-03-20261221-v2-official` y `EXP-18-BENCH-V1-SMALL` ([`REGISTRO_EXPERIMENTOS.md`](../06_Registro_de_Experimentos/REGISTRO_EXPERIMENTOS.md)).
- **Incidencias:** `INC-030` ([`REGISTRO_INCIDENCIAS_FASE_18.md`](../07_Registro_de_Incidencias/REGISTRO_INCIDENCIAS_FASE_18.md)).

## Resumen ejecutivo
`dataset_v2` está construido: `1,004,900,311` tokens en total, con `train` en `54.59 %` ES / `45.41 %` EN, dentro de la tolerancia de ±3 puntos sobre `55 %`. La corrida tardó `3,412 s` (unos `57 min`) en una MacBook Air M5.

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

### 4. Actividades no realizadas
- `EXP-18-BASELINE-BLIND-V1_1`: no hay registro de una línea base sobre la suite ciega sellada.
- Respaldos del corpus: la subida a Kaggle privado y Google Drive (`CIRYN-privado/dataset_v2`) está en curso según Owen, sin evidencia todavía. De Hugging Face privado no hay evidencia.

### 5. Funcionalidades implementadas
ETL Python + PyArrow con Parquet, retención de crudos, deduplicación con confirmación de similitud, PII con contexto y política por fuente, descontaminación y evaluador ciego multi-semilla.

### 6. Cambios realizados (commits en `features`)
`c58ef14`, `be02dc3`, `4d01a7e`, `6878416`, `a7e1b62`, `9606efa`, `b285884` y `1232cd8`; del benchmark `v1`, `a59e728` y `677cdb6`.

### 7. Problemas y errores encontrados
`INC-029` (registrada en la Fase 17, resuelta) e `INC-030` (abierta).

### 8. Causas
`INC-030`: un `%` sin escapar en un texto de ayuda de `argparse`.

### 9. Soluciones aplicadas
Ninguna para `INC-030`: no se modificó `scripts/` durante este cierre.

### 10. Problemas sin resolver
Lo que impide el cierre:
1. Respaldo triple (acuerdo 2) sin evidencia.
2. Línea base sobre la suite ciega sin ejecutar.
3. Umbrales y tamaños definitivos de la suite ciega: `[Pendiente de investigación — Owen y Hernán]`.
4. `INC-030` abierta (no bloqueante).

### 11. Pruebas ejecutadas

| Prueba | Resultado |
| :--- | :--- |
| `uv run pytest` (local, macOS, sobre `f4d49ec`) | `370 passed` |
| `ruff check src tests scripts` y `mypy src` | Sin errores |
| CI de `f4d49ec` | En verde ([ejecución](https://github.com/eduardoevz/CIRYN-1/actions/runs/50913218239)) |
| SHA-256 de los 5 `.bin` | Coinciden con `meta.json` |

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

### 13. Resultados esperados no alcanzados
`train` queda en `984.57M` tokens, por debajo de los `1,000M` de la receta actual.

### 14. Decisiones técnicas tomadas
Adenda de `ADR-013`: 3 fuentes ES y 3 EN, `raw_retention_days = 30` y tolerancia de ±3 puntos.

### 15. Desviaciones respecto al plan
- La corrida se llama `EXP-03-20261221-v2-official`, no `EXP-18-DATA-V2-001`.
- Se extendió `scripts/build_dataset.py` en lugar de crear `scripts/prepare_dataset_v2.py`.

### 16. Recursos utilizados
MacBook Air M5 (arm64, 10 núcleos, `16 GB` de RAM), macOS `27.3`, Python `3.11.18`, PyTorch `2.9.1`, sin GPU CUDA.

### 17. Conclusiones
El corpus está construido y verificado en local, sin solapamiento detectado con la evaluación. La fase no está cerrada.

### 18. Recomendaciones para la siguiente fase
1. Antes de cerrar: registrar los respaldos con verificación SHA-256 y ejecutar la línea base ciega.
2. Que el equipo apruebe la receta de `15,023` pasos y `751` de calentamiento antes de la Fase 19.
3. Medir la perplejidad con los `test_*.bin` de `dataset_v1` si se quiere comparar con `v0.5.0-alpha`.
4. Borrar los crudos al vencer el plazo (2027-01-20) con `build_dataset.py --purge-expired-raw`.

## Parte II — Los 10 puntos de la Regla 5

1. **Qué se terminó:** fuentes, ETL, `dataset_v2`, sello de la suite ciega y evaluador estricto.
2. **Qué quedó pendiente:** ver punto 10.
3. **Pruebas superadas:** las del punto 11.
4. **Errores encontrados:** `INC-029` e `INC-030`.
5. **Cambios hechos:** ver punto 6.
6. **Commits generados:** los del punto 6. Este informe todavía no tiene commit.
7. **Estado de GitHub:** el código está en `origin/features` hasta `f4d49ec`. Los experimentos `EXP-03-20261221-*` y estos documentos están sin subir.
8. **Estado de la documentación:** adenda, informe, incidencias, ficha de datos y registro de experimentos, actualizados.
9. **Criterios de aceptación:**

| Criterio | Estado |
| :--- | :--- |
| 1. Adenda de `ADR-013` con fuentes, licencias y receta | **Parcial:** receta propuesta, sin aprobar |
| 2. `dataset_v2` y respaldo triple | **Parcial:** construido; respaldos sin evidencia |
| 3. Suite sellada, evaluador estricto y línea base ciega | **Parcial:** falta la línea base ciega |
| 4. `pytest`, `ruff`, `mypy`, CI y sin `.bin` en Git | **Cumplido** en `f4d49ec` |
| 5. Tamaños y umbrales de la suite ciega | **Pendiente** |

10. **Riesgos para la siguiente fase:** entrega el 2026-12-23; sin respaldo, el corpus solo existe en un equipo. **La Fase 19 no se inicia sin la aprobación del equipo.**
