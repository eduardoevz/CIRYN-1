# REGISTRO DE INCIDENCIAS — FASE 13 (ANNEALING EDUCATIVO)
## CIRYN-1 — `Documentacion/07_Registro_de_Incidencias/`

Registro auditable conforme a la **Regla 15** del Reglamento General de Desarrollo.

---

## INC-019: `datasets==4.8.5` `IterableDataset.skip(N)` truncó el salto a 1,000 filas (1 lote PyArrow)

- **ID:** `INC-019`
- **Fecha:** 2026-12-01
- **Contexto:** Primera corrida de `scripts/build_anneal_dataset.py` (`EXP-13-ANNEAL-DATA-001`) al intentar ingerir documentos frescos posteriores a `dataset_v1` mediante `stream.skip(src.skip_rows)` (`20,000`–`130,000` filas).
- **Gravedad:** Alta (detectada y bloqueada automáticamente por el control anti-duplicación contra `data/processed/v1/`).
- **Descripción:** Aunque los 5 shards crudos descargaron `295 MB` y pasaron limpieza estricta (`27,173` documentos), el verificador exacto de SHA-256 contra `data/processed/v1/` rechazó `27,170 / 27,173` documentos dejando únicamente `6,286` tokens en `train.bin`. La inspección directa del primer documento de `wikipedia_es_anneal` (*"La mitología..."*) demostró que correspondía a la fila **1,000** de `data/raw/v1/wikipedia_es.jsonl.gz`, no a la fila `20,000`.
- **Causa raíz comprobada:** Comportamiento defectuoso en `datasets==4.8.5` (`IterableDataset.skip(N)` sobre lectores Parquet por lotes de `1,000` filas), que solo omitió el primer lote (`1,000` filas) independientemente de `N`.
- **Solución aplicada:**
  1. Incorporar `shard_num` y `shard_index` en `DataSourceConfig` (`src/ciryn/config/schema.py`) y aplicar `stream.shard(num_shards=src.shard_num, index=src.shard_index)` en `src/ciryn/data/ingest.py` (`shard_num: 2, shard_index: 1` selecciona exclusivamente los shards Parquet impares `{1, 3, 5, ...}` — 100 % disjuntos del shard `0` leído en `dataset_v1`, con latencia de salto `0.0 s`).
  2. Reemplazar el `stream.skip(skip_offset)` de `datasets` por avance explícito con `itertools.islice(stream, skip_offset, None)` cuando `skip_offset > 0` (por ejemplo en reintentos de red o `skip_rows > 0`), garantizando conteo exacto de filas omitidas.
  3. Re-ejecutar `scripts/build_anneal_dataset.py --force-ingest --force-process` y verificar `~40M` tokens frescos con `0` contaminación frente a `val`/`test`/`CIRYN-Eval-Chat-v1`.
- **Archivos afectados:** `src/ciryn/config/schema.py`, `src/ciryn/data/ingest.py`, `configs/data/anneal_v1.yaml`, `tests/test_data_pipeline.py`.
- **Estado:** **Resuelta y verificada.**
