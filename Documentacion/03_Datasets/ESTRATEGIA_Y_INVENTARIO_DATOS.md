# ESTRATEGIA E INVENTARIO DE DATOS Y LICENCIAS — `dataset_v1` (FASE 03)
## Documento Obligatorio #7 — `Documentacion/03_Datasets/`

- **Versión del dataset:** `dataset_v1` (pretraining autoregresivo bilingüe ES/EN)
- **Fecha de verificación previa a ingesta:** 2026-11-28 (Regla 11)
- **Tokenizador acoplado:** `CIRYN-Tok-v1` (`v1.0.0`, `vocab_size = 16,384`, SHA-256 `7ae9dbf6ac511e3b4a996cd05419a745a6873f77d6a3cf504deb95ba9c80ca29`)
- **Política de licencias aprobada (2026-11-28):** Se aceptan fuentes `ODC-By 1.0`, `Apache 2.0`, `Dominio Público` y `CC BY-SA` con atribución formal documentada. Prohibidas fuentes de origen desconocido o destilaciones que infrinjan términos de servicio de APIs propietarias.
- **Política de PII aprobada (2026-11-28):** Enmascaramiento auditable (`<EMAIL>`, `<PHONE>`, `<IP>`, `<CARD>` validado por Luhn) y descarte automático de documentos con más de `5` coincidencias PII.

---

## 1. Inventario y Auditoría Previa de Fuentes (10 criterios de la Regla 11)

| # | ID Fuente | Origen (Hugging Face) | Licencia y permisos | Restricciones de redistribución | Categoría / Idioma | Objetivo texto limpio (Tokens est.) | Calidad y control de duplicados | Control PII | Adecuación |
| :-: | :--- | :--- | :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| 1 | `fineweb2_es` | `HuggingFaceFW/fineweb-2` (`spa_Latn`) | **ODC-By 1.0** (+ términos Common Crawl) | Atribución a HF FineWeb-2; no subir crudos a Git | Web filtrada moderna / **ES** | `392 MB` (~`95.8M` tok) | Web filtrada con heurísticas; dedup SHA-256 + MinHash LSH (0.80) | Regex PII + descarte >5 | Núcleo de español natural contemporáneo (ampliado por `INC-008`) |
| 2 | `wikipedia_es` | `wikimedia/wikipedia` (`20231101.es`) | **CC BY-SA 3.0 + GFDL** (aprobado por dirección) | Atribución + ShareAlike si se redistribuyen derivados de texto | A. Conocimiento general / **ES** | `171 MB` (~`41.8M` tok) | Texto enciclopédico limpio sin wikitext; dedup 2 niveles | Contenido enciclopédico + filtro PII | Vocabulario formal, estructura expositiva y conocimiento general ES (ampliado por `INC-008`) |
| 3 | ~~`spanish_pd_books`~~ *(DESCARTADA — `INC-008`)* | `PleIAs/Spanish-PD-Books` | **Dominio Público** | Evaluada y rechazada en piloto `EXP-03-MINI-CHECK` | C. Literatura / **ES** | `0 MB` (excluida) | **Rechazada por corrupción OCR severa** verificada en piloto (`0` docs válidos) | N/A | Excluida para proteger calidad lingüística (Contingencia `R3.3`) |
| 4 | `fineweb_edu_en` | `HuggingFaceFW/fineweb-edu` (`sample-10BT`) | **ODC-By 1.0** | Atribución a HF FineWeb-Edu; no subir crudos a Git | B. Educativo web / **EN** | `250 MB` (~`63.8M` tok) | Alta densidad pedagógica; dedup SHA-256 + MinHash LSH (0.80) | Regex PII + descarte >5 | Columna vertebral educativa en inglés |
| 5 | `wikipedia_en` | `wikimedia/wikipedia` (`20231101.en`) | **CC BY-SA 3.0 + GFDL** (aprobado por dirección) | Atribución + ShareAlike si se redistribuyen derivados de texto | A. Conocimiento general / **EN** | `118 MB` (~`30.1M` tok) | Texto enciclopédico limpio; dedup 2 niveles | Contenido enciclopédico + filtro PII | Base factual y terminológica equilibrada en inglés |
| 6 | `cosmopedia_openstax` | `HuggingFaceTB/cosmopedia` (`openstax`) | **Apache 2.0** | Atribución Apache 2.0; uso comercial/investigación permitido | B. Libros educativos / **EN** | `73 MB` (~`18.6M` tok) | Libros sintéticos educativos curados sobre OpenStax (Mixtral-8x7B open weights); dedup 2 niveles | Sintético educativo sin datos personales reales + filtro PII | Alta claridad pedagógica ideal para modelos ~10M parámetros |

---

## 2. Arquitectura de Capas Inmutables y Formato de Almacenamiento

1. **`data/raw/v1/` (gitignored, inmutable):** Shards comprimidos `<source_id>.jsonl.gz` directamente desde streaming Hugging Face + `raw_manifest.json` con hashes SHA-256. Jamás se modifican in situ (Regla 11).
2. **`data/processed/v1/` (gitignored):** `processed_es.jsonl.gz` y `processed_en.jsonl.gz` tras normalización NFC, limpieza heurística anti-OCR, filtro `fast-langdetect` (ventana `300` chars, confianza `>= 0.80`), deduplicación exacta SHA-256 + aproximada MinHash LSH (`num_perm=64`, 5-gramas, Jaccard `0.80`) por idioma, y enmascaramiento/filtrado PII + `processed_manifest.json`.
3. **`data/tokenized/v1/` (gitignored):** Binarios `np.uint16` contiguos listos para `np.memmap`:
   - `train.bin`: barajado determinista a nivel documento (`seed=42`) intercalando `~55% ES / ~45% EN` con delimitador `<|eos|>` (`ID = 2`).
   - `val_es.bin` y `val_en.bin`: ~`5M` tokens cada uno para validación separada por idioma en Fases 05–06.
   - `test_es.bin` y `test_en.bin`: ~`5M` tokens cada uno reservados estrictamente para evaluación final en Fase 07.
   - `meta.json`: conteos exactos de tokens, distribución ES/EN, verificación anti-contaminación (`exact_overlap == 0` y `ngram13_overlap == 0`), SHA-256 de cada `.bin` y vínculo al hash de `CIRYN-Tok-v1`.
4. **Reproducibilidad y respaldo (Reglas 12 y 18):** Los scripts, `configs/data/pretrain_v1.yaml` y los manifiestos ligeros (`experiments/EXP-03-.../`) se versionan en Git y se respaldan en Google Drive (`CIRYN-1-Backups/02_Dataset_Manifests/`).

---

## 3. Métricas Reales Obtenidas de `dataset_v1` (`EXP-03-20261128-001`, 2026-11-28)

- **Estado:** **Construido, descontaminado, verificado (`np.uint16` `memmap`) y manifiestos respaldados en Google Drive (`CIRYN-1-Backups/02_Dataset_Manifests/`).**
- **Tiempo acumulado medido:** Ingesta `116.4 s` (`1,213.02 MB` crudos, `245,113` docs) + Procesamiento/MinHash/PII `634.9 s` (`1,004.04 MB` limpios, `215,984` docs) + Descontaminación/Empaquetado `uint16` `492.9 s` = **`1,244.2 s` (~`20.7 min`)**.
- **Huella real en disco (`data/`, 100% gitignored):** `raw/v1`: `534.66 MB` + `processed/v1`: `459.53 MB` + `tokenized/v1`: `477.85 MB` = **`1,472.04 MB` (`1.44 GB`)** (<10% del tope de `15 GB`).
- **Limpieza, PII y deduplicación registradas:** `7,956` docs rechazados por idioma, `768` por calidad/OCR/líneas duplicadas, `367` descartados por alta densidad PII (>5), `10,179` entidades PII enmascaradas (`5,191` emails, `4,033` teléfonos, `495` IPs, `460` tarjetas Luhn), `9` duplicados exactos y `45` casi-duplicados MinHash LSH eliminados.
- **Anti-contaminación verificada (`train` vs `val`/`test`):** `2,169,376` 13-gramas indexados de `val`/`test` (stride `6`); `0` duplicados exactos y **`11,734`** documentos de `train` descartados por solapamiento de 13-gramas $\implies$ **`verified_remaining_overlap = 0`**.

| Split (`data/tokenized/v1/`) | Documentos | Tokens exactos (`uint16`) | Balance ES / EN | Tamaño disco | `max_id` | SHA-256 (prefijo 16) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`train.bin`** | `186,586` | **`230,015,443`** | **`54.86% ES` / `45.14% EN`** | `460.03 MB` | `16,383` | `ed3df1a9e4ee189b` |
| `val_es.bin` | `4,992` | `5,055,421` | `100% ES` | `10.11 MB` | `16,382` | `91266f26f6e35a3d` |
| `test_es.bin` | `4,992` | `5,278,448` | `100% ES` | `10.56 MB` | `16,381` | `3e3ebff34a96c643` |
| `val_en.bin` | `3,968` | `5,101,981` | `100% EN` | `10.20 MB` | `16,383` | `cbcc63200913ac54` |
| `test_en.bin` | `3,712` | `5,079,606` | `100% EN` | `10.16 MB` | `16,383` | `18e110589202ca78` |
| **Total `dataset_v1`** | **`204,250`** | **`250,530,899`** | **~55% ES / ~45% EN** | **`477.85 MB`** | **`<= 16,383`** | Ver `meta.json` |

---

## 4. Corpus Conversacional SFT Bilingüe — `sft_v1` y `sft_v1_stage2` (Fase 08, 2026-11-30)

Construidos de forma auditable con `scripts/prepare_sft_data.py` (`EXP-08-SFT-DATA-001`) y `scripts/prepare_sft_stage2.py` (`EXP-08-SFT-DATA-002`) sobre `CIRYN-Tok-v1` en formato `CIRYN ChatML v1` (`<= 512` tokens, limpieza NFC, filtro de idioma `>= 0.80`, filtro/enmascaramiento PII `<= 5` coincidencias, deduplicación SHA-256 y **`0` solapamiento verificado** con `CIRYN-Eval-Chat-v1` y splits held-out):

### 4.1. Inventario de Fuentes SFT y Licencias (Regla 11)

| # | Fuente SFT | Origen | Licencia | Idiomas | Ejemplos en `sft_v1/train` | Ejemplos en `sft_v1_stage2/train` | Atribución / Restricciones |
| :-: | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| 1 | `oasst2` | `OpenAssistant/oasst2` | **Apache 2.0** | ES + EN | `3,996` (`3,054` ES / `942` EN) | `797` (`645` ES / `152` EN) | Atribución OpenAssistant; solo ramas mejor puntuadas (`deleted=False`, `review_result!=False`). |
| 2 | `aya_dataset` | `CohereLabs/aya_dataset` | **Apache 2.0** | ES (`spa`) + EN (`eng`) | `4,099` (`3,221` ES / `878` EN) | `3,096` (`2,542` ES / `554` EN) | Atribución Cohere For AI Aya; instrucciones humanas verificadas. |
| 3 | `dolly_15k` | `databricks/databricks-dolly-15k` | **CC BY-SA 3.0** *(aprobada en Fase 0)* | EN | `3,314` (EN) | `2,290` (EN) | Atribución Databricks Dolly-15k + ShareAlike si se redistribuyen derivados textuales. |
| 4 | `ciryn_identity_curated` | `data_curated/ciryn_identity_es_en.jsonl` (propio, versionado en Git) | **Proprietary-CIRYN** | ES + EN (`320` únicos: `160` ES / `160` EN) | `864` (`288` únicos × 3; `32` reservados en `val`) | `2,228` (ponderación calibrada por categoría sobre `train` únicamente; `0` fuga con `val`/`test`/`eval`) | Propiedad de CIRYN; redactado manualmente sin destilación de APIs externas. |

### 4.2. Splits Congelados de `sft_v1` y `sft_v1_stage2` (gitignored en `data/sft/`)

| Conjunto | Split | Ejemplos | Balance ES / EN | Tokens totales / Supervisados | SHA-256 (prefijo 16) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`sft_v1`** | `train.jsonl` | **`12,273`** | `54.65% ES / 45.35% EN` | `2,591,884` / `1,398,972` | `09874cfcdab3e661` |
| **`sft_v1_stage2`** | `train.jsonl` *(externos `<=96` tok sup + curados calibrados)* | **`8,411`** | `51.41% ES / 48.59% EN` | `1,121,884` / `294,604` | `96ce1d553d1ccaece` |
| **Común (`v1` y `v1_stage2` byte-idénticos)** | `val_es.jsonl` | `300` | `100% ES` | Held-out (`284` ext + `16` curados) | `4be0fd3e1da54fe5` |
| **Común (`v1` y `v1_stage2` byte-idénticos)** | `val_en.jsonl` | `300` | `100% EN` | Held-out (`284` ext + `16` curados) | `f9952382399c331e` |
| **Común (`v1` y `v1_stage2` byte-idénticos)** | `test.jsonl` | `400` | `50% ES / 50% EN` | Held-out reservado (`0` usado en train) | `9eb6a6e9dae9fef1` |

---

## 5. Corpus Educativo Fresco de Enfriamiento — `anneal_v1` (Fase 13, 2026-12-01)

Construido con `scripts/build_anneal_dataset.py` (`EXP-13-ANNEAL-DATA-001`, config `configs/data/anneal_v1.yaml`, `seed = 1342`) utilizando **selección nativa de shards Parquet impares (`shard_num = 2, shard_index = 1`)** para garantizar disjunción del 100 % respecto al shard `0` leído en `dataset_v1` (resolución de `INC-019`), filtros de calidad más estrictos (`min_chars = 450`, `min_alpha_ratio = 0.72`, `max_symbol_ratio = 0.08`, `lang_confidence_threshold = 0.88`, `max_pii_matches_per_doc = 3`), MinHash LSH (`0.80`) y descontaminación triple frente a `data/processed/v1/` (`215,984` hashes SHA-256), `data/tokenized/v1/{val_es,val_en,test_es,test_en}.bin` (`2,169,006` 13-gramas) y `configs/eval/chat_eval_v1.yaml` (`105` snippets):

| # | ID Fuente | Origen (Hugging Face) | Licencia | Idioma | Docs limpios | Volumen limpio |
| :-: | :--- | :--- | :--- | :---: | :---: | :---: |
| 1 | `wikipedia_es_anneal` | `wikimedia/wikipedia` (`20231101.es`, impares) | **CC BY-SA 4.0 + GFDL** | ES | `18,927` | `58.001 MB` |
| 2 | `fineweb2_es_anneal` | `HuggingFaceFW/fineweb-2` (`spa_Latn`, impares) | **ODC-By 1.0** | ES | `9,954` | `32.001 MB` |
| 3 | `wikipedia_en_anneal` | `wikimedia/wikipedia` (`20231101.en`, impares) | **CC BY-SA 4.0 + GFDL** | EN | `7,620` | `24.003 MB` |
| 4 | `cosmopedia_openstax_anneal` | `HuggingFaceTB/cosmopedia` (`openstax`, impares) | **Apache 2.0** | EN | `7,195` | `24.001 MB` |
| 5 | `fineweb_edu_en_anneal` | `HuggingFaceFW/fineweb-edu` (`sample-10BT`, impares) | **ODC-By 1.0** | EN | `5,623` | `24.006 MB` |
| **Total** | **`anneal_v1/train.bin`** (`uint16`) | `49,073` docs tras descontaminación (`246` descartados por 13-gramas; `0` dup exactos vs `v1`; **`0` solapamiento restante**) | Verificable | **`55.91% ES / 44.09% EN`** | **`49,073`** | **`43,765,666` tokens** (`83.48 MB` `uint16`, SHA-256 `ae096c3965584f98...`, `294.2 MB` disco total) |

---

## 6. Corpus SFT v2 Extractivo, Abstención Honesta y `language_switch` — `sft_v2` (Fase 14, 2026-12-01)

Construido con `scripts/prepare_sft_v2.py` (`EXP-14-SFT-DATA-001`, `002` y `003`) bajo el contrato de contexto compartido `[Contexto local] ... [/Contexto local]` / `[Local context] ... [/Local context]` (`src/ciryn/inference/chat_manager.py`). Tras detectar `INC-020` (rechazo de scripts `.py` heredados por `datasets==4.8.5` en `facebook/mlqa`, `ccasimiro/squad_es` y `PlanTL-GOB-ES/SQAC`), todas las fuentes QA se ingirieron desde repositorios **Parquet nativos con licencia abierta verificada (Regla 11)** más dos micro-corpora propios versionados en Git (`data_curated/`):

| # | Fuente / Artefacto | Origen | Licencia | Idioma | Uso en `sft_v2` |
| :-: | :--- | :--- | :--- | :---: | :--- |
| 1 | `squad_es_v2` | `CarPeAs/squad-es-v2-1-filtrado` (Parquet) | **CC BY 4.0** | ES | QA extractivo respondible + abstención contextual no respondible (`68,731` / `34,407` disp.) |
| 2 | `mlqa_es` | `AdaMLLab/mlqa_repaired` (`mlqa.es.es`, Parquet) | **CC BY-SA 3.0** | ES | QA extractivo en español (`5,253` disp.) |
| 3 | `xquad_es_en` | `google/xquad` (`xquad.es` + `xquad.en`, Parquet) | **CC BY-SA 4.0** | ES / EN | QA extractivo paralelo de alta calidad (`1,190` ES + `1,190` EN) |
| 4 | `squad_v2_en` | `rajpurkar/squad_v2` (Parquet) | **CC BY-SA 4.0** | EN | QA extractivo respondible + abstención contextual en inglés (`86,821` / `43,498` disp.) |
| 5 | `sft_v1_stage2_core` | Derivado Fase 08 (`OASST2`/`Aya`/`Dolly-15k`/`ciryn_identity`) | **Apache 2.0 + CC BY-SA 3.0 + Prop.-CIRYN** | ES / EN | Núcleo conversacional conciso (`12` coincidencias legacy con `factual_rag_v1` filtradas automáticamente; `INC-021`) |
| 6 | `ciryn_abstention_es_en.jsonl` | `data_curated/ciryn_abstention_es_en.jsonl` (Git) | **Proprietary-CIRYN** | ES / EN | **`300`** pares únicos (`75` ES abiertos + `75` EN abiertos + `75` ES contextuales + `75` EN contextuales; `100 %` verificados por `is_abstention_response`) |
| 7 | `ciryn_basics_and_switch_es_en.jsonl` | `data_curated/ciryn_basics_and_switch_es_en.jsonl` (Git) | **Proprietary-CIRYN** | ES / EN | **`440`** pares únicos (`160` hechos básicos disjuntos + `180` `language_switch` ES↔EN con `system_prompt` origen + `100` extracción sintética; `0 %` falsa abstención) |

### Resumen de variantes `sft_v2` generadas (gitignored en `data/sft/v2*`, `0` fuga verificada en las 3):

| Variante (`EXP-ID`) | Perfil | `train.jsonl` (conv.) | Balance ES / EN | Extractivo / Abstención / Switch | `val_es` / `val_en` / `test` | Descontaminación verificada |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `v2` (`EXP-14-SFT-DATA-001`) | `full` inicial | `12,222` | `53.54% / 46.46%` | `38.46% / 12.68% / 9.72%` | `400 / 400 / 400` (`test` byte-idéntico `v1`) | `chat=0`, `factual=0`, `heldout=0` (`12` legacy filtr.) |
| `v2_c2` (`EXP-14-SFT-DATA-002`) | `full` calibrado (`75%` oración clave, `val` 50/50) | **`12,432`** | `53.64% / 46.36%` | `34.99% / 12.87% / 8.54%` | `400 / 400 / 400` (`test` byte-idéntico `v1`) | `chat=0`, `factual=0`, `heldout=0` (`12` legacy filtr.) |
| `v2_c3` (`EXP-14-SFT-DATA-003`) | `polish` Stage-2 (`100%` oración completa `"Según el contexto:"` + 12 plantillas abst.) | **`6,436`** | `52.45% / 47.55%` | `45.06% / 11.03% / 10.07%` | `400 / 400 / 400` (`test` byte-idéntico `v1`) | `chat=0`, `factual=0`, `heldout=0` (`12` legacy filtr.) |

---

## 7. Corpus de Preentrenamiento del Hito 2 — `dataset_v2` (Fase 18, ficha previa a la ingesta, 2026-12-21)

- **Estado:** **construido el 2026-12-21** (`EXP-03-20261221-v2-official`): `1,004,900,311` tokens, `train` en `54.59 %` ES / `45.41 %` EN. Los volúmenes de la tabla son los objetivos de `configs/data/dataset_v2.yaml`; las mediciones están en `INFORME_CIERRE_FASE_18.md` y la lista de fuentes quedó cerrada en la adenda de `ADR-013`.
- **Licencias:** comprobadas el 2026-12-21 en los metadatos de Hugging Face de cada `revision` fijada. Ninguna fuente tiene acceso restringido.
- **Redistribución (común a todas):** ni los textos crudos ni los `.bin` se suben a GitHub (Regla 12).

| # | ID Fuente | Origen (Hugging Face) y `revision` | Licencia | Atribución / restricciones | Idioma / categoría | Objetivo crudo / limpio | Política PII | Adecuación y riesgos |
| :-: | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| 1 | `fineweb2_hq_es` | `epfml/FineWeb2-HQ` (`spa_Latn`) `c0c06e94fd3a44ae9e802b2b0fc533817601eb5e` | **ODC-By 1.0** | Atribución a FineWeb2-HQ y FineWeb-2; términos de Common Crawl | ES / web curada | `1,600` / `1,265 MB` | `web` | Base del español: selección de mayor calidad de FineWeb-2 |
| 2 | `hplt2_es` | `HPLT/HPLT2.0_cleaned` (`spa_Latn`) `d1324a5283f762ee62c2a5c81de08fc6450ea540` | **CC0 1.0** | Sin atribución obligatoria; se cita HPLT | ES / web curada | `820` / `630 MB` | `web` | Diversidad web; puede solapar con la fuente 1, lo cubre la deduplicación |
| 3 | `wikipedia_es` | `wikimedia/wikipedia` (`20231101.es`, shard `0/2`) `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | **CC BY-SA 3.0 + GFDL** | Atribución y compartir igual en derivados de texto | ES / conocimiento | `500` / `385 MB` | `curated` | Vocabulario formal; comparte origen con `dataset_v1` |
| 4 | `fineweb_edu_en` | `HuggingFaceFW/fineweb-edu` (`sample-10BT`, shard `0/2`) `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` | **ODC-By 1.0** | Atribución a FineWeb-Edu; términos de Common Crawl | EN / educativo web | `1,280` / `1,020 MB` | `web` | Base del inglés; comparte origen con `dataset_v1` |
| 5 | `wikipedia_en` | `wikimedia/wikipedia` (`20231101.en`, shard `0/2`) `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | **CC BY-SA 3.0 + GFDL** | Atribución y compartir igual en derivados de texto | EN / conocimiento | `475` / `365 MB` | `curated` | Base factual; comparte origen con `dataset_v1` |
| 6 | `cosmopedia_v2_en` | `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`) `3ba9d605774198c5868892d7a8deda78031a781f` | **ODC-By 1.0** | Atribución a SmolLM-Corpus | EN / educativo sintético | `540` / `430 MB` | `curated` | Prosa didáctica; al ser sintética, puede contener errores factuales |

**Balance estimado en tokens** (bytes por token de `CIRYN-Tok-v1`: `4.09` ES / `3.92` EN): `2,280 MB` ES y `1,815 MB` EN equivalen a **`54.6 %` ES / `45.4 %` EN**, dentro del `55/45` acordado (`#14 A`).

**Controles comunes:**

- **Calidad y duplicados:** los umbrales de `dataset_v1`; SHA-256 más MinHash LSH (`0.80`), conservando el primero y con confirmación exacta de la similitud antes de descartar (`#8`).
- **Descontaminación obligatoria:** las fuentes 3, 4 y 5 comparten origen con `dataset_v1`, así que `build_dataset.py` no descarga nada si no recibe en `--extra-eval-file` los `test_es.bin` y `test_en.bin` de `v1` y la suite ciega, comprobados por SHA-256. `--allow-missing-decontam` lo omite solo para pilotos y queda registrado en `summary.json`.
- **Capa 1 (`#3 C`):** crudos en `data/raw/v2/` (Parquet) con borrado a los `30` días de la primera ingesta; reutilizarlos no alarga el plazo. Se borran al ejecutar `build_dataset.py --purge-expired-raw`.
- **Capas siguientes:** `data/processed/v2/` y `data/tokenized/v2/`.
