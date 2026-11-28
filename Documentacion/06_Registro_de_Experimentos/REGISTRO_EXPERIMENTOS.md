# REGISTRO MAESTRO DE EXPERIMENTOS — CIRYN-1
## Documento Obligatorio #19 — `Documentacion/06_Registro_de_Experimentos/`

Registro auditable y reproducible conforme a la **Regla 9**. Cada corrida significativa recibe un identificador inmutable `EXP-<FASE>-<YYYYMMDD>-<NNN>` respaldado en `experiments/<EXP-ID>/`.

---

## Tabla Comparativa de Experimentos

| EXP-ID | Fecha | Fase | Commit | Tipo | Artefacto / Modelo | Dataset | Tiempo medido | Métricas clave | Estado |
| :--- | :---: | :-: | :---: | :--- | :--- | :--- | :---: | :--- | :--- |
| **`EXP-02-20261128-001`** | 2026-11-28 | 02 | `073f3ac` | Tokenizador BPE vs Unigram | `CIRYN-Tok-v1` (Byte-Level BPE `16,384`) | Muestra 60.03 MB (54.98% ES / 45.02% EN) + 4.05 MB eval | `10.15 s` BPE (`183.53 s` Unigram) | BPE: fert ES=`1.5304`, EN=`1.5983`, ratio=`0.9575`, `0 UNK`, RT=`100.0%` | **Exitoso y congelado** |
| **`EXP-03-MINI-CHECK`** | 2026-11-28 | 03 | `c69265c` | Piloto Pipeline Datos | `dataset_v1_mini` (`uint16`) | 6 fuentes piloto (`5.75 MB` limpios) | `44.68 s` | `1.46M` tokens; detectó corrupción OCR en `Spanish-PD-Books` (`INC-008`) | **Exitoso (piloto)** |
| **`EXP-03-20261128-001`** | 2026-11-28 | 03 | `c69265c` | Pipeline Oficial `dataset_v1` | `data/tokenized/v1/*.bin` (`uint16`) | 5 fuentes limpias ES/EN (`1,004.04 MB` limpios) | `1,244.2 s` (~20.7 min total) | **`250.53M`** tokens (`train=230.02M`, `54.86% ES / 45.14% EN`, `0` overlap, `1.44 GB` disco) | **Exitoso y verificado** |
| **`EXP-04-20261128-001`** | 2026-11-28 | 04 | `c02a679` | Micro-Benchmark CPU `CIRYNTransformer` | `CIRYN-1-Micro` (7.41M) y `Small` (10.62M) | Tensores sintéticos `T=256/512` (`10` pasos) | `50 s` totales | `Small B=2 th=4`: **`1,979.5 tok/s`** (`151.06 GF/s`, **`744.9 MB` RSS**); `Micro B=4`: `2,680.3 tok/s` | **Exitoso y medido** |

---

## Ficha Detallada: `EXP-02-20261128-001`

- **Identificador:** `EXP-02-20261128-001`
- **Fecha (UTC):** `2026-11-28T07:49:18Z`
- **Versión del código (Git):** `073f3ac` (antes de commits de Fase 02)
- **Configuración utilizada:** `configs/base.yaml` + `configs/tokenizer/bpe_16k_es_en.yaml`
- **Semilla aleatoria:** `42`
- **Arquitectura / Parámetros:** No aplica (Fase 02 — Tokenizador; vocabulario `16,384`, 16 tokens especiales ChatML `0..15`)
- **Tokenizador generado:** `CIRYN-Tok-v1` (`artifacts/tokenizer/ciryn_tok_v1/tokenizer.json`, `490,916` bytes, SHA-256 `7ae9dbf6ac511e3b4a996cd05419a745a6873f77d6a3cf504deb95ba9c80ca29`)
- **Dataset y versión:** `tokenizer_sample_v1` (`60.026 MB` train, `12,995` docs: `fineweb2_es` 22.00 MB, `wikipedia_es` 11.00 MB, `fineweb_edu_en` 18.02 MB, `wikipedia_en` 9.00 MB; `4.053 MB` eval disjunta con `0` overlap SHA-256)
- **Hiperparámetros:** `vocab_size=16384`, `min_frequency=2`, `normalization=NFC`, `initial_alphabet=ByteLevel.alphabet()`, regex Unicode ES/EN con dígitos `{1,3}`
- **Hardware real:** Intel Core i5-1135G7 (4C/8T, `torch_num_threads=4`), 15.74 GB RAM visibles (`1,065.0 MB` RSS post-BPE, `1,159.1 MB` RSS final), Windows 11 x64 CPU
- **Tiempo de ejecución medido:** Streaming muestra `39.34 s`; entrenamiento BPE `10.15 s`; comparativa Unigram `183.53 s`
- **Métricas medidas:**
  - **Byte-Level BPE (`CIRYN-Tok-v1`):** `eval_es` fert `1.5304` (`4.0926` B/tok, `0` UNK); `eval_en` fert `1.5983` (`3.9184` B/tok, `0` UNK); ratio ES/EN `0.9575`; round-trip suite `210/210` (`100.0%`); especiales atómicos `true`.
  - **Comparativa Unigram (`Metaspace`):** `eval_es` fert `1.4986` (`4.1795` B/tok, `19` UNK); `eval_en` fert `1.5472` (`4.0478` B/tok, `19` UNK); ratio ES/EN `0.9686`; round-trip suite `208/210` (`99.05%`, fallos en espacios iniciales y emojis convertidos en `<|unk|>`).
- **Artefactos y backups:** `artifacts/tokenizer/ciryn_tok_v1/*`, `experiments/EXP-02-20261128-001/summary.json`, `sample_manifest.json` + copia verificada en Google Drive `CIRYN-1-Backups/01_Tokenizer/`.
- **Observaciones:** Se observó advertencia repetida de `fast-langdetect` por longitud del fragmento de entrada (`1,000` chars); registrada como `INC-006` y corregida a `300` chars en `sample.py` para futuras corridas.

---

## Ficha Detallada: `EXP-03-20261128-001` (`dataset_v1`)

- **Identificador:** `EXP-03-20261128-001` (precedido por piloto `EXP-03-MINI-CHECK`)
- **Fecha (UTC):** `2026-11-28T08:46:19Z`
- **Versión del código (Git):** `c69265c` (+ implementación Fase 03)
- **Configuración utilizada:** `configs/base.yaml` + `configs/data/pretrain_v1.yaml`
- **Semilla aleatoria:** `42`
- **Tokenizador:** `CIRYN-Tok-v1` (`v1.0.0`, `vocab_size=16,384`, SHA-256 `7ae9dbf6...`)
- **Dataset generado:** `dataset_v1` (`data/tokenized/v1/*.bin`, `dtype=uint16`, `250,530,899` tokens totales):
  - `train.bin`: `230,015,443` tokens (`54.86% ES / 45.14% EN`, `186,586` docs barajados)
  - `val_es.bin`: `5,055,421` · `test_es.bin`: `5,278,448` · `val_en.bin`: `5,101,981` · `test_en.bin`: `5,079,606`
- **Hardware real:** Intel Core i5-1135G7 (4C/8T), 15.74 GB RAM visibles (`431.04 MB` RSS final; `5.03 GB` libres), SSD NVMe (`1,472.04 MB` totales en `data/`)
- **Tiempo acumulado medido:** `116.4 s` ingesta + `634.9 s` limpieza/MinHash/PII + `492.9 s` descontaminación/empaquetado `uint16` = `1,244.2 s` (~`20.7 min`)
- **Anti-contaminación:** `11,734` docs eliminados de `train` por solapamiento 13-gramas con `val`/`test`; `verified_remaining_overlap = 0`.
- **Respaldo de manifiestos:** `experiments/EXP-03-20261128-001/*` y Google Drive `CIRYN-1-Backups/02_Dataset_Manifests/`.
- **Observaciones:** Incidencias `INC-008` (OCR roto en `Spanish-PD-Books`, excluida por Contingencia R3.3) e `INC-009` (`\u2028`/`\u2029` en `.splitlines()`, corregida con `newline="\n"` y reutilización verificada de `processed/v1`).

---

## Ficha Detallada: `EXP-04-20261128-001` (Micro-Benchmark CPU `CIRYNTransformer`)

- **Identificador:** `EXP-04-20261128-001`
- **Fecha (UTC):** `2026-11-28T17:38:48Z`
- **Versión del código (Git):** `c02a679` (+ implementación Fase 04)
- **Configuraciones evaluadas:** `configs/model/micro_7m.yaml` (`7,407,872` params) y `configs/model/small_10m.yaml` (`10,621,184` params)
- **Semilla aleatoria:** `42`
- **Hardware real:** Intel Core i5-1135G7 (4C/8T, `torch 2.9.1+cpu`, AVX-512, FP32), `15.74 GB` RAM visibles (`5.07 GB` libres)
- **Métricas medidas (`forward + backward`, sin `AdamW` ni E/S):**
  - `CIRYN-1-Micro (B=4, T=256, 4 hilos)`: `382.04 ms/paso`, **`2,680.34 tok/s`**, `127.57 GFLOP/s`, `467.83 MB` RSS, loss inicial `9.7721`.
  - `CIRYN-1-Small (B=2, T=512, 3 hilos)`: `643.64 ms/paso`, `1,590.95 tok/s`, `121.41 GFLOP/s`, `682.88 MB` RSS.
  - **`CIRYN-1-Small (B=2, T=512, 4 hilos)` (Óptimo):** `517.30 ms/paso`, **`1,979.51 tok/s`**, **`151.06 GFLOP/s`**, **`744.88 MB` RSS**, loss inicial `9.7530`.
  - `CIRYN-1-Small (B=4, T=512, 3 hilos)`: `1,255.76 ms/paso`, `1,630.89 tok/s`, `124.45 GFLOP/s`, `1,079.48 MB` RSS.
  - `CIRYN-1-Small (B=4, T=512, 4 hilos)`: `1,263.12 ms/paso`, `1,621.38 tok/s`, `123.73 GFLOP/s`, `1,088.18 MB` RSS.
- **Artefactos:** `experiments/EXP-04-20261128-001/summary.json`.
- **Observaciones:** `B=2, T=512, 4 hilos` ofrece +22% throughput y -343 MB RAM frente a `B=4` por mejor localidad de caché L2/L3; se usará como base en la calibración completa con `AdamW` de Fase 05.
