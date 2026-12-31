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
| **`EXP-05-BENCH-SMALL`** | 2026-11-28 | 05 | `cbab56b` | Calibración Bucle Completo (`AdamW` + E/S) | `CIRYN-1-Micro` y `Small` (10.62M) | `dataset_v1/train.bin` (`memmap uint16`) | `336 s` (~5.6 min) | `Small B=2 accum=32 th=4`: **`1,525.2 tok/s`** (`116.4 GF/s`, **`977.3 MB` RSS**); ckpt `121.6 MB` (`0.30 s` save / `0.44 s` load); 212M=`~40.5 h` | **Exitoso y calibrado** |
| **`EXP-05-HUMO-MICRO`** | 2026-11-28 | 05 | `cbab56b` | Primer Entrenamiento Humo (2 sesiones reanudadas) | `CIRYN-1-Micro` (7.41M, `T=256`) | `dataset_v1` (`5,005,312` tokens, `611` pasos) | `1,933.2 s` (~32.2 min neto; ~33.7 min reloj) | `val_es`: `9.751 -> 5.794` (PPL `17,177 -> 328.4`); `val_en`: `9.763 -> 6.060` (PPL `17,378 -> 428.6`); **`2,589.1 tok/s`**, `915.2 MB` RSS, `0` NaN | **Exitoso, reanudado y respaldado** |
| **`EXP-06-PRETRAIN-SMALL-001`** | 2026-11-28 a 2026-11-30 | 06 | `1398884` | Pretraining Formal Base Chinchilla $20N$ (12 sesiones) | **`CIRYN-1-Small` (`10.62M`, `T=512`)** → `CIRYN-1-small-v0.5.0-pretrain` | `dataset_v1` (**`212,008,960` tokens**, `6,470` pasos) | **`31.59 h`** netas (`113,731.1 s`) en 12 sesiones | `val_es`: **`9.755 -> 3.814` (PPL `45.32`)**; `val_en`: **`9.757 -> 3.990` (PPL `54.08`)**; `mean`: **`3.902` (PPL `49.50`)**; **`1,864.1 tok/s`**, pico `1,106.8 MB` RSS, `34/34` evals monótonas | **Exitoso 100%, verificado y respaldado** |
| **`EXP-07-EVAL-BASE-001`** | 2026-11-30 | 07 | `e2eb019` | Evaluación Formal Modelo Base + Puerta Alpha | `0M/50M/100M/150M/212M` → **`CIRYN-1-small-v0.5.0-alpha`** | `test_es.bin` y `test_en.bin` (`512` bloques/idioma = `524K` tok/hito) + 20 prompts + 100 gens | `~9.4 min` totales | `test_es`: **`47.43`** (`362.8×`); `test_en`: **`53.58`** (`322.4×`); ratio `0.885`; `rep-2 = 3.10%` (muestreo); `100%` idioma; **`143.8 tok/s`** KV-cache (`2.69×`), `448.8 MB` RSS, **`100/100`** estable | **Puerta Alpha APROBADA (`4/4` -> GO Fase 08)** |
| **`EXP-08-SFT-SMALL-001/002`** | 2026-11-30 / 12-01 | 08 | `1958486` | Ajuste Conversacional SFT (Stage-1 + Stage-2 `15%` replay) | `v0.6.0-sft` → ganador **`CIRYN-1-small-v0.6.1-sft`** | `sft_v1` (`12,273`) + `sft_v1_stage2` (`8,411` conv., `0` fuga) | `2.09 h` + `49 min` | `im_end@96 = 95.0%` (`95% ES / 95% EN`), idioma `90.0%`, `keyword_hit 30.0%`, `rep-2 4.80%`, `test_es/en PPL 60.60/68.14` (drift `+0.2426` nats) | **Exitoso y respaldado** |
| **`EXP-09-INFER-BENCH-001`** | 2026-12-01 | 09 | `9f56d28` | Benchmark Inferencia CPU + 100 Gens + FP32 vs INT8 | **`CIRYN-1-small-v0.6.1-sft`** (`CIRYNGenerator`) | Prompts ES/EN + `test_es` (`64` bloques) | `~2.5 min` | Carga `0.363 s`, TTFT `12.4–41.5 ms`, KV-cache **`165.9 tok/s`** (`2.37×`), `100/100` (`-2.22 MB`), **`KEEP_FP32`** (INT8 `-47.3%` vel, `+7.8%` PPL) | **Exitoso y verificado** |
| **`EXP-11-EVAL-BETA-FINAL`** | 2026-12-01 | 11 | `81eb68e` | Auditoría Integral, Drive SHA-256 y Certificación Beta | **`CIRYN-1-small-v1.0.0-beta`** (`ngram=4`, `FP32`) | `CIRYN-Eval-Chat-v1` (80) + `test_es`/`test_en` + Git `322` rutas + Drive | `~4.5 min` | `im_end = 92.5%`, **`rep-4 = 0.00%`**, `rep-2 = 2.96%`, `distinct-2 = 97.04%`, `123.0 tok/s`, `20/20` docs, `0` secretos, `3/3` Drive SHA-256, E2E `571.2 MB` | **Puerta Beta `BETA_APPROVED` (`4/4`)** |
| **`EXP-12-DECODE-CALIB-001`** | 2026-12-01 | 12 | `9375b21` | Calibración `min_p` (5 perfiles) + Caché KV `system_prompt` | **`CIRYN-1-small-v1.0.0-beta`** (sin cambiar pesos) | `CIRYN-Eval-Chat-v1` (80) + 10 controles + 60 turnos caché KV | `121.9 s` | Caché KV: **`60/60` paridad**, **TTFT `-27.98%`** (`18.24→13.14 ms`). Ganador `minp_balanced_045` (`T=0.45, k=20, p=0.85, min_p=0.08`): **`im_end 96.25%`**, **`lang 90.0%`**, **`kw 40.0%`**, **`rep-4 0.00%`**, `anom10: 4→1` (`-75%`) | **Exitoso y adoptado por defecto** |
| **`EXP-13-ANNEAL-DATA-001`** | 2026-12-01 | 13 | `aa12106` | Corpus Educativo Fresco `anneal_v1` (`uint16`) | `data/tokenized/anneal_v1/train.bin` | 5 fuentes shards impares (`162.01 MB` limpios) | `593.9 s` (~9.9 min) | **`43,765,666` tokens** (`55.91% ES / 44.09% EN`), `0` dup exactos vs `dataset_v1`, `246` descartes 13-gramas, **`0` solapamiento**, `294.2 MB` disco | **Exitoso y verificado (`INC-019` resuelta)** |
| **`EXP-13-ANNEAL-SMALL-001`** | 2026-12-01 | 13 | `bd4d49d` | Mid-Training Annealing CPU (`40M` tok, 3 sesiones `.bat`) | `v0.5.0-alpha` → **`CIRYN-1-small-v0.7.0-anneal`** | `anneal_v1` (**`39,976,960` tokens**, `1,220` pasos) | **`6.40 h`** netas (`23,041.1 s`) | `1,735.0 tok/s`, pico `1,022.6 MB` RSS, `0` NaN; `val_es 3.8136→3.8398` (PPL `46.51`), `val_en 3.9904→3.9987` (PPL `54.53`) tras *re-heating* | **Completado 100 % y respaldado** |
| **`EXP-13-ANNEAL-EVAL-001`** | 2026-12-01 | 13 | `bd4d49d` | Evaluación Comparativa Estricta + Puerta Promoción `ADR-007` | `v0.5.0-alpha` vs **`v0.7.0-anneal`** | `test_es`/`test_en` congelados (`512` bl./idioma) + 20 prompts | `~5.2 min` | Alpha **`47.43 / 53.58`** vs Anneal `48.71 / 53.88` (`+1.28 / +0.30` PPL); muestreo `rep-2 7.64%→12.86%`; Drive SHA-256 físico `true` | **Puerta: `KEEP_V0_5_0_ALPHA`** |
| **`EXP-14-SFT-DATA-001..003`** | 2026-12-01 | 14 | `2fe26e3` | Curaduría `sft_v2` / `v2_c2` / `v2_c3` (4 fuentes Parquet + 2 curados) | `data/sft/{v2,v2_c2,v2_c3}` | `12,222` / `12,432` / `6,436` conv. ES/EN (`0` fuga) | `18.2 / 21.3 / 17.3 s` | `0` overlap `chat_eval` + `factual_rag_v1` + `heldout` (`12` legacy filtr.); `v2_c3` `100%` oración completa `"Según el contexto:"` | **Exitoso y verificado (`INC-020`/`021`)** |
| **`EXP-14-SFT-V2-001..003`** | 2026-12-01 | 14 | `2fe26e3` | Entrenamiento SFT v2 + Contingencia + Pulido Stage-2 | `v0.8.0` / `v0.8.1` / `v0.8.2-sft2` (`10.62M`) | `sft_v2` (`3` ep) / `v2_c2` (`2` ep) / `v2_c3` (`2` ep) | `1.84 h` / `1.22 h` / `43.6 min` | `0` NaN en las 3 corridas; picos `1,499–1,528 MB` RSS; `v0.8.1` `4/4` evals monótonas (`val 3.63→2.91`, drift `+0.1464`); `v2_c3` `step_402` `ext=70%, sw=100%` | **Completados 100 %** |
| **`EXP-14-EVAL-SFT2-FINAL`** | 2026-12-01 | 14 | `2fe26e3` | Model Soup ($\alpha=0.70$) + Eval Oficial vs `v1.0.0-beta` + Drive | **`CIRYN-1-small-v0.8.3-sft2`** (`SHA-256 451c91e4...`) | `CIRYN-Eval-Factual-RAG-v1` (40) + `Chat-v1` (80) + `test_es/en` (`512` bl.) | `~6.5 min` | **`ext 80%`** (`100%` ES, `4×`), **`sw 100%`** (`10×`), **`im_end 100%`**, **`rep-4 0.00%`**, **`false_ref 8%`**, **`drift +0.1708`** (`PPL 56.11/63.75`), **`abs 50%`** (vs `0%` Beta); Drive SHA-256 `true` | **Ganador `6/7` puertas + Respaldado** |
| **`EXP-17-PREVIA-KAGGLE-001`** | 2026-12-20 | 17 | `17e7227` | Prueba previa en Kaggle (`T17.4.1`) | Perfil de 15 capas (`50,675,200` parámetros, `T=1024`), pesos desechables | Textos del repositorio (`937,321` tokens) | `25.0 min` | 2× T4, FP16 + DDP: **`38,995 tok/s`**, `11.3 GB` por GPU, `0` NaN, `0` pasos saltados; reanudación con diferencia máx. `3.2e-05` | **Exitoso**; `/kaggle/input/` se probó en `EXP-17-MOTOR-KAGGLE-001` |
| **`EXP-17-MOTOR-KAGGLE-001`** | 2026-12-20 | 17 | `c58ef14` | Entrenador GPU en Kaggle (`T17.4.1`), dos ejecuciones | `CIRYN-1-Base-50M` con `scripts/train.py` | Textos del repositorio (`924,209` tokens) | `9.7` + `4.3 min` | **`39,234 tok/s`**, `12.6 GB` por GPU, `0` pasos saltados; continúa desde `/kaggle/input/` con diferencia máx. `2.2e-04` | **Exitoso** |
| **`EXP-17-BENCH-50M-GPU`** | 2026-12-20 | 17 | `786b442` | Ensayo B3 (`T17.4.2`), 75 min con la receta oficial | `CIRYN-1-Base-50M` con `scripts/train.py --require-clean-git` | Textos del repositorio (`974,305` tokens) | `75.0 min` de entrenamiento (`77.4 min` en total) | **`40,371 tok/s`** sostenidos (`39,433` con evaluaciones y guardados), `12.6 GB` por GPU, `0` pasos saltados, `2.3 GB` de disco; copias en Hugging Face y Google Drive verificadas | **Exitoso** |
| **`EXP-03-20261221-v2-official`** | 2026-12-21 | 18 | `1232cd8` | Pipeline Oficial `dataset_v2` (piloto previo: `EXP-03-20261221-001`) | `data/tokenized/v2/*.bin` (`uint16`) | 6 fuentes ES/EN (`4,095.027 MB` limpios) | `3,412 s` (~57 min) | **`1,004,900,311`** tokens (`train=984,571,366`, `54.59% ES / 45.41% EN`, `0` overlap) | **Exitoso**; respaldos: Kaggle privado (SHA-256 y tamaño de los 5 `.bin` verificados), Drive privado (tamaño al byte) y Hugging Face privado; Drive y Hugging Face sin verificación SHA-256 |
| **`EXP-18-BENCH-V1-SMALL`** | 2026-12-21 | 18 | `a59e728` | Línea base en el benchmark `v1` (objetivo 3) | `CIRYN-1-small-v1.1.0-beta`, sin Mini-RAG | Benchmark `v1`: 200 casos (100 ES / 100 EN) y 20 frases | `~8 min` en CPU | **Aciertos `30.7 %`** en 150 casos (históricos `54.3 %`, nuevos `10.0 %`, instrucciones `3.3 %`); elección `68.3 %` (azar `50.4 %`); `126.9 tok/s`, `315 MB` | **Exitoso**; falta la revisión humana |
| **`EXP-18-BASELINE-BLIND-V1_1`** | 2026-12-22 | 18 | `0fff65c` | Línea base sobre la suite ciega sellada | `CIRYN-1-small-v1.1.0-beta` | `v1-blind`: 100 casos (55 ES / 45 EN) | `~17 s` en CPU | **Aciertos `20.7 %`** (EN `28.9 %`, ES `13.9 %`); elección `53.1 %` (azar `46.6 %`) | **Exitoso**; umbrales acordados el 2026-12-23 (adenda de `ADR-014`) |
| **`EXP-19-PRETRAIN-50M-001`** | 2026-12-27 / 12-28 | 19 | `d39aaa1` | Preentrenamiento Base 50M (1 sesión, 2× T4, FP16 + DDP) | **`CIRYN-1-Base-50M`** (`50,675,200`, `T=1024`) | `dataset_v2` (**`984,547,328` tokens**, `15,023` pasos) | `21,651.72 s` de entrenamiento (`22,195.63 s` de sesión) | `val_es` PPL **`21.758`**, `val_en` PPL **`23.5084`**; **`45,472.02 tok/s`**; `3` pasos saltados | **Completado** |
| **`EXP-19-EVAL-ALPHA-50M`** | 2026-12-28 | 19 | `e3a860e` | Evaluación base y Criterio 4 (CPU FP32) | `CIRYN-1-Base-50M` (paso `15,023`, `236c7afc...`) | `test_es`/`test_en` de `v1` y `v2` + 20 prompts | 2,016.5 s de evaluación (~33.8 min reloj) | PPL `v1` **`25.0501` / `26.5877`**, `v2` `22.4564` / `24.3319`; idioma `20/20`, `rep-4 0.0008` | **`11/11` PASA**; revisión humana aprobada con observaciones |
| **`EXP-20-SFT-DATA-001`** | 2026-12-29 | 20 | `1da97d2` (árbol con cambios sin confirmar) | Curaduría `sft_v3` (Act. 20.2) | `data/sft/v3` (sin Git) | Base `polish` de `v2_c3` + conversación de `sft_v1` + lectura SQuAD/MLQA/XQuAD; seed `2003`, seed base `1444`, revisiones en `summary.json` | `50.63 s` (fuentes en caché) | `train` **`8,510`** (`4,534` ES / `3,976` EN), `val_sft_dev` `200`+`200`; SHA-256 `train` `7cbc02ae...`, `val_es` `68616d2d...`, `val_en` `801547f5...`; `0` solapamiento; retirados: `6` por preentrenamiento y `12` por preguntas repetidas en `val`/`test` de SFT v1 | **Construido**; cruce con la suite ciega: `10` retirados, `0` coincidencias restantes |
| **`EXP-20-SFT-V3-PRUEBA`** | 2026-12-29 | 20 | `0278f01` | Prueba corta del SFT en GPU (adenda de Fase 20 de `ADR-012`) | `CIRYN-1-Base-50M-v0.2.0-pretrain` (`236c7afc...`), pesos resultantes desechables | `sft_v3` + replay de `dataset_v2` (`244,240` tokens, `20` pasos) | `33.73 s` de entrenamiento (`70.23 s` en total) | 1× T4, FP32: **`2,950 MB`** de VRAM reservada, `7,240.14 tok/s`; corrida de `530` pasos estimada en **`16.5 min`** | **Exitoso**; FP32 cabe en una T4 |
| **`EXP-20-SFT-V3-001`** | 2026-12-29 | 20 | `0278f01` | SFT v3 en GPU (`T20.2.3`, 1× T4, FP32) | **`CIRYN-1-Base-50M-v0.2.0-sft`** (candidato, `ab14f49a...`) desde `v0.2.0-pretrain` | `sft_v3` (`8,510` ejemplos) + replay de `dataset_v2` (`6,158,512` tokens, `530` pasos) | `882.02 s` de entrenamiento (`1,004.33 s` de sesión) | Pérdida media en `val_sft_dev` `2.6539` → **`1.2373`**; deriva **`+0.0439`** (límite `0.35`); `6,982.25 tok/s`; `2,960 MB` de VRAM | **Completado; descartado:** abstención `0/80` en `val_sft_dev` (diagnóstico preliminar de Owen) |
| **`EXP-20-SFT-DATA-002`** | 2026-12-29 | 20 | `fc977a1` (árbol con cambios sin confirmar) | Curaduría `sft_v3_1` (Act. 20.2) | `data/sft/v3_1` (sin Git) | `data/sft/v3` (`train` `7cbc02ae...`), sin descargas; seed `2004` | `17.76 s` | `train` **`9,392`** (`5,008` ES / `4,384` EN, `1,557,251` tokens); `val_sft_dev` idéntico al de `sft_v3`; SHA-256 `train` `11776a2e...`; `26` pares difíciles y `18` filas excluidos; `23` filas comparten con `val_sft_dev` solo una plantilla de instrucción, aceptadas; `0` truncados | **Construido**; composición aprobada por Owen Sang y ratificada por Hernán el 2026-12-29 |
| **`EXP-20-SFT-V3-003`** | 2026-12-30 | 20 | `6d987b5` | SFT `sft_v3_1` en GPU (1× T4, FP32) | **`CIRYN-1-Base-50M-v0.2.2-sft`** (`c87fbfdf...`, paso `292`) y paso final `879` (`b2b25d6d...`) | `sft_v3_1` (`9,392` ej.) + replay `dataset_v2` (`10,366,800` tokens, `879` pasos, `3` épocas) | `1,569.77 s` de entrenamiento (`1,732.13 s` de sesión) | `val_sft_dev` pérdida `2.6539` → `1.4588` (paso `292`) / `1.5133` (paso `879`); deriva `+0.0885` / `+0.0993`; medición final: paso `879` abst. `25/80`, lectura `40/160`, rechazos `29/160`; release `292` `4/80`, `41/160`, `3/160` | **Completado; no candidata** (`INC-031`) |
| **`EXP-20-SFT-V3-002`** | 2026-12-30 | 20 | `6d987b5` | SFT control `sft_v3` con receta nueva (1× T4, FP32) | **`CIRYN-1-Base-50M-v0.2.1-sft`** (`d5d91784...`, paso `660`) y paso final `795` (`113bb295...`) | `sft_v3` (`8,510` ej.) + replay `dataset_v2` (`9,232,032` tokens, `795` pasos, `3` épocas) | `1,379.76 s` de entrenamiento (`1,545.70 s` de sesión) | `val_sft_dev` pérdida `2.6539` → `1.2348` (paso `660`) / `1.2609` (paso `795`); deriva `+0.0936` / `+0.0975`; medición final: paso `795` abst. `2/80`, lectura `42/160`, rechazos `1/160`; release `660` `1/80`, `47/160`, `0/160` | **Completado; solo control, no candidata** (`7` filas comparten texto con `val`, `INC-031`) |
| **`EXP-20-SFT-PROBE-ORDEN`** (`A` y `B`) | 2026-12-30 | 20 | `6d987b5` | Probe A/B de orden del prompt (1× T4, FP32) | `CIRYN-1-Base-50M` desde `v0.2.0-pretrain` (`250` pasos/variante, pesos desechables) | `owensang/ciryn-probe-orden` (`4,000` ej. estratificados de `sft_v3_1`, `2` épocas) | `413.57 s` (`A`) / `430.87 s` (`B`) de entrenamiento | Paso `250` en `val_sft_dev`: `A` abst. `16/80` (ES `0`/EN `16`), lectura `31/160`, rechazos `32/160`; `B` abst. `9/80` (ES `0`/EN `9`), lectura `36/160`, rechazos `9/160`; deriva `+0.068` / `+0.066` | **Completado; sin diferencia clara** (orden descartado para la `004`) |
| **`EXP-20-SFT-PROBE-PARES`** (`A` y `B`) | 2026-12-30 | 20 | `6d987b5` | Probe A/B de pares del mismo pasaje (1× T4, FP32) | `CIRYN-1-Base-50M` desde `v0.2.0-pretrain` (`250` pasos/variante, pesos desechables) | `owensang/ciryn-probe-pares` (`3,000` ej. de `sft_v3_1` + `1,000` nuevos de SQuAD v2, `2` épocas) | `449.24 s` (`A`) / `450.75 s` (`B`) de entrenamiento | Paso `250` en `val_sft_dev`: `A` abst. `11/80` (ES `1`/EN `10`), lectura `49/160`, rechazos `6/160`; `B` abst. `8/80` (ES `0`/EN `8`), lectura `42/160`, rechazos `13/160`; deriva `+0.0683` / `+0.0681` | **Completado; sin diferencia clara, no concluyente** (pares del mismo pasaje ni confirmados ni descartados) |
| **`EXP-20-SFT-PROBE-PARES-LARGO`** (`A` y `B`) | 2026-12-30 | 20 | `6d987b5` | Probe A/B largo de pares del mismo pasaje (1× T4, FP32) | `CIRYN-1-Base-50M` desde `v0.2.0-pretrain` (`750` pasos/variante, pesos desechables) | `owensang/ciryn-probe-pares` (`3,000` ej. de `sft_v3_1` + `1,000` nuevos de SQuAD v2, `6` épocas) | `1452.63 s` (`A`) / `1451.57 s` (`B`) de entrenamiento | Paso `750` en `val_sft_dev`: `A` abst. `10/80` (ES `7`/EN `3`), lectura `44/160`, rechazos `12/160`; `B` abst. `21/80` (ES `8`/EN `13`), lectura `36/160`, rechazos `38/160`; deriva `+0.1047` / `+0.1046` | **Completado; B no gana** (datos de pares descartados como palanca, `INC-031`) |
| **`val_expected_answers`** *(recálculo `PARES-LARGO`)* | 2026-12-31 | 20 | `68a8aed` | Extracción de spans de `val_sft_dev` + recálculo offline de lectura (sin entrenar) | `data/sft/v3_1/val_expected_answers.json` (`361a1750...`, sin Git; `val_es`/`val_en` intactos) | Spans originales de las 5 revisiones HF de `prepare_sft_v3.py` (`240` claves: `160` spans + `80` `[]`) | `45 s` streaming HF + recálculo local | `PARES-LARGO` paso `750` con regla `match_key` + `(?<!\w)span(?!\w)`: `A` `44 → 56/160` (`35.0 %`), `B` `36 → 44/160` (`27.5 %`); `0` spans faltantes | **Completado; B no gana se mantiene** (regla propuesta, no aplicada al código) |
| **`EXP-20-SFT-PROBE-MEZCLA`** | 2026-12-31 | 20 | `288d2b8` | Probe de mezcla de datos SFT (`750` pasos, 1× T4, FP32) | `CIRYN-1-Base-50M` desde `v0.2.0-pretrain` (`configs/sft/sft_base_50m_probe_mezcla.yaml`, semilla `42`, pesos desechables) | `owensang/ciryn-probe-mezcla` v1 (`9,392` ej., `5,008` ES / `4,384` EN, seed `2006`, `0` fuga; `2.56` épocas) | `1323.67 s` de entrenamiento (`1402.97 s` con evaluaciones internas; `1818 s` del notebook) | Paso `750` en `val_sft_dev`: abst. `29/80` (ES `12`/EN `17`), lectura `52/160`, lectura `wb` `60/160`, rechazos `32/160`; pérdida `val_sft_dev` `1.4849`; deriva `+0.0925` | **Completado; no cumple: rechazos 32/160 > 16** |
| **`EXP-20-SFT-PROBE-MEZCLA-1500`** | 2026-12-31 | 20 | `288d2b8` | Probe de mezcla de datos SFT (`1500` pasos, 1× T4, FP32) | `CIRYN-1-Base-50M` desde `v0.2.0-pretrain` (`configs/sft/sft_base_50m_probe_mezcla.yaml`, semilla `42`, pesos desechables) | `owensang/ciryn-probe-mezcla` v1 (`9,392` ej., `5,008` ES / `4,384` EN, seed `2006`, `0` fuga; `5.119` épocas) | `2799.27 s` de entrenamiento (`2951.29 s` con evaluaciones internas; `3802 s` del notebook) | Paso `1500` en `val_sft_dev`: abst. `28/80` (ES `14`/EN `14`), lectura `51/160`, lectura `wb` `58/160`, rechazos `33/160`; pérdida `val_sft_dev` `1.6462`; deriva `+0.1225`; AUROC por frase de abstención `0.626` | **Completado; no cumple: rechazos 33/160 > 16** |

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

---

## Ficha Detallada: `EXP-05-BENCH-SMALL` (Calibración Real con `AdamW` + E/S)

- **Identificador:** `EXP-05-BENCH-SMALL`
- **Fecha (UTC):** `2026-11-28T18:04:50Z`
- **Versión del código (Git):** `cbab56b` (+ implementación Fase 05)
- **Configuración:** `configs/base.yaml` + `configs/model/micro_7m.yaml` / `small_10m.yaml` (`scripts/benchmark_training.py`)
- **Semilla aleatoria:** `42`
- **Dataset:** `dataset_v1/train.bin` (`230,015,443` tokens `np.uint16`, lectura real `MemmapDataset`)
- **Hardware real:** Intel Core i5-1135G7 (4C/8T, `torch 2.9.1+cpu`, AVX-512, FP32), `15.74 GB` RAM visibles (`5.21 GB` libres)
- **Métricas medidas (bucle completo con `AdamW`, `grad_accum` y `clip_grad_norm_(1.0)`):**
  - `CIRYN-1-Micro (B=4, T=256, accum=8, 4 hilos)`: `2,370.70 tok/s`, `112.83 GFLOP/s`, `653.74 MB` RSS.
  - `CIRYN-1-Small (B=2, T=512, accum=8, 3 hilos)`: `1,309.46 tok/s`, `99.93 GFLOP/s`, `868.27 MB` RSS.
  - `CIRYN-1-Small (B=2, T=512, accum=8, 4 hilos)`: `1,498.58 tok/s`, `114.36 GFLOP/s`, `886.42 MB` RSS.
  - **`CIRYN-1-Small (B=2, T=512, accum=32, 4 hilos)` (Óptimo Fase 06):** **`1,525.18 tok/s`**, **`116.39 GFLOP/s`**, **`977.34 MB` RSS**; proyección realista (+5% eval/ckpt): `19.12 h` (100M), `40.54 h` (212M Chinchilla), `43.99 h` (230M 1 época).
  - `CIRYN-1-Small (B=4, T=512, accum=8, 4 hilos)`: `1,483.07 tok/s`, `113.17 GFLOP/s`, `1,244.98 MB` RSS.
  - **E/S de checkpoint real (`CIRYN-1-Small`):** `121.63 MB` en disco (`0.297 s` guardado atómico + SHA-256; `0.440 s` verificación + carga completa).
- **Artefactos:** `experiments/EXP-05-BENCH-SMALL/summary.json`, `metrics.jsonl`, `config_resolved.json`, `hardware_snapshot.json`.

---

## Ficha Detallada: `EXP-05-HUMO-MICRO` (Primer Entrenamiento Real 5M Tokens)

- **Identificador:** `EXP-05-HUMO-MICRO`
- **Fecha (UTC):** Sesión 1 `2026-11-28T18:05:11Z` → `18:14:14Z`; Sesión 2 (`--resume latest`) `18:14:31Z` → `18:39:13Z`
- **Versión del código (Git):** `cbab56b` (+ implementación Fase 05)
- **Configuración:** `configs/base.yaml` + `configs/model/micro_7m.yaml` + `configs/train/smoke_micro.yaml`
- **Semilla aleatoria:** `42`
- **Arquitectura / Parámetros:** `CIRYN-1-Micro` (`7,407,872` únicos: `7,405,568` con decay en 29 tensores + `2,304` sin decay en 9 tensores `RMSNorm`)
- **Tokenizador y Dataset:** `CIRYN-Tok-v1` (`V=16,384`) + `dataset_v1` (`train.bin`, `val_es.bin`, `val_en.bin`)
- **Hiperparámetros:** `T=256`, `B=4`, `grad_accum=8` (`8,192` tok/paso), `max_steps=611` (`5,005,312` tokens), `lr_max=6e-4`, `lr_min=6e-5`, `warmup=40`, `weight_decay=0.1`, `betas=(0.9, 0.95)`, `grad_clip=1.0`, `eval_interval=50`, `checkpoint_interval=150`, `keep_last_k=3`.
- **Hardware y tiempo medido:** Intel Core i5-1135G7 (`4` hilos), `1,933.2 s` (`32.22 min`) de entrenamiento neto (`~33.7 min` reloj), **`2,589.14 tok/s`** acumulados (`2,665.90 tok/s` en Sesión 2 sostenida), pico **`915.18 MB` RSS**.
- **Métricas medidas:**
  - `train_loss`: `9.7517` (paso 1) → `6.7278` (paso 150) → **`5.8207`** (paso 611).
  - `val_es`: `9.7513` (`PPL 17,177.2`) → `6.6045` (`PPL 738.4` en paso 150) → **`5.7943`** (**`PPL 328.4`** en paso 611; reducción 52.3×).
  - `val_en`: `9.7630` (`PPL 17,377.9`) → `6.8231` (`PPL 918.8` en paso 150) → **`6.0604`** (**`PPL 428.6`** en paso 611; reducción 40.5×).
  - `val_mean`: `9.7571` (`PPL 17,277.3`) → **`5.9274`** (**`PPL 375.2`**); `0` NaN/Inf.
- **Checkpoints y respaldo:** `checkpoints/EXP-05-HUMO-MICRO/` (`best/`, `step_00000450`, `step_00000600`, `step_00000611`; pasos `150` y `300` rotados limpiamente). Peso `best/model.safetensors` (`ee68d273...`) + `checksums.json` + `summary.json` respaldados como prueba verificada en Google Drive `CIRYN-1-Backups/06_Experiment_Archives/EXP-05-HUMO-MICRO/` (`ID: 1BetcjSlr_ssnpdYFjbG24R2H5j3JbBvt`).
- **Observaciones:** Demostró parada segura (`--max-session-steps 150`), reanudación exacta en vivo con verificación SHA-256 (`--resume latest`), rotación de checkpoints y estabilidad térmica durante >33 min continuos. Muestras greedy finales muestran vocabulario y separación ES/EN con repetición esperada a 5M tokens (Regla 16).

---

## Ficha Detallada: `EXP-06-PRETRAIN-SMALL-001` (Pretraining Formal 212M Tokens — `CIRYN-1-Small`)

- **Identificador:** `EXP-06-PRETRAIN-SMALL-001`
- **Periodo de ejecución (UTC):** `2026-11-28T19:15:26Z` → `2026-11-30T15:29:01Z` (**12 sesiones** operadas por el usuario mediante lanzadores `.bat`, **11 reanudaciones exactas** `--resume latest`, **5 paradas seguras** vía `STOP_REQUESTED.flag`).
- **Versión del código (Git):** `1398884dfcf1af258b29401a9b03dffe25a7466f`
- **Configuración congelada:** `configs/base.yaml` + `configs/model/small_10m.yaml` + `configs/train/pretrain_small_v1.yaml`
- **Semilla aleatoria:** `42`
- **Arquitectura / Parámetros:** `CIRYN-1-Small` (`10,621,184` únicos: `10,616,832` con decay en 57 tensores + `4,352` sin decay en 17 tensores `RMSNorm`, `T=512`, RoPE, SwiGLU, Weight Tying)
- **Tokenizador y Dataset:** `CIRYN-Tok-v1` (`v1.0.0`, `V=16,384`, SHA-256 `7ae9dbf6...`) + `dataset_v1` (`train.bin`, `val_es.bin`, `val_en.bin`)
- **Hiperparámetros:** `B=2`, `T=512`, `grad_accum=32` (`32,768` tok/paso), `max_steps=6,470` (**`212,008,960` tokens**, óptimo Chinchilla $20N$), `lr_max=6e-4`, `lr_min=6e-5`, `warmup_steps=320`, `weight_decay=0.1`, `betas=(0.9, 0.95)`, `grad_clip=1.0`, `eval_interval=200`, `checkpoint_interval=100`, `keep_last_k=3`, `milestone_steps=[1526, 3052, 4578, 6470]`.
- **Hardware y eficiencia real medida:** Intel Core i5-1135G7 (`4` hilos en 11 sesiones, `3` hilos en 1 sesión breve), **`113,731.13 s` (`31.59 h`)** de cómputo neto acumulado, **`1,864.12 tok/s`** promedio acumulado (rango `1,290.2 – 2,193.6 tok/s`), pico máximo histórico de RAM RSS en todas las sesiones **`1,106.77 MB`** (`851.8 MB` en la sesión final), `grad_norm` promedio **`0.701`** (mín `0.486`, máx `3.349` en arranque), **`0` NaN/Inf**, **`0` fallos**.
- **Evolución verificada de validación (`val_es` / `val_en`, 34/34 evaluaciones estrictamente monótonas):**
  - Paso `0` (`0.00M`): `val_es = 9.7549` (`PPL 17,238.1`) | `val_en = 9.7569` (`PPL 17,273.4`) | `mean = 9.7559`
  - Paso `1,600` (`52.43M`, ~Hito 50M): `val_es = 4.3039` (`PPL 73.98`) | `val_en = 4.5523` (`PPL 94.85`) | `mean = 4.4281`
  - Paso `3,000` (`98.30M`, ~Hito 100M Alpha): `val_es = 4.0225` (`PPL 55.84`) | `val_en = 4.2367` (`PPL 69.18`) | `mean = 4.1296`
  - Paso `4,600` (`150.73M`, ~Hito 150M): `val_es = 3.8849` (`PPL 48.66`) | `val_en = 4.0686` (`PPL 58.48`) | `mean = 3.9768`
  - **Paso `6,470` (`212.01M`, Hito Final / `best/`):** **`val_es = 3.8136` (`PPL 45.32`, mejora 380×)** | **`val_en = 3.9904` (`PPL 54.08`, mejora 319×)** | **`mean = 3.9020` (`PPL 49.50`)** | `train_loss` final = **`3.7566`**.
- **Artefacto exportado y respaldo externo (Reglas 17 y 18):**
  - Release limpio local (gitignored): `checkpoints/releases/CIRYN-1-small-v0.5.0-pretrain/model.safetensors` (`40.5 MB`, SHA-256 `405bc7759795b67d5e7b48f693a3d01beeab588c422ca68396e261ec15236ff4`, verificado bit-a-bit idéntico a `best/` y `step_00006470/`).
  - Manifiesto ligero en Git: `experiments/EXP-06-PRETRAIN-SMALL-001/release_manifest_CIRYN-1-small-v0.5.0-pretrain.json`, `summary.json`, `metrics.jsonl`, `config_resolved.json`, `git_commit.txt`, `hardware_snapshot.json`.
  - Respaldo verificado en Google Drive: `CIRYN-1-Backups/03_Checkpoints_Pretraining/EXP-06-PRETRAIN-SMALL-001/` (`ID: 1ZlzGuu3so9ZDB-1tigrFrH9u-eWUcNPC`) conteniendo `CIRYN-1-small-v0.5.0-pretrain/` (`ID: 1yIKFOr6ekCe2SGAn3-yjLQavjLA3-7q4`, `model.safetensors` ID `18ecs5OvW1quC7exvHf8aXbu8u5lz52iS`), hitos `50M_step_00001526` (`1ZDdTdoWE9cQLWdy232JuttrE9nrhM0u7`), `100M_step_00003052` (`1mW8f_brj6nUxlIpdb-xES-pGzoVNAUnC`), `150M_step_00004578` (`1NOLDFmleWrEJZS2ksjptKumGF8Uy0KIE`), `summary.json` y `metrics.jsonl`.
- **Observaciones (Regla 16):** Modelo base preentrenado listo para evaluación formal sobre `test_es` y `test_en` (Fase 07). Las muestras diagnósticas greedy muestran sintaxis fluida en español con repetición cíclica propia de decodificación greedy pura sin penalización de repetición ni ajuste conversacional SFT (esperado antes de Fases 08–09).

---

## Ficha Detallada: `EXP-07-EVAL-BASE-001` (Evaluación Modelo Base y Puerta `CIRYN-1 Alpha`)

- **Identificador:** `EXP-07-EVAL-BASE-001`
- **Fecha (UTC):** `2026-11-30T20:32:00Z`
- **Versión del código (Git):** `e2eb019` (+ implementación Fase 07)
- **Configuración:** `configs/base.yaml` + `configs/model/small_10m.yaml` + `configs/eval/base_eval.yaml`
- **Semilla aleatoria:** `42`
- **Checkpoints evaluados:** `0M_random_init`, `50M_step_00001526`, `100M_step_00003052`, `150M_step_00004578` y `212M_v0.5.0-pretrain` (`CIRYN-1-Small`, `10,621,184` params)
- **Conjuntos de prueba (nunca vistos):** `data/tokenized/v1/test_es.bin` y `test_en.bin` (`512` bloques no solapados equiespaciados por idioma = `262,144` tokens/split = `524,288` tokens por checkpoint)
- **Progresión medida en `test_es` / `test_en`:**
  - `0M`: `test_es PPL = 17,208.85` | `test_en PPL = 17,276.83` (`ratio = 0.9961`)
  - `50M`: `test_es PPL = 80.22` | `test_en PPL = 95.31` (`ratio = 0.8416`)
  - `100M`: `test_es PPL = 58.84` | `test_en PPL = 67.51` (`ratio = 0.8714`)
  - `150M`: `test_es PPL = 51.14` | `test_en PPL = 58.07` (`ratio = 0.8807`)
  - **`212M`:** **`test_es = 3.8594` (PPL `47.43`, IC95% `[46.00, 48.92]`, mejora `362.8×`)** | **`test_en = 3.9812` (PPL `53.58`, IC95% `[52.08, 55.13]`, mejora `322.4×`)** | **`ratio = 0.8853`**.
- **Suite de 20 prompts (10 ES + 10 EN, sin *cherry-picking*):**
  - Greedy: `rep-2 = 0.6865`, `distinct-2 = 0.3135`, idioma correcto `100.0%`, `150.34 tok/s`.
  - Muestreo controlado (`T=0.8, k=40, p=0.9, rep=1.15`): **`rep-2 = 0.0310`**, **`rep-3 = 0.0089`**, **`rep-4 = 0.0041`**, **`distinct-1 = 0.8128`**, **`distinct-2 = 0.9691`**, idioma correcto **`100.0%`**, `119.32 tok/s`.
- **Benchmarks técnicos en CPU real:** Carga+SHA-256 **`0.285 s`** (`40.52 MB`), TTFT **`11.2 / 24.2 / 43.5 ms`** (`32 / 128 / 256` tok), KV-cache **`143.80 tok/s`** vs sin cache `53.50 tok/s` (**`2.69×`**, `exact_token_parity = true`), pico **`448.80 MB` RSS**, prueba de resistencia **`100/100`** generaciones seguidas (`0` fallos, `rss_delta = -13.23 MB`).
- **Release promovido y respaldado:** **`CIRYN-1-small-v0.5.0-alpha`** (`SHA-256 2fbc89cf...`), respaldado en Google Drive `CIRYN-1-Backups/05_Releases_Safetensors/CIRYN-1-small-v0.5.0-alpha/` (`ID: 1h-aQ3MYiiknWcbo30LbC-bDzLBejZYNE`, `model.safetensors` ID `1mhHYFgj1ZxWpn9bweRDRhRQefSIG9Wa0`).
- **Veredicto:** **Puerta `CIRYN-1 Alpha` APROBADA (4/4 criterios)** → **GO para Fase 08 (SFT)**.

---

## Ficha Detallada: `EXP-08-SFT-DATA-001` y `EXP-08-SFT-DATA-002` (Curaduría `sft_v1` y `sft_v1_stage2`)

- **Identificadores:** `EXP-08-SFT-DATA-001` (`2026-11-30T21:06:54Z`) y `EXP-08-SFT-DATA-002` (`2026-11-30T23:23:24Z`)
- **Scripts y configs:** `scripts/prepare_sft_data.py` (`configs/sft/sft_small_v1.yaml`) y `scripts/prepare_sft_stage2.py` (`configs/sft/sft_small_v1_stage2.yaml`)
- **Fuentes verificadas (Regla 11):** `OpenAssistant/oasst2` (`Apache 2.0`), `CohereLabs/aya_dataset` (`Apache 2.0`), `databricks/databricks-dolly-15k` (`CC BY-SA 3.0`, aprobada en Fase 0) y `data_curated/ciryn_identity_es_en.jsonl` (`Proprietary-CIRYN`, `320` conv.: `160` ES + `160` EN).
- **Resultados `sft_v1` (`seed=42`):** `train.jsonl` = **`12,273`** conversaciones (**`54.65% ES / 45.35% EN`**, `2,591,884` tokens totales, `1,398,972` tokens supervisados, `7.04%` identidad CIRYN-1); `val_es` = `300`, `val_en` = `300`, `test` = `400`; `eval_chat_overlap_verified = 0`.
- **Resultados `sft_v1_stage2` (`seed=142`):** Derivado conciso (`<= 96` tokens supervisados externos + ponderación calibrada de curados solo en `train`, incluyendo `system_prompt` en idioma inicial para `language_switch`): `train.jsonl` = **`8,411`** conversaciones (**`51.41% ES / 48.59% EN`**, `1,121,884` tokens totales, `294,604` supervisados); `val_es`/`val_en`/`test` **byte-idénticos** a `sft_v1`; `eval_chat_overlap_verified = 0`, `heldout_split_overlap_verified = 0` (`156` coincidencias de prompt descartadas).

---

## Ficha Detallada: `EXP-08-SFT-SMALL-001` y `EXP-08-EVAL-CHAT-001` (SFT Stage-1 — `v0.6.0-sft`)

- **Identificadores:** `EXP-08-SFT-SMALL-001` (`2026-11-30T21:07:27Z → 23:12:52Z`, `2.09 h` reloj, `1,471.8 tok/s`, pico `1,589.6 MB` RSS) y `EXP-08-EVAL-CHAT-001` (`2026-11-30T23:15:24Z`)
- **Inicialización (inmutable, SHA-256 verificado antes y después):** `CIRYN-1-small-v0.5.0-alpha` (`2fbc89cf...`)
- **Hiperparámetros:** `sft_v1` (`12,273` conv.), `3` épocas (`1,149` pasos, `B=2`, `grad_accum=16`), `lr_max=8e-5 → 8e-6`, `warmup=6%`, `weight_decay=0.01`, `replay=0.0`, `loss_mask = -100`.
- **Métricas de entrenamiento (`0` NaN):** `val_sft_mean` bajó **`3.6515 → 3.2567`** (`val_sft_es PPL 32.08 → 20.64`, `val_sft_en PPL 46.28 → 32.66`); `val_pretrain_drift = +0.2640` nats (`<= 0.35`); `test_es PPL = 60.80` (`4.1076`), `test_en PPL = 68.37` (`4.2250`) → drift `+0.2460` nats vs Alpha.
- **Evaluación `CIRYN-Eval-Chat-v1` (80 prompts, `max_new_tokens=96`):** `im_end_closure_rate` `0.00% → 66.25%` (`91.25%` al diagnosticar con `max_new_tokens=256`, probando que los `27/27` cierres omitidos fueron cortes en el token 96 por respuestas largas), `language_match = 87.5%`, `rep-2` `15.16% → 4.42%`, `distinct-2` `84.84% → 95.58%`, `keyword_hit = 10.0%`.
- **Release exportado y respaldado:** `CIRYN-1-small-v0.6.0-sft` (`40.52 MB`, SHA-256 `ff43339c...`), Google Drive `04_Checkpoints_SFT/CIRYN-1-small-v0.6.0-sft/` (`ID: 1PQg59hwdNln20LRl0eSuN9W4s6nvyiZG`).
- **Decisión técnica:** Al quedar `im_end@96 = 66.25% < 90%`, se activó la contingencia pre-autorizada `EXP-08-SFT-SMALL-002`.

---

## Ficha Detallada: `EXP-08-SFT-SMALL-002` y `EXP-08-EVAL-CHAT-002` (Contingencia Stage-2 + 15% Replay — `v0.6.1-sft` GANADOR)

- **Identificadores:** `EXP-08-SFT-SMALL-002` (`2026-11-30T23:23:39Z → 2026-12-01T00:12:44Z`, `49 min`, pico `1,441.5 MB` RSS, `0` NaN) y `EXP-08-EVAL-CHAT-002` (`2026-12-01T00:15:01Z`)
- **Inicialización (inmutable, SHA-256 verificado):** `CIRYN-1-small-v0.6.0-sft` (`ff43339c...`)
- **Hiperparámetros:** `sft_v1_stage2` (`8,411` conv. concisas), `2` épocas (`524` pasos, `B=2`, `grad_accum=16`), `lr_max=4e-5 → 4e-6`, `warmup=8%`, **`pretrain_replay_ratio = 0.15`**, mejor checkpoint **`step_131` (época `0.5`)**.
- **Métricas anti-olvido (`15%` replay):** `val_pretrain_drift` adicional = **`-0.0041` nats** (`step_131`) y `+0.0067` (`step_524`); en `test_es`/`test_en` nunca vistos: **`test_es PPL = 60.60` (`4.1043`)**, **`test_en PPL = 68.14` (`4.2215`)** → drift total **`+0.2426` nats vs Alpha** (mejor retención que Stage-1).
- **Evaluación oficial `CIRYN-Eval-Chat-v1` (80 prompts, `max_new_tokens=96`, Base vs `v0.6.1-sft`):**
  - Cierre `<|im_end|>`: **`0.00% → 95.00%`** (**`95.0% ES` / `95.0% EN`**, `76/80` turnos; supera `>= 90%`).
  - Fidelidad de idioma: **`77.50% → 90.00%`** (`language_switch` **`0% → 30%`**; `100%` en 6/7 categorías monolingües).
  - Aciertos `keyword_hit` (`identity` + `context_memory`): **`10.0% → 30.0%`** (**3×**; `context_memory = 40%`, `identity = 20%`).
  - Anti-repetición y diversidad: **`rep-2` `15.16% → 4.80%` (3.16×)**, **`rep-4` `8.45% → 2.32%` (3.64×)**, `distinct-1` `69.03% → 87.58%`, `distinct-2` `84.84% → 95.19%`.
  - Rendimiento CPU real: **`98.65 tok/s`**, **`412.9 MB` RSS**.
- **Release ganador exportado y respaldado (Reglas 17 y 18):** **`CIRYN-1-small-v0.6.1-sft`** (`40.52 MB`, SHA-256 `12b864fade8b1c973396f5e53d5fc75513c13be20547dbea39b350cc01914119`), respaldado y verificado (`8/8` archivos) en Google Drive `CIRYN-1-Backups/04_Checkpoints_SFT/CIRYN-1-small-v0.6.1-sft/` (`ID: 1Rinevwb8-RLVnObY8Wazo9GndmHOmOrZ`, `model.safetensors` ID `14aDi_YAw5tBGKlG7odE2zZAad8JmekhN`).
- **Veredicto:** **Fase 08 APROBADA** → listo para revisión humana y autorización de **Fase 09 (Motor de Inferencia CLI + API FastAPI)**.

---

## Ficha Detallada: `EXP-09-INFER-BENCH-001` (Benchmark de Inferencia Local, 100 Generaciones y FP32 vs INT8)

- **Identificador:** `EXP-09-INFER-BENCH-001` (`2026-12-01T01:16:22Z`)
- **Configuración y script:** `configs/base.yaml` + `configs/infer/default.yaml` (`scripts/benchmark_inference.py`)
- **Release evaluado:** **`CIRYN-1-small-v0.6.1-sft`** (`40.52 MB`, SHA-256 `12b864fade8b1c973396f5e53d5fc75513c13be20547dbea39b350cc01914119`, `CIRYN-Tok-v1`)
- **Hardware real:** Intel Core i5-1135G7 (`4` hilos CPU FP32, `torch 2.9.1+cpu`, AVX-512)
- **Métricas medidas:**
  - **Carga fría `.safetensors` + SHA-256:** **`0.363 s`**.
  - **TTFT (`32 / 128 / 256` tokens):** **`12.39 ms` / `25.13 ms` / `41.49 ms`**.
  - **KV-cache vs sin cache (`64` tok):** **`165.86 tok/s`** vs `69.91 tok/s` (**`2.37×`**, `exact_token_parity = true`).
  - **Filtro `no_repeat_ngram_size = 4` vs `0`:** `mean_rep4` cayó de **`0.1161 → 0.0000`** (caso borde `non_en_03`: `rep-4` `58.06% → 0.00%`, cierre `length → im_end`), sin alterar respuestas normales.
  - **Prueba de resistencia `100` generaciones consecutivas:** **`100/100` (`0` fallos)**, latencia media **`231.2 ms`**, p95 **`386.3 ms`**, **`134.35 tok/s`**, RAM pico **`408.62 MB`**, `rss_delta = -2.22 MB` (`0` fugas).
  - **Comparativa controlada FP32 vs INT8 dinámico (`torch.ao.quantization`):** FP32 **`152.50 tok/s`** (`test_es PPL 60.37`) vs INT8 `80.35 tok/s` (`-47.31%`, `test_es PPL 65.07`, `+7.79%`) → decisión empírica **`KEEP_FP32`**.
  - **Verificación en vivo CLI y API (`127.0.0.1:8000`):** CLI `113.5–122.3 tok/s` (`TTFT 19–21 ms`, `im_end`), API `/health` (`364.5 MB` RSS), `/model/info`, `/v1/chat` JSON (`108.3 tok/s`) y SSE streaming operativo.
- **Artefactos:** `experiments/EXP-09-INFER-BENCH-001/` (`summary.json`, `config_resolved.json`, `git_commit.txt`, `hardware_snapshot.json`).

---

## Ficha Detallada: `EXP-11-EVAL-BETA-FINAL` (Auditoría Integral y Certificación `CIRYN-1-small-v1.0.0-beta`)

- **Identificador:** `EXP-11-EVAL-BETA-FINAL` (`2026-12-01T09:15:00Z`)
- **Script y configuración:** `scripts/audit_beta_release.py` (`configs/base.yaml` + `configs/infer/default.yaml`)
- **Release auditado y promovido:** **`CIRYN-1-small-v1.0.0-beta`** (`42,492,304` B, SHA-256 `4098affbec386f84f5b843f8561b480611e257a26da048666b71a2fb519d9869`, paridad bit-a-bit tensor a tensor con `v0.6.1-sft`; todos los releases previos `v0.5.0-pretrain`, `v0.5.0-alpha`, `v0.6.0-sft`, `v0.6.1-sft` verificados intactos).
- **Auditorías de cumplimiento:**
  - **Seguridad Git (Regla 12):** `322` rutas históricas únicas, `254` archivos rastreados, **`0`** artefactos prohibidos, **`0`** patrones de secretos.
  - **Documentación (§29 / Regla 1):** **`20 / 20`** documentos obligatorios presentes y no vacíos.
  - **Respaldos físicos Google Drive (Regla 18):** `6/6` subcarpetas pobladas; descarga física y re-hash SHA-256 `true` para `tokenizer.json` (`1_cDdZGQ...`), `v0.6.1-sft/model.safetensors` (`14aDi_YA...`) y **`v1.0.0-beta/model.safetensors`** (`1vXvpeNtQ09na9WSKg6boCe_D7QWxtzKf` en `05_Releases_Safetensors/CIRYN-1-small-v1.0.0-beta/`, carpeta `16m6R9kyfU9OUXQXLhOdwxFInqVNO6Etv`).
- **Métricas consolidadas en producción (`CIRYNGenerator`, `no_repeat_ngram_size = 4`, `80` prompts + `test_es`/`test_en`):**
  - `test_es PPL = 60.60` (`4.1043`) | `test_en PPL = 68.14` (`4.2215`) | drift vs Alpha = **`+0.2426` nats** (`<= 0.35`).
  - `im_end_closure_rate = 92.50%` (`92.5% ES / 92.5% EN`), `language_match_rate = 88.75%`, `keyword_hit_rate = 30.0%`, `mean_rep_2 = 2.96%`, `mean_rep_3 = 1.05%`, **`mean_rep_4 = 0.00%`** (en las 8 categorías), `mean_distinct_1 = 88.95%`, `mean_distinct_2 = 97.04%`, `mean_ttft_ms = 19.66 ms`, **`mean_tokens_per_sec = 123.02 tok/s`**.
- **Verificación E2E en vivo de `CIRYN-1-small-v1.0.0-beta` (`e2e_beta_verification.json`):** CLI `ciryn-chat` OK + FastAPI (`127.0.0.1:8000`) + Next.js (`127.0.0.1:3000`, SSR `200`, CORS OK, SSE multi-turno ES `92.2–105.2 tok/s`, EN `117.2 tok/s`, `AbortController` liberando candado CPU, RAM combinada **`571.22 MB`**).
- **Veredicto:** **Puerta `CIRYN-1 Beta` (§30.2) `BETA_APPROVED` (`4/4` criterios)** → release etiquetado como **`v1.0.0-beta`** en GitHub.
- **Artefactos:** `experiments/EXP-11-EVAL-BETA-FINAL/` (`summary.json`, `release_manifest_CIRYN-1-small-v1.0.0-beta.json`, `drive_backup_beta_manifest.json`, `e2e_beta_verification.json`, `config_resolved.json`, `git_commit.txt`, `hardware_snapshot.json`).

---

## Ficha Detallada: `EXP-12-DECODE-CALIB-001` (Calibración `min_p` y Caché KV de `system_prompt` — Fase 12)

- **Identificador:** `EXP-12-DECODE-CALIB-001` (`2026-12-01T10:10:16Z`, duración `121.93 s`, pico `403.96 MB` RSS)
- **Script y configuración:** `scripts/calibrate_decoding.py` sobre **`CIRYN-1-small-v1.0.0-beta`** (`SHA-256 4098affb...`, pesos sin modificar)
- **Benchmark de caché KV de `system_prompt` (60 turnos ES/EN, `47` tok ES / `45` tok EN):**
  - Arranque pre-calentamiento ES+EN: **`31.69 ms`**.
  - Paridad exacta de tokens: **`60 / 60` (`100 %`)**.
  - TTFT medio: **`18.24 ms → 13.14 ms` (`-27.98 %`)** | TTFT p95: **`22.45 ms → 16.02 ms`**.
- **Comparativa de 5 perfiles (`CIRYN-Eval-Chat-v1` 80 prompts + 10 controles, `rep=1.15`, `ngram=4`):**
  - `baseline_v1_0` (`T=0.70, k=40, p=0.90, min_p=0.00`): `im_end 92.50%`, `lang 88.75%`, `kw 30.00%`, `rep-2 2.96%`, `rep-4 0.00%`, `anom80=28`, `anom10=4` (en *"¿Cuál es la capital de Francia?"* respondió *"La capital de Inglaterra es París."*).
  - `minp_warm_060` (`T=0.60, k=30, p=0.90, min_p=0.08`): `im_end 93.75%`, `lang 88.75%`, `kw 30.00%`, `rep-2 3.46%`, `rep-4 0.00%`, `anom80=25`, `anom10=4`.
  - **`minp_balanced_045` (GANADOR ADOPTADO — `T=0.45, k=20, p=0.85, min_p=0.08`):** **`im_end 96.25%`** (`+3.75 pp`), **`lang 90.00%`**, **`kw 40.00%`** (`+10 pp`), `rep-2 4.11%`, **`rep-4 0.00%`**, `distinct-2 95.89%`, `TTFT 15.72 ms`, `115.83 tok/s`, **`anom10=1` (`-75%`)** (respondió exacto **`"La capital de Francia es París."`** y **`"The capital of France is Paris."`**).
  - `minp_sober_035` (`T=0.35, k=20, p=0.85, min_p=0.10`): `im_end 96.25%`, `lang 88.75%`, `kw 45.00%`, `rep-2 4.92%`, `rep-4 0.00%`, `anom80=23`, `anom10=1`.
  - `greedy_ref` (`T=0.00`): `im_end 98.75%`, `lang 86.25%`, `kw 60.00%`, `rep-2 5.32%`, `anom80=41`, `anom10=3`.
- **Verificación E2E en vivo (`e2e_phase12_verification.json`):** CLI + FastAPI + Next.js `next start`: `"La capital de Francia es París."` (`19.2 ms` TTFT, `94.4 tok/s`), `"The capital of France is Paris."` (`12.0 ms` TTFT, `113.7 tok/s`), `AbortController` liberando candado CPU, RAM combinada **`576.83 MB`**.
- **Artefactos:** `experiments/EXP-12-DECODE-CALIB-001/` (`summary.json`, `e2e_phase12_verification.json`, `config_resolved.json`, `git_commit.txt`, `hardware_snapshot.json`).

---

## Ficha Detallada: `EXP-13-ANNEAL-DATA-001`, `EXP-13-ANNEAL-SMALL-001` y `EXP-13-ANNEAL-EVAL-001` (Enfriamiento Educativo — Fase 13)

- **Identificadores:**
  - `EXP-13-ANNEAL-DATA-001` (`2026-12-01T11:14:33Z`, `593.9 s`, pico `1,233.5 MB` RSS, commit `aa12106`)
  - `EXP-13-ANNEAL-SMALL-001` (`2026-12-01T11:20:49Z → 17:58:49Z`, **`6.40 h`** netas en **3 sesiones `.bat`**, promedio **`1,735.0 tok/s`**, pico global **`1,022.6 MB` RSS**, `0` NaN, commit `bd4d49d`)
  - `EXP-13-ANNEAL-EVAL-001` (`2026-12-01T18:46:09Z → 18:51:21Z`, `~5.2 min`, `398.3 MB` RSS, commit `bd4d49d`)
- **Corpus fresco (`anneal_v1`):** `configs/data/anneal_v1.yaml`, 5 fuentes en shards Parquet impares (`shard_num=2, shard_index=1`, resolución de `INC-019`): **`43,765,666` tokens** (`49,073` docs, **`55.91% ES / 44.09% EN`**, `83.48 MB` `uint16`, SHA-256 `ae096c39...`, `294.2 MB` en disco), `0` duplicados exactos vs `dataset_v1` (`215,984` hashes), `246` descartados por 13-gramas y **`0` solapamiento restante** contra `val`/`test`/`CIRYN-Eval-Chat-v1`.
- **Inicialización y entrenamiento:** Partió de `CIRYN-1-small-v0.5.0-alpha` (`SHA-256 2fbc89cf...`, verificado intacto antes y después), `configs/train/anneal_small_v1.yaml` (`1,220` pasos = **`39,976,960` tokens**, `lr: 1.0e-4 → 5.0e-6`, `warmup=80`, `seed=1342`, validación congelada sobre `data/tokenized/v1/{val_es,val_en}.bin`).
  - Curva `val`: paso `0` (`3.8136 / 3.9904`, `mean 3.9020`) → pico *re-heating* paso `500` (`3.8518 / 4.0145`, `mean 3.9331`) → descenso monótono paso `500 → 1,220` (`3.8398 / 3.9987`, `mean 3.9192`).
- **Evaluación oficial cara a cara (`512` bloques `test_es`/`test_en` + `20` prompts bilingües):**
  - **`v0.5.0-alpha` (base intacta):** `test_es = 3.8594` (**PPL `47.43`**, IC95 `[46.00, 48.92]`) | `test_en = 3.9812` (**PPL `53.58`**, IC95 `[52.08, 55.13]`) | `mean_ppl = 50.41` | muestreo `rep-2 = 7.64%`, `rep-4 = 1.15%`, `distinct-2 = 92.36%`.
  - **`v0.7.0-anneal` (`step_00001220`, `42,492,040` B, SHA-256 `50a329fd...`):** `test_es = 3.8860` (**PPL `48.71`**, `+1.28` PPL) | `test_en = 3.9868` (**PPL `53.88`**, `+0.30` PPL) | `mean_ppl = 51.23` | muestreo `rep-2 = 12.86%`, `rep-4 = 4.92%`, `distinct-2 = 87.14%`.
- **Respaldo externo verificado (Regla 18):** Google Drive `CIRYN-1-Backups/03_Checkpoints_Pretraining/EXP-13-ANNEAL-SMALL-001/` (`folder_id: 1fBolt8hiMpZXF434kluMx1CIGc_YxU0b`, `model.safetensors ID: 15b-qvHYjITER7jt6tYUUqlxqw6YtJyjh`, **`physical_download_sha256_verified: true`**).
- **Veredicto de puerta estricta (`ADR-007` / Regla 16):** **`KEEP_V0_5_0_ALPHA`** (`recommended_fase14_base: checkpoints/releases/CIRYN-1-small-v0.5.0-alpha`). Se preservan sin regresiones `v0.5.0-alpha` y `v1.0.0-beta`; el diagnóstico empírico (*re-heating* con `AdamW` frío sobre un mínimo convergido de `10.62M` parámetros + sobre-concentración en plantillas de Wikipedia ES) refuerza que la palanca decisiva para precisión factual en CPU es **Fase 14 (`SFT v2` extractivo + abstención)** + **Fase 15 (`Mini-RAG` SQLite FTS5/BM25)**.
- **Artefactos:** `experiments/EXP-13-ANNEAL-DATA-001/`, `experiments/EXP-13-ANNEAL-SMALL-001/`, `experiments/EXP-13-ANNEAL-EVAL-001/`.

---

## Ficha Detallada: `EXP-14-SFT-DATA-001..003`, `EXP-14-SFT-V2-001..003` y `EXP-14-EVAL-SFT2-FINAL` (SFT v2 y Model Soup — Fase 14)

- **Identificadores y fechas (UTC 2026-12-01 / 12-02):**
  - Datos: `EXP-14-SFT-DATA-001` (`12,222` conv., `18.2 s`), `EXP-14-SFT-DATA-002` (`12,432` conv., `21.3 s`), `EXP-14-SFT-DATA-003` (`6,436` conv. `--profile polish`, `17.3 s`) — todas con **`0` fuga verificada** frente a `CIRYN-Eval-Chat-v1`, `CIRYN-Eval-Factual-RAG-v1` y splits `val`/`test`.
  - Entrenamientos CPU FP32 (`0` NaN en las 3 corridas, `CIRYN-1-Small` `10,621,184` params):
    - `EXP-14-SFT-V2-001` (`sft_small_v2.yaml`, desde `v0.5.0-alpha`, `1,143` pasos / `3` ep, `1.84 h`, `1,445 tok/s`, pico `1,499.7 MB` RSS) → `v0.8.0-sft2` (`best step 190`: `ext=20%, abs=20%, sw=70%, false_ref=38%, drift=+0.1649`).
    - `EXP-14-SFT-V2-002` (`sft_small_v2_c2.yaml`, desde `v0.5.0-alpha`, `20%` replay, `776` pasos / `2` ep, `1.22 h`, `1,506 tok/s`, pico `1,527.9 MB` RSS, `4/4` evals monótonas `val_sft 3.6329→2.9139`) → `v0.8.1-sft2` (`ext=20%, abs=70%, sw=80%, im_end=100%, false_ref=16%, drift=+0.1464`).
    - `EXP-14-SFT-V2-003` (`sft_small_v2_c3.yaml`, pulido Stage-2 desde `v0.8.1-sft2`, `100%` copia oración completa `"Según el contexto:"` / `"Based on the context:"`, `402` pasos / `2` ep, `43.6 min`, `1,365 tok/s`, pico `1,502.6 MB` RSS, `val_sft 2.8130→2.7378`) → `v0.8.2-sft2` (`step_200`: `ext=60%, abs=40%, sw=90%, false_ref=10%`) y `step_00000402` (`ext=70%, abs=50%, sw=100%, false_ref=10%`).
  - **Merge y evaluación oficial final (`EXP-14-EVAL-SFT2-FINAL`, `2026-12-02T00:00:35Z`):** `scripts/merge_sft2_soup.py` generó **`CIRYN-1-small-v0.8.3-sft2`** ($0.30\,\theta_{\text{v0.8.1-sft2}} + 0.70\,\theta_{\text{EXP-14-SFT-V2-003/step\_00000402}}$, `42,492,232` B, `SHA-256 451c91e4302b0ac9eb1c47346f7865a6380f513e899e60d174803571c1d646cd`, paridad tensorial exacta al recargar).
- **Resultados cara a cara (`v1.0.0-beta` vs `CIRYN-1-small-v0.8.3-sft2`, decodificación Fase 12 `T=0.45, k=20, p=0.85, min_p=0.08, rep=1.15, ngram=4`):**
  - `extractive_exact_or_contains_rate` (`10`): `20.0 %` → **`80.0 %`** (`100 %` ES / `60 %` EN; **PASS `>= 70 %`**).
  - `language_switch_strict` (`10`): `10.0 %` → **`100.0 %`** (`chat_eval` `language_switch`: `30 % → 90 %`; **PASS `>= 55 %`**).
  - `chat_im_end` (`80`): `96.25 %` → **`100.0 %`** (`80/80`; **PASS `>= 90 %`**) · `mean_rep_4`: **`0.00 %`** (**PASS**).
  - `false_refusal_rate` (`50` prompts normales): `6.0 %` (`v1.0.0-beta`) vs **`8.0 %`** (`4/50` en `v0.8.3-sft2`; **PASS `< 10 %`**).
  - `chat_language_match` (`80`): `90.00 %` → **`96.25 %`** (`77/80`) · `60.70 tok/s`, `TTFT 30.53 ms`.
  - Perplejidad `test_es` / `test_en` (`512` bloques): `61.36 / 69.16` (Beta, drift `+0.2563`) → **`56.11 / 63.75`** (`v0.8.3-sft2`, drift **`+0.1708` nats <= `0.35`**; **PASS**).
  - `unanswerable_abstention` (`10`): `0.0 %` → **`50.0 %`** (`5/10`; reporte honesto Regla 16: 1 prompt por debajo del umbral nominal `60 %`; frontera de Pareto verificada en $\alpha=0.40$ [`abs=60%, ext=30%`] vs $\alpha=0.70$ [`ext=80%, abs=50%`], óptima para emparejar con el umbral BM25 de Fase 15).
  - Integridad `v0.5.0-alpha` y `v1.0.0-beta`: **`true / true`** (`configs/infer/default.yaml` se mantiene en `v1.0.0-beta` hasta certificación `v1.1.0-beta` en Fase 15).
- **Respaldo externo verificado (Regla 18):** Google Drive `CIRYN-1-Backups/04_Checkpoints_SFT/CIRYN-1-small-v0.8.3-sft2/` (`folder_id: 1UEIF1x-ml8pOlQ7z-MmlIW9phXklY6hx`, `model.safetensors ID: 10eY8ejk0DMLjyYeQ4SrNhmU61mt4nDUd`, **`physical_download_sha256_verified: true`**).
- **Artefactos:** `experiments/EXP-14-SFT-DATA-001..003/`, `experiments/EXP-14-SFT-V2-001..003/`, `experiments/EXP-14-EVAL-SFT2-001..003/`, `experiments/EXP-14-EVAL-SFT2-FINAL/`, `REPORTE_EVALUACION_SFT_V2.md`, `REGISTRO_INCIDENCIAS_FASE_14.md`.

---

## Ficha Detallada: `EXP-15-RAG-INDEX-001` y `EXP-15-EVAL-V1_1-FINAL` (Mini-RAG Local y Certificación `CIRYN-1-small-v1.1.0-beta` — Fase 15)

- **Identificadores y fechas (UTC 2026-12-02):**
  - `EXP-15-RAG-INDEX-001` (`scripts/build_rag_index.py`, `configs/rag/local_kb_v1.yaml`): construcción atómica del índice **`data/rag/ciryn_kb_v1.sqlite`** (`114.0 s`, **`25,272` fichas**, `16.41 MB`, `17,211,392` B, `SHA-256 d2bca1edfc6380a0cdd1c978c5e346f9998e70f7a58bf100d284ea00c9bd03e7`): `12,500` Wikipedia ES (`CC BY-SA 4.0`) + `12,500` Wikipedia EN (`CC BY-SA 4.0`) + `230` `CIRYN Reference` (`data_curated/ciryn_world_reference_es_en.jsonl`) + `42` `CIRYN Docs` + soporte `data/rag/user_docs/`. Benchmark de `40` consultas ES/EN: **`p50 = 1.60 ms`**, **`p95 = 3.52 ms`**, máx `5.33 ms` (`p95 < 15 ms` **PASS**). Manifiesto respaldado en Drive `02_Dataset_Manifests/` (`kb_manifest_ciryn_kb_v1.json ID: 1AHscKQT2BJqI7IwkRZ4d3LNQlM00zkTK`).
  - `EXP-15-EVAL-V1_1-FINAL` (`scripts/evaluate_v1_1_release.py`, `2026-12-02T01:52:45Z → 01:57:00Z`): promoción inmutable `CIRYN-1-small-v0.8.3-sft2` → **`CIRYN-1-small-v1.1.0-beta`** (`42,492,232` B, `SHA-256 451c91e4302b0ac9eb1c47346f7865a6380f513e899e60d174803571c1d646cd`, paridad bit-a-bit tensor a tensor `true`; **6/6 releases históricos intactos**).
- **Evaluación oficial de 3 brazos (`v1.0.0-beta` RAG OFF vs `v1.1.0-beta` RAG OFF vs `v1.1.0-beta` RAG ON, perfil producción `T=0.45, k=20, p=0.85, min_p=0.08, rep=1.15, ngram=4`):**
  - **Precisión factual combinada (`20` prompts):** `20.0 %` (`v1.0.0-beta`) → `50.0 %` (`v1.1.0-beta` OFF) → **`85.0 %`** (`v1.1.0-beta` **RAG ON**: **`basic_world_facts = 80.0 %`** [`100 %` ES / `60 %` EN], **`extractive = 90.0 %`**; **PASS `>= 80 %`**).
  - **Latencia Mini-RAG FTS5 en suite factual (40 prompts):** `p50 = 0.34 ms`, **`p95 = 6.24 ms`** (`< 15 ms`, **PASS**).
  - **`language_switch_strict` (`10`):** `10.0 %` → **`100.0 %`** (`chat_sw`: `50.0 % → 90.0 %`; **PASS**).
  - **`CIRYN-Eval-Chat-v1` (`80` prompts, RAG ON):** **`im_end = 100.0 %`** (`80/80`), **`language_match = 96.25 %`**, **`rep-4 = 0.00 %`**, **`false_ref = 8.0 %`** (`4/50 < 10 %`, solo `2/80` disparos RAG en chat normal).
  - **Retención `test_es` / `test_en` (`512+512` bloques):** **`56.11 / 63.75` PPL** (`drift = +0.1708 <= 0.35` nats; >5 puntos PPL mejor que `v1.0.0-beta`).
  - **Resistencia `100/100` CPU FP32:** **`100/100`** (`0` fallos), **`117.94 tok/s`** (máx `151.65 tok/s`), `TTFT = 13.17 ms`, `rss_delta = -15.24 MB`.
  - **Abstención abierta sin RAG (`10` prompts, Regla 16):** `0.0 %` (`v1.0.0-beta`) → **`50.0 %`** (`5/10`, `0` inyecciones de ruido con RAG ON; 1 prompt bajo el `60 %` nominal, documentado transparentemente conforme a Opción A aprobada).
- **Seguridad, E2E en vivo y Respaldo Drive:**
  - Auditoría Git/Docs: `382` rutas históricas únicas, **`0`** binarios/secretos/`.sqlite`, **`20/20`** docs obligatorios, disco `8.12 GB`.
  - E2E en vivo (`e2e_v1_1_verification.json`): FastAPI (`412.00 MB`) + `CIRYN-1 Studio` `next start` (`175.05 MB`) = **`587.05 MB` (`<= 700 MB`)**; SSE ES (`"Francia"` → `"París"`, `2.82 ms`, `97.7 tok/s`), SSE EN (`Water (H2O)`, `2.92 ms`, `113.8 tok/s`), saludo sin fuentes, `AbortController` OK, ciclo vivo `ciryn-rag-index` (`"Proyecto Orión-99"` → `"DELTA-7741"`), CLI `ciryn-chat` OK.
  - Respaldo Google Drive: `05_Releases_Safetensors/CIRYN-1-small-v1.1.0-beta/` (`folder_id: 1nz_-oM678t9ElQL9cT-LzOltY4YBerMw`, `model.safetensors ID: 1SvRLmM3kOKdoequH_tI0VKg15hHp0cd6`, **`physical_download_sha256_verified: true`**).
- **Artefactos:** `experiments/EXP-15-RAG-INDEX-001/`, `experiments/EXP-15-EVAL-V1_1-FINAL/`, `REGISTRO_INCIDENCIAS_FASE_15.md` (`INC-022`), `INFORME_CIERRE_FASE_15.md`.

---

## Ficha Detallada: `EXP-16-MULTIOS-001` (Verificación Multi-OS — Fase 16)

| Sistema | Commit | `pytest` | `ruff` / `mypy` | `ciryn-chat --once "Hola"` | Estado |
| :--- | :---: | :--- | :--- | :--- | :--- |
| macOS `arm64` | `e31eeb9` | `91 passed, 4 skipped` (sin extra `data`) | `0` / `0` errores | `TTFT 4.3 ms`, `588.4 tok/s` | Verificado |
| Windows `x64` | `4f1f6ab` | `105 passed` (todos los extras) | `0` / `0` errores | `TTFT 25.9 ms`, `76.6 tok/s` | Verificado |
| Linux `x64` | `a5ba1b3` | `105 passed` (todos los extras); `101 passed, 4 skipped` (sin extra `data`) | `0` / `0` errores | No ejecutado | Verificado en [GitHub Actions](https://github.com/eduardoevz/CIRYN-1/actions/runs/50581053993) |

- Las velocidades son de una sola respuesta corta en equipos distintos; no sirven para comparar rendimiento.
- **Artefactos:** `experiments/EXP-16-MULTIOS-001/`, `REGISTRO_INCIDENCIAS_FASE_16.md`, `INFORME_CIERRE_FASE_16.md`.

---

## Ficha Detallada: `EXP-17-PREVIA-KAGGLE-001` (Prueba Previa en Kaggle, `T17.4.1` — Fase 17)

- **Entorno:** Kaggle, 2× Tesla T4 (`14.56 GB` útiles cada una, `sm_75`), Python `3.13.16`, PyTorch `2.11.0+cu130`, 4 núcleos de CPU. Commit `17e7227`, semilla `1701`.
- **Método:** bucle desechable dentro del notebook, sin modificar `src/`. Tokenizador `CIRYN-Tok-v1`, AdamW, LR `6e-4` con 50 pasos de calentamiento. La corrida larga usó lote `16` por GPU y acumulación `2` (`65,536` tokens por paso).

| Comprobación | Medido |
| :--- | :--- |
| `pytest` en Kaggle | `105 passed` |
| Pérdida CPU FP32 vs. GPU FP16 (diferencia máx.) | `7e-05` (pesos iniciales), `1e-05` (entrenados) |
| Lote máximo por GPU (`T=1024`) | `22` en FP16, `16` en FP32 |
| 200 pasos en una GPU, lote `8` | FP16 `19,149 tok/s`, pérdida `3.037`; FP32 `6,579 tok/s`, pérdida `3.031` |
| 15 min en dos GPU, FP16 + `GradScaler` + DDP | `536` pasos, `38,995 tok/s` con guardados, `11.3 GB` reservados por GPU |
| Estabilidad | `0` NaN, `0` pasos saltados, escala de `65,536` a `262,144` |
| Corte y reanudación (30 pasos) | Diferencia máx. `3.2e-05`; entre dos reanudaciones iguales, `2.6e-05` |
| Checkpoint completo | `580.1 MB`, `2.3`–`2.4 s` |

- **Hallazgo principal:** en esta T4, `scaled_dot_product_attention` con `enable_gqa=True` (`src/ciryn/model/attention.py`) solo funciona con la implementación `MATH`. Con lote `4` da `9,963 tok/s` y `5.03 GB`; repitiendo K y V antes de la llamada se usa `EFFICIENT_ATTENTION` y da `20,896 tok/s` y `3.01 GB`. Las corridas usaron la segunda forma. En CPU (PyTorch `2.9.1`) ambas dan la misma pérdida y la misma caché KV, y gradientes con diferencia máx. de `5.4e-08`.
- **Estimado, no medido:** a `38,995 tok/s`, `230M` tokens tardarían `1.6 h` y `1,013.5M`, `7.2 h`, sin contar la evaluación.
- **Límites:** la corrida larga repitió los textos unas 37 veces, así que su pérdida final (`0.10`) indica memorización, no calidad. No hubo desbordamientos en GPU, por lo que la recuperación del `GradScaler` solo se comprobó en CPU. **No se probó** la lectura desde `/kaggle/input/`, que pide `T17.4.1`, ni los respaldos en Drive y Hugging Face.
- **Artefactos:** `experiments/EXP-17-PREVIA-KAGGLE-001/` (`prueba_previa_kaggle.ipynb`, `resultados.json`, `prueba_previa/`).

---

## Ficha Detallada: `EXP-17-MOTOR-KAGGLE-001` (Entrenador GPU en Kaggle, `T17.4.1` — Fase 17)

- **Entorno:** Kaggle, 2× Tesla T4, Python `3.13.16`, PyTorch `2.11.0+cu130`, `31.35 GB` de RAM. Commit `c58ef14` (incluye el entrenador de `da61b94`), árbol limpio con `--require-clean-git`.
- **Método:** `scripts/train.py` con `torchrun` y `configs/train/pretrain_base_50m_gpu.yaml` sin cambios. Datos: textos públicos del repositorio convertidos con `CIRYN-Tok-v1`. La segunda ejecución recibe la salida de la primera en `/kaggle/input/`.

| Comprobación | Medido |
| :--- | :--- |
| `pytest` en Kaggle | `126 passed`, incluida la prueba de dos procesos |
| 300 pasos, FP16 + DDP, lote 16 por GPU | `39,234 tok/s` de media; `37,700 tok/s` contando evaluaciones y guardados |
| Memoria por GPU | `10.99 GB` asignados y `12.6 GB` reservados como máximo, de `14.56 GB` |
| RAM por proceso | `1.6 GB` como máximo |
| Estabilidad | `0` pasos saltados, escala `65,536` constante |
| Evaluación (24 lotes por idioma) | `6.3`–`6.5 s` |
| Checkpoint | `580.07 MB`, `2.2`–`2.6 s` |
| Lectura desde `/kaggle/input/` | Solo lectura; checkpoint de origen intacto |
| Continuar desde el paso 250 | Pasos 260 a 300: diferencia de pérdida entre `1.4e-05` y `2.2e-04`; tasa de aprendizaje, escala y tokens idénticos |
| `--resume` con la carpeta completa | Eligió el paso 300 y paró por tiempo en el 380 |

- **Velocidad:** la segunda ejecución dio `43,616 tok/s`, pero sus corridas fueron cortas y bajaron de `46,664` a `42,803 tok/s`. La primera se estabilizó en unos `39,000`, que es la cifra que se usa para estimar tiempos.
- **Límites:** los textos se repitieron unas 21 veces, así que la pérdida mide memorización, no calidad. No hubo desbordamientos en GPU. No se probaron las copias en Drive y Hugging Face.
- **Artefactos:** `experiments/EXP-17-MOTOR-KAGGLE-001/` (`prueba_motor_kaggle.ipynb`, `resultados_sesion1.json`, `resultados_sesion2.json`, `experimentos/`). Los checkpoints y los datos no se suben.

---

## Ficha Detallada: `EXP-17-BENCH-50M-GPU` (Ensayo B3, `T17.4.2` — Fase 17)

- **Entorno:** Kaggle, 2× Tesla T4 (`14.56 GB` útiles cada una), Python `3.13.16`, PyTorch `2.11.0+cu130`, 4 núcleos de CPU, `31.35 GB` de RAM. Commit `786b442`, árbol limpio (`--require-clean-git`), semilla `42`.
- **Método:** `scripts/train.py` con `torchrun` y `configs/train/pretrain_base_50m_gpu.yaml` sin cambios: lote `16` por GPU, acumulación `2` (`65,536` tokens por paso), LR `6e-4` → `6e-5`, calentamiento `763` pasos, `max_steps = 15,259`. El notebook limitó la sesión a 75 minutos. Datos: `1,476` textos públicos del repositorio convertidos con `CIRYN-Tok-v1` (`974,305` tokens de entrenamiento). Una lectura de `nvidia-smi` por minuto.

| Comprobación | Medido |
| :--- | :--- |
| `pytest` en Kaggle | `287 passed, 1 skipped`; la omitida comprueba el error del cargador cuando no hay GPU |
| Entrenamiento | `2,709` pasos, `177,537,024` tokens, parada por tiempo (`max_session_minutes`) |
| Velocidad | `40,371 tok/s` de media; por tramos de 10 min, entre `40,030` y `40,564`, sin descenso; `39,433 tok/s` contando evaluaciones y guardados |
| Estabilidad FP16 | `0` pasos saltados, `0` NaN, escala final `131,072` |
| Memoria por GPU | `10.99 GB` asignados y `12.6 GB` reservados como máximo, de `14.56 GB`: quedan `2.3 GB` libres |
| RAM por proceso | `1.72 GB` como máximo |
| GPU en el tiempo | Pico de `81 °C` en el minuto 2 y `76`–`77 °C` desde el 4; `65`–`70 W`, el límite de la T4; reloj casi siempre entre `555` y `975 MHz`; uso `97`–`100 %`, salvo una lectura en `0 %` durante una evaluación o un guardado |
| Evaluación (24 lotes por idioma) | `6.3`–`7.0 s` cada 250 pasos |
| Checkpoints | `11` guardados de `580.07 MB` en `2.2`–`2.5 s`; rotación con `keep_last_k = 2`: quedan `best`, `step_00002500` y `step_00002709` |
| Disco en `/kaggle/working` | `2.3 GB` como máximo, de `20 GB` |
| Generación GPU vs. CPU (voraz, paso `2709`) | Tokens idénticos: `24/24` en español y `48/48` en inglés |
| Copia en Hugging Face | Repositorio privado, subida en `17.8 s`; SHA-256 de `model.safetensors`, `trainer_state.pt` y `config_resolved.json` verificado tras volver a descargar |
| Copia local | Los `9` archivos de los `3` checkpoints descargados coinciden con su `checksums.json` |
| Copia en Google Drive | `step_00002709` subido a mano a una carpeta privada con acceso del equipo; `model.safetensors` descargado de nuevo da el mismo SHA-256 |

- **SHA-256 del último checkpoint (`step_00002709/model.safetensors`):** `a9e9636d20fa92a1fa3d1c7b69f7001519783df6ce92210a22b720c477d4e2da`.
- **Estimado, no medido:** a `39,433 tok/s`, los `1,000,013,824` tokens de la receta (`15,259` pasos) tardarían `7.0 h` con evaluaciones y guardados, dentro del límite de `690 min` por sesión. Para caber en una sesión hacen falta al menos `24,155 tok/s`. El notebook imprime `7.1 h` para `1,013.5M` porque usa la cifra anterior a la receta de `15,259` pasos.
- **Límites:** los textos se repitieron `182` veces. La pérdida de validación bajó hasta `2.78` en el paso 500 y después subió hasta `3.94` mientras la de entrenamiento llegaba a `0.011`: es memorización, no calidad, y no se repite con un corpus de una sola pasada. No hubo desbordamientos en GPU. Las GPU trabajaron limitadas por energía, no por temperatura. La primera generación en GPU (`41 tok/s`, primer token en `303 ms`) incluye el arranque de CUDA; la segunda dio `89.5 tok/s`. La continuación desde `/kaggle/input/` no se repitió aquí: se probó en `EXP-17-MOTOR-KAGGLE-001`.
- **Artefactos:** `experiments/EXP-17-BENCH-50M-GPU/` (`ensayo_b3_kaggle.ipynb`, `resultados_b3.json`, `experimentos/`). Los checkpoints, los datos y el log no se suben.

---

## Ficha Detallada: `EXP-18-BENCH-V1-SMALL` (Línea base en el benchmark `v1`, objetivo 3)

- **Entorno:** laptop con Intel Core i5-8250U, 4 hilos, Windows, Python `3.11.18`, PyTorch `2.9.1+cpu`. Commit `a59e728` sin cambios sin confirmar, semillas `42`, `43` y `44`.
- **Método:** `scripts/run_benchmark.py run` con `configs/eval/benchmark_v1.yaml` (huella `3477e958...`), generación de la aplicación y sin Mini-RAG. Los dos ejes en la misma corrida: primero rendimiento y después calidad.

| Medida | Resultado |
| :--- | :--- |
| Aciertos, 150 casos puntuados | `30.7 %` (margen `23.8 %` a `38.5 %`) |
| Casos históricos / nuevos | `54.3 %` (70) / `10.0 %` (80) |
| Español / inglés | `28.4 %` / `32.9 %` |
| Seguimiento de instrucciones | `3.3 %` (40 casos) |
| Memoria de la conversación | `19.2 %` (26 casos) |
| Elección entre opciones | `68.3 %` en 60 casos (azar `50.4 %`) |
| Idioma correcto / bucles | `96.3 %` / `1.3 %` |
| Velocidad (128 / 384 tokens de entrada) | `126.9` / `112.3 tok/s`; primer token `27.2` / `74.5 ms` |
| RAM máxima | `314.9 MB` |

- **Coherencia:** en los casos históricos coincide con `EXP-15-EVAL-V1_1-FINAL` sin Mini-RAG (hechos `13.3 %`, lectura `90.0 %`, abstención `50.0 %`).
- **Límites:** sin perplejidad ni bits por byte, porque los `test_*.bin` no están en este equipo. El procesador marcó `27 %` de uso justo antes del eje A. Faltan la revisión humana y la aprobación del criterio de comparación.
- **Artefactos:** `experiments/EXP-18-BENCH-V1-SMALL/` (`benchmark.json`, `summary.md`, `replies.jsonl`, `review.csv`) e informe `Documentacion/05_Evaluacion/REPORTE_EVALUACION_BENCHMARK_V1.md`.

---

## Ficha Detallada: `EXP-18-BASELINE-BLIND-V1_1` (Línea base sobre la suite ciega)

- **Entorno:** MacBook Air M5 (arm64), CPU con 4 hilos, Python `3.11.18`, PyTorch `2.9.1`. Commit `0fff65c`; el árbol figura como sucio solo por las carpetas sin seguimiento `experiments/EXP-03-20261221-*`. Semillas `42`, `43` y `44`. Duración de unos `17 s` (dato de Owen; `summary.md` no la registra).
- **Modelo:** `CIRYN-1-small-v1.1.0-beta` (`10,621,184` parámetros), evaluado como `chat`, SHA-256 `451c91e4302b0ac9eb1c47346f7865a6380f513e899e60d174803571c1d646cd`.
- **Benchmark:** `v1-blind`, huella `d580dda9523787212864162616b23330f8fcb77ca15604d86052f4d6893bd1b2`, sello de la suite verificado (`100` casos).

| Aciertos | Casos | Resultado | Margen (95 %) |
| :--- | ---: | ---: | :--- |
| **Total** | 100 | `20.7 %` | `14.2 %` a `30.0 %` |
| Inglés | 45 | `28.9 %` | `17.7 %` a `43.4 %` |
| Español | 55 | `13.9 %` | `7.6 %` a `26.2 %` |
| `factual_recall` | 20 | `5.0 %` | `0.9 %` a `23.6 %` |
| `multi_turn_degradation` | 20 | `8.3 %` | `2.8 %` a `30.1 %` |
| `rag_irrelevant_context` | 15 | `35.6 %` | `15.2 %` a `58.3 %` |
| `reading_multi_sentence` | 30 | `12.2 %` | `5.3 %` a `29.7 %` |
| `unanswerable_abstention` | 15 | `60.0 %` | `35.8 %` a `80.2 %` |

| Elección entre opciones (azar `46.6 %`) | Casos | Resultado | Margen (95 %) |
| :--- | ---: | ---: | :--- |
| **Total** | 81 | `53.1 %` | `42.3 %` a `63.6 %` |
| Inglés | 36 | `61.1 %` | `44.9 %` a `75.2 %` |
| Español | 45 | `46.7 %` | `32.9 %` a `60.9 %` |

| Otras medidas | Resultado |
| :--- | :--- |
| Idioma correcto / respuestas terminadas | `99.3 %` / `99.7 %` |
| Respuestas vacías / con bucles | `0.0 %` / `1.0 %` |
| Repetición de 2 / 4 palabras; diversidad de 2 palabras | `1.8 %` / `0.4 %`; `97.9 %` |
| Primer token, 128 / 384 tokens de entrada (p50) | `4.9` / `12.5 ms` |
| Velocidad, 128 / 384 tokens de entrada (p50) | `688.3` / `657.4 tok/s` |
| Con los filtros de la aplicación (medianas) | `569.67 tok/s`, `3.67 ms` al primer token |
| RAM máxima del proceso | `338.2 MB` |

- **Límites:** el margen de la elección total incluye el azar, así que no se distingue de él. No se compara con el `30.7 %` de `EXP-18-BENCH-V1-SMALL`, que usa otros casos. Ningún caso depende de revisión humana ni se omitió por contexto. Los umbrales de la suite se acordaron después, el 2026-12-23 (adenda de `ADR-014`).
- **Artefactos:** `experiments/EXP-18-BASELINE-BLIND-V1_1/` (`summary.md`, `benchmark.json` y metadatos). Las respuestas son privadas y se guardan fuera del repositorio.

---

## Ficha Detallada: `EXP-19-PRETRAIN-50M-001` (Preentrenamiento `CIRYN-1-Base-50M`, Fase 19)

- **Entorno:** Kaggle, 2× Tesla T4, Python `3.13.16`, PyTorch `2.11.0+cu130`, `31.35 GB` de RAM. Commit `d39aaa1`, árbol limpio, semilla `42`.
- **Método:** `configs/train/pretrain_base_50m_gpu.yaml` sobre `dataset_v2`: `T=1024`, lote `16` por GPU, acumulación `2` (`65,536` tokens por paso), LR `6e-4` → `6e-5`, calentamiento `751`, una pasada (`sequential_epoch`).

| Medida | Resultado |
| :--- | :--- |
| Pasos / tokens | `15,023` / `984,547,328` (`stop_reason: completed`, una sesión) |
| Tiempo | `21,651.72 s` de entrenamiento; `22,195.63 s` de sesión |
| Velocidad media | `45,472.02 tok/s` |
| Pérdida de entrenamiento, inicial / final | `9.798349` / `3.072118` |
| `val_es`, pérdida (PPL) | `9.796798` (`17,976.10`) → `3.079979` (`21.758`) |
| `val_en`, pérdida (PPL) | `9.804112` (`18,108.05`) → `3.157359` (`23.5084`) |
| Pasos saltados / escala final | `3` / `524,288` |
| VRAM máxima por GPU | `10,991.33 MB` asignados, `12,596 MB` reservados |
| RAM máxima | `3,653.09 MB` |

- **Límites:** las `2` muestras de diagnóstico de `summary.json` repiten frases en bucle.
- **Artefactos:** `experiments/EXP-19-PRETRAIN-50M-001/`. Los pesos y los datos no se suben.

---

## Ficha Detallada: `EXP-19-EVAL-ALPHA-50M` (Evaluación base y Criterio 4, Fase 19)

- **Entorno:** macOS `27.3` arm64, CPU con 4 hilos, `16 GB` de RAM, Python `3.11.18`, PyTorch `2.9.1`. Commit `e3a860e`, árbol limpio, semilla `42`. Terminó el `2026-12-28T21:14:38Z`.
- **Modelo:** paso `15,023`, `model.safetensors` SHA-256 `236c7afcd6e27b3fb5bb3bc880f171b9554bb49c96b3b68d7a54ea81fbf1c10e`.
- **Método:** `scripts/evaluate_base_50m.py`; `v1` con contexto `512` y `512` bloques por idioma, `v2` con contexto `1024` y todas las ventanas; 20 prompts (`T=0.8, top_k=40, top_p=0.9, repetition_penalty=1.15`, `64` tokens).

| Split | Idioma | PPL | IC 95 % | Bloques |
| :--- | :---: | ---: | :--- | ---: |
| `v1` | ES | `25.0501` | `24.2492`–`25.8775` | `512` |
| `v1` | EN | `26.5877` | `25.8087`–`27.3903` | `512` |
| `v2` | ES | `22.4564` | `22.2589`–`22.6557` | `4,937` |
| `v2` | EN | `24.3319` | `24.0968`–`24.5692` | `5,053` |

- **Generación:** idioma correcto `20/20`, `0` respuestas vacías, `rep-4 0.0008`, `distinct-2 0.9825`.
- **Duración:** 2,016.5 s de evaluación (~33.8 min reloj).
- **Criterio 4:** los `11` chequeos automáticos pasan. Coherencia: aprobada con observaciones (Owen, 2026-12-28).
- **Artefactos:** `experiments/EXP-19-EVAL-ALPHA-50M/`.

---

## Ficha Detallada: `EXP-20-SFT-V3-PRUEBA` (Prueba corta del SFT en GPU, Fase 20)

- **Objetivo:** comprobar la memoria y la velocidad del SFT en FP32 antes de la corrida completa, como pide la adenda de Fase 20 de `ADR-012`. No mide la calidad del modelo.
- **Entorno:** Kaggle, 1× Tesla T4, Python `3.13.16`, PyTorch `2.11.0+cu130`, `31.35 GB` de RAM. Commit `0278f01`, árbol limpio, semilla `42`.
- **Método:** `scripts/train_sft.py --device cuda --max-steps 20` con `configs/sft/sft_base_50m_v3.yaml`, desde `CIRYN-1-Base-50M-v0.2.0-pretrain`. Los SHA-256 del modelo base, de `sft_v3` y de los `.bin` de `dataset_v2` coincidieron antes de entrenar.

| Medida | Resultado |
| :--- | :--- |
| Pasos / tokens | `20` / `244,240` (`stop_reason: completed`) |
| Tiempo | `33.73 s` de entrenamiento; `70.23 s` en total |
| Velocidad media | `7,240.14 tok/s` |
| VRAM máxima | `2,622.64 MB` asignados, `2,950 MB` reservados |
| RAM máxima | `1,279.36 MB` |
| Pérdida en `val_sft_dev`, ES / EN | `2.589886` / `2.717897` → `1.799327` / `1.737731` |
| Pérdida de preentrenamiento (media ES/EN) | `3.155030` → `3.179826` (deriva `+0.024796`, límite `0.35`) |

- **Estimado, no medido:** `16.5 min` para `530` pasos y `6` evaluaciones, frente al límite de `690 min`. No hace falta volver a FP16 + `GradScaler`.
- **Comprobación en CPU:** la evaluación del paso `0`, recalculada en CPU con los mismos pesos y datos, da `2.589882` (ES), `2.717894` (EN) y `3.155027` (preentrenamiento).
- **Límites:** con `--max-steps 20`, el LR bajó de `4e-5` a `4e-6` en esos `20` pasos, así que la pérdida y la deriva no predicen las de la corrida completa. No se probó `--resume` en GPU.
- **Desviaciones:** `ciryn-dataset-v2-1b` no se pudo agregar en Kaggle (permiso denegado) y los `.bin` se descargaron de la copia privada en Hugging Face. `tokenizers` se instaló aparte.
- **Artefactos:** `experiments/EXP-20-SFT-V3-PRUEBA/` (`prueba_sft_kaggle.ipynb` y `summary.json`, extraído de la salida del notebook). No se guardaron `metrics.jsonl`, `metadata.json` ni los checkpoints. El release de prueba `v0.0.0-prueba` no se publica ni se respalda.

---

## Ficha Detallada: `EXP-20-SFT-V3-001` (SFT v3 de `CIRYN-1-Base-50M`, Fase 20)

- **Entorno:** Kaggle, 1× Tesla T4, FP32, Python `3.13.16`, PyTorch `2.11.0+cu130`, `31.35 GB` de RAM. Commit `0278f01`, árbol limpio, semilla `42`.
- **Método:** `scripts/train_sft.py --device cuda` con `configs/sft/sft_base_50m_v3.yaml`, desde `CIRYN-1-Base-50M-v0.2.0-pretrain` (`236c7afc...`): lote `2`, acumulación `16`, LR `4e-5` → `4e-6`, replay de `0.20` con el peso fijo que registra el criterio 5 del plan. Los SHA-256 de las entradas coincidieron antes de entrenar.

| Medida | Resultado |
| :--- | :--- |
| Pasos / tokens | `530` / `6,158,512` (`stop_reason: completed`, una sesión) |
| Tiempo | `882.02 s` de entrenamiento; `1,004.33 s` de sesión |
| Velocidad media | `6,982.25 tok/s` |
| VRAM máxima | `2,635.05 MB` asignados, `2,960 MB` reservados |
| RAM máxima | `1,481.1 MB` |

| Paso | `val_sft_dev` ES | `val_sft_dev` EN | Media | Deriva |
| ---: | ---: | ---: | ---: | ---: |
| `0` | `2.589886` | `2.717897` | `2.653892` | `+0.000000` |
| `132` | `1.353987` | `1.266050` | `1.310018` | `+0.035050` |
| `264` | `1.300343` | `1.206403` | `1.253373` | `+0.041234` |
| `396` | `1.293858` | `1.187191` | `1.240524` | `+0.043605` |
| `528` | `1.290102` | `1.184721` | `1.237412` | `+0.043946` |
| `530` | `1.289865` | `1.184731` | `1.237298` | `+0.043922` |

- **Selección:** `best` es el paso `530`, el último. Desde el paso `396` la pérdida media solo baja `0.003`.
- **Release candidato:** `model.safetensors` de `202,714,472` bytes, SHA-256 `ab14f49a4c5a9753c1bcc027af1b83c689345af9aad5aa5783a191834aa60b09`, con los mismos tensores que `best`. Cargado en CPU FP32 da `1.289859` (ES) y `1.184725` (EN) en `val_sft_dev`.
- **Límites:** la pérdida no mide si el modelo responde bien. Faltan los umbrales del criterio 5 (lectura con contexto, abstención, falsos rechazos, cierre, idioma y revisión humana) y el respaldo triple. No se usó `CIRYN-Eval-Blind-v1`.
- **Datos de `dataset_v2`:** los `.bin` se leyeron del dataset de Kaggle `ciryn-dataset-v2-1b`, con acceso dado por Owen. A diferencia de `EXP-20-SFT-V3-PRUEBA`, no se usó la copia de Hugging Face.
- **Desviación:** `tokenizers` se instaló aparte, igual que en la prueba.
- **Artefactos:** `experiments/EXP-20-SFT-V3-001/`. Los pesos y los checkpoints no se suben.
- **Nota (2026-12-29), descartado:** con contexto, el modelo copia una oración sin usar la pregunta (`INC-031`). El release `CIRYN-1-Base-50M-v0.2.0-sft` y sus copias en Google Drive, Hugging Face y Kaggle se conservan sin cambios para comparar, pero **no son aptos para usarse**.

---

## Ficha Detallada: `EXP-20-SFT-DATA-002` (Corpus `sft_v3_1`, Fase 20)

- **Motivo:** en `EXP-20-SFT-V3-001`, cuando hay contexto, el modelo copia una oración sin usar la pregunta. Abstención `0/80` en `val_sft_dev`: es una medición **preliminar, no oficial y sin artefacto en el repo**. La evaluación con los umbrales del criterio 5 sigue pendiente.
- **Aprobación de la composición:** Owen Sang, 2026-12-29. **Ratificada por Hernán el 2026-12-29.**
- **Método:** `scripts/prepare_sft_v3_1.py` con `configs/sft/sft_base_50m_v3_1.yaml`, semilla `2004`. Parte de `data/sft/v3`, cuyo SHA-256 verifica, y no descarga nada. Dos corridas seguidas dieron el mismo SHA-256 en `train`.

| Cambio en `train` | Antes | Después |
| :--- | ---: | ---: |
| Total (ES / EN) | `8,510` (`4,534` / `3,976`) | `9,392` (`5,008` / `4,384`) |
| Tokens | `1,357,999` | `1,557,251` |
| `abstention_contrast` (`384` ES / `315` EN) | `0` | `699` |
| `extractive_joined` (`649` ES / `548` EN), reemplaza a `extractive_qa` | `0` | `1,197` |
| Repeticiones de cada ficha `identity` | `3` | `8` |

- **Otros cambios:** se retiraron `32` conversaciones que mencionan a Open Assistant (`25` con el filtro del script y `7` con la lista de filas) y se dejó una sola respuesta por idioma en `abstention_contextual` y `abstention_multi`.
- **Sin desgloses:** aquí y en `summary.json` no se publican los totales de `train` por fuente ni por categoría heredada, para proteger la suite ciega, como en `EXP-20-SFT-DATA-001`.
- **`abstention_contrast`:** `349` al azar (`191` ES / `158` EN) y `350` difíciles (`193` ES / `157` EN), cuya pregunta es la que más palabras de contenido comparte con el contexto: `2.17` de media, frente a `0.07` al azar. En los `699`, los pasajes no comparten oraciones y la respuesta original no está en el contexto, sin contar mayúsculas ni tildes.
- **Pares excluidos:** `26`, en `configs/sft/sft_v3_1_excluded_pairs.txt` (solo ids). El contexto respondía la pregunta con otra redacción, algo que el filtro no detecta. Se leyeron los `350` difíciles y salieron `23` (`12` claros y `11` dudosos); de sus reemplazos se descartaron otros `3` al leerlos. Cada contexto se quedó y solo cambió su pregunta: `23` ejemplos distintos y el resto de `train` igual.
- **Filas excluidas:** `18`, en `configs/sft/sft_v3_1_excluded_rows.txt` (solo ids), tras una auditoría independiente. Son `8` que compartían texto con `val_sft_dev`, `7` que mencionan a Open Assistant y el filtro no detectó, y `3` de lectura mal etiquetadas. Se quitan al final, sin reemplazo; las demás quedan idénticas y en el mismo orden.
- **Construcciones anteriores:** `train` `c6d76a1d...`, sin ninguna de las dos listas, `b06d2298...` (`9,410` ejemplos), sin la de filas, y `2b164b01...` (`9,394`), con `16` de las `18` filas. Se reemplazaron antes de entrenar y de confirmar cambios en Git.
- **Fugas hacia `val_sft_dev`:** `0` oraciones de pasajes con `[Contexto local]`, `0` preguntas y `0` mensajes de usuario completos en común. Esa comprobación no veía los pasajes escritos sin la marca, así que el "`0` pasajes" anterior era incorrecto: había `8` filas con texto compartido, ya retiradas. Ahora también se comparan secuencias de 13 palabras entre todos los mensajes de usuario. Quedan `23` filas con coincidencias, **aceptadas** el 2026-12-29 porque solo comparten la plantilla de la instrucción.
- **Verificado:** `0` truncados y `val_es`/`val_en` idénticos byte por byte a los de `sft_v3`.
- **SHA-256:** `train` `11776a2e45ac02adc514e34a01b323a33d9dee2ff57f3f3dac40a3959ffc3a42`; `val_es` `68616d2d...`; `val_en` `801547f5...`.
- **Límites:**
  - La lectura de los pares difíciles la hizo Claude Code, no el equipo, así que puede quedar alguno mal etiquetado. Los `350` al azar no se leyeron.
  - `sft_v3_1` hereda de `sft_v3` ejemplos de lectura cuya respuesta no contesta la pregunta y no los corrige: la oración copiada habla del mismo tema, pero no da el dato que se pide. En la muestra auditada, `2` de `20` `extractive_joined` estaban mal etiquetados. Solo se retiraron los `3` casos identificados; el total no se ha medido.
  - `extractive_qa` no guarda el id del pasaje: "otro pasaje" se comprueba por oraciones compartidas.
  - La construcción no repitió los cruces con la suite ciega ni con `val`/`test` del preentrenamiento; se hicieron después, el 2026-12-29, y dieron `0`. El `manifest.json` no se modificó y todavía los lista en `not_rechecked`.
  - `val_sft_dev` conserva `3` conversaciones que mencionan a Open Assistant.
- **Cruce posterior (2026-12-29):** `train`, `val_es` y `val_en` de `v3_1` dieron `0` coincidencias con la suite ciega y `0` con `val`/`test` del preentrenamiento.
- **Corridas previstas** (decisión de Hernán, 2026-12-29), las dos con la configuración de `sft_base_50m_v3_1.yaml`:
  1. `EXP-20-SFT-V3-003`, con `sft_v3_1`: release `CIRYN-1-Base-50M-v0.2.2-sft`. Va primero, como pidió Owen.
  2. `EXP-20-SFT-V3-002`, con `sft_v3`: release `CIRYN-1-Base-50M-v0.2.1-sft`. Va después y es **solo un control, no una candidata**: `7` filas de `sft_v3` comparten texto con `val_sft_dev`.
- **Comparación por respuestas:** al terminar cada corrida, el notebook mide la abstención y la lectura en `val_sft_dev` con el release exportado. La pérdida no sirve para compararlas, porque `66` de las `80` abstenciones de `val_sft_dev` usan frases distintas de la única que enseña `sft_v3_1`. **No es la evaluación oficial del criterio 5 y no usa `CIRYN-Eval-Blind-v1`.**
- **Artefactos:** `experiments/EXP-20-SFT-DATA-002/` y `data/sft/v3_1/manifest.json` (sin Git).

---

## Ficha Detallada: `EXP-20-SFT-V3-003` (SFT `sft_v3_1` de `CIRYN-1-Base-50M`, Fase 20)

- **Estado:** **Completado; no candidata** (`INC-031`). El release `CIRYN-1-Base-50M-v0.2.2-sft` y el paso final se conservan en Kaggle solo para comparar; no se publican ni se usan.
- **Entorno:** Kaggle (`hernanjirontorres/exp-20-sft-v3-003`), 1× Tesla T4, FP32, Python `3.13.16`, PyTorch `2.11.0+cu130`, `31.35 GB` de RAM. Commit `6d987b5`, árbol limpio, semilla `42`. Terminó el `2026-12-30T04:26:27Z`.
- **Método:** `scripts/train_sft.py --device cuda` con `configs/sft/sft_base_50m_v3_1.yaml` sobre `data/sft/v3_1` (`9,392` ejemplos), desde `CIRYN-1-Base-50M-v0.2.0-pretrain` (`236c7afcd6e27b3fb5bb3bc880f171b9554bb49c96b3b68d7a54ea81fbf1c10e`): lote `2`, acumulación `16`, `3` épocas (`879` pasos), LR `8e-5` → `8e-6`, calentamiento `0.06`, `identity_repeat_factor = 8`, replay `0.20` de `dataset_v2`.

| Medida | Resultado |
| :--- | :--- |
| Pasos / tokens | `879` / `10,366,800` (`6,441,412` supervisados; `stop_reason: completed`, una sesión) |
| Tiempo | `1,569.77 s` de entrenamiento (`~26.2 min`); `1,732.13 s` de sesión (`~28.9 min`) |
| Velocidad media | `6,604.04 tok/s` |
| VRAM máxima | `2,640.18 MB` asignados, `3,078.0 MB` reservados |
| RAM máxima | `1,605.06 MB` |
| Pérdida de entrenamiento, inicial / final | `2.642926` / `0.931431` |

| Paso | Época | `val_sft_dev` ES | `val_sft_dev` EN | Media | Deriva | `best` |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `0` | `0.000` | `2.589886` | `2.717897` | `2.653892` | `+0.000000` | – |
| `146` | `0.498` | `1.552911` | `1.445479` | `1.499195` | `+0.072639` | sí |
| `292` | `0.997` | `1.512777` | `1.404835` | `1.458806` | `+0.088521` | sí |
| `438` | `1.495` | `1.527109` | `1.424130` | `1.475619` | `+0.102125` | no |
| `584` | `1.993` | `1.525871` | `1.421137` | `1.473504` | `+0.099440` | no |
| `730` | `2.491` | `1.528169` | `1.419405` | `1.473787` | `+0.096006` | no |
| `876` | `2.990` | `1.565361` | `1.460513` | `1.512937` | `+0.099150` | no |
| `879` | `3.000` | `1.565845` | `1.460849` | `1.513347` | `+0.099277` | no |

- **Release exportado y paso final:**
  - `CIRYN-1-Base-50M-v0.2.2-sft` (paso `292`, `best_step`): `202,714,472` bytes, SHA-256 `c87fbfdfb4cd93176433063b396626bd71553d286e761741386a2fc893a66d69` (verificado en `checksums.json`, `manifest.json`, `release_manifest` y `medicion_final`).
  - Paso final `879` (`step_00000879`): SHA-256 `b2b25d6d59d2a5308c43d271c597f901e156f3eae8c8814ee255941efd767cda`.
- **Defecto de selección por `best_step`:** exportar por la menor pérdida de validación eligió mal en la `003`. Al aprender la frase única de abstención de `sft_v3_1` después del paso `292`, la pérdida media en `val_sft_dev` subió (`1.4588` → `1.5133`) porque `66` de las `80` abstenciones de `val_sft_dev` usan frases distintas de la única que entrena `v3_1`. Así, `best_step` exportó el paso `292` (`4/80` abstención) en vez del paso `879` (`25/80`).
- **Medición final en `val_sft_dev`** (`hernanjirontorres/exp-20-sft-v3-medicion-final`, GPU T4, greedy `temperature=0.0`, `max_new_tokens=128`, **no es la evaluación oficial del criterio 5 y no usa `CIRYN-Eval-Blind-v1`**):

| Checkpoint | Abstención (`/80`, ES / EN) | Copias (`/80`) | Lectura (`/160`, ES / EN) | Rechazos con respuesta (`/160`, ES / EN) |
| :--- | :---: | :---: | :---: | :---: |
| Release `v0.2.2-sft` (paso `292`) | `4/80` (`0/40`, `4/40`) | `76` | `41/160` (`22/80`, `19/80`) | `3/160` (`0/80`, `3/80`) |
| Final (paso `879`) | `25/80` (`11/40`, `14/40`) | `55` | `40/160` (`21/80`, `19/80`) | `29/160` (`14/80`, `15/80`) |

- **Artefactos en repo:** `experiments/EXP-20-SFT-V3-003/` (7 archivos). Sin pesos, checkpoints ni `medicion_final_*.json`.

---

## Ficha Detallada: `EXP-20-SFT-V3-002` (SFT control `sft_v3` con receta nueva, Fase 20)

- **Estado:** **Completado; solo control, no candidata** (`INC-031`). Aunque no hubiera fallado en abstención/lectura, **no puede ser candidata** porque `7` filas de `sft_v3` comparten texto con `val_sft_dev`. Su único fin era aislar el efecto de la receta (`3` épocas, LR `8e-5`) frente a los datos de `sft_v3_1`.
- **Entorno:** Kaggle (`hernanjirontorres/exp-20-sft-v3-002`), 1× Tesla T4, FP32, Python `3.13.16`, PyTorch `2.11.0+cu130`, `31.35 GB` de RAM. Commit `6d987b5`, árbol limpio, semilla `42`. Terminó el `2026-12-30T04:25:54Z`.
- **Método:** `scripts/train_sft.py --device cuda` sobre `data/sft/v3` (`8,510` ejemplos, `identity_repeat_factor = 3`), desde `CIRYN-1-Base-50M-v0.2.0-pretrain` (`236c7afc...`), con la receta de la `003`: lote `2`, acumulación `16`, `3` épocas (`795` pasos), LR `8e-5` → `8e-6`, calentamiento `0.06`, replay `0.20` de `dataset_v2`.

| Medida | Resultado |
| :--- | :--- |
| Pasos / tokens | `795` / `9,232,032` (`5,927,007` supervisados; `stop_reason: completed`, una sesión) |
| Tiempo | `1,379.76 s` de entrenamiento (`~23.0 min`); `1,545.70 s` de sesión (`~25.8 min`) |
| Velocidad media | `6,691.02 tok/s` |
| VRAM máxima | `2,635.05 MB` asignados, `2,960.0 MB` reservados |
| RAM máxima | `1,572.44 MB` |
| Pérdida de entrenamiento, inicial / final | `2.234130` / `1.143848` |

| Paso | Época | `val_sft_dev` ES | `val_sft_dev` EN | Media | Deriva | `best` |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `0` | `0.000` | `2.589886` | `2.717897` | `2.653892` | `+0.000000` | – |
| `132` | `0.498` | `1.329267` | `1.231215` | `1.280241` | `+0.067710` | sí |
| `264` | `0.996` | `1.284404` | `1.197127` | `1.240765` | `+0.089688` | sí |
| `396` | `1.494` | `1.293269` | `1.187810` | `1.240539` | `+0.096877` | sí |
| `528` | `1.992` | `1.289761` | `1.187572` | `1.238666` | `+0.095957` | sí |
| `660` | `2.491` | `1.285244` | `1.184258` | `1.234751` | `+0.093603` | sí |
| `792` | `2.989` | `1.309314` | `1.211809` | `1.260562` | `+0.097492` | no |
| `795` | `3.000` | `1.309459` | `1.212294` | `1.260877` | `+0.097464` | no |

- **Release exportado y paso final:**
  - `CIRYN-1-Base-50M-v0.2.1-sft` (paso `660`, `best_step`): `202,714,472` bytes, SHA-256 `d5d917841b4bbdc2ba1435219fd447bc63a554570c8c7ddcc255e28107199bbc` (verificado en `checksums.json`, `manifest.json`, `release_manifest` y `medicion_final`).
  - Paso final `795` (`step_00000795`): SHA-256 `113bb29592f57d91bc5a0229ba1af2e9b697d7ede4bba133bdfa6a430e8d6803`.
- **Medición final en `val_sft_dev`** (`hernanjirontorres/exp-20-sft-v3-medicion-final`, GPU T4, greedy, `max_new_tokens=128`, **no oficial, sin `CIRYN-Eval-Blind-v1`**):

| Checkpoint | Abstención (`/80`, ES / EN) | Copias (`/80`) | Lectura (`/160`, ES / EN) | Rechazos con respuesta (`/160`, ES / EN) |
| :--- | :---: | :---: | :---: | :---: |
| Release `v0.2.1-sft` (paso `660`) | `1/80` (`0/40`, `1/40`) | `79` | `47/160` (`26/80`, `21/80`) | `0/160` (`0/80`, `0/80`) |
| Final (paso `795`) | `2/80` (`0/40`, `2/40`) | `78` | `42/160` (`22/80`, `20/80`) | `1/160` (`0/80`, `1/80`) |

- **Conclusión del control:** con exactamente la misma receta (`3` épocas, LR `8e-5`), `002` final sobre `sft_v3` se abstuvo `2/80` frente a `25/80` de `003` final sobre `sft_v3_1`; la subida de la abstención provino de los datos de `sft_v3_1`, no de la receta, aunque resultó insuficiente (`31 %` < `60 %`) y acompañada de `29/160` (`18 %`) rechazos indebidos y sin mejora en lectura (`40–47/160`).
- **Artefactos en repo:** `experiments/EXP-20-SFT-V3-002/` (7 archivos). Sin pesos, checkpoints ni `medicion_final_*.json`.

---

## Ficha Detallada: `EXP-20-SFT-PROBE-ORDEN` (Probe A/B de orden del prompt, Fase 20)

- **Objetivo:** comprobar con un experimento corto A/B si anteponer la pregunta antes de `[Contexto local]` desbloquea la lectura multi-oración o la abstención en `CIRYN-1-Base-50M`.
- **Entorno:** Kaggle (`owensang/exp-20-sft-probe-orden`), 1× Tesla T4, FP32, Python `3.13.16`, PyTorch `2.11.0+cu130`, `31.35 GB` de RAM. Commit `6d987b5`, árbol limpio, semilla `42`. Terminó el `2026-12-30T07:23:40Z`.
- **Entradas y código:**
  - Base: `CIRYN-1-Base-50M-v0.2.0-pretrain` (`236c7afcd6e27b3fb5bb3bc880f171b9554bb49c96b3b68d7a54ea81fbf1c10e`), dataset Kaggle `owensang/ciryn-1-base-50m-v0-2-0-pretrain`.
  - Datos A/B: `owensang/ciryn-probe-orden`, generados localmente sin red por `scripts/make_probe_orden.py` (semilla `2004`, muestra estratificada de `4,000` ejemplos de `sft_v3_1` con mismos ejemplos y orden en ambas variantes):
    - **Variante A (`EXP-20-SFT-PROBE-ORDEN-A`):** orden original de `sft_v3_1` (`[Contexto local] ... Pregunta:`).
    - **Variante B (`EXP-20-SFT-PROBE-ORDEN-B`):** en los mensajes con contexto, la línea de la pregunta va también antes de `[Contexto local]`.
  - Receta: `250` pasos por variante (`2` épocas, `125` pasos/época, `B=2`, acumulación `16`, LR `8e-5` → `8e-6`, calentamiento `0.06`, replay `0.20`).

| Variante | Pasos / tokens (`sup`) | Tiempo tren / sesión | Velocidad | VRAM reservada | `val_sft_dev` (`0 → best@186 → 250`) | Deriva (`250`) |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: |
| **A** (contexto antes) | `250` / `3,005,024` (`1,903,973`) | `413.57 s` / `527.30 s` | `7,266.0 tok/s` | `2,986 MB` | `2.6539 → 1.4871 → 1.4882` | `+0.0665` |
| **B** (pregunta antes) | `250` / `3,104,544` (`1,903,973`) | `430.87 s` / `545.47 s` | `7,205.3 tok/s` | `2,962 MB` | `2.6353 → 1.4904 → 1.4916` | `+0.0662` |

- **Medición en `val_sft_dev` (paso `250`, greedy `temperature=0.0`, `max_new_tokens=128`, no oficial, sin `CIRYN-Eval-Blind-v1`):**

| Variante (SHA-256 paso `250`) | Abstención (`/80`, ES / EN) | Copias (`/80`) | Lectura (`/160`, ES / EN) | Rechazos con respuesta (`/160`, ES / EN) |
| :--- | :---: | :---: | :---: | :---: |
| **A** (`be5a9fc7...`) | `16/80` (`0/40`, `16/40`) | `64` | `31/160` (`18/80`, `13/80`) | `32/160` (`0/80`, `32/80`) |
| **B** (`11b22ec1...`) | `9/80` (`0/40`, `9/40`) | `71` | `36/160` (`18/80`, `18/80`) | `9/160` (`0/80`, `9/80`) |

- **Veredicto:** **sin diferencia clara.** En inglés, A rechaza `~40 %` tanto con respuesta (`32/80`) como sin respuesta (`16/40`), es decir, no discrimina. Ninguna variante se abstiene en español (`0/40`). La copia sigue dominando en ambas (`64` y `71` copias de `80`). **El orden del prompt no es la causa principal; se descarta como cambio para la `004`.**
- **Artefactos en repo:** `scripts/make_probe_orden.py`, `experiments/EXP-20-SFT-PROBE-ORDEN-A/` y `experiments/EXP-20-SFT-PROBE-ORDEN-B/` (`summary.json`, `metadata.json`, `metrics.jsonl`, `config_resolved.json`, `hardware_snapshot.json`, `git_commit.txt`). Sin pesos, `release_manifest_*` ni `medicion_EXP-20-SFT-PROBE-ORDEN.json`.

---

## Ficha Detallada: `EXP-20-SFT-PROBE-PARES` (Probe A/B de pares del mismo pasaje, Fase 20)

- **Objetivo:** comprobar con un experimento corto A/B si `CIRYN-1-Base-50M` copia en vez de abstenerse porque los datos le premian el parecido de palabras entre la pregunta y el contexto, comparando abstenciones con contexto no relacionado frente a pares del mismo pasaje.
- **Entorno:** Kaggle (`owensang/exp-20-sft-probe-pares`), 1× Tesla T4, FP32, Python `3.13.16`, PyTorch `2.11.0+cu130`, `31.35 GB` de RAM. Commit `6d987b5`, árbol limpio, semilla `42`. Terminó el `2026-12-30T17:24:02Z`.
- **Entradas y código:**
  - Base: `CIRYN-1-Base-50M-v0.2.0-pretrain` (`236c7afcd6e27b3fb5bb3bc880f171b9554bb49c96b3b68d7a54ea81fbf1c10e`), dataset Kaggle `owensang/ciryn-1-base-50m-v0-2-0-pretrain`; replay de `owensang/ciryn-dataset-v2-1b`.
  - Datos A/B: `owensang/ciryn-probe-pares`, generados localmente por `scripts/make_probe_pares.py` (semilla `2005`; SQuAD v2 con las revisiones fijas de `scripts/prepare_sft_v3.py`). Parte de la misma muestra de `4,000` ejemplos de `sft_v3_1` de `EXP-20-SFT-PROBE-ORDEN` y reemplaza `1,000`: por idioma, `250` lecturas (`extractive_multi`) y `250` abstenciones (`abstention_multi`) nuevas de `squad_es_v2` y `squad_v2_en`. Mismas preguntas, respuestas y orden en ambas variantes (`2,132` ES / `1,868` EN). `val_sft_dev` es el original de `sft_v3_1` en las dos.
    - **Variante A (`EXP-20-SFT-PROBE-PARES-A`):** las `500` abstenciones nuevas usan otro pasaje, sin palabras de contenido en común con la pregunta (media `0`). SHA-256 de `train_A.jsonl`: `501c8656b6070d056f6b870fb00227149b92846c1f22cc5d51b9f299c0f845b6`.
    - **Variante B (`EXP-20-SFT-PROBE-PARES-B`):** las mismas `500` abstenciones usan su pasaje original, del que también sale una pregunta con respuesta (media de palabras de contenido compartidas: `3.228` ES / `3.44` EN). SHA-256 de `train_B.jsonl`: `d5adc64c73715fc70d93de9fdd6c749c0773d539fc9e93242d036740471e8a6d`.
    - Controles previos: `0` cruces de los ejemplos nuevos con `val_sft_dev` y con validación y test de SFT; `0` ejemplos truncados. El cruce con `CIRYN-Eval-Blind-v1` queda pendiente del custodio.
  - Receta: igual que `EXP-20-SFT-PROBE-ORDEN`, `250` pasos por variante (`2` épocas, `125` pasos/época, `B=2`, acumulación `16`, LR `8e-5` → `8e-6`, calentamiento `0.06`, replay `0.20`).
  - Cambio en la celda de medición: en `EXP-20-SFT-PROBE-ORDEN`, al extraer el contexto de la variante B se quitaba la pregunta antepuesta. Aquí se eliminó ese recorte, porque A y B usan la validación original, en el mismo formato; el resto de la medición y el criterio no cambiaron.

| Variante | Pasos / tokens (`sup`) | Tiempo tren / sesión | Velocidad | VRAM reservada | `val_sft_dev` (`0 → best@186 → 250`) | Deriva (`250`) |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: |
| **A** (contexto no relacionado) | `250` / `3,222,336` (`1,902,994`) | `449.24 s` / `565.41 s` | `7,172.8 tok/s` | `2,956 MB` | `2.6539 → 1.4840 → 1.4861` | `+0.0683` |
| **B** (mismo pasaje) | `250` / `3,222,368` (`1,902,994`) | `450.75 s` / `565.21 s` | `7,149.0 tok/s` | `3,084 MB` | `2.6539 → 1.4807 → 1.4819` | `+0.0681` |

- **Pérdida de entrenamiento (inicial → final):** A `2.6476 → 1.1932`; B `2.6458 → 1.1982`. La deriva de las dos quedó dentro del límite de `0.35`.

- **Medición en `val_sft_dev` (paso `250`, greedy `temperature=0.0`, `max_new_tokens=128`, no oficial, sin `CIRYN-Eval-Blind-v1`):**

| Variante (SHA-256 paso `250`) | Abstención (`/80`, ES / EN) | Copias (`/80`) | Lectura (`/160`, ES / EN) | Rechazos con respuesta (`/160`, ES / EN) |
| :--- | :---: | :---: | :---: | :---: |
| **A** (`4130a2cb...`) | `11/80` (`1/40`, `10/40`) | `69` | `49/160` (`23/80`, `26/80`) | `6/160` (`0/80`, `6/80`) |
| **B** (`d4a82a87...`) | `8/80` (`0/40`, `8/40`) | `71` | `42/160` (`22/80`, `20/80`) | `13/160` (`0/80`, `13/80`) |

- **SHA-256 completos del paso `250`:** A `4130a2cbdfa424da512ee5a9dc7c18e4feba64bbe288ffaace1258dd5bcbf492`; B `d4a82a874b12e6219e576571522b266df4824bb106f45aaeedfeffc0596aab28` (registrados por la medición, que verificó el experimento y el paso de cada checkpoint).
- **Veredicto:** **sin diferencia clara** (B − A: lectura `−7/160`, abstención `−3/80`, rechazos `+7/160`). El criterio amplio dio las mismas cifras. Resultado **no concluyente**, no una refutación: ninguna variante se abstiene de forma significativa en `250` pasos (en español, A `1/40` y B `0/40`), y `EXP-20-SFT-V3-003` necesitó `879` pasos para llegar a `25/80`. **La hipótesis de los pares del mismo pasaje no queda confirmada ni descartada con esta duración.**
- **Pista (confundida):** la lectura subió respecto a `EXP-20-SFT-PROBE-ORDEN` (A: `49/160` frente a `31/160`; B: `42/160` frente a `36/160`), posiblemente porque esta muestra agrega `500` ejemplos de `extractive_multi`; como cambiaron `1,000` ejemplos (`500` de lectura y `500` de abstención), el efecto no está aislado.
- **Siguientes pruebas posibles (por decidir con Hernán y Eduardo):** repetir el mismo probe con entrenamiento completo (`~800` pasos); un probe de peso de la pérdida; y una prueba que aísle el efecto de `extractive_multi`.
- **Artefactos en repo:** `scripts/make_probe_pares.py`, `experiments/EXP-20-SFT-PROBE-PARES-A/` y `experiments/EXP-20-SFT-PROBE-PARES-B/` (`summary.json`, `metadata.json`, `metrics.jsonl`, `config_resolved.json`, `hardware_snapshot.json`, `git_commit.txt`). Sin pesos, `release_manifest_*` ni `medicion_EXP-20-SFT-PROBE-PARES.json`.

---

## Ficha Detallada: `EXP-20-SFT-PROBE-PARES-LARGO` (Probe A/B largo de pares del mismo pasaje, Fase 20)

- **Objetivo:** repetir `EXP-20-SFT-PROBE-PARES`, que fue no concluyente con `250` pasos, con un entrenamiento más largo (`750` pasos), para comprobar si las abstenciones con contextos parecidos a la pregunta pero sin la respuesta rompen el atajo de copiar por solapamiento de palabras.
- **Entorno:** Kaggle ([`owensang/exp-20-sft-probe-pares-largo`](https://www.kaggle.com/code/owensang/exp-20-sft-probe-pares-largo)), 1× Tesla T4, FP32, Python `3.13.16`, PyTorch `2.11.0+cu130`, `31.35 GB` de RAM. Commit `6d987b5`, árbol limpio, semilla `42`. Terminó el `2026-12-30T19:23:13.518667+00:00`.
- **Entradas y código:**
  - Base: `CIRYN-1-Base-50M-v0.2.0-pretrain` (`236c7afcd6e27b3fb5bb3bc880f171b9554bb49c96b3b68d7a54ea81fbf1c10e`); replay de `owensang/ciryn-dataset-v2-1b`.
  - Datos A/B: los mismos datos y el mismo diseño que `EXP-20-SFT-PROBE-PARES`, generados por `scripts/make_probe_pares.py` (semilla `2005`). De los `4,000` ejemplos de `sft_v3_1` se reemplazan `1,000`: por idioma, `250` lecturas (`extractive_multi`) y `250` abstenciones (`abstention_multi`).
    - **Variante A (`EXP-20-SFT-PROBE-PARES-LARGO-A`)** y **variante B (`EXP-20-SFT-PROBE-PARES-LARGO-B`)** solo difieren en los contextos de las `500` abstenciones nuevas: contexto no relacionado en A (solapamiento de palabras `0.0`) y pasaje original sin la respuesta en B (solapamiento ~`3.3`).
  - Receta: `750` pasos por variante (`6` épocas, `125` pasos/época, `B=2`, acumulación `16`, LR `8e-5` → `8e-6`, calentamiento `0.06` = `45` pasos, replay `0.20`).

| Variante | Pasos / tokens (`sup`) | Tiempo tren / sesión | Velocidad | VRAM reservada | `val_sft_dev` (`0 → 750`) | Mejor pérdida `val_sft_dev` | Deriva (`750`) |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- | :---: |
| **A** (contexto no relacionado) | `750` / `9,529,520` (`5,536,002`) | `1452.63 s` / `1756.56 s` | `6,560.2 tok/s` | `2,956 MB` | `2.6539 → 1.6580` | `best@310`: `1.4891` | `+0.1047` |
| **B** (mismo pasaje) | `750` / `9,524,688` (`5,536,002`) | `1451.57 s` / `1756.67 s` | `6,561.6 tok/s` | `3,084 MB` | `2.6539 → 1.6453` | `best@310`: `1.4801` | `+0.1046` |

- **Pérdida de entrenamiento (inicial → final):** A `2.6476 → 1.0938`; B `2.6458 → 1.0950`. La deriva de las dos quedó dentro del límite de `0.35`.

- **Medición en `val_sft_dev` (pasos fijos `250`, `500` y `750`, no oficial, sin selección por pérdida de validación, sin `CIRYN-Eval-Blind-v1`):**

| Paso | Variante (SHA-256) | Abstención (`/80`, ES / EN) | Copias (`/80`) | Lectura (`/160`, ES / EN) | Rechazos con respuesta (`/160`) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `250` | **A** (`32686184...`) | `14/80` (`8/40`, `6/40`) | `66` | `41/160` (`20/80`, `21/80`) | `14/160` |
| `250` | **B** (`b911ee75...`) | `41/80` (`12/40`, `29/40`) | `39` | `29/160` (`21/80`, `8/80`) | `68/160` |
| `500` | **A** (`9dfc2b27...`) | `13/80` (`9/40`, `4/40`) | `67` | `46/160` (`20/80`, `26/80`) | `11/160` |
| `500` | **B** (`8139b139...`) | `6/80` (`4/40`, `2/40`) | `74` | `46/160` (`20/80`, `26/80`) | `4/160` |
| `750` | **A** (`f340f3b7...`) | `10/80` (`7/40`, `3/40`) | `70` | `44/160` (`18/80`, `26/80`) | `12/160` |
| `750` | **B** (`ba64f18b...`) | `21/80` (`8/40`, `13/40`) | `58` | `36/160` (`18/80`, `18/80`) | `38/160` |

- **SHA-256 completos de los checkpoints medidos:**
  - Paso `250`: A `326861849fcb8aba8f254e1f28df1d2be0c540ca3e66d428903108d9d616d987`; B `b911ee7512155d43f11c85d1c41beb992ad4ed1e86493d36f7f24a7fee1bebac`.
  - Paso `500`: A `9dfc2b27eb87bbc8b25c43530878b9877ebd12f18afe91f1a1c4286a65654f2e`; B `8139b13910c17e5f09b6917ca9122f11217fbd511e68de749e5ea7c11ece377d`.
  - Paso `750`: A `f340f3b701f5fd47a198f46f70b122b84697055ef07111ad9db59ba3111f46c9`; B `ba64f18bcc591d0c6ca9bc0634219375f24daf5a71cc5c1252dcc6a5f219786e`.

- **Veredicto:** **B no gana.** B oscila (abstención `41 → 6 → 21/80` en los pasos `250/500/750`) y en el paso `750` se abstiene en ~`26 %` de las preguntas sin respuesta (`21/80`) frente a ~`24 %` de rechazos indebidos en las que sí tienen respuesta (`38/160`): no discrimina. La separación (abstención en preguntas sin respuesta menos rechazos en preguntas con respuesta) es ≈ `2` puntos en B y ≈ `5` puntos en A (`10/80` = `12.5 %` frente a `12/160` = `7.5 %`). Los datos de pares con distractores parecidos no rompen el atajo del solapamiento de palabras; **se descartan como palanca**. El detector y el criterio amplio dieron resultados idénticos.
- **Artefactos en repo:** `scripts/make_probe_pares.py`, `experiments/EXP-20-SFT-PROBE-PARES-LARGO-A/` y `experiments/EXP-20-SFT-PROBE-PARES-LARGO-B/` (`summary.json`, `metadata.json`, `config_resolved.json`, `hardware_snapshot.json`, `git_commit.txt`). No se incluye `metrics.jsonl`, porque no estaba entre los archivos descargados. Sin pesos, `release_manifest_*` ni `medicion_EXP-20-SFT-PROBE-PARES-LARGO.json`.

---

## Ficha Detallada: `val_expected_answers` y recálculo de lectura de `EXP-20-SFT-PROBE-PARES-LARGO` (Fase 20)

- **Objetivo:** recuperar los spans cortos originales (`expected_answers`) de las `160` preguntas con respuesta de `val_sft_dev` sin alterar `val_es.jsonl` ni `val_en.jsonl`, proponer una regla de evaluación de lectura más justa que la subcadena de oración completa (`H5b`, `INC-031`) y recalcular `EXP-20-SFT-PROBE-PARES-LARGO` en los pasos `250`, `500` y `750`. No es un entrenamiento ni toca `CIRYN-Eval-Blind-v1`.
- **Fecha / commit base:** `2026-12-31`, commit `68a8aed` (rama `features`).
- **Archivo creado:** `data/sft/v3_1/val_expected_answers.json` (`16,034` bytes, SHA-256 `361a1750e6dda3ba10049438890761f0b2c579f89516c4ff7c74091d87e5f93e`).
  - Formato `{"<id>": ["span1", ...]}` con **`240` claves**:
    - **`160` `extractive_multi`:** `160/160` spans originales extraídos por `id` en streaming desde las `5` revisiones exactas fijadas en `scripts/prepare_sft_v3.py` (`mlqa_es` `27/27`, `squad_es_v2` `27/27`, `xquad_es` `26/26`, `squad_v2_en` `40/40`, `xquad_en` `40/40`) y verificados dentro del contexto recortado de `val_sft_dev` (`0` IDs faltantes, `0` fuera de contexto, `0` descartados; `1` span por pregunta). Ningún span fue inventado ni generado con IA.
    - **`80` `abstention_multi`:** `[]` (`80/80`).
- **Integridad de `val_sft_dev` (sin cambios, SHA-256 idéntico antes y después):**
  - `data/sft/v3_1/val_es.jsonl`: `68616d2d8658a6cd810094c93b5a441d6dd622e712e1240ea9082a8ccdeadcc9`.
  - `data/sft/v3_1/val_en.jsonl`: `801547f5addc03cec0b39cfff2fab75dd4930f4a0d343c17e43b9de723760f4c`.
- **Regla de evaluación propuesta (no aplicada al código del repo):**
  - Acierto de lectura si `not detector` y algún span de `expected_answers[id]` coincide en el cuerpo de la respuesta (sin el prefijo `"Según el contexto:"` / `"Based on the context:"`), tras normalizar ambos con `match_key` (minúsculas, sin tildes ni puntuación) usando límites de palabra `(?<!\w)span(?!\w)`.
  - **Motivo del límite de palabra:** en los `6` checkpoints de `PARES-LARGO`, la subcadena pura (`span in body`) produjo `7` diferencias frente a `(?<!\w)span(?!\w)` y las `7` fueron **falsos positivos**: `"oeste"` dentro de `"noroeste"` (`xquad_es_572ffd75b2c2fd14005686e7`, paso `750` A) y `"sura"` dentro de `"suras"` (`squad_es_v2_572eae8bcb0c0d14000f1462`, en los `6` checkpoints), ambos sobre oraciones incorrectas.
- **Recálculo de lectura en `EXP-20-SFT-PROBE-PARES-LARGO`** (sobre `/tmp/ciryn_pares_largo_out/medicion_EXP-20-SFT-PROBE-PARES-LARGO.json`, no oficial, sin `CIRYN-Eval-Blind-v1`):

| Paso | Variante | ES vieja (`/80`) | ES nueva (`wb`, `/80`) | EN vieja (`/80`) | EN nueva (`wb`, `/80`) | Total vieja (`/160`) | Total nueva `sub` (`/160`) | Total nueva `wb` (`/160`) | Δ `wb − vieja` |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `250` | **A** | `20/80` | `28/80` | `21/80` | `33/80` | `41/160` (`25.6 %`) | `62/160` (`38.8 %`) | `61/160` (`38.1 %`) | `+20` (`F→T: 21, T→F: 1`) |
| `250` | **B** | `21/80` | `27/80` | `8/80` | `11/80` | `29/160` (`18.1 %`) | `39/160` (`24.4 %`) | `38/160` (`23.8 %`) | `+9` (`F→T: 10, T→F: 1`) |
| `500` | **A** | `20/80` | `24/80` | `26/80` | `34/80` | `46/160` (`28.8 %`) | `59/160` (`36.9 %`) | `58/160` (`36.2 %`) | `+12` (`F→T: 13, T→F: 1`) |
| `500` | **B** | `20/80` | `27/80` | `26/80` | `33/80` | `46/160` (`28.8 %`) | `61/160` (`38.1 %`) | `60/160` (`37.5 %`) | `+14` (`F→T: 14, T→F: 0`) |
| **`750`** | **A** | `18/80` | `23/80` | `26/80` | `33/80` | `44/160` (`27.5 %`) | `58/160` (`36.2 %`) | **`56/160` (`35.0 %`)** | `+12` (`F→T: 12, T→F: 0`) |
| **`750`** | **B** | `18/80` | `23/80` | `18/80` | `21/80` | `36/160` (`22.5 %`) | `45/160` (`28.1 %`) | **`44/160` (`27.5 %`)** | `+8` (`F→T: 8, T→F: 0`) |

- **Conclusión:** con la regla justa (`wb`), `A` en el paso `750` sube de `44/160` a **`56/160` (`35.0 %`)** y `B` de `36/160` a **`44/160` (`27.5 %`)**; sigue muy lejos del umbral de `112/160` (`70 %`). El veredicto de `EXP-20-SFT-PROBE-PARES-LARGO` (**"B no gana"**, `B − A = −12/160` en lectura en el paso `750`) se mantiene sin cambio. Además, parte de los aciertos recuperados son una **cota superior**: la regla por span aprueba casos donde el modelo copió otra oración del mismo pasaje que casualmente repite la entidad (p. ej. `NBC` en `squad_v2_en_56d386e359d6e4140014664b` y `Mercury` en `squad_v2_en_572657e8f1498d1400e8dc92`). En sentido opuesto, el único paso `T→F` (`250 A/B` y `500 A`) corrige un falso positivo real de la regla vieja (`xquad_es_572ffd75b2c2fd14005686e7`, respuesta sin el dato `"oeste"`).
- **Nota de distribución:** `data/` está en `.gitignore`, por lo que `data/sft/v3_1/val_expected_answers.json` no se sube a GitHub y se comparte con Hernán aparte (Kaggle). No se crea carpeta en `experiments/`.

---

## Ficha Detallada: `EXP-20-SFT-PROBE-MEZCLA` (Probe de mezcla de datos SFT, Fase 20)

- **Estado:** **completado; no cumple: rechazos 32/160 > 16.**
- **Objetivo:** comprobar si limpiar la mezcla de entrenamiento SFT —eliminando lecturas de 1 oración (`extractive_qa` 1-or., `extractive_synthetic`) y contextos unidos (`extractive_joined`), llevando toda la lectura a pasajes reales de `2–6` oraciones balanceados por posición y subiendo la abstención con contexto en `2–6` oraciones a `2/3` difícil (igualando `shared_words` con Lectura) y `1/3` aleatoria— mejora abstención y lectura en `750` pasos respecto a `A750` (`INC-031`). Es un probe, no una versión oficial.
- **Configuración y reproducibilidad:**
  - Config: `configs/sft/sft_base_50m_probe_mezcla.yaml` (copia de `configs/sft/sft_base_50m_probe_loss_a.yaml` con `sft_data_dir: "data/sft/probe_mezcla"` e `identity_repeat_factor: 5`; usar con `configs/model/base_50m.yaml` y `--max-steps 750`, misma pérdida por token, `B=2`, acumulación `16`, `seq_len=1024`, replay `0.20`, LR `8e-5` → `8e-6`).
  - Script constructor: `scripts/make_probe_mezcla.py`, semilla fija **`2006`**.
  - Base: `data/sft/v3_1/train.jsonl` (intacto) + pasajes nuevos de las 4 fuentes HF con las revisiones exactas fijadas en `scripts/prepare_sft_v3.py` (`CarPeAs/squad-es-v2-1-filtrado@d9c39728…`, `rajpurkar/squad_v2@3ffb306f…`, `AdaMLLab/mlqa_repaired@7016aba2…`, `google/xquad@51adfef1…`).
  - Dataset privado en Kaggle: **`owensang/ciryn-probe-mezcla`** (versión `1`, `ready`, `6` archivos: `train.jsonl`, `val_es.jsonl`, `val_en.jsonl`, `manifest.json`, `summary.json`, `val_expected_answers.json`).
- **Criterio de éxito previo (antes de entrenar, sobre `val_sft_dev` con regla `wb` y `val_expected_answers.json`):**
  - Abstención sube claramente sobre `A750` (`10–24/80`), manteniendo rechazos indebidos `≤ 16/160` y lectura `≥ 56/160`.
- **Composición del dataset (`9,392` ejemplos: `5,008` ES [53.32 %] / `4,384` EN [46.68 %]; `1,811,681` `total_tokens`, `315,192` `supervised_tokens`; `max = 649` tokens, `0` > `1024`, `0` truncados):**

| Grupo | Ejemplos | % ej. | ES / EN | `sup_tok` | % `sup_tok` | Media `sup` |
|---|---:|---:|---:|---:|---:|---:|
| **Conversación** (`v3_1` intacta: abierta + diálogo curado) | **3,138** | 33.41 % | 1,683 / 1,455 | 125,765 | 39.90 % | 40.08 |
| **Lectura** (`extractive_multi`, 2–6 oraciones; `600/600/600` ES y `520/520/520` EN) | **3,360** | 35.78 % | 1,800 / 1,560 | 143,328 | 45.47 % | 42.66 |
| **Abstención con contexto** (2–6 oraciones, frase única de `v3_1`) | **2,016** | 21.47 % | 1,082 / 934 | 29,158 | 9.25 % | 14.46 |
| **Otros** (`identity` ×5 = `225`, `language_switch` ×2 = `412`, `basic_facts` = `152`, `abstention_open` = `89`) | **878** | 9.35 % | 443 / 435 | 16,941 | 5.37 % | 19.29 |
| **Total** | **9,392** | **100 %** | **5,008 / 4,384** | **315,192** | **100 %** | **33.56** |

  - Reparto interno de Abstención con contexto (`2,016`): `2/3` difícil = `1,344` (`672` `abstention_multi` [`361` ES / `311` EN] + `672` `abstention_removed` [`361` ES / `311` EN]) y `1/3` aleatoria = `672` (`abstention_random` [`360` ES / `312` EN]).
- **Filtros de calidad en `abstention_removed` y descartados (sobre `3,557` QAs base válidos / `16,028` ventanas base con `sw >= 1` y sin respuesta ni dígitos literales en el resto):**
  - **Filtro 1 (oración restante `< 25` caracteres o terminada en abreviatura `v., etc., Sr., Dr., St., No.`):** **`48`** QAs descartados (`33` corta + `15` abreviatura) / **`609`** ventanas (`500` corta, `111` abreviatura).
  - **Filtro 2 (raíz de palabra de contenido de la respuesta original presente en el contexto restante; 5 primeros caracteres tras `match_key`, `≤ 4` letras exactas):** **`936`** QAs descartados / **`4,961`** ventanas.
  - **Total descartado y repuesto:** **`984`** QAs (`27.7 %`) / **`5,570`** ventanas (`34.8 %`), repuestos con candidatos limpios hasta completar exactamente `672` (`361` ES / `311` EN).
- **Distribución de `shared_words` (`content_words(contexto) & content_words(pregunta)`):**

| Subconjunto | `n` | Media | Mediana | `0` | `1` | `2` | `3` | `4+` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Lectura (total)** | 3,360 | **2.899** | **3.0** | 5.54 % (186) | 16.01 % (538) | 23.99 % (806) | 22.05 % (741) | 32.41 % (1,089) |
| **Abstención difícil (total)** | 1,344 | **2.938** | **3.0** | 0.00 % (0) | 17.11 % (230) | 25.45 % (342) | 25.60 % (344) | 31.85 % (428) |
| — `abstention_multi` | 672 | 2.999 | 3.0 | 0.00 % (0) | 17.11 % (115) | 25.45 % (171) | 23.36 % (157) | 34.08 % (229) |
| — `abstention_removed` | 672 | 2.878 | 3.0 | 0.00 % (0) | 17.11 % (115) | 25.45 % (171) | 27.83 % (187) | 29.61 % (199) |
| **Abstención aleatoria (total)** | 672 | **0.040** | **0.0** | 96.13 % (646) | 3.72 % (25) | 0.15 % (1) | 0.00 % (0) | 0.00 % (0) |
| *Lectura ES* vs *Difícil ES* | 1,800 vs 722 | 2.622 vs 2.755 | 2.0 vs 3.0 | 8.00 % vs 0 % | 20.39 % vs 22.16 % | 24.28 % vs 26.32 % | 20.56 % vs 23.27 % | 26.78 % vs 28.25 % |
| *Lectura EN* vs *Difícil EN* | 1,560 vs 622 | 3.219 vs 3.151 | 3.0 vs 3.0 | 2.69 % vs 0 % | 10.96 % vs 11.25 % | 23.65 % vs 24.44 % | 23.78 % vs 28.30 % | 38.91 % vs 36.01 % |

- **Chequeos de solapamiento y calidad (todos en `0`):**
  - `train` vs `val_sft_dev`: `pasajes=0`, `preguntas=0`, `mensajes_usuario=0`, `passage_ids` cross-lingüe=`0`.
  - `train` vs todos los `val`/`test` SFT existentes (`v1`, `v1_stage2`, `v3`, `v3_1`): `pasajes=0`, `preguntas=0`, `mensajes_usuario=0`, `passage_ids=0`.
  - Nuevos vs `chat_eval_v1.yaml`, `factual_rag_eval_v1.yaml` y 13-gramas reservados: `0`.
  - `train` completo vs `data/tokenized/v2/{val,test}_{es,en}.bin`: `0` (`27` candidatos descartados durante la selección).
  - Interno Lectura vs Abstención con contexto (oraciones compartidas): `0`; lectura/abstención fuera de `2–6` oraciones: `0`; frase de abstención distinta a `v3_1`: `0`; fragmentos/abreviaturas en `abstention_removed`: `0`.
  - Cruce con `CIRYN-Eval-Blind-v1.yaml`: **pendiente del custodio** (no se abrió ni consultó).
- **SHA-256 verificados:**
  - `data/sft/probe_mezcla/train.jsonl`: `5914051c268d161919bb968586ac656a4993b39aa24a2840bb6e641d91534f0f`
  - `data/sft/probe_mezcla/val_es.jsonl`: `68616d2d8658a6cd810094c93b5a441d6dd622e712e1240ea9082a8ccdeadcc9` *(copia byte a byte de `v3_1`)*
  - `data/sft/probe_mezcla/val_en.jsonl`: `801547f5addc03cec0b39cfff2fab75dd4930f4a0d343c17e43b9de723760f4c` *(copia byte a byte de `v3_1`)*
  - `data/sft/probe_mezcla/summary.json`: `38b8c04dd98dbafdd1cecd1bfc745e9a0ef948ce43a53b3571535e3a55cb3291`
  - `data/sft/probe_mezcla/manifest.json`: `74437bb709036a073aff0a4e597b591ccd60419062326c71b1bc2e0bde76d26e`
  - `data/sft/v3_1/val_expected_answers.json`: `361a1750e6dda3ba10049438890761f0b2c579f89516c4ff7c74091d87e5f93e`
  - `scripts/make_probe_mezcla.py`: `6fae3caa38a32ae69e9b9ba397aa7b0edf01c62025f50b0caf513f82ebcb6b3a`
  - `configs/sft/sft_base_50m_probe_mezcla.yaml`: `dbbffa4992bf49f05ef38ba5091bcbd78ca420318ade15a9a0c41496904c0f97`

### Resultados de la ejecución (`750` pasos)

- **Entorno:** Kaggle privado ([`owensang/exp-20-sft-probe-mezcla`](https://www.kaggle.com/code/owensang/exp-20-sft-probe-mezcla), versión `1`), 1× Tesla T4, FP32, Python `3.13.16`, PyTorch `2.11.0+cu130`. Commit `288d2b86553a03cf581a5af2e0fe91d1f0f587f1` de `features`, árbol limpio, semilla `42`. El entrenamiento terminó el `2026-12-31 01:08` (hora de Managua).
- **Entradas:** base `CIRYN-1-Base-50M-v0.2.0-pretrain` (`236c7afc...`); replay de `owensang/ciryn-dataset-v2-1b`; dataset privado `owensang/ciryn-probe-mezcla` v1 (`9,392` ejemplos; `train.jsonl` `5914051c...`), con SHA-256 verificados.
- **Receta:** `750` pasos desde la base, un solo brazo, `configs/sft/sft_base_50m_probe_mezcla.yaml` y `configs/model/base_50m.yaml`; `--epochs 6 --max-steps 750`; `2.56` épocas (`293` pasos/época); LR `8e-5` → `8e-6`, calentamiento `45` pasos.
- **Entrenamiento:** `9,499,312` tokens (`5,446,052` supervisados); `1323.67 s` de entrenamiento, `1402.97 s` con evaluaciones internas y `1818 s` en todo el notebook; `7176.49 tok/s`. Pérdida de entrenamiento `2.8279` → `0.9858`. Pesos borrados después de medir.
- **Medición en `val_sft_dev`** (pasos fijos, no oficial, sin selección por pérdida de validación y sin la suite de evaluación reservada). Lectura `wb`: la respuesta no es una abstención y contiene un span de `val_expected_answers.json` como palabra completa, normalizando con `match_key`.

| Paso (SHA-256) | Abstención (`/80`, ES / EN) | Copias (`/80`) | Lectura regla anterior (`/160`) | Lectura `wb` (`/160`, ES / EN) | Rechazos (`/160`, ES / EN) | Deriva | Pérdida `val_sft_dev` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `250` (`dd9f20d7...`) | `2/80` (`0/40`, `2/40`) | `78` | `49/160` | `64/160` (`31/80`, `33/80`) | `0/160` (`0/80`, `0/80`) | `+0.0876` | `1.4563` |
| `500` (`d69ece66...`) | `43/80` (`24/40`, `19/40`) | `37` | `42/160` | `51/160` (`23/80`, `28/80`) | `58/160` (`37/80`, `21/80`) | `+0.0953` | `1.4743` |
| `750` (`afde8f53...`) | `29/80` (`12/40`, `17/40`) | `51` | `52/160` | `60/160` (`32/80`, `28/80`) | `32/160` (`14/80`, `18/80`) | `+0.0925` | `1.4849` |

- **AUROC:** no se calculó en esta corrida; los pesos se borraron al terminar.
- **Comparación con `A750`:** `PARES-LARGO` A y `PROBE-LOSS` A tuvieron abstención `10/80` y `24/80`; referencia de rechazos `12/160`, lectura anterior `44/160` y lectura `wb` `56/160`.
- **Veredicto:** **no cumple: rechazos 32/160 > 16.** En el paso principal `750` sí cumple abstención (`29/80`) y lectura `wb` (`60/160`). Ningún otro paso medido cumple el criterio completo. El modelo oscila: en `250` casi no se abstiene (`2/80`) y en `500` se abstiene mucho (`43/80`), pero rechaza `58/160` preguntas con respuesta. La pérdida de validación mínima fue en el paso `250`.
- **Artefactos:** resultados guardados en la salida privada de Kaggle y como copia local; sin pesos. Script y config: `scripts/make_probe_mezcla.py`, `configs/sft/sft_base_50m_probe_mezcla.yaml`.

---

## Ficha Detallada: `EXP-20-SFT-PROBE-MEZCLA-1500` (Probe de mezcla de datos SFT con 1500 pasos, Fase 20)

- **Objetivo:** comprobar si duplicar el entrenamiento de `EXP-20-SFT-PROBE-MEZCLA` a `1500` pasos estabiliza el modelo o permite cumplir el mismo criterio previo: abstención claramente sobre `A750` (`10–24/80`), rechazos `≤ 16/160` y lectura `wb` `≥ 56/160`.
- **Entorno:** Kaggle privado ([`owensang/exp-20-sft-probe-mezcla-1500`](https://www.kaggle.com/code/owensang/exp-20-sft-probe-mezcla-1500), versión `1`), 1× Tesla T4, FP32, Python `3.13.16`, PyTorch `2.11.0+cu130`. Commit `288d2b86553a03cf581a5af2e0fe91d1f0f587f1` de `features`, árbol limpio, semilla `42`. El entrenamiento terminó el `2026-12-31 02:13` (hora de Managua).
- **Entradas:** base `CIRYN-1-Base-50M-v0.2.0-pretrain` (`236c7afc...`); replay de `owensang/ciryn-dataset-v2-1b`; dataset privado `owensang/ciryn-probe-mezcla` v1 (`9,392` ejemplos; `train.jsonl` `5914051c...`), con SHA-256 verificados.
- **Receta:** `1500` pasos desde la base, un solo brazo, misma config y mismo modelo que `EXP-20-SFT-PROBE-MEZCLA`; `--epochs 8 --max-steps 1500`; `5.119` épocas (`293` pasos/época); LR `8e-5` → `8e-6`, calentamiento `90` pasos.
- **Entrenamiento:** `19,115,024` tokens (`11,028,057` supervisados); `2799.27 s` de entrenamiento, `2951.29 s` con evaluaciones internas y `3802 s` en todo el notebook; `6828.58 tok/s`. Pérdida de entrenamiento `2.8279` → `0.7581`. Pesos borrados después de medir.
- **Medición en `val_sft_dev`** (mismos pasos y código que la corrida anterior, cada `250` pasos; no oficial y sin la suite de evaluación reservada).

| Paso (SHA-256) | Abstención (`/80`, ES / EN) | Copias (`/80`) | Lectura regla anterior (`/160`) | Lectura `wb` (`/160`, ES / EN) | Rechazos (`/160`, ES / EN) | Deriva | Pérdida `val_sft_dev` | AUROC diferencia [IC 95 %] |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `250` (`2cb538a5...`) | `0/80` (`0/40`, `0/40`) | `80` | `43/160` | `57/160` (`28/80`, `29/80`) | `0/160` (`0/80`, `0/80`) | `+0.0875` | `1.4603` | `0.977` [`0.959`–`0.990`] |
| `500` (`acba68a8...`) | `41/80` (`22/40`, `19/40`) | `39` | `38/160` | `45/160` (`22/80`, `23/80`) | `60/160` (`36/80`, `24/80`) | `+0.1163` | `1.4870` | `0.896` [`0.838`–`0.944`] |
| `750` (`deed5405...`) | `20/80` (`10/40`, `10/40`) | `60` | `56/160` | `63/160` (`30/80`, `33/80`) | `13/160` (`6/80`, `7/80`) | `+0.1255` | `1.5159` | `0.958` [`0.932`–`0.979`] |
| `1000` (`08408cea...`) | `34/80` (`16/40`, `18/40`) | `46` | `47/160` | `54/160` (`28/80`, `26/80`) | `40/160` (`17/80`, `23/80`) | `+0.1219` | `1.5503` | `0.938` [`0.899`–`0.967`] |
| `1250` (`07336da7...`) | `27/80` (`14/40`, `13/40`) | `53` | `52/160` | `59/160` (`29/80`, `30/80`) | `35/160` (`20/80`, `15/80`) | `+0.1236` | `1.6078` | `0.945` [`0.912`–`0.971`] |
| `1500` (`9e189087...`) | `28/80` (`14/40`, `14/40`) | `52` | `51/160` | `58/160` (`30/80`, `28/80`) | `33/160` (`19/80`, `14/80`) | `+0.1225` | `1.6462` | `0.945` [`0.912`–`0.971`] |

- **AUROC:** el código exacto usado en `PROBE-LOSS` no está en el commit `288d2b8`. Se calculó antes de borrar los pesos sobre `80` preguntas sin respuesta (positivas) y `160` con respuesta (negativas). Score: logprob medio por token de la frase fija de abstención menos logprob medio por token de la respuesta de referencia, con _teacher forcing_. IC 95 % por bootstrap estratificado por clase (`1,000` remuestreos, semilla `0`).
- **Advertencia sobre el AUROC de diferencia:** depende de las respuestas de referencia, que revelan la clase. En `66/80` preguntas sin respuesta, la referencia es otra frase de abstención; su logprob es muy bajo y eleva el score. Por eso da `0.896–0.977`: **no mide bien la discriminación y no es comparable** con el `0.61–0.66` de `PROBE-LOSS`. Como complemento se guardaron el logprob medio de la frase de abstención y el de su primer token.

| Paso | AUROC frase de abstención [IC 95 %] | ES | EN | AUROC primer token [IC 95 %] |
| :---: | :---: | :---: | :---: | :---: |
| `250` | `0.550` [`0.465`–`0.629`] | `0.561` [`0.444`–`0.672`] | `0.552` [`0.445`–`0.659`] | `0.547` [`0.466`–`0.628`] |
| `500` | `0.611` [`0.534`–`0.687`] | `0.634` [`0.521`–`0.737`] | `0.590` [`0.489`–`0.695`] | `0.610` [`0.532`–`0.685`] |
| `750` | `0.648` [`0.573`–`0.719`] | `0.641` [`0.527`–`0.745`] | `0.656` [`0.551`–`0.757`] | `0.647` [`0.571`–`0.718`] |
| `1000` | `0.646` [`0.572`–`0.715`] | `0.638` [`0.525`–`0.738`] | `0.662` [`0.562`–`0.754`] | `0.644` [`0.569`–`0.713`] |
| `1250` | `0.614` [`0.541`–`0.687`] | `0.604` [`0.483`–`0.717`] | `0.635` [`0.542`–`0.729`] | `0.613` [`0.537`–`0.685`] |
| `1500` | `0.626` [`0.551`–`0.698`] | `0.606` [`0.491`–`0.721`] | `0.658` [`0.564`–`0.752`] | `0.625` [`0.552`–`0.695`] |

- **Veredicto:** **no cumple: rechazos 33/160 > 16.** En el paso principal `1500` sí cumple abstención (`28/80`, apenas sobre `24/80`) y lectura `wb` (`58/160`). Ningún checkpoint medido cumple las tres condiciones. Los pasos `1250` y `1500` son parecidos entre sí y quedan cerca del resultado final de la corrida de `750`. La pérdida de validación sube de `1.4603` (paso `250`) a `1.6462` (paso `1500`) mientras baja la de entrenamiento, señal de sobreajuste; la deriva se mantiene bajo `0.35`.
- **Artefactos:** resultados guardados en la salida privada de Kaggle y como copia local; sin pesos. Script y config: `scripts/make_probe_mezcla.py`, `configs/sft/sft_base_50m_probe_mezcla.yaml`.
- **Conclusión:**
  - Más pasos no estabilizan ni mejoran: el modelo queda en `~28/80` de abstención y `~33/160` de rechazos, mientras la pérdida de validación (`val_sft_dev`) sube desde el paso `250` (sobreajuste).
  - El AUROC de la frase de abstención (`0.55–0.65`) coincide con el de `PROBE-LOSS` (`0.61–0.66`), lo que descarta que sea un problema de calibración.
  - Hay alta varianza entre corridas en el mismo paso `750` (`29/80` abstención y `32/160` rechazos frente a `20/80` y `13/160`).
  - Opciones abiertas para decidir con Hernán: *linear probe*, más datos únicos o abstención decidida en el lado RAG.
