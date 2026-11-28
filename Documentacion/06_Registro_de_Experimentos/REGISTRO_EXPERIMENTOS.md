# REGISTRO MAESTRO DE EXPERIMENTOS — CIRYN-1
## Documento Obligatorio #19 — `Documentacion/06_Registro_de_Experimentos/`

Registro auditable y reproducible conforme a la **Regla 9**. Cada corrida significativa recibe un identificador inmutable `EXP-<FASE>-<YYYYMMDD>-<NNN>` respaldado en `experiments/<EXP-ID>/`.

---

## Tabla Comparativa de Experimentos

| EXP-ID | Fecha | Fase | Commit | Tipo | Artefacto / Modelo | Dataset | Tiempo medido | Métricas clave | Estado |
| :--- | :---: | :-: | :---: | :--- | :--- | :--- | :---: | :--- | :--- |
| **`EXP-02-20261128-001`** | 2026-11-28 | 02 | `073f3ac` | Tokenizador BPE vs Unigram | `CIRYN-Tok-v1` (Byte-Level BPE `16,384`) | Muestra 60.03 MB (54.98% ES / 45.02% EN) + 4.05 MB eval | `10.15 s` BPE (`183.53 s` Unigram) | BPE: fert ES=`1.5304`, EN=`1.5983`, ratio=`0.9575`, `0 UNK`, RT=`100.0%` | **Exitoso y congelado** |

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
