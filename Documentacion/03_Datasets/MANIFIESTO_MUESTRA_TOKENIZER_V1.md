# MANIFIESTO DE MUESTRA Y AUDITORÍA DE LICENCIAS — TOKENIZER `CIRYN-Tok-v1` (FASE 02)
## `Documentacion/03_Datasets/` — Cumplimiento Regla 11

- **Fecha de verificación previa a descarga:** 2026-11-28
- **Propósito:** Entrenamiento y evaluación *held-out* del tokenizador propio `CIRYN-Tok-v1` (Byte-Level BPE, `V = 16,384`, 55% ES / 45% EN) y comparativa experimental Unigram 16K.
- **Política de licencias aprobada por dirección humana (2026-11-28):** Se aprueban fuentes `ODC-By 1.0`, `Apache 2.0`, `Dominio Público` y `CC BY-SA` con atribución formal documentada.
- **Almacenamiento local de la muestra cruda:** `data/tokenizer_sample/` (excluida de Git conforme a Regla 12; manifiesto ligero `sample_manifest.json` respaldado en Google Drive `CIRYN-1-Backups/01_Tokenizer/`).

---

## 1. Auditoría Previa de Fuentes (10 criterios obligatorios, Regla 11)

| Fuente | Origen (Hugging Face) | Licencia y permisos | Restricciones de redistribución | Idioma | Tamaño muestreado (Train / Eval) | Calidad y duplicados | Control PII | Adecuación |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| **FineWeb-2 (`spa_Latn`)** | `HuggingFaceFW/fineweb-2` (Common Crawl filtrado por HF) | **ODC-By 1.0** (uso comercial/investigación con atribución) | Atribución obligatoria + términos Common Crawl; no subir crudos a Git | Español (`es`) | 22.0 MB / 1.3 MB (streaming) | Alta calidad web filtrada; dedup SHA-256 exacta y filtro longitud `200..25,000` chars | Solo frecuencias subword (sin memorización de texto en el modelo); filtrado de líneas con emails/URLs densas | Columna vertebral de español natural moderno |
| **Wikipedia ES (`20231101.es`)** | `wikimedia/wikipedia` (dump oficial Wikimedia) | **CC BY-SA 3.0 + GFDL** (aprobado por dirección humana) | Atribución + ShareAlike si se redistribuyen derivados de texto | Español (`es`) | 11.0 MB / 0.7 MB (streaming) | Texto enciclopédico limpio sin wikitext; dedup SHA-256 | Contenido público enciclopédico | Vocabulario formal, acentuación y terminología en español |
| **FineWeb-Edu (`sample-10BT`)** | `HuggingFaceFW/fineweb-edu` (subconjunto educativo HF) | **ODC-By 1.0** (uso comercial/investigación con atribución) | Atribución obligatoria; no subir crudos a Git | Inglés (`en`) | 18.0 MB / 1.3 MB (streaming) | Alta densidad pedagógica; dedup SHA-256 y filtro `fast-langdetect` | Sin almacenamiento de crudos en Git; solo estadísticas subword | Columna vertebral educativa y técnica en inglés |
| **Wikipedia EN (`20231101.en`)** | `wikimedia/wikipedia` (dump oficial Wikimedia) | **CC BY-SA 3.0 + GFDL** (aprobado por dirección humana) | Atribución + ShareAlike si se redistribuyen derivados de texto | Inglés (`en`) | 9.0 MB / 0.7 MB (streaming) | Texto enciclopédico limpio; dedup SHA-256 | Contenido público enciclopédico | Equilibrio formal y terminológico en inglés |

---

## 2. Balance y Separación Anti-Contaminación

- **Balance objetivo de entrenamiento (`train`):** `33.0 MB` Español (**55.0%**) + `27.0 MB` Inglés (**45.0%**) = **`60.0 MB`** totales.
- **Balance de evaluación (*held-out*):** `2.0 MB` Español + `2.0 MB` Inglés = **`4.0 MB`** totales.
- **Anti-contaminación verificada:** Los documentos de `eval` se muestrean únicamente después de completar las cuotas de `train` y se verifica mediante tabla de hashes **SHA-256** que la intersección exacta entre documentos de `train` y `eval` sea estrictamente **`0`**.
- **Normalización y filtrado:** Cada documento se normaliza en Unicode **NFC**, se filtra por idioma real con `fast-langdetect` (umbral de confianza `>= 0.80`), y se descartan documentos menores a `200` caracteres o se recortan/filtran por encima de `25,000` caracteres para evitar que un solo documento domine el presupuesto de bytes.

---

## 3. Métricas Reales Recolectadas (`EXP-02-20261128-001`, 2026-11-28)

- **Estado:** **Ejecutada y verificada** en `39.34 s` (`train_eval_exact_overlap = 0`).
- **Resumen global:**
  - `train`: **`60.026 MB`** (`12,995` docs) — **`33.002 MB` ES (`54.98%`)** / **`27.024 MB` EN (`45.02%`)**.
  - `eval` (*held-out*): **`4.053 MB`** (`840` docs) — **`2.022 MB` ES (`497` docs)** / **`2.031 MB` EN (`343` docs)**.

| Fuente | Escaneados | Train docs (MB) | Eval docs (MB) | Desc. cortos | Desc. idioma | Desc. dup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `fineweb2_es` (`spa_Latn`) | 7,564 | 7,082 (22.001 MB) | 440 (1.313 MB) | 0 | 42 | 0 |
| `wikipedia_es` (`20231101.es`) | 1,108 | 1,009 (11.001 MB) | 57 (0.709 MB) | 6 | 36 | 0 |
| `fineweb_edu_en` (`sample-10BT`) | 4,634 | 4,295 (18.019 MB) | 293 (1.307 MB) | 0 | 46 | 0 |
| `wikipedia_en` (`20231101.en`) | 669 | 609 (9.004 MB) | 50 (0.724 MB) | 3 | 7 | 0 |

- **Hashes SHA-256 de archivos locales en `data/tokenizer_sample/` (gitignored):**
  - `train_es.jsonl`: `4df91967ed7452209fd88a79ed30533ea4f17de6ba67ea05053000e0e6d716ae` (`35,884,271` B)
  - `train_en.jsonl`: `62d289c08608889ea40b07ae6f2ba48b70ce068776afc5b9be0b9b9cdd466fb3` (`29,181,987` B)
  - `eval_es.jsonl`: `a330d568ebdd454a9e73719c26a858d989d6d0960a9e303bfb12e2e9bc402c86` (`2,198,784` B)
  - `eval_en.jsonl`: `4f13681d4ab817ce25ac19d1dd12a16254ec5d6942dc0a9b36adac3403acdffa` (`2,189,793` B)
- Manifiesto completo guardado en `experiments/EXP-02-20261128-001/sample_manifest.json` y respaldado en Google Drive (`CIRYN-1-Backups/01_Tokenizer/`).
