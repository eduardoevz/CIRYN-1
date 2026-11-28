# ESPECIFICACIÓN DEL TOKENIZADOR — `CIRYN-Tok-v1`
## Documento Obligatorio #6 — `Documentacion/01_Arquitectura/`

- **Nombre y versión:** `CIRYN-Tok-v1` (`1.0.0`, congelado)
- **Fase de creación:** Fase 02 (2026-11-28)
- **Experimento de origen:** `EXP-02-20261128-001`
- **Artefacto congelado:** `artifacts/tokenizer/ciryn_tok_v1/` (respaldo externo en Google Drive `CIRYN-1-Backups/01_Tokenizer/`)
- **Gobernanza:** `ADR-002` (aprobada y validada empíricamente)

---

## 1. Arquitectura del Tokenizador

- **Algoritmo:** **Byte-Level BPE** (Hugging Face `tokenizers 0.23.3`, motor Rust), entrenado 100% desde cero sobre muestra bilingüe propia/abierta (`60.026 MB`, `54.98% ES / 45.02% EN`), sin vocabularios preentrenados de terceros.
- **Tamaño de vocabulario exacto:** **`16,384`** (`2^14`), potencia de 2 alineada para cómputo SIMD AVX-512 y totalmente representable en **`np.uint16`** (`0..65535`, 2 bytes por token).
- **Normalización:** Unicode **`NFC`** (compone secuencias acentuadas descompuestas como `a` + `\u0301` en `á`; conserva mayúsculas, tildes, diéresis y `ñ`).
- **Pre-tokenización:** Secuencia de:
  1. `Split(Regex, behavior="isolated")` con regex Unicode consciente de español/inglés y agrupación numérica de 1–3 dígitos:
     `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
  2. `ByteLevel(add_prefix_space=False, use_regex=False)` sobre el alfabeto completo de 256 bytes (`ByteLevel.alphabet()`).
- **Post-procesador y Decodificador:** `ByteLevel(trim_offsets=False)` / `ByteLevelDecoder()`, garantizando reversibilidad exacta (lossless) tras NFC y **`0` tokens `[UNK]`** sobre cualquier cadena UTF-8 válida.

---

## 2. Contrato Inmutable de Tokens Especiales (`IDs 0..15`)

| ID | Token | Tipo | Uso en CIRYN-1 |
| :-: | :--- | :---: | :--- |
| `0` | `<\|pad\|>` | Especial | Relleno de secuencias (enmascarado con `ignore_index=-100`) |
| `1` | `<\|bos\|>` | Especial | Inicio opcional de secuencia |
| `2` | `<\|eos\|>` | Especial | Separador de documentos en pretraining y fin de secuencia |
| `3` | `<\|im_start\|>` | Especial | Inicio de turno en formato `CIRYN ChatML v1` |
| `4` | `<\|im_end\|>` | Especial | Fin de turno conversacional (parada principal en inferencia) |
| `5` | `<\|system\|>` | Especial | Rol de mensaje de sistema |
| `6` | `<\|user\|>` | Especial | Rol de mensaje de usuario |
| `7` | `<\|assistant\|>` | Especial | Rol de respuesta del asistente |
| `8..15` | `<\|reserved_0\|>` .. `<\|reserved_7\|>` | Especial | 8 slots reservados para futuras capacidades sin romper compatibilidad |

- **IDs `16..271`:** 256 símbolos del alfabeto base ByteLevel.
- **IDs `272..16383`:** 16,112 fusiones BPE aprendidas.

---

## 3. Resultados Medidos y Comparativa Empírica (`EXP-02-20261128-001`)

Evaluación sobre conjunto *held-out* disjunto (`497` docs ES = `2.022 MB`, `343` docs EN = `2.031 MB`, **`0` solapamiento SHA-256** con entrenamiento) + suite multilingüe de `210` casos complejos:

| Métrica medida | **`CIRYN-Tok-v1` (Byte-Level BPE 16K)** | Candidato Unigram 16K (`Metaspace`) | Criterio Fase 02 |
| :--- | :---: | :---: | :---: |
| **Tiempo de entrenamiento (CPU)** | **`10.15 s`** | `183.53 s` (18× más lento) | — |
| **Tamaño vocabulario** | **`16,384`** | `16,384` | `== 16,384` |
| **Tamaño `tokenizer.json`** | **`490,916` bytes** (`479.4 KB`) | N/A (descartado) | — |
| **Fertilidad Español (`eval_es`)** | **`1.5304` tok/palabra** | `1.4986` tok/palabra | Medido |
| **Fertilidad Inglés (`eval_en`)** | **`1.5983` tok/palabra** | `1.5472` tok/palabra | Medido |
| **Compresión ES (`eval_es`)** | **`4.0926` bytes/token** | `4.1795` bytes/token | Medido |
| **Compresión EN (`eval_en`)** | **`3.9184` bytes/token** | `4.0478` bytes/token | Medido |
| **Ratio $\text{fert}_{ES} / \text{fert}_{EN}$** | **`0.9575`** (ES más eficiente que EN) | `0.9686` | **`<= 1.15`** (Cumplido) |
| **Tokens `<\|unk\|>` en `eval_es` / `eval_en`** | **`0` / `0`** | `19` / `19` | **`0`** (Cumplido) |
| **Round-trip suite (`210` casos NFC)** | **`210 / 210` (`100.00%`)** | `208 / 210` (`99.05%`) | **`100.0%`** (Cumplido) |
| **Atomicidad tokens especiales (`0..15`)** | **`Sí` (`0` errores)** | `Sí` | **`Sí`** (Cumplido) |

**Conclusión técnica:** Aunque Unigram obtiene ~2.1% menos tokens/palabra en prosa estándar, introduce `<|unk|>` reales (38 en *held-out* y destrucción de emojis), pierde espacios iniciales en `MetaspaceDecoder` y tarda 18× más en entrenar. **`CIRYN-Tok-v1` (Byte-Level BPE)** garantiza fidelidad 100% lossless, cero `[UNK]` y eficiencia prioritaria en español (`ratio = 0.9575`), validando empíricamente `ADR-002`.

---

## 4. Integridad y Verificación (SHA-256)

- `tokenizer.json`: `7ae9dbf6ac511e3b4a996cd05419a745a6873f77d6a3cf504deb95ba9c80ca29`
- `tokenizer_meta.json`: `cc640732cfd422a444f17da5b172eb2af8daca8cf196f0f7f3ea44d5bb2370e3`
- Carga segura en código: `CIRYNTokenizer.from_dir(Path("artifacts/tokenizer/ciryn_tok_v1"), verify_checksum=True)` valida ambos hashes en cada carga y rechaza cualquier alteración.
