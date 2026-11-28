# PLAN DE IMPLEMENTACIÓN — FASE 02: TOKENIZER PROPIO
## CIRYN-1 — `Fases de implementacion/02_Tokenizer/`

- **Estado:** Plan preliminar elaborado en Fase 0 (NO iniciar sin aprobación humana — Regla 5 y Regla 20)

---

## 1. Identificación y Nombre de la Fase
**FASE 02 — Diseño, Entrenamiento y Validación del Tokenizador Propio (`CIRYN-Tok-v1`).**

## 2. Objetivo General
Desarrollar, entrenar desde cero sobre datos propios licenciados y validar cuantitativamente un tokenizador **Byte-Level BPE bilingüe (55% Español / 45% Inglés)** con vocabulario $V = 16{,}384$ y tokens especiales conversacionales.

## 3. Objetivos Específicos
1. Recopilar una muestra limpia y balanceada (55% ES / 45% EN, ~50–100 MB de texto) debidamente licenciada para entrenar el vocabulario.
2. Implementar el pipeline reproducible de entrenamiento de Byte-Level BPE con Hugging Face `tokenizers` (Rust).
3. Fijar el mapa inmutable de los 16 tokens especiales (`<|pad|>`, `<|bos|>`, `<|eos|>`, roles ChatML y slots reservados).
4. Evaluar fertilidad (tokens/palabra), tasa de compresión, manejo de acentos (`áéíóúüñ¿¡`), cero `[UNK]` y round-trip lossless en ES y EN.
5. Congelar y versionar `CIRYN-Tok-v1` con checksum SHA-256 y su especificación técnica (#6).

## 4. Alcance
- **Obligatorio:** Módulo `src/ciryn/tokenizer/`, configuración `configs/tokenizer/bpe_16k_es_en.yaml`, script de entrenamiento y evaluación, artefacto versionado `tokenizer.json` + metadatos, suite de pruebas lingüísticas y `ESPECIFICACION_TOKENIZADOR.md`.
- **Opcional:** Experimento comparativo controlado contra un tokenizador Unigram LM de 16K sobre la misma muestra para confirmar empíricamente la decisión ADR-002.
- **Fuera de alcance:** Usar vocabularios de modelos preentrenados (GPT-2, Llama, Mistral, etc.) o tokenizar el corpus masivo completo de pretraining (pertenece a Fase 03).

## 5. Actividades, 6. Tareas y 7. Subtareas
- **Act. 2.1 — Preparación de muestra de entrenamiento del tokenizador (Obligatoria)**
  - **T2.1.1:** Definir manifiesto de muestra balanceada 55% ES / 45% EN (~50–100 MB) de fuentes verificadas (Wikipedia ES/EN + muestra FineWeb-2 ES / FineWeb-Edu EN).
  - **T2.1.2:** Aplicar normalización Unicode NFC y limpieza básica sin perder tildes ni mayúsculas.
- **Act. 2.2 — Implementación del módulo `ciryn.tokenizer` (Obligatoria)**
  - **T2.2.1:** Implementar constructor de modelo Byte-Level BPE (`normalizer=NFC`, pre-tokenizador Unicode + dígitos + ByteLevel, decodificador ByteLevel).
    - *ST2.2.1a:* Fijar IDs `0..15` de tokens especiales mediante configuración YAML validada.
  - **T2.2.2:** Implementar clase wrapper `CIRYNTokenizer` (`encode`, `decode`, `encode_batch`, `format_chat`, verificación de hash y versión).
- **Act. 2.3 — Entrenamiento y congelamiento de `CIRYN-Tok-v1` (Obligatoria)**
  - **T2.3.1:** Ejecutar entrenamiento reproducible (`EXP-02-...`) con semilla fija y medir tiempo y RAM.
  - **T2.3.2:** Exportar `tokenizer.json` y `tokenizer_meta.json` (hash SHA-256, tamaño de vocabulario, lista de fuentes de muestra).
- **Act. 2.4 — Evaluación lingüística y pruebas (Obligatoria)**
  - **T2.4.1:** Medir fertilidad (tokens/palabra) y compresión (bytes/token) sobre texto *held-out* ES y EN.
  - **T2.4.2:** Ejecutar suite `tests/test_tokenizer.py` (tildes, `ñ`, `¿¡`, saltos de línea, espacios múltiples, código, emojis, 0 `[UNK]`).
- **Act. 2.5 — Benchmark comparativo BPE vs Unigram (Opcional)**
  - **T2.5.1:** Entrenar candidato Unigram 16K en la misma muestra y comparar fertilidad ES/EN y fidelidad round-trip.

## 8. Dependencias
- Cierre y aprobación de **Fase 01** (entorno Python 3.11, `ciryn.config`, Git).
- Instalación del grupo de dependencias `tokenizers` (wheel precompilado Windows) y acceso a la muestra de fuentes licenciadas aprobadas.

## 9. Orden de Ejecución
`Act. 2.1 (Muestra ES/EN) → Act. 2.2 (Módulo tokenizer) → Act. 2.3 (Entrenamiento v1) → Act. 2.4 (Evaluación y tests) → Act. 2.5 (Opcional) → Documentación y cierre Regla 19`.

## 10. Tecnologías y Herramientas
Hugging Face `tokenizers` (Rust wheel), `datasets` (streaming muestra), `unicodedata` (NFC), `pytest`, `psutil`.

## 11. Archivos y Módulos Involucrados
`configs/tokenizer/bpe_16k_es_en.yaml`, `src/ciryn/tokenizer/trainer.py`, `src/ciryn/tokenizer/wrapper.py`, `src/ciryn/tokenizer/metrics.py`, `scripts/train_tokenizer.py`, `tests/test_tokenizer.py`, `Documentacion/01_Arquitectura/ESPECIFICACION_TOKENIZADOR.md`, `Documentacion/09_Informes_de_Fases/INFORME_CIERRE_FASE_02.md`.

## 12. Estrategia de Implementación
Mantener el contrato de IDs de tokens especiales como constante validada por esquema Pydantic. Entrenar primero sobre una micro-muestra (1 MB) en test automatizado y luego sobre la muestra completa (50–100 MB).

## 13. Pruebas Previstas
- `vocab_size == 16384` exacto (compatibilidad `uint16` verificada).
- Round-trip 100% idéntico en 200+ cadenas de prueba (español formal, español con tildes/diéresis/`ñ`/`¿¡`, inglés, mezcla ES/EN, números, código Python/JSON, emojis).
- Cero ocurrencias de `[UNK]` y preservación intacta de los tokens especiales ChatML (nunca divididos en subwords).
- Verificación de carga determinista y detección de corrupción por SHA-256.

## 14. Criterios de Aceptación
1. `CIRYN-Tok-v1` entrenado exclusivamente con datos licenciados propios/abiertos (sin vocabularios preentrenados).
2. `vocab_size == 16,384`, 0 `[UNK]`, 100% round-trip exacto en suite NFC.
3. Paridad lingüística razonable: relación $\text{fertilidad}_{ES} / \text{fertilidad}_{EN} \le 1.15$ (medida y documentada).
4. `pytest tests/test_tokenizer.py` 100% verde y `ESPECIFICACION_TOKENIZADOR.md` completa.

## 15. Riesgos
- **R2.1:** Fragmentación excesiva de palabras españolas con tilde si la regex de pre-tokenización es solo ASCII.
- **R2.2:** Desbalance si la muestra real contiene texto en inglés mezclado dentro de fuentes etiquetadas como español.
- **R2.3:** Cambiar el tokenizador después de Fase 3 invalida todos los binarios tokenizados y modelos.

## 16. Plan de Contingencia
- **Ante R2.1:** Ajustar regex Unicode (`\p{L}` vía `tokenizers` Rust regex) y re-entrenar en minutos antes de congelar v1.
- **Ante R2.2:** Filtrar la muestra con `fast-langdetect` antes de entrenar el tokenizador.
- **Ante R2.3:** Congelar estrictamente `CIRYN-Tok-v1` antes de pasar a Fase 03; cualquier cambio posterior requiere ADR formal y nueva versión mayor.

## 17. Entregables
Módulo `ciryn.tokenizer`, config YAML, artefacto `CIRYN-Tok-v1` (`tokenizer.json` + metadatos + hash), reporte de fertilidad ES/EN, suite `tests/test_tokenizer.py`, `ESPECIFICACION_TOKENIZADOR.md` e informe de cierre.

## 18. Condiciones para Considerar Terminada la Fase
Cumplimiento de los 13 pasos de la **Regla 19**, verificación de criterios de aceptación, sincronización en GitHub y **aprobación humana explícita** para iniciar Fase 03.
