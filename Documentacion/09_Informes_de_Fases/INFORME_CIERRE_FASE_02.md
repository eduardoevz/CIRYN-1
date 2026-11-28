# INFORME DE CIERRE — FASE 02: TOKENIZER PROPIO (`CIRYN-Tok-v1`)
## CIRYN-1 — `Documentacion/09_Informes_de_Fases/`

- **Fecha:** 2026-11-28
- **Fase:** Fase 02 — Diseño, Entrenamiento y Validación del Tokenizador Propio (`CIRYN-Tok-v1`)
- **Experimento oficial:** `EXP-02-20261128-001`
- **Artefacto congelado:** `artifacts/tokenizer/ciryn_tok_v1/` (`tokenizer.json`, `tokenizer_meta.json`, `checksums.json`)
- **Respaldo externo (Regla 18):** Google Drive `CIRYN-1-Backups/01_Tokenizer/` (5 archivos verificados)
- **Estado de la fase:** **TERMINADA, VERIFICADA, RESPALDADA Y SINCRONIZADA EN GITHUB — PENDIENTE DE APROBACIÓN HUMANA PARA FASE 03 (Regla 5)**

---

## Parte A — Registro Obligatorio de Fase (18 puntos, Regla 1)

### 1. Objetivos establecidos
1. Instalar el stack de tokenización/ingesta (`--extra tokenizer --extra data`) en Python 3.11 desde wheels binarios Windows.
2. Recolectar mediante streaming una muestra balanceada y licenciada de `60 MB` (`55% ES / 45% EN`) más `4 MB` *held-out* disjuntos con filtrado `fast-langdetect`.
3. Implementar `src/ciryn/tokenizer/`, `scripts/train_tokenizer.py` y `tests/test_tokenizer.py`.
4. Entrenar desde cero y congelar `CIRYN-Tok-v1` (Byte-Level BPE, `V=16,384`, NFC, IDs `0..15` ChatML, `0 [UNK]`, 100% round-trip).
5. Ejecutar la comparativa empírica opcional Act. 2.5 contra Unigram 16K sobre la misma muestra.
6. Respaldar los artefactos en Google Drive (`01_Tokenizer/`), producir el Documento Obligatorio #6 y el Registro de Experimentos (#19), y sincronizar con GitHub.

### 2. Actividades planificadas
- Act. 2.1 (Muestra ES/EN + manifiesto de licencias), Act. 2.2 (Módulo `ciryn.tokenizer` + esquemas config), Act. 2.3 (Entrenamiento y congelado `CIRYN-Tok-v1`), Act. 2.4 (Evaluación lingüística y suite `pytest`), Act. 2.5 (Comparativa empírica BPE vs Unigram 16K — aprobada por el usuario), respaldo Google Drive y cierre Regla 19.

### 3. Actividades realizadas (con evidencia verificada)
- **Instalación de wheels Windows:** `uv sync --python 3.11 --extra dev --extra tokenizer --extra data` instaló 36 paquetes en `1.41 s` (`tokenizers==0.23.3`, `datasets==4.8.5`, `pyarrow==21.0.0`, `fast-langdetect==0.3.2`, `datasketch==1.10.0`), cero compilación local.
- **Muestra streaming (`39.34 s`):** `60.026 MB` train (`12,995` docs: `54.98% ES` / `45.02% EN`) + `4.053 MB` eval (`840` docs: `497` ES / `343` EN), **`0` solapamiento exacto SHA-256**, `131` documentos fuera de idioma descartados por `fast-langdetect`.
- **Entrenamiento `CIRYN-Tok-v1` (`10.15 s`):** Byte-Level BPE `V=16,384` congelado (`tokenizer.json` = `490,916` B, SHA-256 `7ae9dbf6ac511e3b4a996cd05419a745a6873f77d6a3cf504deb95ba9c80ca29`).
- **Comparativa Unigram 16K (`183.53 s`):** Ejecutada sobre la misma muestra de 60 MB y evaluada sobre los mismos `840` documentos *held-out* + suite de `210` casos.
- **Respaldo externo verificado:** 5 archivos subidos y comprobados mediante `gdrive readonly ls` en `CIRYN-1-Backups/01_Tokenizer/`.
- **Documentación producida:** `ESPECIFICACION_TOKENIZADOR.md` (#6), `MANIFIESTO_MUESTRA_TOKENIZER_V1.md`, `REGISTRO_EXPERIMENTOS.md` (#19), `REGISTRO_INCIDENCIAS_FASE_02.md`, actualización de `PLAN_DE_PRUEBAS.md`, `ADRS_FASE_00.md`, `CHANGELOG_Y_VERSIONADO.md`, `AGENTS.md` y este informe.

### 4. Actividades que no se realizaron
- Ninguna actividad planificada quedó pendiente; tanto las tareas obligatorias como la comparativa opcional Act. 2.5 se ejecutaron por completo.

### 5. Funcionalidades implementadas
- Esquemas Pydantic `TokenizerSourceConfig` y `TokenizerConfig` + `configs/tokenizer/bpe_16k_es_en.yaml`.
- `ciryn.tokenizer.sample` (streaming determinista HF, normalización NFC, filtrado `fast-langdetect`, deduplicación SHA-256, verificación de 0 solapamiento y manifiesto).
- `ciryn.tokenizer.trainer` (Byte-Level BPE, baseline Unigram, verificación de IDs `0..15`, guardado atómico con SHA-256).
- `ciryn.tokenizer.wrapper.CIRYNTokenizer` (carga con validación SHA-256, `encode`/`encode_batch`/`decode` y `format_chat` en `CIRYN ChatML v1`).
- `ciryn.tokenizer.metrics` (fertilidad/compresión ES/EN, tasa UNK, suite multilingüe de 210 casos round-trip y atomicidad ChatML).
- CLI reproducible `scripts/train_tokenizer.py`.

### 6. Cambios realizados
- Creación de `configs/tokenizer/`, `src/ciryn/tokenizer/*`, `scripts/train_tokenizer.py`, `tests/test_tokenizer.py`, `artifacts/tokenizer/ciryn_tok_v1/*`, `experiments/EXP-02-20261128-001/*`, excepción precisa en `.gitignore` y documentación de Fase 02.

### 7. Problemas y errores encontrados
Registrados íntegramente en [REGISTRO_INCIDENCIAS_FASE_02.md](../07_Registro_de_Incidencias/REGISTRO_INCIDENCIAS_FASE_02.md):
- `INC-006`: Advertencias repetitivas en stderr de `fast-langdetect 0.3.2` por pasar fragmentos de `1,000` chars.
- `INC-007`: Regla `*token*.json` en `.gitignore` bloqueó inicialmente `tokenizer.json` y `tokenizer_meta.json` al hacer commit.
- Errores menores de formato (`5` líneas >100 chars en `ruff` y `1` verificación `None` en `mypy`) corregidos antes de entrenar.

### 8. Causas de los problemas
- Umbral interno de longitud de `fast-langdetect` (`INC-006`) y patrón global `*token*.json` en `.gitignore` (`INC-007`).

### 9. Soluciones aplicadas
- Reducción de ventana de detección de idioma a `300` chars en `sample.py` (`INC-006`).
- Whitelist explícita `!artifacts/tokenizer/**/tokenizer.json` y `!artifacts/tokenizer/**/tokenizer_meta.json` en `.gitignore` + prueba de regresión en `tests/test_environment.py` (`INC-007`).

### 10. Problemas que permanecen sin resolver
- Ninguno. Todas las incidencias de Fase 02 fueron resueltas y verificadas. *(Nota: existe un cambio de espaciado de tablas en `Fases de implementacion/00_Plan_Maestro/PLAN_MAESTRO_CIRYN_1.md` producto del formateador del editor local; se mantuvo sin alterar ni incluir en commits de Fase 02 por Regla 2).*

### 11. Pruebas ejecutadas
1. `uv run pytest -v` (tras corrección `INC-007`): **22/22 pruebas aprobadas** (`test_config.py`, `test_environment.py`, `test_tokenizer.py`, incluyendo contrato completo del artefacto congelado `CIRYN-Tok-v1`).
2. `uv run ruff check src tests scripts`: **`All checks passed!`**.
3. `uv run mypy src`: **`Success: no issues found in 19 source files`**.
4. Verificación de backup en Google Drive (`gdrive readonly ls 1cZj7HYN6rkxbMomGXMERYRNh-D2Z_1GV`): 5/5 archivos presentes.

### 12. Resultados obtenidos (medidos en `EXP-02-20261128-001`)
- **`CIRYN-Tok-v1` (Byte-Level BPE 16K):** entrenamiento `10.15 s`, RSS `1,065.0 MB`, `vocab_size=16,384`, fertilidad **`ES=1.5304`** (`4.0926` B/tok), **`EN=1.5983`** (`3.9184` B/tok), **ratio ES/EN = `0.9575`** (criterio `<= 1.15`), **`0 [UNK]`**, **`210/210 (100.0%)`** round-trip exacto, especiales ChatML atómicos `true`.
- **Comparativa Unigram 16K:** entrenamiento `183.53 s`, fertilidad `ES=1.4986 / EN=1.5472`, pero `38` tokens `<|unk|>` en *held-out* y `208/210 (99.05%)` round-trip (corrompe espacios iniciales y emojis).

### 13. Resultados esperados que no se alcanzaron
- Ninguno; todos los criterios de aceptación de Fase 02 fueron superados con holgura.

### 14. Decisiones técnicas tomadas
- Confirmación empírica de `ADR-002` (Byte-Level BPE 16K) frente a Unigram 16K con datos reales.
- Inclusión en Git del artefacto congelado compacto (`479.4 KB`) junto a su copia de respaldo en Google Drive (`01_Tokenizer/`), manteniendo la muestra cruda de `64 MB` fuera de Git (`data/`).

### 15. Desviaciones respecto al plan original
- Ninguna desviación negativa; se ejecutó la actividad opcional Act. 2.5 aprobada expresamente por la dirección humana.

### 16. Recursos utilizados
- Streaming de `~64 MB` de texto desde Hugging Face (`39.34 s`), entrenamiento CPU de `10.15 s` (BPE) + `183.53 s` (Unigram), pico RAM `1,159.1 MB` RSS (muy por debajo del límite de `3.0 GB`), espacio local `~69 MB` en `data/tokenizer_sample/` y `482 KB` en `artifacts/tokenizer/ciryn_tok_v1/`.

### 17. Conclusiones de la fase
- `CIRYN-Tok-v1` cumple todos los requisitos lingüísticos, técnicos y multilingües del proyecto, otorgando prioridad efectiva real al español (`0.9575` de fertilidad relativa frente al inglés), cero `[UNK]` y 100% compatibilidad `uint16`. Queda congelado como contrato estable para el resto de CIRYN-1.

### 18. Recomendaciones para la siguiente fase (Fase 03 — Pipeline de Datos)
- Reutilizar la ventana corta de `300` caracteres en `fast-langdetect` para logs limpios.
- Mantener el procesamiento por bloques (chunks) para conservar la RAM bajo `2.5 GB` durante la deduplicación MinHash LSH y el empaquetado `np.uint16` (~250M tokens ≈ 500 MB en disco).

---

## Parte B — Resumen de Cierre para Aprobación Humana (Regla 5)

| Elemento (Regla 5) | Estado verificado |
| :--- | :--- |
| **Qué se terminó** | Stack Fase 02 (`tokenizers`, `datasets`, `fast-langdetect`), muestra streaming 60.03 MB + 4.05 MB (54.98% ES / 45.02% EN, 0 overlap), paquete `ciryn.tokenizer`, `CIRYN-Tok-v1` congelado y verificado, comparativa Unigram 16K, respaldo Google Drive (`01_Tokenizer/`), Docs #6 y #19, actualización `AGENTS.md`. |
| **Qué quedó pendiente** | Nada pendiente de Fase 02. |
| **Qué pruebas se superaron** | `pytest -v` (22/22 incluyendo contrato congelado `CIRYN-Tok-v1` y regresión `.gitignore`), `ruff check` (`0` errores), `mypy src` (`0` errores en 19 archivos). |
| **Qué errores se encontraron** | `INC-006` (warnings `fast-langdetect` 1000 chars) e `INC-007` (`*token*.json` en `.gitignore`), ambos resueltos y probados. |
| **Qué cambios se hicieron** | Nuevo paquete `src/ciryn/tokenizer/`, `configs/tokenizer/`, `scripts/train_tokenizer.py`, `tests/test_tokenizer.py`, `artifacts/tokenizer/ciryn_tok_v1/`, `experiments/EXP-02-20261128-001/`, `.gitignore` y docs de Fase 02. |
| **Qué commits se generaron** | `73975e2` (`build`), `258d250` (`feat(config)`), `f3ac65f` (`feat(tokenizer)`), `a6806d5` (`test`), `34f9044` (`experiment`), `f90f2dd` (`docs`) + commits de corrección `INC-007` (artefactos congelados + test `.gitignore`) y de este informe de cierre. |
| **Estado de GitHub** | **Sincronizado y verificado** en `https://github.com/eduardoevz/CIRYN-1` (rama `main`, remoto verificado con `git ls-remote`). |
| **Estado de la documentación** | Actualizada al 100% (`ESPECIFICACION_TOKENIZADOR.md`, `MANIFIESTO_MUESTRA_TOKENIZER_V1.md`, `REGISTRO_EXPERIMENTOS.md`, `REGISTRO_INCIDENCIAS_FASE_02.md`, `PLAN_DE_PRUEBAS.md`, `ADRS_FASE_00.md`, `CHANGELOG`, `AGENTS.md` e informe de cierre). |
| **Cumplimiento de criterios de aceptación** | **100% cumplido** (`vocab=16,384`, `0 UNK`, `100%` round-trip, ratio `0.9575 <= 1.15`, respaldo Drive y tests verdes). |
| **Riesgos para Fase 03** | Consumo de RAM durante MinHash LSH sobre ~250M tokens (`R3.2`) y posibles interrupciones de red durante streaming extendido (`R3.1`). |

---

**Acción actual:** Ejecución detenida conforme a la **Regla 5**. Se espera confirmación y **aprobación humana explícita** para iniciar la **Fase 03 — Pipeline de Datos (`uint16 mmap`)**.
