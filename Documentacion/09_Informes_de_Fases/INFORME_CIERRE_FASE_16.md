# INFORME DE CIERRE DE FASE 16 — PORTABILIDAD MULTI-OS, INTEGRIDAD DE ARTEFACTOS, EXTRAS OPCIONALES, CONFIGURACIÓN SFT Y CONCILIACIÓN DE MÉTRICAS

- **Proyecto:** CIRYN-1 (CIRYN Artificial Intelligence Research & Development)
- **Fase:** Fase 16 — Estabilización Multi-OS y Correcciones de Auditoría (`L1–L5`, `L13`) en rama `features`
- **Fecha de cierre parcial (verificación macOS):** 2026-12-19
- **Rama Git:** `features` *(sin `git push` todavía; `main` y Fases 00–15 preservados intactos)*
- **Estado de la fase:** **IMPLEMENTADA Y VERIFICADA EN `macOS (arm64)` · WINDOWS (`x64`) Y LINUX (`x64`) MARCADOS COMO «PENDIENTE DE VERIFICACIÓN»**
- **Evidencia experimental registrada:** [`experiments/EXP-16-MULTIOS-001/`](../../experiments/EXP-16-MULTIOS-001/summary.json)
- **Cumplimiento normativo:** 18 puntos obligatorios (Regla 1), 10 puntos de cierre para revisión humana (Regla 5), integridad de resultados (Regla 16) y proceso de cierre (Regla 19) del [Reglamento General de Desarrollo](../00_Gobierno_del_Proyecto/REGLAMENTO_GENERAL_DE_DESARROLLO.md).

---

## Parte I — Reporte de los 18 Puntos Obligatorios (Regla 1)

### 1. Objetivos establecidos
1. Garantizar que la verificación de integridad SHA-256 de archivos de texto (`.json`, `.md`, `.yaml`, `.yml`) sea independiente de finales de línea `LF`/`CRLF` entre sistemas operativos, manteniendo verificación binaria estricta en pesos y bases de datos.
2. Distinguir en `scripts/fetch_release_assets.py` entre un manifiesto desactualizado de la base Mini-RAG (`MANIFEST_STALE`, con `.zip` verificado contra `SHA256SUMS.txt`) y un archivo realmente corrupto (`CORRUPT`), usando como fuente canónica el manifiesto versionado en `experiments/EXP-15-RAG-INDEX-001/`.
3. Desacoplar las dependencias opcionales del extra `data` (`datasketch`, `datasets`, `fast-langdetect`) mediante importación diferida (`L3`) para que el entorno base de inferencia/API/tests funcione sin instalar el extra `data`.
4. Leer `identity_repeat_factor` desde la configuración YAML en `scripts/prepare_sft_v2.py`, registrarlo en el manifiesto y agregar la configuración reproducible `configs/sft/sft_small_v2_idrep3.yaml` sin reentrenar (`L4`/`L5`).
5. Conciliar las cifras publicadas en `README.md` y `Documentacion/10_Versiones_y_Cambios/MODEL_CARD_CIRYN_1.md` contra `REGISTRO_EXPERIMENTOS.md` y los reportes JSON oficiales (`EXP-02`..`EXP-15`), corrigiendo únicamente inconsistencias con cita explícita de fuente (`L13`).
6. Registrar evidencia reproducible de ejecución real en macOS (`EXP-16-MULTIOS-001`) y emitir el informe de cierre de Fase 16 conforme a la Regla 19, declarando Windows y Linux como **«pendiente de verificación»** hasta probarlos en dichos sistemas.

### 2. Actividades planificadas
- `Act. 16.1`: Verificación SHA-256 tolerante a `LF`/`CRLF` en archivos de texto (`src/ciryn/utils/integrity.py`, `.gitattributes`, cargadores/scripts y tests de regresión).
- `Act. 16.2`: Clasificación canónica de integridad de la KB Mini-RAG (`classify_kb_integrity`) en `src/ciryn/utils/integrity.py`, `scripts/fetch_release_assets.py` y `tests/test_rag.py`.
- `Act. 16.3` (`L3`): Importación diferida de dependencias del extra `data` (`src/ciryn/_optional.py`, `src/ciryn/data/*`, `src/ciryn/tokenizer/sample.py` y skips condicionales en `tests/`).
- `Act. 16.4` (`L4`/`L5`): Lectura de `identity_repeat_factor` desde YAML (`src/ciryn/data/sft_dataset.py`, `scripts/prepare_sft_v2.py`, `configs/sft/sft_small_v2_idrep3.yaml` y cobertura en `tests/test_sft.py`).
- `Act. 16.5` (`L13`): Auditoría numérica de `README.md` y `MODEL_CARD_CIRYN_1.md` frente a `REGISTRO_EXPERIMENTOS.md` y `experiments/EXP-*/summary.json`; corrección exclusiva de inconsistencias citando fuente.
- `Act. 16.6`: Descarga verificada de artefactos `v1.1.0-beta` en macOS, captura de evidencia real (`EXP-16-MULTIOS-001`: `pytest`, `ruff`, `mypy`, `ciryn-chat --once "Hola"`) y redacción de `INFORME_CIERRE_FASE_16.md`.

### 3. Actividades realizadas
**100 % de las actividades de código, documentación y verificación en macOS (`Act. 16.1` a `Act. 16.6`) fueron completadas** en la rama `features`, sin alterar ningún documento ni artefacto de las Fases 00–15.

### 4. Actividades no realizadas (pendientes de entorno)
- **Verificación en Windows (`x64`):** **pendiente de verificación** hasta ejecutar la suite (`pytest`, `ruff`, `mypy`, `ciryn-chat --once "Hola"`) en una máquina Windows.
- **Verificación en Linux (`x64`):** **pendiente de verificación** hasta ejecutar la suite (`pytest`, `ruff`, `mypy`, `ciryn-chat --once "Hola"`) en una máquina Linux.
- **Ejecución de `pytest` con extra `--extra data` instalado en macOS:** pendiente (en la corrida `EXP-16-MULTIOS-001` el entorno macOS se sincronizó sin `--extra data`, por lo que los 4 tests dependientes de `data` fueron omitidos limpiamente por diseño de `L3`).
- **`git push` remoto de la rama `features`:** detenido intencionalmente por instrucción explícita del usuario y Regla 5/19 hasta revisión humana.

### 5. Funcionalidades implementadas
- **`src/ciryn/utils/integrity.py`:**
  - `verify_file_sha256`: valida hash crudo y normalizado `LF`/`CRLF` para archivos de texto (`.json`, `.md`, `.yaml`, `.yml`), manteniendo validación estricta de bytes crudos en binarios (`.safetensors`, `.sqlite`, `.pt`, `.bin`) y rechazando cualquier corrupción real.
  - `classify_kb_integrity`: fuente única de verdad para validar `data/rag/ciryn_kb_v1.sqlite` contra el manifiesto canónico en `experiments/EXP-15-RAG-INDEX-001/`, diferenciando `OK`, `MANIFEST_STALE` (transporte `.zip` verificado contra `SHA256SUMS.txt`) y `CORRUPT`.
- **`src/ciryn/_optional.py` (`L3`):** helper `import_data_extra` para importación diferida de `datasketch`, `datasets` y `fast_langdetect` con mensaje `ImportError` claro apuntando a `uv sync --extra data`.
- **`src/ciryn/data/sft_dataset.py` y `configs/sft/sft_small_v2_idrep3.yaml` (`L4`/`L5`):** función `identity_repeat_count` leída desde YAML en `scripts/prepare_sft_v2.py`, trazada en el manifiesto del dataset SFT v2, y perfil configurable de factor 3 (no entrenado).
- **Conciliación documental (`L13`):** corrección puntual de etiquetas de experimento, deltas de perplejidad, desglose de latencias FTS5 (`KB` vs `eval`), separación de filas `chat_eval (80)` vs `resistencia (100/100)` y precisión decimal del tokenizador en `README.md` y `MODEL_CARD_CIRYN_1.md`, con citas explícitas a `EXP-02`, `EXP-07`, `EXP-08`, `EXP-09`, `EXP-11`, `EXP-14`, `EXP-15-RAG-INDEX-001` y `EXP-15-EVAL-V1_1-FINAL`.

### 6. Cambios realizados
- `4050659` — `.gitattributes`, `src/ciryn/utils/integrity.py`, `src/ciryn/tokenizer/wrapper.py`, `src/ciryn/training/checkpoint.py`, `scripts/{audit_beta_release,evaluate_anneal,evaluate_v1_1_release,merge_sft2_soup}.py`, `tests/test_tokenizer.py`.
- `3cc04ba` — `src/ciryn/utils/integrity.py`, `scripts/fetch_release_assets.py`, `tests/test_rag.py`.
- `f807817` — `src/ciryn/_optional.py`, `src/ciryn/data/{dedup,ingest,language}.py`, `src/ciryn/tokenizer/sample.py`, `tests/{test_data_pipeline,test_evaluation}.py`.
- `819ed65` — `configs/sft/sft_small_v2_idrep3.yaml`, `scripts/prepare_sft_v2.py`, `src/ciryn/data/sft_dataset.py`, `tests/test_sft.py`.
- `e31eeb9` — `README.md`, `Documentacion/10_Versiones_y_Cambios/MODEL_CARD_CIRYN_1.md`.
- Evidencia y cierre de Fase 16 — `experiments/EXP-16-MULTIOS-001/*` y `Documentacion/09_Informes_de_Fases/INFORME_CIERRE_FASE_16.md`.

### 7. Problemas y errores encontrados
1. **Desajuste `LF`/`CRLF` en hashes de archivos de texto (resuelto en `4050659`):** `checksums.json` grabado desde checkouts Windows (`CRLF`) fallaba en checkouts `LF` (macOS/Linux).
2. **Falso diagnóstico de corrupción en KB Mini-RAG (resuelto en `3cc04ba`):** `fetch_release_assets.py` no distinguía entre manifiesto desactualizado y archivo corrupto; en la ejecución real en macOS de `fetch_release_assets.py --tag v1.1.0-beta` el nuevo aviso `[AVISO] Manifiesto de la KB desactualizado: el .zip verificó contra SHA256SUMS, el archivo NO está corrupto.` operó correctamente (`17,211,392 B OK`).
3. **Fallo de colección `pytest` sin `--extra data` (resuelto en `f807817`):** importaciones en nivel superior de `datasketch`, `datasets` y `fast_langdetect` rompían la recolección de toda la suite.
4. **Factor de repetición de identidad fijo en código (resuelto en `819ed65`):** `prepare_sft_v2.py` ignoraba el factor desde YAML y no lo registraba en el manifiesto.
5. **Inconsistencias de atribución/mezcla de métricas en `README.md` y `MODEL_CARD_CIRYN_1.md` (`L13`, resuelto en `e31eeb9`):**
   - `README.md` L31 reportaba `-5.3 puntos PPL` (correspondiente a la media geométrica en `EXP-14`: `65.14 → 59.81`) mientras la tabla en L90 mostraba `60.60 / 68.14` (`EXP-11`, cuya diferencia real es `-4.49` ES / `-4.39` EN).
   - `README.md` L81 titulaba la columna `v1.0.0-beta (Fase 11)` conteniendo métricas de `EXP-15` bajo decodificación Fase 12 (`im_end 96.25 %`, `rep-2 4.20 %` vs `92.50 %` / `2.96 %` en `EXP-11`), y L86 mostraba `0.0 %` en `v0.5.0-alpha` para `language_switch_strict (10)` cuando provenía de `chat_sw` en `EXP-08`.
   - `README.md` L92 reportaba únicamente `3.52 ms` (`EXP-15-RAG-INDEX-001`) omitiendo `6.24 ms` (`EXP-15-EVAL-V1_1-FINAL`), y L58 truncaba `ratio 0.9575` a `0.957`.
   - `MODEL_CARD_CIRYN_1.md` L44 atribuía a `EXP-07` métricas de `CIRYN-Eval-Chat-v1` que provienen de `EXP-08`; L57 mezclaba cuatro benchmarks distintos en la fila `100/100` (`143.8` KV-cache `EXP-07`, `123.0` chat `EXP-11`, `105.7` chat RAG OFF `EXP-15`, y `117.94` `stability_100` `EXP-15`); y L58 listaba `448.8 MB` de proceso Python (`EXP-07`) en la fila `RAM combinada E2E (FastAPI + Web Studio)`.
6. **Artefactos de release no presentes inicialmente en el checkout limpio de macOS:** `uv run ciryn-chat --once "Hola"` arrojó `FileNotFoundError` antes de descargar `v1.1.0-beta`; se resolvió ejecutando el procedimiento oficial `uv run python scripts/fetch_release_assets.py --tag v1.1.0-beta`.

### 8. Causas de los problemas
- Diferencias de normalización `CRLF`/`LF` entre Windows y sistemas POSIX.
- Acoplamiento de importaciones opcionales en el nivel superior de módulos importados durante la recolección de tests.
- Resúmenes editoriales posteriores a Fase 15 que combinaron valores de distintas corridas (`EXP-07`, `EXP-08`, `EXP-09`, `EXP-11`, `EXP-14`, `EXP-15`) en una misma fila o columna sin anotar el experimento de origen.

### 9. Soluciones aplicadas
- Implementación de `src/ciryn/utils/integrity.py`, `src/ciryn/_optional.py`, `identity_repeat_count`, `.gitattributes` y sus pruebas de regresión dedicadas.
- Conciliación exacta de `README.md` y `MODEL_CARD_CIRYN_1.md` contra `REGISTRO_EXPERIMENTOS.md` y los JSON de `experiments/EXP-*/summary.json`, sin inventar ninguna métrica y citando cada experimento fuente.
- Ejecución de descarga verificada de `v1.1.0-beta` y captura automatizada de evidencia real en `experiments/EXP-16-MULTIOS-001/`.

### 10. Problemas sin resolver
- **Verificación pendiente en Windows y Linux:** la matriz multi-OS solo cuenta actualmente con evidencia verificada en **`macOS arm64`**; **`Windows x64`** y **`Linux x64`** permanecen marcados explícitamente como **«pendiente de verificación»**.
- **Nota menor observada en salida de `ciryn-chat` (Regla 16):** en la respuesta real sin editar a `"Hola"` (`¡Hola! Soy CIRYN-1, tu asistente experimental local desarrollado por CIRYS. ¿En qué puedo ayudarte?`), el modelo de `10.62M` parámetros cometió la errata léxica `"CIRYS"` (comportamiento estocástico propio del checkpoint congelado `v1.1.0-beta`, sin cambios de pesos en Fase 16).
- **Nota de `mypy`:** `pyproject.toml: note: unused section(s): module = ['datasketch', 'fast_langdetect']` al ejecutarse sin `--extra data` (`0` errores en 58 archivos).

### 11. Pruebas ejecutadas (`EXP-16-MULTIOS-001` — macOS `arm64`, commit `e31eeb9`)
Todas las pruebas se ejecutaron sobre **`macOS-27.3-arm64-arm-64bit`**, `Python 3.11.18`, `torch 2.9.1` (`4` hilos CPU, `cuda=false`, `mps=false`, `10` núcleos, `16.0 GB` RAM):

| Verificación | Comando | Resultado medido (`macOS arm64`) | Duración | Evidencia |
| :--- | :--- | :--- | :---: | :--- |
| **Suite `pytest`** | `uv run pytest -v` | **`91 passed, 4 skipped`** (`0` fallos; 4 skips por ausencia de extra `data` — `L3`) | `4.433 s` | [`pytest_macos.txt`](../../experiments/EXP-16-MULTIOS-001/pytest_macos.txt) |
| **Linter `ruff`** | `uv run ruff check src tests scripts` | **`All checks passed!`** (`exit_code = 0`) | `0.045 s` | [`ruff_macos.txt`](../../experiments/EXP-16-MULTIOS-001/ruff_macos.txt) |
| **Tipado `mypy`** | `uv run mypy src` | **`Success: no issues found in 58 source files`** (`exit_code = 0`) | `0.286 s` | [`mypy_macos.txt`](../../experiments/EXP-16-MULTIOS-001/mypy_macos.txt) |
| **Inferencia CLI** | `uv run ciryn-chat --once "Hola"` | **`exit_code = 0`**, `finish=im_end`, `prompt=56 tok`, `gen=31 tok`, **`TTFT=4.3 ms`**, **`588.4 tok/s`** | `0.810 s` | [`ciryn_chat_once_macos.txt`](../../experiments/EXP-16-MULTIOS-001/ciryn_chat_once_macos.txt) |

**Matriz de verificación multiplataforma (Regla 16):**

| Plataforma | Estado de verificación | Evidencia |
| :--- | :---: | :--- |
| **macOS (`arm64`)** | **Verificado (`4/4` PASS)** | `experiments/EXP-16-MULTIOS-001/summary.json` |
| **Windows (`x64`)** | **Pendiente de verificación** | Sin ejecutar en Fase 16 |
| **Linux (`x64`)** | **Pendiente de verificación** | Sin ejecutar en Fase 16 |

### 12. Resultados obtenidos
- **Integridad y descarga en macOS:** `scripts/fetch_release_assets.py --tag v1.1.0-beta` descargó y verificó con SHA-256 los artefactos `CIRYN-1-small-v1.1.0-beta.zip` (`4` archivos) y `ciryn_kb_v1.sqlite.zip` (`17,211,392` B), clasificando limpiamente el manifiesto de la KB como desactualizado sin falso positivo de corrupción.
- **Calidad estática y pruebas:** `91 passed, 4 skipped` (`95` tests totales recolectados; +4 respecto a los 91 de Fase 15), `0` errores `ruff`, `0` errores `mypy` en `58` archivos fuente (+2 módulos nuevos: `integrity.py` y `_optional.py`).
- **Inferencia local real en macOS:** `uv run ciryn-chat --once "Hola"` cargó `CIRYN-1-small-v1.1.0-beta` en FP32 CPU (`4` hilos) y respondió en `0.810 s` totales (`TTFT = 4.3 ms`, `588.4 tok/s`, cierre limpio `im_end`).
- **Trazabilidad documental (`L13`):** 100 % de las cifras en `README.md` y `MODEL_CARD_CIRYN_1.md` conciliadas contra `REGISTRO_EXPERIMENTOS.md` y reportes JSON oficiales.

### 13. Resultados esperados no alcanzados
- La validación cruzada en **Windows** y **Linux** queda explícitamente **pendiente de verificación** (no se dispone de ejecución en esos SO dentro de esta sesión) y no se afirma compatibilidad probada en ellos hasta ejecutar las corridas correspondientes.

### 14. Decisiones técnicas tomadas
1. Mantener estrictamente intactos los documentos y resultados congelados de las Fases 00–15 (`main` y tag `v1.1.0-beta`).
2. Usar el manifiesto versionado en `experiments/EXP-15-RAG-INDEX-001/` como fuente canónica de integridad de la KB Mini-RAG en `classify_kb_integrity`.
3. Separar en `MODEL_CARD_CIRYN_1.md` las filas de velocidad `chat_eval (80 prompts)` y `resistencia (100/100)` en lugar de mezclar benchmarks incompatibles en una sola fila.
4. No ejecutar `git push` hasta revisión humana y confirmación de la estrategia de verificación en Windows y Linux.

### 15. Desviaciones respecto al plan
- Ninguna desviación de arquitectura ni de pesos del modelo (`CIRYN-1-small-v1.1.0-beta` permanece inmutable). La ejecución en Windows y Linux queda registrada de forma transparente como pendiente de verificación.

### 16. Recursos utilizados
- **Hardware verificado:** macOS `27.3` (`arm64`, `10` núcleos físicos/lógicos, `16.0 GB` RAM, `5.05 GB` disponibles al momento de la corrida), `Python 3.11.18`, `torch 2.9.1` CPU (`4` hilos).
- **Tiempo de verificación medido (`EXP-16-MULTIOS-001`):** `5.574 s` acumulados en los 4 comandos (`pytest` `4.433 s` + `ruff` `0.045 s` + `mypy` `0.286 s` + `ciryn-chat` `0.810 s`).

### 17. Conclusiones
Los hallazgos `L1–L5` y `L13` quedaron resueltos con commits atómicos en la rama `features`, sin modificar Fases 00–15 ni inventar métricas. La evidencia empírica en `experiments/EXP-16-MULTIOS-001/` confirma el funcionamiento completo en **macOS (`arm64`)**, dejando **Windows** y **Linux** claramente marcados como **pendiente de verificación** conforme a la Regla 16.

### 18. Recomendaciones para la siguiente etapa
1. Ejecutar los mismos 4 comandos (`pytest`, `ruff`, `mypy`, `ciryn-chat --once "Hola"`) en **Windows (`x64`)** y **Linux (`x64`)** y anexar sus resultados a `experiments/EXP-16-MULTIOS-001/` antes de cerrar definitivamente la matriz multi-OS.
2. Opcionalmente ejecutar `uv sync --extra data` y correr la suite completa (`95/95` sin skips) para validar también los 4 tests del pipeline de datos en macOS.
3. Tras revisión humana de este informe, autorizar el `git push` de la rama `features` (y eventual merge/PR hacia `main`).

---

## Parte II — Resumen de Cierre para Revisión Humana (10 Puntos Obligatorios — Regla 5)

1. **Qué se terminó:** Correcciones de integridad multi-OS `LF`/`CRLF` (`4050659`), distinción `MANIFEST_STALE` vs `CORRUPT` en `fetch_release_assets.py` (`3cc04ba`), importación diferida del extra `data` (`L3`, `f807817`), lectura de `identity_repeat_factor` desde YAML (`L4`/`L5`, `819ed65`), conciliación de cifras `L13` en `README.md` y `MODEL_CARD_CIRYN_1.md` (`e31eeb9`), evidencia real de macOS en `experiments/EXP-16-MULTIOS-001/` e `INFORME_CIERRE_FASE_16.md`.
2. **Qué quedó pendiente:** Verificación real en **Windows (`x64`)** y **Linux (`x64`)** (**pendiente de verificación**), corrida opcional con `--extra data` instalada y `git push` de la rama `features` (detenido intencionalmente).
3. **Qué pruebas pasaron (macOS `arm64`):** `uv run pytest -v` (`91 passed, 4 skipped`), `uv run ruff check src tests scripts` (`All checks passed!`), `uv run mypy src` (`0` errores en `58` archivos) y `uv run ciryn-chat --once "Hola"` (`exit_code=0`, `finish=im_end`, `TTFT=4.3 ms`, `588.4 tok/s`).
4. **Qué errores se encontraron:** `FileNotFoundError` inicial al invocar `ciryn-chat` antes de descargar los artefactos `v1.1.0-beta` (resuelto mediante `scripts/fetch_release_assets.py --tag v1.1.0-beta`); e inconsistencias documentales `L13` en `README.md` y `MODEL_CARD_CIRYN_1.md` (resueltas en `e31eeb9`).
5. **Qué cambios se hicieron:** Módulos `src/ciryn/utils/integrity.py` y `src/ciryn/_optional.py`, ajustes en `src/ciryn/{tokenizer,training,data}/`, `scripts/`, `configs/sft/sft_small_v2_idrep3.yaml`, `.gitattributes`, `tests/`, conciliación en `README.md` y `MODEL_CARD_CIRYN_1.md`, evidencia `experiments/EXP-16-MULTIOS-001/` e `INFORME_CIERRE_FASE_16.md`.
6. **Qué commits se generaron en `features`:**
   - `4050659` — `fix(integrity): make text-file SHA-256 verification independent of LF/CRLF`
   - `3cc04ba` — `fix(integrity): distinguish stale KB manifest from corrupt file in fetch_release_assets`
   - `f807817` — `fix(data): lazy-import optional data extra deps (L3, Fase 16)`
   - `819ed65` — `fix(sft): read identity_repeat_factor from YAML in prepare_sft_v2 and log it in manifest (L4/L5, Fase 16)`
   - `e31eeb9` — `docs(metrics): reconcile README and Model Card figures against official experiment reports (L13, Fase 16)`
   - Commit de evidencia y cierre de Fase 16 (`experiments/EXP-16-MULTIOS-001/` + `INFORME_CIERRE_FASE_16.md`, listo para revisión local sin push).
7. **Estado de GitHub:** **Sin push todavía** (rama local `features` por delante de `origin/main`, respetando la instrucción explícita de no hacer push todavía).
8. **Estado de la documentación:** `README.md` y `MODEL_CARD_CIRYN_1.md` conciliados con fuentes oficiales (`L13`), evidencia `EXP-16-MULTIOS-001` guardada e `INFORME_CIERRE_FASE_16.md` redactado conforme a Reglas 1, 5, 16 y 19; Fases 00–15 sin modificar.
9. **Cumplimiento de criterios de aceptación:** Criterios de código, calidad estática, conciliación `L13` y verificación en macOS (`4/4`) cumplidos al 100 %; verificación en Windows y Linux marcada transparentemente como **pendiente de verificación**.
10. **Riesgos y siguientes pasos:** Bajo riesgo técnico; no fusionar ni declarar compatibilidad Windows/Linux verificada hasta ejecutar la suite en ambos sistemas operativos. **Detenido a la espera de revisión humana y autorización para `git push` (Regla 5 y Regla 19).**

---

## Parte III — Adenda del 2026-12-19: pendientes del plan resueltos

Esta adenda completa el informe anterior, que se conserva sin cambios.

| Pendiente del plan | Estado | Evidencia |
| :--- | :--- | :--- |
| Verificación en Windows `x64` | **Verificado** | `105 passed`, `ruff`, `mypy` y `ciryn-chat` sin errores (`summary_windows.json`) |
| Suite con el extra `data` | **Verificado** | Incluida en la corrida de Windows, sin pruebas omitidas |
| Escritura en LF (`T16.1.2`) | **Implementado** | Commit `cc65f38` y pruebas de regresión |
| `test_environment.py` portable (`T16.2.2`) | **Implementado** | Commit `841b7e4`; no se ha ejecutado con CUDA |
| CI en Linux y Windows (`T16.3.1`) | **Implementado, sin ejecutar** | Commit `4f1f6ab`; se ejecuta al subir la rama |
| `git_dirty` (`T16.3.2`) | **Implementado** | Commit `a9c2764` y `tests/test_tracker.py` |
| Registro de incidencias (`T16.1.3`) | **Hecho** | `REGISTRO_INCIDENCIAS_FASE_16.md` (`INC-023` a `INC-025`) |
| Verificación en Linux `x64` | **Pendiente** | Depende de la primera ejecución del CI |

**Para cerrar la fase faltan dos cosas:** que el CI termine en verde en Linux y Windows, y la aprobación del equipo (Regla 5).

---

## Parte IV — Cierre de la fase (2026-12-19)

**Estado final: FASE 16 CERRADA.** Esta parte actualiza los pendientes de la Parte III. **Aprobada por el equipo (Regla 5)**, con los resultados de Linux y Windows en verde.

### Criterios de aceptación del plan

| Criterio | Resultado | Evidencia |
| :--- | :--- | :--- |
| 1. `checksums.json` valida en Linux y Windows sin parches | **Cumplido** | Pruebas del tokenizador en el CI; el archivo no cambió |
| 2. `checkpoint.py` escribe en LF | **Cumplido** | Commit `cc65f38` y `tests/test_training.py` |
| 3. `test_environment.py` pasa con Python `>= 3.11`, en CPU y con CUDA | **Cumplido en CPU; CUDA sin ejecutar** | Python `3.11` en el CI y `3.13` en Windows (`INC-025`) |
| 4. Pruebas sin el extra `data` | **Cumplido** | `101 passed, 4 skipped` en Linux |
| 5. CI verde en Linux y Windows | **Cumplido** | [Ejecución en GitHub Actions](https://github.com/eduardoevz/CIRYN-1/actions/runs/50581053993), commit `a5ba1b3` |
| 6. Matriz macOS | **No aplica al CI** | macOS se verificó a mano en `EXP-16-MULTIOS-001` |

### Qué pasa a la Fase 17
- **Pruebas con CUDA:** se ejecutan en la prueba previa en Kaggle (`T17.4.1`). Si fallan, se registra una incidencia.
- **`checkpoint.py` v2:** debe conservar la escritura en LF (`ADR-010`).

### Riesgos para la siguiente fase
- El proyecto no se ha ejecutado en Kaggle. La guía está en la sección 9 de `MANUAL_INSTALACION.md`.
- `ciryn-chat` no se ha probado en Linux, porque el CI no descarga los pesos.
