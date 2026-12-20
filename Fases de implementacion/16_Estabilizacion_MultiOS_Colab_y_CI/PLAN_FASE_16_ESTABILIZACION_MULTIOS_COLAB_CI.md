# PLAN DE IMPLEMENTACIÓN — FASE 16: ESTABILIZACIÓN MULTI-OS PARA KAGGLE/LINUX Y CI BÁSICO (CAMINO CRÍTICO)
## CIRYN-1 Hito 2 (`CIRYN-1-Base-50M` / `v0.2` en rama `features`) — `Fases de implementacion/16_Estabilizacion_MultiOS_Colab_y_CI/`

- **Estado:** **Aprobado por el equipo el 2026-12-19 (17 acuerdos cerrados en rama `features` — Reglas 3, 5 y 20)** · **Fase cerrada por el equipo el 2026-12-19** (`INFORME_CIERRE_FASE_16.md`)
- **Referencia arquitectónica:** [ANEXO_HITO_2_ESCALADO_50M_COLAB.md](../00_Plan_Maestro/ANEXO_HITO_2_ESCALADO_50M_COLAB.md) y `ADR-010` ([ADRS_HITO_2_50M_COLAB.md](../../Documentacion/08_Decisiones_Tecnicas/ADRS_HITO_2_50M_COLAB.md))
- **Responsable:** Owen José Aburto Sang
- **Hallazgos cubiertos (camino crítico):** `Lim 1` / `L-01` (CRLF/SHA-256 en `tokenizer_meta.json`), `G-02` (`checkpoint.py:150,159` CRLF en `config_resolved.json` y `checksums.json`), `Lim 3` / `G-03` (imports ansiosos de `datasketch`/`datasets`), `G-03` (`test_environment.py` fijo a Python 3.11 y `cuda == False`), `L-17` / `G-09` (ausencia de CI), `L-16` (guarda ligera de trazabilidad `dirty tree`).

---

## 1. Identificación y Nombre de la Fase
**FASE 16 — Estabilización Multi-OS para Kaggle/Linux, Verificación SHA-256 LF/CRLF y CI Básico (Camino Crítico).**

## 2. Objetivo General
Eliminar exclusivamente los bloqueos técnicos que hoy impiden clonar, instalar, probar y verificar checksums de **CIRYN-1** en **Kaggle (Linux)**, macOS y Windows con total portabilidad, estableciendo una red mínima de integración continua (CI) para habilitar inmediatamente el trabajo en paralelo de las **Fases 17 y 18**.

## 3. Objetivos Específicos
1. Resolver la portabilidad de finales de línea entre sistemas operativos según **`ADR-010`**: fijar reglas en `.gitattributes`, corregir la escritura JSON en `src/ciryn/tokenizer/trainer.py:111` y `src/ciryn/training/checkpoint.py:150,159` (`config_resolved.json` y `checksums.json`) con **`newline="\n"`**, y verificar los archivos de texto con `verify_file_sha256` (raw/LF/CRLF) conservando intacto `artifacts/tokenizer/ciryn_tok_v1/checksums.json`.
2. Convertir en **imports perezosos (*lazy imports*)** las dependencias opcionales del extra `data` (`datasketch`, `datasets`) en `src/ciryn/data/` y `src/ciryn/tokenizer/` para que `pytest` recolecte y ejecute pruebas base sin exigir dependencias ajenas al entorno mínimo.
3. Actualizar `tests/test_environment.py` para eliminar la aserción fija de Python `3.11` exacto (admitir Python `>= 3.11`, compatible con la versión que ofrezca Kaggle) y eliminar `assert torch.cuda.is_available() is False` (permitir entornos CPU y CUDA por igual).
4. Configurar un flujo de **CI básico** en `.github/workflows/ci.yml` que ejecute `ruff`, `mypy` y `pytest` en Linux y Windows en cada *push* y *pull request*.
5. Añadir una verificación ligera de trazabilidad (`git status --porcelain`) en `ExperimentTracker` para registrar si un experimento se lanzó con árbol limpio o sucio sin bloquear pruebas de desarrollo.

## 4. Alcance
- **Obligatorio (camino crítico para Kaggle):**
  - `.gitattributes` con `eol=lf` para código, configuraciones y artefactos JSON/YAML (preservando `*.bat text eol=crlf`).
  - Escritura con `newline="\n"` en `src/ciryn/tokenizer/trainer.py`, `src/ciryn/training/checkpoint.py` (`config_resolved.json`, `checksums.json`, `latest.txt`) y escritores de manifiestos de entrenamiento.
  - Conservación intacta de `artifacts/tokenizer/ciryn_tok_v1/checksums.json` y verificación con `verify_file_sha256` en `src/ciryn/utils/integrity.py` (`ADR-010`) + registro de incidencia técnica en `Documentacion/07_Registro_de_Incidencias/`.
  - Imports perezosos en `src/ciryn/data/__init__.py`, `src/ciryn/data/dedup.py`, `src/ciryn/tokenizer/__init__.py` y `src/ciryn/tokenizer/sample.py`.
  - Portabilidad de `tests/test_environment.py` (Python `>= 3.11` y compatibilidad CPU/CUDA).
  - Workflow `.github/workflows/ci.yml` (matriz Linux + Windows: `ruff`, `mypy`, `pytest`).
  - Registro de estado `git_dirty` en `src/ciryn/training/tracker.py`.
- **Opcional (solo si no retrasa Fases 17/18):**
  - Agregar job macOS a la matriz de CI si la cuota de GitHub Actions lo permite.
- **Fuera de alcance (movido explícitamente a Fase 21 o parche independiente para no bloquear Kaggle):**
  - Correcciones de frontend (`frontend/src/components/{CirynApp,Sidebar,InspectorPanel}.tsx`), auditoría `npm audit` y prompts de inicio (`L-22`, `L-23`, `L-24`).
  - Creación de archivos legales `LICENSE` / `NOTICE` y limpieza de rutas personales o inconsistencias documentales históricas (`L-18`, `L-19`, `L-20`, `Lim 13`).
  - Corrección del manifiesto RAG de `v1.1.0-beta` (`L-02` / `Lim 2`) e ingesta `user_docs` (`L-06`), atendidos junto al paquete RAG en Fase 20 o Fase 21.
  - Cualquier modificación a archivos de las Fases 00–15 o a los releases certificados en Google Drive.

## 5. Actividades, 6. Tareas y 7. Subtareas
- **Act. 16.1 — Verificación SHA-256 Multi-OS y Escritura en LF (`ADR-010`) (Obligatoria)**
  - **T16.1.1:** Actualizar `.gitattributes` declarando `text eol=lf` para `*.py`, `*.json`, `*.yaml`, `*.yml`, `*.md`, `*.txt`, `*.toml`, `*.sh` y conservando `*.bat text eol=crlf`.
  - **T16.1.2:** Corregir `src/ciryn/training/checkpoint.py` (líneas 150 y 159: `config_resolved.json` y `checksums.json`, además de `_atomic_write_text`) y `src/ciryn/tokenizer/trainer.py` (línea 111: `tokenizer_meta.json` y `checksums.json`) para escribir explícitamente con `encoding="utf-8", newline="\n"`. `checkpoint.py` v2 (Fase 17) conserva este comportamiento (`ADR-010`).
  - **T16.1.3:** Conservar intacto `artifacts/tokenizer/ciryn_tok_v1/checksums.json` (`ADR-010`), comprobar con `verify_file_sha256` que los archivos del tokenizador validan en LF y en CRLF, y registrar la incidencia formal en `Documentacion/07_Registro_de_Incidencias/`.
- **Act. 16.2 — Imports Perezosos y Portabilidad de Tests para Kaggle (Obligatoria)**
  - **T16.2.1:** Refactorizar `src/ciryn/data/__init__.py` y `src/ciryn/tokenizer/__init__.py` (mediante `__getattr__` o importación diferida dentro de funciones que usen `datasketch`/`datasets`) para no romper `import ciryn` ni la recolección de `pytest` cuando `--extra data` no está instalado.
  - **T16.2.2:** Actualizar `tests/test_environment.py` para validar `sys.version_info >= (3, 11)` y aceptar tanto entornos CPU como entornos con CUDA disponible, sin exigir `torch.cuda.is_available() is False`.
  - **T16.2.3:** Añadir pruebas de regresión en `tests/test_training.py` y `tests/test_tokenizer.py` verificando ausencia de `\r\n` en archivos JSON generados y estabilidad de SHA-256 entre plataformas.
- **Act. 16.3 — CI Básico y Guarda de Trazabilidad (Obligatoria)**
  - **T16.3.1:** Crear `.github/workflows/ci.yml` ejecutando en `ubuntu-latest` y `windows-latest`: instalación vía `uv`, `uv run ruff check src tests scripts`, `uv run mypy src` y `uv run pytest -v`.
  - **T16.3.2:** Añadir en `src/ciryn/training/tracker.py` el campo `git_dirty: bool` (y lista resumida de archivos sin confirmar) en `metadata.json` del experimento, con opción `allow_dirty` para no bloquear pruebas locales pero exigir árbol limpio en corridas oficiales.

## 8. Dependencias
- Aprobación por el equipo el `2026-12-19` de `ANEXO_HITO_2_ESCALADO_50M_COLAB.md`, `ADR-010` y este `PLAN_FASE_16` para la versión objetivo **`v0.2` en rama `features`** (Reglas 3, 5 y 20).
- Repositorio base en `main` (`02ab83d`, Fases 00–15) intacto.

## 9. Orden de Ejecución
`Act. 16.1 (LF + checkpoint.py + checksums.json) → Act. 16.2 (Lazy imports + test_environment.py + tests regresión) → Act. 16.3 (CI básico + trazabilidad tracker) → Verificación local + CI remoto → Cierre Regla 19`.

## 10. Tecnologías y Herramientas
Python `>= 3.11`, `uv`, Git (`.gitattributes`), GitHub Actions (`ubuntu-latest`, `windows-latest`), `pytest`, `ruff`, `mypy`.

## 11. Archivos y Módulos Involucrados
- Configuración y CI: `.gitattributes`, `.github/workflows/ci.yml`.
- Código fuente: `src/ciryn/tokenizer/trainer.py`, `src/ciryn/tokenizer/__init__.py`, `src/ciryn/tokenizer/sample.py`, `src/ciryn/data/__init__.py`, `src/ciryn/data/dedup.py`, `src/ciryn/training/checkpoint.py`, `src/ciryn/training/tracker.py`.
- Artefactos del tokenizador: `artifacts/tokenizer/ciryn_tok_v1/tokenizer_meta.json` (LF mediante `.gitattributes`), `artifacts/tokenizer/ciryn_tok_v1/checksums.json` (sin cambios, conforme a `ADR-010`).
- Pruebas y documentación: `tests/test_environment.py`, `tests/test_training.py`, `tests/test_tokenizer.py`, `Documentacion/07_Registro_de_Incidencias/`, `Documentacion/09_Informes_de_Fases/INFORME_CIERRE_FASE_16.md`.

## 12. Estrategia de Implementación
Cambios quirúrgicos y mínimos enfocados estrictamente en desbloquear Kaggle (Linux) y garantizar paridad de hashes entre Kaggle y Windows. No alterar contratos públicos de inferencia, modelo ni entrenamiento en esta fase; todas las pruebas previas deben seguir pasando más las nuevas pruebas multi-OS.

## 13. Pruebas Previstas
1. `uv run ruff check src tests scripts` y `uv run mypy src` con `0` errores.
2. `uv run pytest -v` ejecutado tanto con instalación mínima (`--extra tokenizer --extra api --extra dev`, verificando recolección sin `datasketch`/`datasets` o saltando limpiamente los tests que requieran `--extra data`) como con instalación completa (`--extra data`).
3. Test unitario verificando que `save_training_checkpoint()` escribe `config_resolved.json` y `checksums.json` sin bytes `\r` (`b"\r" not in raw`) y pasa `verify_checkpoint_integrity()`.
4. Ejecución real del workflow `.github/workflows/ci.yml` en GitHub Actions sobre Linux (`ubuntu-latest`) y Windows (`windows-latest`).

## 14. Criterios de Aceptación
1. `artifacts/tokenizer/ciryn_tok_v1/checksums.json` valida correctamente en Linux (Kaggle/CI) y Windows sin parches manuales, manteniendo intacto el SHA-256 de `tokenizer.json` (`7ae9dbf6…`).
2. `src/ciryn/training/checkpoint.py` escribe `config_resolved.json` y `checksums.json` con `newline="\n"` verificado por prueba automatizada.
3. `tests/test_environment.py` pasa en entornos Python `>= 3.11`, tanto en CPU como con CUDA presente.
4. Imports perezosos operativos sin errores de recolección de `pytest` en entorno sin `--extra data`.
5. CI en GitHub Actions verde en `ubuntu-latest` y `windows-latest`.
6. Criterios adicionales de matriz macOS (si aplica): `[Pendiente de investigación — Owen y Hernán]`.

## 15. Riesgos
- **R16.1:** En máquinas Windows locales con `core.autocrlf=true`, un `git pull` podría conservar temporalmente CRLF en copia de trabajo previa a aplicar `.gitattributes`.
- **R16.2:** Tests existentes en `tests/test_data_pipeline.py` pueden depender directamente de `datasketch`/`datasets` en entornos donde CI instale sin `--extra data`.
- **R16.3:** Expansión accidental del alcance hacia fixes de frontend o documentación extensa retrasando el inicio de las Fases 17 y 18.

## 16. Plan de Contingencia
- **Ante R16.1:** Ejecutar `git add --renormalize .` controlado solo sobre archivos autorizados y documentar el comando `git checkout -- artifacts/tokenizer/ciryn_tok_v1/tokenizer_meta.json` en la guía rápida del equipo.
- **Ante R16.2:** Usar `pytest.importorskip("datasketch")` / `pytest.importorskip("datasets")` exclusivamente en los tests que ejercitan esos módulos opcionales, mientras el job principal de CI prueba la suite completa con `--extra data` y un paso ligero verifica recolección sin `--extra data`.
- **Ante R16.3:** Cualquier hallazgo de UI, legal o documental detectado durante Fase 16 se registra en el backlog de Fase 21 sin ampliar el alcance de esta fase (Regla 14).

## 17. Entregables
`.gitattributes` actualizado, parches LF en `checkpoint.py` y `tokenizer/trainer.py`, `src/ciryn/utils/integrity.py` con `verify_file_sha256`, `artifacts/tokenizer/ciryn_tok_v1/checksums.json` intacto (`ADR-010`), imports perezosos en `data/` y `tokenizer/`, `tests/test_environment.py` portable, `.github/workflows/ci.yml` en verde, campo `git_dirty` en `tracker.py`, incidencia documentada e `INFORME_CIERRE_FASE_16.md`.

## 18. Condiciones para Considerar Terminada la Fase
Cumplimiento íntegro de los 13 pasos de la **Regla 19**, verificación de CI verde en Linux y Windows tras `git push`, entrega del informe de 10 puntos (Regla 5) y **aprobación humana explícita** para habilitar el inicio paralelo de las Fases 17 y 18.

