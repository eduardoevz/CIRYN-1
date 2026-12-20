# REGISTRO DE INCIDENCIAS — FASE 16 (ESTABILIZACIÓN MULTI-OS Y CI)
## CIRYN-1 — `Documentacion/07_Registro_de_Incidencias/`

Registro auditable conforme a la **Regla 15** del Reglamento General de Desarrollo. Ninguna incidencia resuelta se oculta ni se elimina.

---

## INC-023: Falsos errores de corrupción por saltos de línea LF/CRLF
- **Fecha:** 2026-12-19
- **Contexto:** Uso del proyecto en macOS, Linux o desde un ZIP, con `checksums.json` generado en Windows.
- **Gravedad:** Alta. Impedía cargar el tokenizador fuera de Windows.
- **Causa raíz:** `tokenizer_meta.json` se registró con su hash en CRLF (`cc640732…`), pero Git lo entrega en LF (`e65bcedf…`). Varios escritores de texto no fijaban el salto de línea.
- **Solución aplicada:**
  1. `.gitattributes` y `verify_file_sha256`, que acepta raw, LF o CRLF solo en archivos de texto (commit `4050659`, `ADR-010`). `checksums.json` se conserva intacto.
  2. Escritura con `newline="\n"` en el tokenizador, los checkpoints, los manifiestos de datos y `git_commit.txt`.
- **Archivos afectados:** `.gitattributes`, `src/ciryn/utils/integrity.py`, `src/ciryn/tokenizer/{trainer,sample,wrapper}.py`, `src/ciryn/training/{checkpoint,tracker}.py`, `src/ciryn/data/{ingest,pack}.py`.
- **Pruebas posteriores:** regresión en `tests/test_tokenizer.py`, `tests/test_training.py` y `tests/test_tracker.py`.
- **Estado:** **Resuelta.** Verificada en macOS y Windows; Linux queda pendiente de la primera ejecución del CI.

## INC-024: El entorno de pruebas rechazaba Linux con GPU y versiones nuevas de Python
- **Fecha:** 2026-12-19
- **Contexto:** Preparación de la prueba previa en Kaggle (`#1 A`).
- **Gravedad:** Media. Las pruebas habrían fallado en Kaggle aunque el código funcionara.
- **Causa raíz:** `tests/test_environment.py` exigía Python `3.11` exacto y que no hubiera CUDA.
- **Solución aplicada:** se admite Python `>= 3.11` y cualquier equipo con CPU o CUDA.
- **Pruebas posteriores:** suite completa en Windows. No se ha ejecutado en un equipo con CUDA.
- **Estado:** **Resuelta en código; falta ejecutarla en Kaggle.**

## INC-025: Kaggle usa Python 3.13 y el proyecto solo se instala en 3.11
- **Fecha:** 2026-12-19
- **Contexto:** La imagen oficial de Kaggle instala sus paquetes en Python `3.13` y parte de la de Google Colab, que publica PyTorch `2.14.1+cu130` (repositorios `Kaggle/docker-python` y `googlecolab/backend-info`, consultados ese día).
- **Gravedad:** Alta para la prueba previa. `pyproject.toml` exige Python `< 3.12` y PyTorch `< 2.10`, así que `pip install .` falla allí.
- **Solución aplicada:** ejecutar el código sin instalar el paquete, con `PYTHONPATH=src`, como explica la sección 9 de `MANUAL_INSTALACION.md`. `pyproject.toml` y `uv.lock` no cambian, para mantener reproducible el entorno local.
- **Pruebas posteriores:** en Windows, con Python `3.13.17`, PyTorch `2.14.1+cpu`, NumPy `2.4.6`, PyArrow `23.0.1` y `datasets 5.0.1`, las 105 pruebas pasan. Con `fast-langdetect 1.2.0` fallan 3, porque esa versión eliminó un parámetro; hay que instalar la rama `< 1.0.0` que ya pide el proyecto.
- **Estado:** **Resuelta con las versiones de Kaggle simuladas en CPU; falta ejecutarla en Kaggle.**
