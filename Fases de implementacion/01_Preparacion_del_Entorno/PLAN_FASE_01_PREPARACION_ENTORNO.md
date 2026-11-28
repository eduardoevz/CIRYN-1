# PLAN DE IMPLEMENTACIÓN — FASE 01: PREPARACIÓN DEL ENTORNO
## CIRYN-1 — `Fases de implementacion/01_Preparacion_del_Entorno/`

- **Estado:** Plan preliminar elaborado en Fase 0 (NO iniciar sin aprobación humana — Regla 5 y Regla 20)

---

## 1. Identificación y Nombre de la Fase
**FASE 01 — Preparación del Entorno, Control de Versiones y Estructura Base del Proyecto.**

## 2. Objetivo General
Establecer un entorno reproducible, aislado, seguro y versionado en Windows 11 x64 CPU (Python 3.11.9 + PyTorch CPU + Git/GitHub) con la arquitectura de carpetas y configuración base validada para soportar todas las fases posteriores.

## 3. Objetivos Específicos
1. Resolver la ubicación del repositorio y directorios pesados respecto a OneDrive (ADR-005).
2. Inicializar el repositorio Git local, configurar `.gitignore`, `.env.example` y conectar el remoto de GitHub.
3. Crear la estructura modular del paquete `src/ciryn/`, `configs/`, `scripts/`, `tests/` y `experiments/`.
4. Configurar el entorno virtual aislado en Python 3.11.9 mediante `uv` con dependencias base CPU verificadas.
5. Validar ejecución real de PyTorch CPU (AVX-512/oneDNN, hilos físicos, uso de RAM) y `pytest`.
6. Producir el Plan de Pruebas (#14), Manual de Instalación (#16) y Registro de Riesgos (#15).

## 4. Alcance
- **Obligatorio (In-Scope):** Repositorio Git + GitHub, `.gitignore`, `.env.example`, `pyproject.toml`, `.venv` Python 3.11.9 con grupo `core` y `dev`, cargador de configuración YAML + Pydantic, logging estructurado, pruebas de entorno y documentación de fase.
- **Opcional:** Configuración de `pre-commit` local para `ruff`.
- **Fuera de alcance:** Entrenar tokenizador, descargar datasets, implementar el Transformer o inicializar el frontend Next.js.

## 5. Actividades, 6. Tareas y 7. Subtareas
- **Act. 1.1 — Saneamiento de ubicación y Git (Obligatoria)**
  - **T1.1.1:** Aplicar decisión humana sobre ubicación fuera de OneDrive (mover repo o definir `CIRYN_DATA_DIR` / `CIRYN_CHECKPOINT_DIR`).
    - *ST1.1.1a:* Verificar rutas locales con permisos de escritura y espacio libre.
  - **T1.1.2:** Inicializar Git (`git init`), rama `main`, `.gitignore` estricto (Regla 12) y `.env.example`.
    - *ST1.1.2a:* Configurar remoto de GitHub y verificar conectividad sin exponer credenciales.
    - *ST1.1.2b:* Versionar la documentación aprobada de Fase 0 con commits atómicos.
- **Act. 1.2 — Estructura de proyecto y dependencias (Obligatoria)**
  - **T1.2.1:** Crear árbol de paquetes `src/ciryn/` (`config`, `tokenizer`, `data`, `model`, `training`, `evaluation`, `inference`, `api`), `configs/`, `scripts/`, `tests/`.
  - **T1.2.2:** Definir `pyproject.toml` con grupos separados (`core`, `data`, `api`, `dev`) y lockfile determinista vía `uv`.
    - *ST1.2.2a:* Crear entorno aislado `uv venv --python 3.11`.
    - *ST1.2.2b:* Instalar PyTorch CPU desde índice oficial `https://download.pytorch.org/whl/cpu` y verificar cero compilación local requerida.
- **Act. 1.3 — Infraestructura base de configuración y logging (Obligatoria)**
  - **T1.3.1:** Implementar módulo `ciryn.config` (lectura YAML, resolución de variables de entorno y validación Pydantic v2).
  - **T1.3.2:** Implementar utilidad de logging estructurado + fijación determinista de semillas + diagnóstico de hardware (`scripts/check_env.py`).
- **Act. 1.4 — Pruebas de humo y documentación (Obligatoria)**
  - **T1.4.1:** Crear `tests/test_environment.py` y `tests/test_config.py`.
  - **T1.4.2:** Redactar `MANUAL_INSTALACION.md`, `PLAN_DE_PRUEBAS.md` y `INFORME_CIERRE_FASE_01.md`.
- **Act. 1.5 — Automatización de calidad local (Opcional)**
  - **T1.5.1:** Configurar `ruff` en `pyproject.toml` y hook opcional de pre-commit.

## 8. Dependencias
- Aprobación humana del Plan Maestro (Fase 0) y resolución de las 5 decisiones abiertas (OneDrive, GitHub, backups, perfil 10.62M, política de licencias).

## 9. Orden de Ejecución
`Act. 1.1 (Ubicación/Git) → Act. 1.2 (Estructura y venv Python 3.11) → Act. 1.3 (Config/Logging) → Act. 1.4 (Tests y Docs) → Act. 1.5 (Opcional) → Cierre Regla 19`.

## 10. Tecnologías y Herramientas
Python 3.11.9, `uv 0.13.6`, Git 2.55.0, PyTorch CPU (2.6–2.8+ estable), `numpy`, `pyyaml`, `pydantic`, `safetensors`, `psutil`, `pytest`, `ruff`, `mypy`.

## 11. Archivos y Módulos Involucrados
`pyproject.toml`, `.gitignore`, `.env.example`, `README.md`, `src/ciryn/__init__.py`, `src/ciryn/config/schema.py`, `src/ciryn/config/loader.py`, `src/ciryn/utils/logging.py`, `src/ciryn/utils/seed.py`, `scripts/check_env.py`, `tests/test_environment.py`, `tests/test_config.py`, `Documentacion/00_Gobierno_del_Proyecto/MANUAL_INSTALACION.md`, `Documentacion/05_Evaluacion/PLAN_DE_PRUEBAS.md`.

## 12. Estrategia de Implementación
Construcción incremental con commits atómicos por cada tarea lógica (`build:`, `chore:`, `feat(config):`, `test:`, `docs:`). Verificar instalación mediante wheels binarios únicamente; fijar versiones exactas en `uv.lock`.

## 13. Pruebas Previstas
- Verificación de versión Python `3.11.x`, PyTorch CPU funcional (`torch.cuda.is_available() == False`), multiplicación matricial FP32 sin errores, control de hilos (`torch.set_num_threads(4)`).
- Verificación de carga/validación de configuraciones YAML válidas e inválidas (errores explícitos Pydantic).
- Verificación de `.gitignore` comprobando que archivos simulados en `data/`, `checkpoints/`, `.env` y `.venv/` quedan ignorados por Git.

## 14. Criterios de Aceptación
1. Entorno reproducible instalable desde cero siguiendo `MANUAL_INSTALACION.md`.
2. `pytest`, `ruff check` y `scripts/check_env.py` finalizan con código `0`.
3. Repositorio Git limpio, sin secretos ni archivos pesados, sincronizado con GitHub (Regla 4).
4. Documentación e informe de cierre de Fase 01 completos.

## 15. Riesgos
- **R1.1:** Bloqueo de archivos si el usuario mantiene el repo dentro de OneDrive.
- **R1.2:** Alguna dependencia requiere compilación C++ en Windows.
- **R1.3:** Falta de credenciales o remoto de GitHub configurado.

## 16. Plan de Contingencia
- **Ante R1.1:** Externalizar obligatoriamente `.venv`, `data/` y `checkpoints/` mediante `.env` fuera de OneDrive.
- **Ante R1.2:** Fijar versión menor anterior con wheel Windows verificado en PyPI.
- **Ante R1.3:** Completar trabajo local, registrar el bloqueo en incidencias y notificar al usuario sin declarar sincronización remota (Regla 4).

## 17. Entregables
Repositorio estructurado, `pyproject.toml` + `uv.lock`, módulo `ciryn.config`, `scripts/check_env.py`, tests verdes, `MANUAL_INSTALACION.md`, `PLAN_DE_PRUEBAS.md`, `INFORME_CIERRE_FASE_01.md`.

## 18. Condiciones para Considerar Terminada la Fase
Cumplimiento íntegro de los 13 pasos de la **Regla 19**, todos los criterios de aceptación verificados y **aprobación humana explícita** para avanzar a Fase 02.
