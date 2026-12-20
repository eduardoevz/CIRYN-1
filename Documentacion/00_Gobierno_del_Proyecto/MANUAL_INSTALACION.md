# MANUAL DE INSTALACIÓN — CIRYN-1
## Documento Obligatorio #16 — `Documentacion/00_Gobierno_del_Proyecto/`

- **Versión:** `1.1.0-beta` *(Actualizado al cierre de Fase 15 — 2026-12-01)*
- **Plataforma verificada:** Windows 11 x64 (CPU Intel Core i5-1135G7, 16 GB RAM, SSD NVMe)
- **Ruta recomendada del repositorio:** `C:\Projects\CIRYN-1` (fuera de carpetas sincronizadas como OneDrive)

---

## 1. Requisitos previos

1. **Sistema operativo:** Windows 10/11 x64.
2. **Git:** `>= 2.40` (verificado `2.55.0.windows.4`).
3. **Python 3.11 (64-bit):** verificado `Python 3.11.9` vía launcher `py -3.11`.
4. **uv:** gestor determinista de entornos y paquetes Python (verificado `uv 0.13.6`).
5. **Node.js (solo requerido a partir de Fase 10):** `>= 20 LTS` (verificado `v24.19.0`).
6. **Sin requisitos de CUDA ni compilador C++:** Todas las dependencias de Fase 01 se instalan desde wheels binarios precompilados (PyTorch CPU oficial).

---

## 2. Clonación y configuración inicial

```powershell
# 1. Crear directorio local fuera de OneDrive y clonar repositorio
mkdir C:\Projects -Force
cd C:\Projects
git clone https://github.com/eduardoevz/CIRYN-1.git
cd C:\Projects\CIRYN-1

# 2. (Opcional) Crear archivo local .env a partir de la plantilla
Copy-Item .env.example .env
```

> **Seguridad (Regla 12):** Nunca subas `.env` ni credenciales al repositorio. `.gitignore` excluye automáticamente `.env`, `.venv/`, `data/`, `checkpoints/` y `logs/`.

---

## 3. Instalación del entorno Python 3.11 + PyTorch CPU

El archivo `pyproject.toml` fija explícitamente el índice `https://download.pytorch.org/whl/cpu` para `torch` y separa dependencias por grupos (`core`, `tokenizer`, `data`, `api`, `dev`) para proteger la RAM y el almacenamiento.

```powershell
# Entorno base + herramientas de calidad y testing (Fase 01)
uv sync --python 3.11 --extra dev
```

Cuando avances a fases posteriores, habilita únicamente los extras necesarios:
- **Fase 02 (Tokenizador):** `uv sync --python 3.11 --extra dev --extra tokenizer`
- **Fase 03 (Datos):** `uv sync --python 3.11 --extra dev --extra tokenizer --extra data`
- **Fase 09 (API local):** `uv sync --python 3.11 --extra dev --extra tokenizer --extra api`

---

## 4. Verificación de la instalación

Ejecuta los cuatro comandos de comprobación:

```powershell
# 1. Diagnóstico del entorno, PyTorch CPU FP32 y perfiles de modelo
uv run python scripts/check_env.py

# 2. Suite de pruebas unitarias y de protecciones Git
uv run pytest -v

# 3. Análisis estático de estilo y calidad
uv run ruff check src tests scripts

# 4. Comprobación estricta de tipos
uv run mypy src
```

La instalación se considera válida únicamente cuando los cuatro comandos terminan con código de salida `0`.

---

## 5. Solución de problemas frecuentes

- **Error de versión de Python (`3.14` detectado en lugar de `3.11`):** Ejecuta siempre con `--python 3.11` o a través de `uv run`, que respeta `.python-version`.
- **Consumo alto de CPU durante trabajo normal en Windows:** Ajusta `CIRYN_CPU_THREADS=3` en tu `.env` local para dejar un núcleo físico libre al sistema operativo.
- **Advertencias de espacio o bloqueos:** Verifica que el proyecto no resida dentro de OneDrive, Dropbox o carpetas con sincronización continua en tiempo real.

---

## 6. Ejecución Local del Motor de Inferencia (CLI y API FastAPI — Fases 09, 12 y 15)

Descarga automáticamente el release certificado **`CIRYN-1-small-v1.1.0-beta`** y la base Mini-RAG **`ciryn_kb_v1.sqlite`** desde **GitHub Releases** (sin reentrenar y con verificación SHA-256 automática):

```powershell
# 1. Instalar extras de tokenizador, datos, API y desarrollo
uv sync --python 3.11 --extra tokenizer --extra data --extra api --extra dev

# 2. Descargar pesos + base Mini-RAG desde GitHub Releases (requiere `gh auth login`):
uv run python scripts/fetch_release_assets.py --tag v1.1.0-beta
#    Opcional: añadir --include-alpha para traer también el modelo base v0.5.0-alpha (pretraining 212M tok)
#    Alternativa sin gh CLI: descargar los .zip desde https://github.com/eduardoevz/CIRYN-1/releases/tag/v1.1.0-beta
#    y ejecutar: uv run python scripts/fetch_release_assets.py --from-dir C:\Users\<usuario>\Downloads

# 3. Conversar en terminal interactiva (español o inglés)
uv run ciryn-chat --lang es
# o directamente:
uv run python scripts/chat_cli.py --lang es

# 4. Consulta rápida de un solo turno
uv run ciryn-chat --once "Hola, ¿quién eres?" --lang es

# 5. Levantar servidor API local FastAPI (127.0.0.1:8000, SSE listo para CIRYN-1 Studio)
uv run ciryn-api
# o directamente:
uv run python scripts/run_api.py --host 127.0.0.1 --port 8000
```

Endpoints locales disponibles una vez iniciado el servidor:
- `GET http://127.0.0.1:8000/health`
- `GET http://127.0.0.1:8000/model/info`
- `POST http://127.0.0.1:8000/v1/chat` (`"stream": false` JSON o `"stream": true` SSE)

---

## 7. Instalación y Ejecución de la Aplicación Web Local (`frontend/` — Fase 10)

Requiere Node.js `>= 20 LTS` (verificado `v24.19.0`) y `npm` (`11.17.0`). Todos los datos del chat permanecen localmente en `localStorage` del navegador.

```powershell
# 1. Instalar dependencias del frontend y compilar el build ligero de producción (recomendado R10.1)
cd C:\Projects\CIRYN-1\frontend
npm install
npm run build

# 2. (Opción más rápida en Windows — 1 comando que levanta API + Web y abre el navegador):
cd C:\Projects\CIRYN-1
.\scripts\start_ciryn.ps1
# Opciones útiles: .\scripts\start_ciryn.ps1 -NoBrowser | -Mode dev | -ApiPort 8000 -WebPort 3000

# 3. (Alternativa multiplataforma en Python):
uv run python scripts/start_ciryn_local.py
# Abrir en el navegador: http://127.0.0.1:3000

# 4. (Alternativa en dos terminales separadas):
# Terminal 1: uv run ciryn-api
# Terminal 2: cd C:\Projects\CIRYN-1\frontend; npm run start
```

Comandos de verificación del frontend:
```powershell
cd C:\Projects\CIRYN-1\frontend
npm run test
npm run typecheck
npm run lint
npm run build
```

---

## 8. Mini-RAG Local SQLite FTS5 / BM25 y Documentos Propios (`data/rag/` — Fase 15)

`CIRYN-1-small-v1.1.0-beta` utiliza de forma predeterminada (`rag_enabled_default: true`) el índice local 100 % offline `data/rag/ciryn_kb_v1.sqlite` (gitignored, `16.41 MB`, `25,272` fichas).

```powershell
# 1. (Solo la primera vez en un equipo nuevo) Construir la base completa (25k Wikipedia ES/EN + almanaque + docs):
uv run python scripts/build_rag_index.py

#    Alternativa 100 % offline sin descargar Wikipedia (~272 fichas en < 1 s):
uv run python scripts/build_rag_index.py --skip-wikipedia

# 2. Agregar tus propios apuntes o documentos (.md o .txt) a la carpeta local:
#    C:\Projects\CIRYN-1\data\rag\user_docs\
#    y reindexarlos en < 1 segundo sin tocar las fichas de Wikipedia:
uv run ciryn-rag-index

# 3. Controlar el Mini-RAG desde la CLI (o desde el switch en CIRYN-1 Studio):
uv run ciryn-chat --once "¿Cuál es la capital de Francia?" --lang es
uv run ciryn-chat --no-rag --once "Hola, ¿cómo estás?" --lang es
```

---

## 9. Ejecución en Kaggle (GPU `T4 x2` — Hito 2)

Kaggle ya trae PyTorch con CUDA, pero usa Python `3.13`. El paquete no se instala allí, porque `pyproject.toml` exige Python `3.11`: se ejecuta con `PYTHONPATH=src`.

En un notebook con internet activado y el acelerador `GPU T4 x2`:

```bash
!git clone -b features https://github.com/eduardoevz/CIRYN-1.git
%cd CIRYN-1
!pip install -q pytest "datasketch>=1.6.5,<2.0.0" sse-starlette "fast-langdetect>=0.2.4,<1.0.0" "tokenizers>=0.20.0,<1.0.0"
!PYTHONPATH=src python -m pytest -q
```

- **Verificado en Kaggle el 2026-12-20:** 105 pruebas pasan con Python `3.13.16` y PyTorch `2.11.0+cu130` (`EXP-17-PREVIA-KAGGLE-001`).
- `tokenizers 1.0.0` y `datasketch 2.0.0` rompen el proyecto; por eso se fijan versiones anteriores (`INC-027`, `INC-029`).
- Para entrenar con las dos GPU, ver la sección 11 de `MANUAL_ENTRENAMIENTO.md`.
- Las claves se guardan en **Kaggle Secrets**, nunca en el notebook ni en el repositorio.
