# CIRYN-1 (`v1.1.0-beta`)

**CIRYN-1** es el primer modelo de lenguaje propio (**Decoder-only Transformer autoregresivo bilingüe ES/EN**) de **CIRYN — Artificial Intelligence Research & Development**, diseñado, tokenizado, preentrenado desde pesos aleatorios, ajustado conversacionalmente (SFT v1 + SFT v2 extractivo) e integrado con un **motor Mini-RAG 100 % local SQLite FTS5/BM25** sobre **CPU FP32**, sin GPU, sin APIs externas ni pesos preentrenados de terceros.

> **Estado oficial (`2026-12-01`):** **`CIRYN-1-small-v1.1.0-beta` CERTIFICADO (`V1_1_BETA_CERTIFIED` — Puerta §30.3)** · Etiqueta Git **`v1.1.0-beta`** *(preservando `v1.0.0-beta` intacto)* · **`16/16` fases (`Fases 00–15`)** completadas bajo las 20 reglas del [Reglamento General de Desarrollo](Documentacion/00_Gobierno_del_Proyecto/REGLAMENTO_GENERAL_DE_DESARROLLO.md).

---

## Arquitectura y Artefactos Verificados

| Componente | Especificación Real Medida (`v1.1.0-beta`) |
| :--- | :--- |
| **Release Certificado** | **`CIRYN-1-small-v1.1.0-beta`** (`40.52 MB` `.safetensors` FP32, SHA-256 `451c91e4...`, respaldo físico Drive verificado) |
| **Arquitectura** | `CIRYNTransformer` (PyTorch puro): `L = 8`, `d_model = 256`, `n_heads = 4`, `n_kv_heads = 4`, `d_ff = 704`, `T = 512`, **RoPE**, **Pre-RMSNorm**, **SwiGLU**, **Weight Tying**, `bias = False` |
| **Parámetros Exactos** | **`10,621,184`** (`CIRYN-1-Small`); perfiles `Micro` (`7.41M`), `Plus` (`18.88M` GQA) y `Exp` (`42.22M` GQA) validados |
| **Tokenizador Propio** | **`CIRYN-Tok-v1`** (`Byte-Level BPE`, `V = 16,384`, NFC, `0 [UNK]`, `210/210` round-trip, 16 tokens ChatML, SHA-256 `7ae9dbf6...`) |
| **Pretraining (`dataset_v1`)** | **`212,008,960` tokens** (`54.86% ES / 45.14% EN`, Chinchilla $20N$) en **`31.59 h`** netas (CPU i5-1135G7, `0` NaN) |
| **SFT v2 + Model Soup** | QA extractivo ES/EN (`SQuAD-es`, `MLQA`, `XQuAD`, `SQuAD v2`) + abstención + `language_switch` + `20 %` replay + Model Soup convexo ($\alpha=0.70$) |
| **Mini-RAG Local Offline** | **SQLite FTS5 / BM25** (`src/ciryn/rag/`): **`25,272` fichas** (`16.41 MB`, Wikipedia ES/EN `CC BY-SA 4.0` + almanaque + docs + `user_docs/`), **`p50 = 1.60 ms`**, **`p95 = 3.52 ms`** |
| **Calidad `v1.1.0-beta` (`EXP-15`)** | **Factual RAG ON: `85.0 %`** (`basic 80 %` / **`100 %` ES**, `ext 90 %`) · **`language_switch: 100 %`** · **`im_end: 100 %`** · **`rep-4: 0.00 %`** · `test_es/en PPL 56.11 / 63.75` (`drift +0.1708`) |
| **Rendimiento Local CPU FP32** | **`117.9 tok/s`** (`151.7` máx, `TTFT 13.2 ms` con caché KV sistema + `min_p = 0.08`), `100/100` sin fugas, **`587.05 MB`** RAM (API + Web Studio) |
| **Calidad de Software y Seguridad** | **`91/91` `pytest`** + `0` `ruff`/`mypy` (56 módulos) + **`6/6` Frontend** + `0` `tsc`/`eslint` + **`20/20` docs** + **`0` secretos/binarios** en `382` rutas Git |

---

## Arranque Rápido en Otro Equipo (`~2 min`, Sin Reentrenar, `100 %` Offline)

### 1. Clonar, instalar Python y descargar los pesos + Mini-RAG desde GitHub Releases
```powershell
git clone https://github.com/eduardoevz/CIRYN-1.git
cd CIRYN-1

# 1) Entorno Python 3.11 + dependencias CPU
uv sync --python 3.11 --extra tokenizer --extra data --extra api --extra dev

# 2) Descargar y verificar SHA-256 de CIRYN-1-small-v1.1.0-beta + ciryn_kb_v1.sqlite (requiere `gh auth login`):
uv run python scripts/fetch_release_assets.py --tag v1.1.0-beta
#    (Opcional: agrega --include-alpha si también quieres el modelo base v0.5.0-alpha para entrenar nuevos SFT)
#    (Si descargaste los .zip manualmente desde GitHub Releases en tu navegador, usa --from-dir <carpeta>)

# 3) Compilar CIRYN-1 Studio
cd frontend
npm install
npm run build
cd ..
```

> **Higiene del repositorio (Regla 12):** Los pesos `.safetensors` y el índice `.sqlite` no contaminan el historial Git; viven adjuntos en **[GitHub Releases (`v1.1.0-beta`)](https://github.com/eduardoevz/CIRYN-1/releases/tag/v1.1.0-beta)** con `SHA256SUMS.txt` y respaldados también en Google Drive (`CIRYN-1-Backups`). Si prefieres reconstruir el índice RAG desde cero en vez de descargarlo, ejecuta `uv run python scripts/build_rag_index.py` (o `--skip-wikipedia`).

### 2. Iniciar `CIRYN-1 Studio` (API FastAPI + Web Next.js + Mini-RAG) en 1 comando
```powershell
# Windows PowerShell (inicia API 127.0.0.1:8000 + Web 127.0.0.1:3000 y abre el navegador):
.\scripts\start_ciryn.ps1

# Alternativa multiplataforma Python:
uv run python scripts/start_ciryn_local.py
```

### 3. Consultar tus propios documentos locales, CLI o API FastAPI
```powershell
# 1) Coloca archivos .md o .txt en data\rag\user_docs\ e indexa en < 1 segundo:
uv run ciryn-rag-index

# 2) Chat interactivo en terminal (ES / EN, con /rag on|off|status y min_p):
uv run ciryn-chat --lang es
uv run ciryn-chat --once "¿Cuál es la capital de Francia?" --lang es
uv run ciryn-chat --no-rag --once "Hola, ¿cómo estás?" --lang es

# 3) Solo servidor API local FastAPI (GET /health, GET /model/info, POST /v1/chat JSON/SSE + event: sources)
uv run ciryn-api
```

---

## Estructura del Repositorio

- `Documentacion/` — Los **20 documentos obligatorios** (§29), auditoría final `v1.0.0-beta` / `v1.1.0-beta`, incidencias (`INC-001`..`022`), ADRs (`ADR-001`..`009`) e informes de cierre de las Fases 00–15.
- `Fases de implementacion/` — Plan Maestro, Anexo CPU `v1.1.0-beta` y planes individuales de Fases 01–15.
- `configs/` — Única fuente de verdad en YAML (`base.yaml`, `model/`, `tokenizer/`, `data/`, `train/`, `eval/`, `sft/`, `rag/local_kb_v1.yaml`, `infer/default.yaml`).
- `src/ciryn/` — Paquete Python tipado (`config`, `tokenizer`, `data`, `model`, `training`, `evaluation`, `inference`, `rag`, `api`, `utils`).
- `data_curated/` — Micro-corpora propios versionados en Git (`ciryn_identity_es_en.jsonl`, `ciryn_abstention_es_en.jsonl`, `ciryn_basics_and_switch_es_en.jsonl`, `ciryn_world_reference_es_en.jsonl`).
- `frontend/` — Aplicación web local **CIRYN-1 Studio** (Next.js 15.5, React 19, TypeScript `strict`, Tailwind CSS v4, toggle RAG + visor colapsable de fuentes).
- `scripts/` — CLIs reproducibles de pipeline, entrenamiento, evaluación, indexación RAG (`build_rag_index.py`), auditoría (`evaluate_v1_1_release.py`) y lanzadores locales (`start_ciryn.ps1`, `start_ciryn_local.py`).
- `experiments/` — Registros reproducibles `EXP-02`..`EXP-15` (`summary.json`, `config_resolved.json`, manifiestos de release/Drive y E2E).
- `tests/` — Suite automatizada de **`91` pruebas `pytest`** (más `6` pruebas nativas en `frontend/tests/`).

---

## Limitaciones Honestas (Regla 16)

`CIRYN-1-small-v1.1.0-beta` es un **modelo experimental de `10.62M` parámetros** entrenado en CPU doméstica:
- Con el **Mini-RAG local activado (`rag_enabled = true`)**, alcanza **`85.0 %`** de precisión factual combinada (**`100 %`** en español básico) y `100 %` en cambio estricto de idioma, pero **sin RAG** su memoria paramétrica factual abierta es limitada (`10 %`) y el razonamiento multi-paso o aritmética compleja son modestos.
- Su abstención abierta sin evidencia es **`50.0 %`** (gran avance desde `0.0 %` en `v1.0.0-beta`, aunque 1 prompt debajo del `60 %` nominal en preguntas no respondibles). **No debe utilizarse para asesoramiento médico, legal, financiero ni decisiones críticas.**
- Ventana de contexto máxima: **`512` tokens totales** (`<= 140` tokens asignados al pasaje RAG).

---

## Documentación Principal

- [Model Card `1.1.0-beta`](Documentacion/10_Versiones_y_Cambios/MODEL_CARD_CIRYN_1.md)
- [Auditoría Final `v1.0.0-beta` / `v1.1.0-beta` y Hoja de Ruta `CIRYN-2`](Documentacion/05_Evaluacion/AUDITORIA_FINAL_BETA.md)
- [Informe de Cierre de Fase 15](Documentacion/09_Informes_de_Fases/INFORME_CIERRE_FASE_15.md) · [Incidencias Fase 15 (`INC-022`)](Documentacion/07_Registro_de_Incidencias/REGISTRO_INCIDENCIAS_FASE_15.md)
- [Manual de Instalación](Documentacion/00_Gobierno_del_Proyecto/MANUAL_INSTALACION.md) · [Manual de Entrenamiento](Documentacion/04_Entrenamiento/MANUAL_ENTRENAMIENTO.md)
- [Registro de Experimentos](Documentacion/06_Registro_de_Experimentos/REGISTRO_EXPERIMENTOS.md) · [Changelog y Versionado](Documentacion/10_Versiones_y_Cambios/CHANGELOG_Y_VERSIONADO.md)
