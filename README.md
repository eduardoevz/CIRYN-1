# CIRYN-1 (`v1.0.0-beta`)

**CIRYN-1** es el primer modelo de lenguaje propio (**Decoder-only Transformer autoregresivo bilingüe ES/EN**) de **CIRYN — Artificial Intelligence Research & Development**, diseñado, tokenizado, preentrenado desde pesos aleatorios, ajustado conversacionalmente (SFT), evaluado y desplegado **100 % en local sobre CPU FP32** sin dependencias de APIs externas ni pesos preentrenados de terceros.

> **Estado oficial (`2026-12-01`):** **`CIRYN-1-small-v1.0.0-beta` CERTIFICADO (`BETA_APPROVED` 4/4 criterios §30.2)** · Etiqueta Git **`v1.0.0-beta`** · `12/12` fases (`Fases 00–11`) completadas bajo las 20 reglas del [Reglamento General de Desarrollo](Documentacion/00_Gobierno_del_Proyecto/REGLAMENTO_GENERAL_DE_DESARROLLO.md).

---

## Arquitectura y Artefactos Verificados

| Componente | Especificación Real Medida |
| :--- | :--- |
| **Release Certificado** | **`CIRYN-1-small-v1.0.0-beta`** (`40.52 MB` `.safetensors` FP32, SHA-256 `4098affb...`, respaldo Drive verificado) |
| **Arquitectura** | `CIRYNTransformer` (PyTorch puro): `L = 8`, `d_model = 256`, `n_heads = 4`, `n_kv_heads = 4`, `d_ff = 704`, `T = 512`, **RoPE**, **Pre-RMSNorm**, **SwiGLU**, **Weight Tying**, `bias = False` |
| **Parámetros Exactos** | **`10,621,184`** (`CIRYN-1-Small`); perfiles `Micro` (`7.41M`), `Plus` (`18.88M` GQA) y `Exp` (`42.22M` GQA) validados |
| **Tokenizador Propio** | **`CIRYN-Tok-v1`** (`Byte-Level BPE`, `V = 16,384`, NFC, `0 [UNK]`, `210/210` round-trip, 16 tokens ChatML, SHA-256 `7ae9dbf6...`) |
| **Pretraining (`dataset_v1`)** | **`212,008,960` tokens** (`54.86% ES / 45.14% EN`, Chinchilla $20N$) en **`31.59 h`** netas (12 sesiones CPU i5-1135G7, `0` NaN) |
| **SFT Conversacional** | Stage-1 (`12,273` conv.) + Stage-2 (`8,411` conv. concisas + `15%` replay pretraining, `loss_mask = -100`, `0` contaminación) |
| **Calidad Beta (`EXP-11`, `ngram=4`)** | `test_es/en PPL 60.60 / 68.14` (drift `+0.2426` nats) · **`im_end = 92.5%`** · **`rep-4 = 0.00%`** · `rep-2 = 2.96%` · `distinct-2 = 97.04%` |
| **Rendimiento Local CPU FP32** | **`123–166 tok/s`** con KV-cache (`TTFT 19.7 ms`), `100/100` generaciones sin fugas (`-2.22 MB` delta), **`571.2 MB`** RAM (API + Web Studio) |
| **Calidad de Software y Seguridad** | `77/77` `pytest` + `0` `ruff`/`mypy` + `6/6` tests Frontend + `0` `tsc`/`eslint` + `20/20` docs obligatorios + `0` secretos en `322` rutas Git |

---

## Arranque Rápido (`100%` Offline en Windows)

### 1. Instalar entorno Python y compilar `CIRYN-1 Studio`
```powershell
# Desde C:\Projects\CIRYN-1
uv sync --python 3.11 --extra tokenizer --extra data --extra api --extra dev

cd frontend
npm install
npm run build
cd ..
```

> **Pesos del modelo (`checkpoints/releases/CIRYN-1-small-v1.0.0-beta/`):** Por política de seguridad (Regla 12), los pesos `.safetensors` no se almacenan en GitHub. Si clonas en un equipo nuevo, descárgalos desde Google Drive `CIRYN-1-Backups/05_Releases_Safetensors/CIRYN-1-small-v1.0.0-beta/` y verifica su SHA-256 automáticamente al iniciar.

### 2. Iniciar `CIRYN-1 Studio` (API FastAPI + Web Next.js) en 1 comando
```powershell
# Windows PowerShell (inicia API 127.0.0.1:8000 + Web 127.0.0.1:3000 y abre el navegador):
.\scripts\start_ciryn.ps1

# Alternativa multiplataforma Python:
uv run python scripts/start_ciryn_local.py
```

### 3. Usar desde CLI o API FastAPI
```powershell
# Chat interactivo en terminal (ES / EN)
uv run ciryn-chat --lang es
uv run ciryn-chat --once "Hola, ¿quién eres?" --lang es

# Solo servidor API local FastAPI (GET /health, GET /model/info, POST /v1/chat JSON/SSE)
uv run ciryn-api
```

---

## Estructura del Repositorio

- `Documentacion/` — Los **20 documentos obligatorios** (§29), auditoría final Beta, incidencias (`INC-001`..`018`), ADRs e informes de cierre de las Fases 00–11.
- `Fases de implementacion/` — Plan Maestro (`PLAN_MAESTRO_CIRYN_1.md`) y planes individuales de Fases 01–11.
- `configs/` — Única fuente de verdad en YAML (`base.yaml`, `model/`, `tokenizer/`, `data/`, `train/`, `eval/`, `sft/`, `infer/default.yaml`).
- `src/ciryn/` — Paquete Python tipado (`config`, `tokenizer`, `data`, `model`, `training`, `evaluation`, `inference`, `api`, `utils`).
- `frontend/` — Aplicación web local **CIRYN-1 Studio** (Next.js 15.5, React 19, TypeScript `strict`, Tailwind CSS v4, `frontend/DESIGN.md`).
- `scripts/` — CLIs reproducibles de pipeline, entrenamiento, evaluación, auditoría (`audit_beta_release.py`) y lanzadores locales (`start_ciryn.ps1`, `start_ciryn_local.py`).
- `experiments/` — Registros reproducibles `EXP-02`..`EXP-11` (`summary.json`, `config_resolved.json`, manifiestos de release/Drive).
- `tests/` — Suite automatizada de `77` pruebas `pytest` (más `6` pruebas nativas en `frontend/tests/`).

---

## Limitaciones Honestas (Regla 16)

`CIRYN-1-small-v1.0.0-beta` es un **modelo experimental de `10.62M` parámetros** entrenado en CPU doméstica:
- Mantiene estructura conversacional limpia (`92.5%` `<|im_end|>`) y elimina bucles de 4-gramas (`0.00%`), pero su precisión factual, aritmética y razonamiento multi-paso son limitados (`0.91 / 2.0` en evaluación cualitativa humana).
- **Puede alucinar hechos con tono convincente.** No debe utilizarse para asesoramiento médico, legal, financiero ni decisiones críticas.
- Ventana de contexto máxima: **`512` tokens totales**. Cambio de idioma (`language_switch 30%`) y memoria de contexto (`40%`) son parciales.

---

## Documentación Principal

- [Model Card Final `1.0.0-beta`](Documentacion/10_Versiones_y_Cambios/MODEL_CARD_CIRYN_1.md)
- [Auditoría Final Beta y Hoja de Ruta `CIRYN-2`](Documentacion/05_Evaluacion/AUDITORIA_FINAL_BETA.md)
- [Informe de Cierre de Fase 11](Documentacion/09_Informes_de_Fases/INFORME_CIERRE_FASE_11.md)
- [Manual de Instalación](Documentacion/00_Gobierno_del_Proyecto/MANUAL_INSTALACION.md) · [Manual de Entrenamiento](Documentacion/04_Entrenamiento/MANUAL_ENTRENAMIENTO.md)
- [Registro de Experimentos](Documentacion/06_Registro_de_Experimentos/REGISTRO_EXPERIMENTOS.md) · [Changelog y Versionado](Documentacion/10_Versiones_y_Cambios/CHANGELOG_Y_VERSIONADO.md)
