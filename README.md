<div align="center">

<img src="Documentacion/assets/ciryn1_banner.svg" alt="CIRYN-1 v1.1.0-beta — Bilingual LLM + Local Mini-RAG Built 100% From Scratch on CPU" width="100%" />

<br/>

[![Release](https://img.shields.io/badge/release-v1.1.0--beta-2FB3A4?style=flat-square)](https://github.com/eduardoevz/CIRYN-1/releases/tag/v1.1.0-beta)
[![Parameters](https://img.shields.io/badge/parameters-10.62M-151A22?style=flat-square&logoColor=white)](Documentacion/01_Arquitectura/ARQUITECTURA_MODELO_CIRYN_1.md)
[![Hardware](https://img.shields.io/badge/hardware-100%25_CPU_FP32-1E293B?style=flat-square)](Documentacion/02_Investigacion/ESTUDIO_DE_VIABILIDAD_Y_HARDWARE.md)
[![Python](https://img.shields.io/badge/python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Frontend](https://img.shields.io/badge/studio-Next.js_15_%2B_TS_strict-0E1116?style=flat-square&logo=nextdotjs&logoColor=white)](Documentacion/01_Arquitectura/ARQUITECTURA_APLICACION.md)
[![Tests](https://img.shields.io/badge/tests-91_pytest_%2B_6_UI_passing-16A34A?style=flat-square)](Documentacion/05_Evaluacion/PLAN_DE_PRUEBAS.md)
[![Offline](https://img.shields.io/badge/inference-100%25_offline-0F766E?style=flat-square)](Documentacion/01_Arquitectura/ARQUITECTURA_INFERENCIA.md)

**Un ciclo completo de ingeniería de LLM — desde el tokenizador Byte-Level BPE y pesos aleatorios hasta un asistente conversacional bilingüe (ES/EN) con Mini-RAG local, streaming SSE y aplicación web — construido y certificado 100 % en un portátil sin GPU.**

[Arquitectura](#-arquitectura-del-sistema) · [Resultados Medidos](#-resultados-medidos-y-evolución) · [Ejemplos Reales](#-salidas-reales-sin-editar) · [Arranque en 2 Minutos](#-arranque-rápido-2-min-sin-reentrenar) · [Ingeniería CPU](#-hallazgos-de-ingeniería-comprobados-en-cpu) · [Limitaciones Honestas](#-limitaciones-honestas-regla-16) · [Documentación](#-documentación-y-trazabilidad)

</div>

---

## ¿Qué es CIRYN-1?

**CIRYN-1** es el primer modelo de lenguaje propio desarrollado por **CIRYN — Artificial Intelligence Research & Development**. A diferencia de proyectos que envuelven APIs externas o ajustan modelos preentrenados de terceros, **cada pieza de CIRYN-1 fue diseñada, entrenada, medida y auditada desde cero en una laptop Intel Core i5-1135G7 (4 núcleos, 16 GB RAM, sin GPU)**:

- **Cero pesos preentrenados de terceros y cero APIs externas** durante entrenamiento o inferencia.
- **Tokenizador propio (`CIRYN-Tok-v1`):** Byte-Level BPE de `16,384` tokens optimizado para paridad español/inglés (`0` `[UNK]`, `210/210` *round-trip* sin pérdidas, 16 tokens especiales ChatML).
- **Transformer Decoder-only moderno en PyTorch puro:** `10,621,184` parámetros con **RoPE**, **Pre-RMSNorm**, **SwiGLU**, **Weight Tying**, soporte **GQA** escalable y **KV-cache** con caché de prefijo de sistema (`-28 %` TTFT).
- **Pretraining óptimo Chinchilla (`20N`):** `212,008,960` tokens bilingües limpios y descontaminados (`54.9 % ES / 45.1 % EN`) en `31.59 h` de CPU con `0` `NaN`.
- **SFT v2 extractivo + Model Soup convexo:** ajustado para lectura comprensiva sobre contexto, abstención honesta y cambio estricto de idioma (`ES ↔ EN`), logrando mejor perplejidad que `v1.0.0-beta` (`-4.49` ES / `-4.39` EN puntos PPL frente a `EXP-11`; `-5.33` media geométrica en `EXP-14`).
- **Mini-RAG 100 % local y offline (`SQLite FTS5 / BM25`):** `25,272` fichas bilingües (`16.41 MB`) + soporte instantáneo para tus propios archivos `.md`/`.txt` en **`1.6–6.2 ms`**, sin embeddings externos ni GPU.
- **Producto completo (`CIRYN-1 Studio` + FastAPI + CLI):** streaming SSE en tiempo real, citas verificables colapsables, `118 tok/s` en CPU y solo **`587 MB` de RAM combinada**.

---

## Arquitectura del Sistema

```mermaid
flowchart LR
    User["Usuario (ES / EN)<br/>Navegador o Terminal"] --> Studio["CIRYN-1 Studio<br/>Next.js 15 · React 19 · TS strict"]
    User --> CLI["CLI Interactiva<br/>uv run ciryn-chat"]
    Studio -->|"HTTP / SSE (127.0.0.1:8000)"| API["FastAPI Local<br/>Semáforo CPU · CancelScope · event: sources"]
    CLI --> Gen
    API --> RAG["Mini-RAG Local (src/ciryn/rag/)<br/>SQLite FTS5 + BM25 · Compuerta anti-ruido · <=140 tok"]
    RAG <--> KB[("ciryn_kb_v1.sqlite<br/>25,272 fichas · 16.41 MB<br/>+ data/rag/user_docs/")]
    API --> Gen["CIRYNGenerator (FP32 AVX-512)<br/>min_p=0.08 · KV-Cache Prefijo · No-Penalty RAG"]
    Gen --> Model["CIRYNTransformer (10.62M)<br/>8L · d=256 · 4H · RoPE · RMSNorm · SwiGLU"]
    Model <--> Tok["CIRYN-Tok-v1<br/>16,384 Byte-Level BPE · ChatML v1"]
```

### Especificación Técnica Verificada (`CIRYN-1-small-v1.1.0-beta`)

| Componente | Especificación Real Medida |
| :--- | :--- |
| **Release Certificado** | [`CIRYN-1-small-v1.1.0-beta`](https://github.com/eduardoevz/CIRYN-1/releases/tag/v1.1.0-beta) · `40.52 MB` `.safetensors` FP32 (*zero-pickle*) · `SHA-256: 451c91e4...` |
| **Arquitectura** | `CIRYNTransformer` (`L=8, d=256, H=4, KV=4, d_ff=704, T=512`), RoPE ($\theta=10{,}000$), Pre-RMSNorm, SwiGLU, Weight Tying, `bias=False` *(perfiles `Micro 7.41M`, `Plus 18.88M GQA` y `Exp 42.22M GQA` validados en tests)* |
| **Tokenizador** | `CIRYN-Tok-v1` (`V=16,384`, NFC, fertilidad ES `1.5304` / EN `1.5983`, ratio `0.9575`, `0 [UNK]`, `SHA-256: 7ae9dbf6...`) |
| **Pretraining (`dataset_v1`)** | `212,008,960` tokens (`6,470` pasos, `54.86 % ES / 45.14 % EN`) en `31.59 h` CPU (`1,864 tok/s`, pico `1.11 GB` RAM, `0` NaN) |
| **SFT v2 + Model Soup** | QA extractivo ES/EN (`SQuAD-es`, `MLQA`, `XQuAD`, `SQuAD v2`) + abstención + `language_switch` + `20 %` replay + Model Soup convexo ($\alpha = 0.70$) |
| **Mini-RAG Local** | `sqlite3` FTS5 (`unicode61 remove_diacritics 2`) + `bm25(4.0, 1.0)` · `25,272` fichas (`12.5k` Wiki ES + `12.5k` Wiki EN `CC BY-SA 4.0` + `230` almanaque + `42` docs + `user_docs/`) |
| **Inferencia CPU FP32** | **`117.9 tok/s`** media (`151.7` máx), **`13.2 ms` TTFT**, **`1.60 ms` p50 / `3.52 ms` p95** búsqueda RAG, **`587.05 MB` RAM** (FastAPI + Next.js) |
| **Calidad & Seguridad** | **`91/91` `pytest`** · `0` `ruff` · `0` `mypy` (`56` archivos) · **`6/6` tests UI** · `0` `tsc`/`eslint` · **`20/20` docs** · `0` secretos en `382` rutas Git |

---

## Resultados Medidos y Evolución

### 1. Convergencia del Pretraining desde Cero (`EXP-06-PRETRAIN-SMALL-001`)

<div align="center">
  <img src="Documentacion/assets/ciryn1_pretraining_curve.svg" alt="Curva real de pérdida de validación de pretraining de CIRYN-1-Small en 212M tokens" width="100%" />
</div>

### 2. Salto de Capacidades: `v1.0.0-beta` → `v1.1.0-beta` (`EXP-15-EVAL-V1_1-FINAL`)

<div align="center">
  <img src="Documentacion/assets/ciryn1_v1_vs_v1_1.svg" alt="Comparativa medida de métricas entre CIRYN-1 v1.0.0-beta y v1.1.0-beta con Mini-RAG" width="100%" />
</div>

| Métrica Oficial (`EXP-15-EVAL-V1_1-FINAL`) | `v0.5.0-alpha` (Base) | `v1.0.0-beta` (`EXP-15`, decod. F12) | `v1.1.0-beta` (RAG OFF) | **`v1.1.0-beta` (RAG ON)** |
| :--- | :---: | :---: | :---: | :---: |
| **Precisión factual combinada (`20` prompts)** | — | `20.0 %` | `50.0 %` | **`85.0 %`** (`17/20`) |
| **Hechos básicos del mundo (`10` prompts)** | — | `40.0 %` | `10.0 %` | **`80.0 %`** (**`100 %` ES** / `60 %` EN) |
| **Lectura extractiva con contexto (`10` prompts)** | — | `0.0 %` | **`90.0 %`** | **`90.0 %`** (`100 %` ES / `80 %` EN) |
| **Cambio estricto de idioma `ES ↔ EN` (`10`)** | — *(chat_sw: `0.0 %`, `EXP-08`)* | `10.0 %` | **`100.0 %`** | **`100.0 %`** (`chat_sw: 90.0 %`) |
| **Cierre limpio `<\|im_end\|>` (`80` chat)** | `0.00 %` *(`EXP-08`)* | `96.25 %` | **`100.0 %`** | **`100.0 %`** (`80/80`) |
| **Repetición `rep-4` / `rep-2` (`80` chat)** | `8.45 %` / `15.16 %` *(`EXP-08`)* | `0.00 %` / `4.20 %` | **`0.00 %` / `2.05 %`** | **`0.00 %` / `2.05 %`** |
| **Falsos rechazos en chat normal (`50` prompts)** | — | `6.0 %` | **`8.0 %`** | **`8.0 %`** (`2/80` disparos RAG) |
| **Perplejidad no vista `test_es` / `test_en`** | `47.43` / `53.58` *(`EXP-07`)* | `60.60` / `68.14` *(`EXP-11`)* | **`56.11` / `63.75`** | **`56.11` / `63.75`** *(drift `+0.1708`)* |
| **Abstención honesta sin evidencia (`10`)** | — | `0.0 %` | **`50.0 %`** | **`50.0 %`** *(0 ruido inyectado)* |
| **Resistencia `100/100` / Latencia FTS5 `p95`** | `100/100` *(`EXP-07`)* / — | `100/100` *(`EXP-09`, `v0.6.1-sft`)* / — | — | **`100/100` (`117.9 tok/s`) / `3.52 ms` (`KB`) · `6.24 ms` (`eval`)** |

> *Fuentes de la tabla:* `EXP-15-EVAL-V1_1-FINAL/summary.json` (3 brazos bajo perfil de decodificación Fase 12 `T=0.45, k=20, p=0.85, min_p=0.08`, más `stability_100`); `EXP-15-RAG-INDEX-001/summary.json` (`p95 = 3.52 ms` en benchmark KB de 40 consultas); `EXP-11-EVAL-BETA-FINAL/summary.json` (PPL `v1.0.0-beta`; con decodificación Fase 11 `T=0.70` obtuvo `im_end 92.50 %` y `rep-2 2.96 %`); `EXP-09-INFER-BENCH-001/summary.json` (`100/100` sobre pesos equivalentes `v0.6.1-sft`); `EXP-08-EVAL-CHAT-002/summary.json` (chat base `v0.5.0-alpha`); `EXP-07-EVAL-BASE-001/summary.json` (PPL y `100/100` base `v0.5.0-alpha`). Ver [`REGISTRO_EXPERIMENTOS.md`](Documentacion/06_Registro_de_Experimentos/REGISTRO_EXPERIMENTOS.md).

---

## Salidas Reales (Sin Editar ni *Cherry-Picking*)

Tomadas literalmente de [`factual_40_v1_1_rag_on.json`](experiments/EXP-15-EVAL-V1_1-FINAL/factual_40_v1_1_rag_on.json) y [`e2e_v1_1_verification.json`](experiments/EXP-15-EVAL-V1_1-FINAL/e2e_v1_1_verification.json) bajo el perfil de producción (`T=0.45, k=20, p=0.85, min_p=0.08, rep=1.15, ngram=4`):

- **Factual ES con cita local (`2.55 ms` FTS5 · `19.6 ms` TTFT):**
  > **Usuario:** *¿Cuál es la capital de Francia?*
  > **CIRYN-1:** `Según el contexto: la capital de Francia es París.` *(Fuente: `Francia · CIRYN Reference`)*
- **Documento privado del usuario indexado en `< 1 s` (`data/rag/user_docs/`):**
  > **Usuario:** *¿Cuál es el código interno del servidor Orión-99?*
  > **CIRYN-1:** `Según el contexto: el código interno del servidor Orión-99 es DELTA-7741.` *(Fuente: `Proyecto Orión-99 · User Document`)*
- **Saludo casual (compuerta anti-ruido omite RAG automáticamente):**
  > **Usuario:** *Hola, ¿cómo estás?*
  > **CIRYN-1:** `¡Hola! Soy CIRYN-1. ¿En qué puedo ayudarte hoy?` *(Fuentes: `[]`)*
- **Abstención honesta ante preguntas futuras (`rag_used = false` por consistencia de año `2042`):**
  > **Usuario:** *Who will win the football World Cup in the year 2042?*
  > **CIRYN-1:** `I cannot confirm that because it is beyond my knowledge and I do not have internet access.`
- **Ejemplo real de limitación (honestidad Regla 16 — copia de oración secundaria en inglés):**
  > **Usuario:** *What is the chemical formula of water?*
  > **CIRYN-1:** `Based on the context: Water is composed of two hydrogen atoms and one oxygen atom; it boils at 100 degrees Celsius...` *(recuperó `Water (H2O)` en `2.92 ms`, pero copió la segunda oración descriptiva en lugar de `H2O`).*

---

## Hallazgos de Ingeniería Comprobados en CPU

Algunas decisiones clave que nacieron de medir en hardware real en lugar de asumir teoría genérica:

1. **FP32 AVX-512 superó a INT8 dinámico por `+89.8 %` (`EXP-09`):** En un Transformer compacto (`d=256`), el sobrecoste por paso de cuantizar activaciones en `B=1` redujo la velocidad de `152.5 → 80.4 tok/s` y empeoró la perplejidad `+7.8 %` → decisión medida: **`KEEP_FP32`**.
2. **Desactivar `repetition_penalty` sobre el pasaje RAG duplicó la precisión (`INC-022`):** Penalizar tokens del prompt dentro de `[Contexto local]` castigaba las propias respuestas (`"París"`, `"Room 314"`). Aplicar `repetition_penalty = 1.15` únicamente a los tokens generados + un prefijo BPE exacto sin espacio final disparó la precisión factual RAG de **`40 % → 85 %`**.
3. **Caché KV del `system_prompt` + `min_p = 0.08` (`EXP-12`):** Pre-calentar ES (`47` tok) y EN (`45` tok) en `~1.3 MB` RAM redujo el TTFT medio en **`-27.98 %`** (`18.24 → 13.14 ms`) con paridad exacta `60/60` y redujo anomalías léxicas en `-75 %`.
4. **Puerta científica real en Annealing (`EXP-13`):** Tras entrenar `39.98M` tokens educativos adicionales (`6.40 h`), la evaluación sobre `test_es`/`test_en` mostró que `v0.5.0-alpha` (`47.43 / 53.58` PPL) seguía venciendo a `v0.7.0-anneal` (`48.71 / 53.88` PPL) → se ejecutó el veredicto **`KEEP_V0_5_0_ALPHA`** sin introducir regresiones.

---

## Arranque Rápido (`~2 min`, Sin Reentrenar, `100 %` Offline)

> **Requisitos:** Windows 10/11 (o Linux/macOS), **Git**, **Python 3.11**, **[`uv`](https://docs.astral.sh/uv/)**, **Node.js 20+ LTS** y **[GitHub CLI (`gh`)](https://cli.github.com/)** *(o descarga manual desde [GitHub Releases](https://github.com/eduardoevz/CIRYN-1/releases/tag/v1.1.0-beta))*.

### 1. Clonar, instalar y descargar pesos + Mini-RAG verificados con `SHA-256`
```powershell
git clone https://github.com/eduardoevz/CIRYN-1.git
cd CIRYN-1

# 1) Instalar entorno Python 3.11 (PyTorch CPU + tokenizador + API)
uv sync --python 3.11 --extra tokenizer --extra data --extra api --extra dev

# 2) Descargar pesos v1.1.0-beta + índice Mini-RAG (25,272 fichas) desde GitHub Releases
gh auth login
uv run python scripts/fetch_release_assets.py --tag v1.1.0-beta
#    (Sin gh CLI: descarga los .zip desde Releases y usa `--from-dir C:\Users\<tu-usuario>\Downloads`)
#    (Opcional: agrega `--include-alpha` para bajar también el modelo base v0.5.0-alpha)

# 3) Compilar el build ligero de CIRYN-1 Studio
cd frontend
npm install
npm run build
cd ..
```

### 2. Iniciar `CIRYN-1 Studio` en 1 comando
```powershell
# Windows PowerShell — arranca FastAPI (127.0.0.1:8000) + Next.js (127.0.0.1:3000) y abre el navegador:
.\scripts\start_ciryn.ps1

# Alternativa multiplataforma en Python:
uv run python scripts/start_ciryn_local.py
```

### 3. Consultar tus propios documentos locales o chatear en terminal
```powershell
# 1) Copia archivos .md o .txt en data\rag\user_docs\ e indexa en < 1 segundo (sin tocar Wikipedia):
uv run ciryn-rag-index

# 2) Chat interactivo en terminal (ES / EN, con /rag on|off|status, /lang, /params):
uv run ciryn-chat --lang es
uv run ciryn-chat --once "¿Cuál es la capital de Francia?" --lang es

# 3) Levantar únicamente el servidor API FastAPI (GET /health, GET /model/info, POST /v1/chat JSON/SSE):
uv run ciryn-api
```

<details>
<summary><strong>Reconstruir datasets o reentrenar desde cero (opcional — solo para experimentación ML)</strong></summary>

Los ~`1.9 GB` de datasets públicos descargados no contaminan GitHub (Regla 12); cada etapa cuenta con su script reproducible conectado a `configs/`:

```powershell
# Pretraining base (250.5M tokens) y entrenamiento por sesiones
uv run python scripts/build_dataset.py
uv run python scripts/train.py --model-config configs/model/small_10m.yaml --config configs/train/pretrain_small_v1.yaml

# SFT v2 extractivo + abstención + language_switch + Model Soup
uv run python scripts/prepare_sft_v2.py --profile full
uv run python scripts/prepare_sft_v2.py --profile polish
uv run python scripts/train_sft.py --config configs/sft/sft_small_v2_c2.yaml
uv run python scripts/train_sft.py --config configs/sft/sft_small_v2_c3.yaml
uv run python scripts/merge_sft2_soup.py

# Reconstruir índice Mini-RAG desde cero y ejecutar certificación completa v1.1.0-beta
uv run python scripts/build_rag_index.py
uv run python scripts/evaluate_v1_1_release.py --experiment-id EXP-15-EVAL-V1_1-FINAL --promote-v1-1
```

Consulta la guía completa paso a paso en [`Documentacion/04_Entrenamiento/MANUAL_ENTRENAMIENTO.md`](Documentacion/04_Entrenamiento/MANUAL_ENTRENAMIENTO.md).

</details>

---

## Metodología de Ingeniería y Estructura del Repositorio

**CIRYN-1** fue desarrollado en **16 fases auditadas (`Fases 00–15`)** bajo una metodología híbrida **Phase-Gate Iterativo + SDD (*Spec-Driven*) + EDD (*Evaluation-Driven*) + ADRs (`001`–`009`) + MLOps reproducible**:

- **Calidad automatizada:** `uv run ruff check src tests scripts` (`0` err) · `uv run mypy src` (`0` err en 56 archivos) · `uv run pytest -v` (`91/91` verdes) · `frontend` `npm run test && npm run typecheck && npm run lint && npm run build` (`6/6` verdes, `0` err).
- **Seguridad y trazabilidad:** carga *zero-pickle* `.safetensors`, `SHA-256` obligatorio, `0` secretos en `382` rutas históricas Git, releases inmutables etiquetados (`v1.0.0-beta`, `v1.1.0-beta`) y respaldo externo verificado.

<details>
<summary><strong>Ver mapa completo de carpetas del repositorio</strong></summary>

```text
CIRYN-1/
├── src/ciryn/                # Paquete Python tipado (src-layout, 10 módulos)
│   ├── config/               # Esquemas Pydantic inmutables + cargador YAML
│   ├── tokenizer/            # Byte-Level BPE CIRYN-Tok-v1 + plantilla ChatML
│   ├── data/                 # Ingesta streaming, limpieza, MinHash, PII, SFTDataset
│   ├── model/                # CIRYNTransformer puro PyTorch (RoPE, RMSNorm, SwiGLU, GQA, KV-cache)
│   ├── training/             # CIRYNTrainer, CIRYNSFTTrainer, checkpoint SHA-256, ExperimentTracker
│   ├── evaluation/           # PPL, rep-n/distinct-n, chat_eval, factual_eval, tech_bench
│   ├── inference/            # min_p, no_repeat_ngram, loader zero-pickle, CIRYNGenerator, CLI
│   ├── rag/                  # Mini-RAG local SQLite FTS5/BM25 (normalizer, store, retriever, ingest)
│   ├── api/                  # FastAPI SSE local (schemas, app, server)
│   └── utils/                # Logging estructurado, psutil y determinismo
├── frontend/                 # CIRYN-1 Studio (Next.js 15.5, React 19, TS strict, Tailwind v4)
├── configs/                  # Única fuente de verdad en YAML (model, data, train, sft, eval, rag, infer)
├── scripts/                  # CLIs reproducibles, fetch_release_assets.py y lanzadores start_ciryn.*
├── tests/                    # 91 pruebas pytest (causalidad, KV-cache, SHA-256, fuzzing FTS5, API)
├── artifacts/tokenizer/      # Artefacto congelado CIRYN-Tok-v1 (479 KB + checksums.json)
├── data_curated/             # 4 micro-corpora propios en JSONL (identidad, abstención, switch, almanaque)
├── experiments/              # Registros auditables EXP-02..EXP-15 (summary.json, configs, E2E)
├── control_entrenamiento/    # Lanzadores .bat seguros para pausar/reanudar sesiones largas en Windows
├── Fases de implementacion/  # Plan Maestro, Anexo v1.1.0-beta y 15 planes individuales (18 apartados)
└── Documentacion/            # 20 documentos obligatorios, 9 ADRs, INC-001..022, 16 informes y SVGs
```

</details>

---

## Limitaciones Honestas (Regla 16)

`CIRYN-1-small-v1.1.0-beta` es un **modelo experimental de `10.62M` parámetros** entrenado en CPU doméstica — **no compite con modelos comerciales de decenas o cientos de miles de millones de parámetros**:

- **Memoria paramétrica acotada:** Con el Mini-RAG activado responde hechos verificables al **`85.0 %`** (`100 %` ES básico) y extrae datos de tus documentos al **`90.0 %`**, pero **sin RAG** acierta solo ~`10 %` de hechos abiertos y no sirve para programación compleja ni matemáticas multi-paso.
- **Abstención parcial (`50.0 %` sin RAG):** Aunque mejoró radicalmente desde `0.0 %` en `v1.0.0-beta`, aún puede alucinar ante preguntas fuera de dominio o con distractores. **No utilizar para asesoramiento médico, legal, financiero ni decisiones críticas.**
- **Búsqueda léxica y ventana fija (`512` tokens):** SQLite FTS5/BM25 busca coincidencias de palabras (no embeddings semánticos de terceros) y presupuesta `<= 140` tokens de contexto dentro de la ventana de `512`. En fichas multioración en inglés ocasionalmente copia la segunda oración en vez de la primera (`60 %` EN vs `100 %` ES).

---

## Documentación y Trazabilidad

| Documento | Contenido |
| :--- | :--- |
| [Model Card `CIRYN-1-small-v1.1.0-beta`](Documentacion/10_Versiones_y_Cambios/MODEL_CARD_CIRYN_1.md) | Linaje inmutable, arquitectura, licencias de datos, métricas consolidadas y límites |
| [Auditoría Final `v1.0.0-beta` / `v1.1.0-beta` y Hoja de Ruta](Documentacion/05_Evaluacion/AUDITORIA_FINAL_BETA.md) | Certificaciones §30.2 y §30.3, seguridad Git, Drive SHA-256 y escalado `CIRYN-2` |
| [Manual de Instalación](Documentacion/00_Gobierno_del_Proyecto/MANUAL_INSTALACION.md) · [Manual de Entrenamiento](Documentacion/04_Entrenamiento/MANUAL_ENTRENAMIENTO.md) | Despliegue en 2 min desde Releases y reconstrucción completa de datasets/entrenamientos |
| [Arquitectura del Modelo](Documentacion/01_Arquitectura/ARQUITECTURA_MODELO_CIRYN_1.md) · [Inferencia y Mini-RAG](Documentacion/01_Arquitectura/ARQUITECTURA_INFERENCIA.md) · [CIRYN-1 Studio](Documentacion/01_Arquitectura/ARQUITECTURA_APLICACION.md) | Diseño interno de Transformer, `min_p`, KV-cache, SQLite FTS5 y frontend |
| [ADRs `001–005`](Documentacion/08_Decisiones_Tecnicas/ADRS_FASE_00.md) · [ADRs `006–009`](Documentacion/08_Decisiones_Tecnicas/ADRS_EXTENSION_V1_1.md) | Decisiones técnicas documentadas con comparativa de alternativas |
| [Registro de Experimentos](Documentacion/06_Registro_de_Experimentos/REGISTRO_EXPERIMENTOS.md) · [Incidencias Fase 15 (`INC-022`)](Documentacion/07_Registro_de_Incidencias/REGISTRO_INCIDENCIAS_FASE_15.md) | Bitácora reproducible `EXP-02`..`EXP-15` y resolución transparente de incidencias |
| [Informe de Cierre Fase 15](Documentacion/09_Informes_de_Fases/INFORME_CIERRE_FASE_15.md) · [Changelog y Versionado](Documentacion/10_Versiones_y_Cambios/CHANGELOG_Y_VERSIONADO.md) | Cierre oficial de las 16 fases e historial completo de versiones |

---

<div align="center">
  <sub>Construido con disciplina científica y transparencia total bajo las 20 reglas de <a href="AGENTS.md">AGENTS.md</a> · <strong>CIRYN — Artificial Intelligence Research &amp; Development</strong></sub>
</div>
