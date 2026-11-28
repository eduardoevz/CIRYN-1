# PLAN MAESTRO DE IMPLEMENTACIÓN DE CIRYN-1
## CIRYN — Artificial Intelligence Research & Development

- **Documento:** Plan Maestro de Implementación (Fase 0)
- **Versión:** `0.1.0-plan`
- **Estado:** Borrador completo pendiente de revisión y aprobación humana (Regla 5 y Regla 20)
- **Fecha:** 2026-11-28
- **Gobernanza:** Subordinado estrictamente al [Reglamento General de Desarrollo](../../Documentacion/00_Gobierno_del_Proyecto/REGLAMENTO_GENERAL_DE_DESARROLLO.md)

> **Convención de rigor epistemológico (Regla 6 y Regla 16):** En todo este documento se distingue explícitamente entre **[HECHO VERIFICADO]** (observado en el equipo o confirmado en documentación oficial/literatura), **[RECOMENDACIÓN]** (propuesta técnica fundamentada), **[ESTIMACIÓN]** (cálculo teórico pendiente de medición local), **[HIPÓTESIS]** (supuesto técnico a validar experimentalmente) y **[DECISIÓN PENDIENTE]** (requiere confirmación humana antes de Fase 1).

---

## 1. Resumen Ejecutivo

CIRYN-1 es la primera iniciativa formal de investigación y desarrollo de un **Large Language Model (LLM) propio** por parte de CIRYN, diseñado como un **Transformer Decoder-only autoregresivo entrenado desde pesos aleatorios**, con tokenizador propio, pipeline de datos auditable, inferencia local e interfaz conversacional, ejecutado inicialmente en una laptop **Dell Inspiron 15 3520 (Intel Core i5-1135G7, 16 GB RAM DDR4-3200 dual-channel, NVMe 1 TB, sin GPU dedicada, Windows 11)**.

### Hallazgos críticos de la auditoría e investigación (Fase 0)
1. **Entorno real verificado [HECHO VERIFICADO]:**
   - CPU **Intel Core i5-1135G7** (4 núcleos físicos / 8 hilos, 5 MB L2, 8 MB L3) con soporte confirmado de **AVX, AVX2 y AVX-512F** (y VNNI), pero **sin soporte nativo de `AVX512_BF16` ni Intel AMX** (confirmado en documentación oficial de Intel para microarquitectura Tiger Lake).
   - **16 GB RAM DDR4-3200 en configuración dual-channel (2 × 8 GB)** (~15.74 GiB visibles para Windows; **4.65 GiB libres** en el momento de la auditoría; `pagefile.sys` de 8 GB).
   - **Intel Iris Xe Graphics (80 EUs)** integrada; **no soportada oficialmente** por PyTorch XPU nativo (reservado a Intel Arc y Core Ultra Meteor Lake+) y con estabilidad/cobertura limitada en `torch-directml`. Por tanto, el entrenamiento inicial es **estrictamente en CPU (FP32)**.
   - **SSD NVMe Kingston 1 TB (`KINGSTON SFYRSK1000G`)** con **313.15 GiB libres**, excelente para lectura `mmap` de datasets tokenizados.
   - Ya se encuentran instalados **Python 3.11.9**, Python 3.14.7, **uv 0.13.6**, **Git 2.55.0** y **Node.js v24.19.0 / npm 11.17.0**. No existe compilador C/C++ (`cl.exe`, `gcc`) ni `cargo` instalados.
   - **Riesgo operativo crítico detectado:** el directorio actual del proyecto (`C:\Users\eduem\OneDrive\Desktop\Ciryn AI`) está **dentro de OneDrive**, lo cual pone en riesgo `.git/`, entornos virtuales, datasets y checkpoints por bloqueos de sincronización y agotamiento de cuota.

2. **Decisión arquitectónica recomendada [RECOMENDACIÓN]:**
   - **Tokenizador propio:** **Byte-Level BPE** entrenado con Hugging Face `tokenizers` (Rust, wheels binarios para Windows) con vocabulario **$V = 16{,}384$** (potencia de 2 óptima para alineación AVX-512) sobre corpus balanceado **55% Español / 45% Inglés**, garantizando cero tokens `[UNK]`, representación fiel de acentos (`á, é, í, ó, ú, ü, ñ, ¿, ¡`) y almacenaje compacto en `uint16` (2 bytes/token).
   - **Arquitectura del modelo:** Decoder-only Transformer moderno con **RoPE**, **Pre-RMSNorm**, **SwiGLU**, **atención causal (MHA/GQA configurable)** y **Weight Tying** (sin sesgos lineales).
   - **Perfiles escalonados (mismo código, mismo tokenizador):**
     - `CIRYN-1-Micro` (**7.41M** parámetros, $L=4, d=256, T=256$): pruebas de humo, debugging y validación end-to-end (Fases 4–5).
     - `CIRYN-1-Small` (**10.62M** parámetros, $L=8, d=256, n_h=4, d_{ff}=704, T=512$): **perfil recomendado para entrenamiento completo en CPU local** (~170 MB estado estático FP32+AdamW; ~1.7–2.2 GB RAM pico; ~212M tokens óptimo Chinchilla, ejecutable en sesiones reanudables de ~37–75 h totales estimadas **[ESTIMACIÓN]**).
     - `CIRYN-1-Plus` (**18.88M**, GQA 3:1) y `CIRYN-1-Exp` (**42.22M**, GQA 4:1): perfiles de escalamiento opcional o GPU futura.

3. **Expectativas honestas (Regla 10 y Regla 16):**
   - Con 10.62M parámetros entrenados en CPU local, CIRYN-1 podrá demostrar **aprendizaje real desde cero**, coherencia gramatical en frases y párrafos cortos bilingües, seguimiento de formatos conversacionales simples e inferencia local fluida (>40 tokens/s estimados).
   - **No** alcanzará razonamiento complejo, conocimiento enciclopédico confiable ni capacidades equivalentes a modelos de 1B–70B+ parámetros. La arquitectura queda preparada para escalar sin rediseño cuando se disponga de GPU dedicada o cómputo en la nube.

---

## 2. Definición del Proyecto

| Atributo | Especificación |
| :--- | :--- |
| **Nombre oficial** | CIRYN-1 |
| **Organización** | CIRYN — Artificial Intelligence Research & Development |
| **Categoría** | Small / Large Language Model (SLM/LLM) propietario |
| **Familia arquitectónica** | GPT / Decoder-only Transformer autoregresivo |
| **Entrenamiento** | Desde pesos aleatorios (*from scratch*), sin inicialización con pesos preentrenados |
| **Idiomas iniciales** | Español (prioritario) e Inglés; diseño extensible a lenguas romances y germánicas |
| **Plataforma inicial** | Windows 11 x64 local (CPU Intel Core i5-1135G7) |
| **Naturaleza** | Investigación aplicada, ingeniería reproducible y base de la familia CIRYN |
| **Licencia objetivo del código** | **[DECISIÓN PENDIENTE]** (a definir por CIRYN; compatible con datasets Apache 2.0 / ODC-By / CC BY-SA según uso) |

### Contradicciones normativas detectadas y resueltas (Reglamento General)
Antes de proponer el diseño final, se detectaron cuatro tensiones entre el Prompt Maestro, el Reglamento General y el entorno real:
1. **`docs/` (Sección 13 Prompt Maestro) vs. `Documentacion/` y `Fases de implementacion/` (Reglas 1 y 3):** Por prioridad del Reglamento, se eliminó `docs/` y se consolidó toda la documentación en `Documentacion/` y los planes en `Fases de implementacion/` (única fuente de verdad, Regla 7).
2. **Creación de archivos en Fase 0 (Sección 22 #2 vs. Regla 20):** Se respeta la Regla 20 creando exclusivamente nuevos documentos de planificación en `Documentacion/` y `Fases de implementacion/` sin tocar archivos preexistentes, sin código ni instalaciones.
3. **Cierre con Git/GitHub (Reglas 2, 4, 19) vs. Fase 0 sin repositorio Git:** No existe repositorio Git inicializado ni remoto configurado; por Regla 20 no se ejecuta `git init` todavía y se documenta el estado local conforme a la Regla 4.
4. **Regla 12 (sin checkpoints en GitHub) vs. Regla 18 (respaldo externo obligatorio de checkpoints):** Se resuelve proponiendo un almacenamiento externo de respaldo fuera del repositorio Git (disco externo o carpeta de respaldo explícita en nube/OneDrive separada del directorio de trabajo).

---

## 3. Objetivos y Alcance

### 3.1. Objetivo general
Diseñar, construir, entrenar desde cero, evaluar y desplegar localmente un modelo Transformer autoregresivo bilingüe (español/inglés) denominado **CIRYN-1**, junto con su tokenizador, pipeline de datos auditable, motor de inferencia local e interfaz conversacional, bajo ingeniería reproducible y compatible con hardware CPU de 16 GB RAM.

### 3.2. Objetivos específicos verificables
1. Construir y validar un tokenizador Byte-Level BPE propio ($V = 16{,}384$) optimizado para español e inglés.
2. Implementar un pipeline de datos auditable (licencias, limpieza, deduplicación, detección de idioma, filtrado PII, tokenización `uint16` `mmap`).
3. Implementar la arquitectura Transformer Decoder-only modular en PyTorch puro con pruebas unitarias matemáticas exhaustivas.
4. Validar entrenamiento end-to-end mediante experimentos controlados en CPU con checkpoints seguros y reanudables.
5. Ejecutar pretraining autoregresivo bilingüe medido con métricas de pérdida y perplejidad separadas por idioma.
6. Ejecutar Supervised Fine-Tuning (SFT) conversacional en formato estructurado con enmascaramiento de pérdida en el prompt.
7. Desarrollar un motor de inferencia local (CLI y API FastAPI) con decodificación controlable (greedy, temperature, top-k, top-p, repetition penalty, KV-cache).
8. Construir una interfaz conversacional local (Next.js + React + TypeScript) que consuma exclusivamente el modelo local CIRYN-1.
9. Documentar íntegramente experimentos, decisiones técnicas, incidencias, evaluaciones y Model Card.

### 3.3. Alcance explícito (In-Scope vs. Out-of-Scope)
- **Dentro del alcance (CIRYN-1 v1 Beta):** Tokenizador propio ES/EN, corpus curado y licenciado (escala 100M–300M tokens), modelo 10.62M entrenado en CPU desde cero, SFT conversacional básico, inferencia local CLI + FastAPI, UI web local, suite de pruebas y evaluación cuantitativa/cualitativa.
- **Fuera del alcance en v1 (registrado como evolución futura, Regla 14):** Entrenamiento distribuido multi-GPU, RLHF/DPO/GRPO, RAG con bases vectoriales externas, multimodalidad (imagen/audio), soporte de más de 2 idiomas en el primer pretraining, despliegue en producción multiusuario en la nube, cuantización personalizada de kernels C++/CUDA.

---

## 4. Análisis de Viabilidad del Hardware

### 4.1. Auditoría verificada del equipo real **[HECHO VERIFICADO]**

| Componente | Especificación verificada (2026-11-28) | Implicación técnica para CIRYN-1 |
| :--- | :--- | :--- |
| **Equipo / BIOS** | Dell Inspiron 15 3520 / BIOS Dell `1.44.0` (2026-08-24) | Chasis portátil delgado; límite térmico sostenido de ~15–28 W en CPU. |
| **Sistema Operativo** | Microsoft Windows 11 Home Single Language x64 (versión `10.0.26300`, Build `26300`) | Compatible con PyTorch Windows CPU x64 y ecosistema Python/Node. |
| **CPU** | Intel Core i5-1135G7 (Tiger Lake, 11.ª Gen), 4 núcleos físicos / 8 hilos, base 2.40 GHz (boost hasta 4.20 GHz), L2 = 5 MB, L3 = 8 MB | 4 hilos físicos útiles para cómputo matricial (`torch.set_num_threads(4)`). |
| **Extensiones SIMD** | Verificadas: `SSE2..4.2`, `AVX`, `AVX2`, `AVX512F` = `True` (Tiger Lake incluye `AVX512VNNI`). **Sin `AVX512_BF16` ni AMX** | FP32 sobre AVX2/AVX-512 es la precisión óptima en entrenamiento. **NO usar BF16 en entrenamiento CPU** (emulación lenta sin hardware BF16). |
| **Memoria RAM** | 16 GB totales: **2 × 8 GB DDR4-3200 MHz** (`DIMM A` + `DIMM B`, dual-channel). Visible por SO: `15.74 GiB`. Libre en auditoría: **`4.65 GiB`** (`4.87 GB`). Pagefile: `8 GB` | Dual-channel (~51.2 GB/s teóricos) acelera inferencia CPU. Presupuesto seguro para proceso de entrenamiento: **≤ 3.0 GB RAM** para no saturar Windows ni activar swap en disco. |
| **GPU** | Intel Iris Xe Graphics (80 EUs, driver `32.0.101.7088`, memoria compartida) | **No soportada** por PyTorch XPU oficial; `torch-directml` inestable/limitado en autograd. Entrenamiento 100% CPU. |
| **Almacenamiento** | **KINGSTON SFYRSK1000G** (SSD NVMe 1 TB, Healthy), NTFS. Libre en `C:`: **`313.15 GiB`** (`336.24 GB`) | Lectura secuencial/aleatoria muy alta; ideal para `np.memmap`. Presupuesto asignado a CIRYN-1: **≤ 25 GB** (<8% libre). |
| **Ruta actual** | `C:\Users\eduem\OneDrive\Desktop\Ciryn AI` (`$env:OneDrive = C:\Users\eduem\OneDrive`) | **ALERTA CRÍTICA:** Carpeta sincronizada por OneDrive. Requiere mover repositorio o externalizar `data/`, `checkpoints/` y `.venv/`. |
| **Toolchains existentes** | `Python 3.11.9`, `Python 3.14.7`, `uv 0.13.6`, `Git 2.55.0`, `Node.js v24.19.0`, `npm 11.17.0`, `WSL 2`. **Sin `cl.exe`, `gcc` ni `cargo`** | Usar **Python 3.11.9** (wheels estables garantizados) + **`uv`**. Dependencias estrictamente por wheels precompilados. `torch.compile` (Inductor CPU) requiere `cl.exe` (MSVC), por lo que no aplica inicialmente. |
| **Plan de energía** | `Equilibrado` | Recomendable monitorear temperatura y evitar ejecuciones desatendidas sin pausas térmicas. |

### 4.2. Presupuesto de cómputo en CPU y escalamiento realista **[ESTIMACIÓN]**
- Cada núcleo Tiger Lake ejecuta 1 FMA AVX-512 (o 2 FMA AVX2) por ciclo = **32 FLOPs FP32/ciclo/núcleo**.
- A frecuencia sostenida realista en laptop bajo carga continua (~2.4 GHz en 4 núcleos):
  $$\text{Pico teórico sostenido} = 4 \times 2.4 \times 10^9 \times 32 \approx 307.2 \text{ GFLOP/s}$$
- Considerando utilización efectiva realista (MFU 15%–35% en PyTorch CPU eager por ancho de banda de memoria y operaciones no matriciales): **45 a 105 GFLOP/s sostenidos** *(estimación conservadora; se reemplazará con medición real en Fase 4/5)*.
- Según la relación de cómputo $C \approx 6 N D$ (Kaplan et al., 2020; Hoffmann et al., 2022) más el término de atención $O(L \cdot T^2 \cdot d)$:

| Perfil | Parámetros ($N$) | Tokens Chinchilla ($20N$) | Cómputo aprox. ($6ND$) | Tiempo estimado @ 50–100 GFLOP/s **[ESTIMACIÓN]** | Veredicto CPU local |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **CIRYN-1-Micro** | 7.41M | 148M (Humo: 10M) | 6.58e15 (Humo: 4.45e14) | Humo: **1.2–2.5 h** / Full: 18–37 h | **Totalmente viable** (desarrollo y humo) |
| **CIRYN-1-Small (Obj.)** | **10.62M** | **212M** (Hito 1: 100M) | **1.35e16** (Hito 1: 6.37e15) | Hito 1: **18–35 h** / Full: **37–75 h** | **Viable en sesiones reanudables** (recomendado) |
| **CIRYN-1-Plus** | 18.88M | 378M | 4.28e16 (+ attn ~7e15) | **138–277 h** (6–11.5 días continuos) | **Límite práctico** (solo parcial en CPU o con GPU) |
| **CIRYN-1-Exp** | 42.22M | 844M | 2.14e17 (+ attn) | **600–1,200 h** (25–50 días continuos) | **INVIABLE en CPU local** (solo GPU futura) |
| **CIRYN-1-Scale** | 113.27M | 2.27B | 1.54e18 | >4,200 h (>175 días) | **INVIABLE en CPU local** (cloud/GPU) |

### 4.3. Viabilidad por componente y estrategia escalonada
- **Tokenizador ($V=16{,}384$ sobre ~50–100 MB de texto muestreado):** Totalmente viable; `tokenizers` en Rust entrena en **< 5 minutos** y < 2 GB RAM **[ESTIMACIÓN]**.
- **Pipeline de datos (~200–300M tokens):** Totalmente viable mediante streaming y procesamiento por lotes en SSD NVMe; resultado final en `uint16` ocupa **~400–600 MB**.
- **Pretraining en CPU (`CIRYN-1-Small`, 10.62M):** Viable en sesiones de 2–6 horas con guardado automático de checkpoints cada $K$ pasos y pausa limpia (`SIGINT` / límite de pasos por sesión) para proteger la salud térmica del portátil.
- **SFT conversacional (~20k–50k ejemplos, ~10M–20M tokens, 2–3 épocas):** Totalmente viable en CPU (**~4–12 horas** estimadas **[ESTIMACIÓN]**).
- **Inferencia local (10.62M FP32 = 42.5 MB):** Muy rápida en DDR4-3200 dual-channel (**>40 tokens/s estimados** con KV-cache), sobradamente fluida para chat en tiempo real.
- **Limitaciones honestas de calidad lingüística:** Con 10.62M parámetros, el modelo aprenderá gramática, vocabulario bilingüe frecuente, estructura conversacional básica y patrones del dominio entrenado (en línea con hallazgos de *TinyStories*, Eldan & Li, 2023), pero presentará alucinaciones factuales, ventana de memoria limitada (512 tokens) y capacidad de razonamiento muy reducida frente a LLMs de miles de millones de parámetros.

---

## 5. Requisitos Funcionales y No Funcionales

### 5.1. Requisitos Funcionales (RF)
- **RF-01:** Entrenar, guardar, cargar y versionar un tokenizador Byte-Level BPE propio (ES/EN) con soporte lossless de UTF-8 y tokens especiales conversacionales.
- **RF-02:** Ingestar, auditar licencias, limpiar, normalizar, detectar idioma, deduplicar, filtrar PII y tokenizar corpus hacia archivos binarios `uint16` con separación estricta `train / val / test`.
- **RF-03:** Instanciar un modelo Transformer Decoder-only configurable mediante YAML/TOML sin hardcodear hiperparámetros.
- **RF-04:** Entrenar autoregresivamente desde pesos aleatorios con pérdida Cross-Entropy, AdamW, warmup + cosine decay, gradient clipping y gradient accumulation.
- **RF-05:** Guardar checkpoints atómicos y reanudar entrenamientos exactamente desde el último paso válido (pesos, optimizador, scheduler, paso, RNG, hash SHA-256).
- **RF-06:** Ejecutar evaluación cuantitativa automática (loss y perplejidad separadas en `es` y `en`, métricas de repetición y benchmarks técnicos).
- **RF-07:** Ejecutar ajuste supervisado conversacional (SFT) aplicando máscara de pérdida únicamente sobre tokens de respuesta del asistente (`loss_mask`).
- **RF-08:** Ejecutar inferencia local con KV-cache, greedy decoding, temperature, top-k, top-p, repetition penalty y parada por token de fin de turno (`<|im_end|>` / `<|eos|>`).
- **RF-09:** Exponer inferencia vía CLI interactiva y vía API REST/SSE local (FastAPI) con streaming de tokens.
- **RF-10:** Proveer aplicación web local (Next.js + React + TypeScript) con chat multi-turno, selector de idioma/parámetros de generación, historial local, versión del modelo y estado de carga, sin dependencias de APIs externas de LLM.

### 5.2. Requisitos No Funcionales (RNF)
- **RNF-01 (Memoria):** El entrenamiento local no debe superar **3.5 GB de RAM RSS** (objetivo operativo ≤ 2.5 GB) en el perfil recomendado.
- **RNF-02 (Almacenamiento):** El proyecto completo (datos + checkpoints + entornos + logs) no debe exceder **30 GB** locales en v1.
- **RNF-03 (CPU / Térmica):** Número de hilos configurable (por defecto 4 físicos, o 3 en modo "trabajo concurrente" para no congelar Windows) y soporte de límite de pasos/tiempo por sesión.
- **RNF-04 (Reproducibilidad):** Semillas fijadas (`random`, `numpy`, `torch`), configuración inmutable por experimento y trazabilidad de commit Git + versión de dataset + versión de tokenizador.
- **RNF-05 (Seguridad):** Pesos finales exportados en `.safetensors` (cero pickle en inferencia); secretos excluidos vía `.gitignore`; validación estricta de entradas en API.
- **RNF-06 (Mantenibilidad):** Código tipado (`mypy`/type hints), formateado (`ruff`), modular, con pruebas unitarias e integración automatizadas (`pytest`).
- **RNF-07 (Extensibilidad):** La arquitectura y formato de configuración deben permitir escalar a 42M–1B+ parámetros y migrar a CUDA/GPU con cambio exclusivo de dispositivo (`device: cpu | cuda`) y perfil YAML.

---

## 6. Investigación de Tecnologías

Todas las selecciones priorizan compatibilidad verificada en **Windows 11 x64 CPU**, instalación mediante **wheels binarios precompilados** (sin requerir MSVC/Rust) y respaldo en documentación oficial.

| Categoría | Tecnología recomendada | Alternativa descartada | Justificación técnica y compatibilidad Windows CPU |
| :--- | :--- | :--- | :--- |
| **Intérprete Python** | **Python 3.11.9** (ya instalado en el equipo) | Python 3.14.7 (instalado por defecto) | **[HECHO VERIFICADO]** PyTorch estable y el ecosistema científico (`pyarrow`, `tokenizers`, `datasets`, `fast-langdetect`) ofrecen cobertura de wheels binarios madura y probada en Python 3.11–3.13; Python 3.14 tiene riesgo de falta de wheels en paquetes nativos. |
| **Gestor de entornos** | **`uv` 0.13.6** (ya instalado) + `.venv` separados | `conda` / `pip` manual global | Ultra-rápido, determinista (`uv.lock`), crea entornos aislados (`--python 3.11`) sin contaminar el sistema. |
| **Framework DL** | **PyTorch 2.6–2.8+ CPU wheel** (`--index-url https://download.pytorch.org/whl/cpu`) | JAX (soporte Windows nativo limitado), `torch-directml` (inestable en Tiger Lake), TensorFlow | Estándar de investigación LLM, kernels CPU optimizados con oneDNN/MKL/AVX-512, `F.scaled_dot_product_attention`, transición trivial a CUDA futura. Versión exacta se fijará en Fase 1 verificando índice oficial CPU. |
| **Tokenizador** | **Hugging Face `tokenizers`** (Rust con wheels Windows) | `sentencepiece` (menos flexible para Byte-Level BPE estilo GPT), BPE en Python puro (muy lento) | Entrenamiento y codificación multihilo en Rust sin GIL; wheels precompilados para `x86_64-pc-windows-msvc`; serialización estándar en JSON. |
| **Ingesta de datos** | **Hugging Face `datasets`** (modo `streaming=True`) + `pyarrow` / `numpy` | Descarga completa masiva en disco | Permite muestrear por idioma sin descargar cientos de GB; `numpy.memmap` (`uint16`) permite entrenar con ~MB de RAM. |
| **Detección de idioma** | **`fast-langdetect`** (FastText `lid.176` wheel) para corpus masivo + **`lingua-language-detector`** (opcional en evaluación/textos cortos) | `langdetect` (100–1000× más lento, sin mantenimiento), `fasttext` original (falla en Windows sin MSVC) | `fast-langdetect` ofrece wheels Windows y miles de documentos/s con ~50–200 MB RAM; `lingua` aporta máxima precisión en frases cortas ES vs EN. |
| **Serialización de pesos** | **`safetensors`** (inferencia y releases) + **`torch.save`** (solo estado completo de reanudación de entrenamiento) | Solo `.pt` pickle | `safetensors` elimina riesgo de RCE por pickle y soporta `mmap` zero-copy. `torch.save` solo se usa en checkpoints locales confiables con estado del optimizador (con verificación SHA-256). |
| **Configuración** | **YAML** (`PyYAML`) + validación con **Pydantic v2** | JSON sin comentarios / `argparse` plano | YAML es legible, admite comentarios y composición de perfiles; Pydantic garantiza validación estricta de tipos y rangos antes de ejecutar. |
| **Experiment Tracking** | **Registro estructurado local (JSONL + CSV + TensorBoard opcional ligero)** | Weights & Biases / MLflow Server con BD | Cero dependencia externa/cloud, 100% auditable, ligero en RAM y versionable en `Documentacion/06_Registro_de_Experimentos/`. |
| **Backend API** | **FastAPI + Uvicorn** (entorno separado o extra opcional) | Flask (sin async/SSE nativo moderno), Django (sobreingeniería) | Tipado Pydantic nativo, soporte SSE para streaming de tokens, mínimo consumo de memoria. |
| **Frontend Web** | **Next.js (App Router) + React + TypeScript** (Node.js v24 ya instalado) | HTML vanilla desorganizado / frameworks pesados con estado complejo | Solicitado como candidato, tipado seguro, interfaz reactiva de chat y separación total de dependencias del backend Python. |
| **Calidad / Testing** | **`pytest` + `ruff` + `mypy` + `psutil`** | Pruebas manuales ad-hoc | Verificación automatizada de tensores, atención causal, gradientes, memoria RAM real (`psutil`) y calidad de código. |

### Separación de dependencias (Entrenamiento vs. Inferencia vs. Frontend)
Se recomienda gestionar dependencias en grupos explícitos dentro de `pyproject.toml` (o archivos en `requirements/`):
- `core`: `torch` (CPU), `tokenizers`, `safetensors`, `numpy`, `pyyaml`, `pydantic`, `psutil`.
- `data`: `datasets`, `pyarrow`, `fast-langdetect`, `datasketch` (MinHash LSH para deduplicación aproximada).
- `api`: `fastapi`, `uvicorn[standard]`, `sse-starlette`.
- `dev`: `pytest`, `ruff`, `mypy`.
- `frontend/`: completamente aislado en `frontend/package.json` (Node.js).
Esto evita cargar bibliotecas de ingesta de datos o servidores web durante el entrenamiento en CPU, protegiendo la RAM.

---

## 7. Comparación de Alternativas Arquitectónicas

Todas las variantes modernas emplean **RoPE + Pre-RMSNorm + SwiGLU + Weight Tying** (`bias=False`) y vocabulario unificado **$V = 16{,}384$**, comparadas frente a la Hipótesis Inicial clásica de la Sección 7.1 del Prompt Maestro.

| Parámetro / Métrica | Hipótesis Inicial (Clásica GPT) | **CIRYN-1-Micro** (Humo / Dev) | **CIRYN-1-Small** **(RECOMENDADA CPU)** | **CIRYN-1-Plus** (Límite CPU / GQA) | **CIRYN-1-Exp** (Escalamiento GPU) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Capas ($L$)** | 6 | 4 | **8** | 8 | 12 |
| **Dimensión oculta ($d$)** | 256 | 256 | **256** | 384 | 512 |
| **Cabezas Q / KV ($n_h / n_{kv}$)** | 4 / 4 (MHA) | 4 / 4 (MHA) | **4 / 4 (MHA)** | 6 / 2 (GQA 3:1) | 8 / 2 (GQA 4:1) |
| **Dimensión por cabeza ($d_h$)** | 64 | 64 | **64** | 64 | 64 |
| **FFN ($d_{ff}$)** | 1,024 (GELU 2M) | 704 (SwiGLU 3M) | **704 (SwiGLU 3M)** | 1,024 (SwiGLU 3M) | 1,408 (SwiGLU 3M) |
| **Posicional / Norm** | Learned / LN | RoPE / RMSNorm | **RoPE / RMSNorm** | RoPE / RMSNorm | RoPE / RMSNorm |
| **Contexto ($T$)** | 256 | 256 | **512** | 512 | 1,024 |
| **Vocabulario ($V$)** | 12,000 | 16,384 | **16,384** | 16,384 | 16,384 |
| **Weight Tying** | Sí (sin tying: 10.93M) | Sí | **Sí** | Sí | Sí |
| **Parámetros Embeddings** | 3,072,000 (+65k pos) | 4,194,304 | **4,194,304** | 6,291,456 | 8,388,608 |
| **Parámetros por bloque** | 787,456 | 803,328 | **803,328** | 1,573,632 | 2,819,072 |
| **Parámetros totales exactos** | **7,862,784** (7.86M) | **7,407,872** (7.41M) | **10,621,184** (**10.62M**) | **18,880,896** (18.88M) | **42,217,984** (42.22M) |
| **Parámetros no-embedding** | 4.79M (60.9%) | 3.21M (43.4%) | **6.43M (60.5%)** | 12.59M (66.7%) | 33.83M (80.1%) |
| **Estado estático FP32 + AdamW** | 125.8 MB | 118.5 MB | **169.9 MB** | 302.1 MB | 675.5 MB |
| **RAM pico est. entrenando** | ~1.5 GB ($B=4$) | ~1.4 GB ($B=4$) | **~1.7–2.2 GB** ($B=4$) | ~2.3–2.9 GB ($B=4$) | ~3.5–4.5 GB ($B=2$) |
| **Checkpoint `.safetensors` FP32** | 31.5 MB | 29.6 MB | **42.5 MB** | 75.5 MB | 168.9 MB |
| **Checkpoint completo (c/ AdamW)** | 94.4 MB | 88.9 MB | **127.5 MB** | 226.6 MB | 506.6 MB |
| **Tokens Chinchilla ($20N$)** | 157M | 148M | **212M** | 378M | 844M |
| **Tiempo est. CPU (50–100 GF/s)** | ~26–52 h | ~18–37 h | **~37–75 h** | ~138–277 h | ~600–1,200 h (Inviable) |

### Análisis comparativo de componentes (Sección 7.3)
1. **Positional Embeddings Aprendidos vs. RoPE (Su et al., 2021):** Se selecciona **RoPE** porque no agrega parámetros entrenables, codifica distancias relativas con mejor generalización en diálogos multi-turno y permite extender el contexto posteriormente mediante escalado de frecuencia ($\theta = 10{,}000$).
2. **LayerNorm vs. RMSNorm (Zhang & Sennrich, 2019):** Se selecciona **Pre-RMSNorm** porque elimina el cálculo de la media y el parámetro $\beta$, reduce operaciones de memoria en CPU (~10–15% menos sobrecarga de normalización) y estabiliza el flujo de gradientes desde el paso 0 sin necesidad de warmups extremos (Xiong et al., 2020).
3. **GELU (2 proyecciones) vs. SwiGLU (Shazeer, 2020):** Se selecciona **SwiGLU** con $d_{ff} \approx \frac{8}{3}d$ redondeado a múltiplo de 64 ($704$ para $d=256$): iguala el costo computacional del FFN $4d$ clásico pero ofrece consistentemente menor perplejidad en modelos pequeños y grandes (Llama, SmolLM, MobileLLM).
4. **MHA vs. GQA (Ainslie et al., 2023):** El código soportará `n_kv_heads` configurable. En `CIRYN-1-Small` ($d=256, T=512$) el KV-cache MHA ocupa apenas 8.4 MB por secuencia, por lo que **MHA (`n_kv_heads = 4`)** maximiza la expresividad sin penalizar memoria; en `CIRYN-1-Plus` (18.9M) y superiores se activa **GQA** para reducir ancho de banda de memoria.
5. **Weight Tying (Press & Wolf, 2017):** **Obligatorio** en modelos <100M. Sin Weight Tying, `CIRYN-1-Small` desperdiciaría 4.19M parámetros adicionales (elevando embeddings + LM head al 56.6% del modelo). Compartir `tok_emb.weight` con `lm_head.weight` mejora la regularización y la eficiencia paramétrica.
6. **Sin sesgos lineales (`bias=False`):** Estándar en Llama/PaLM/SmolLM; mejora estabilidad numérica y simplifica la arquitectura.

---

## 8. Arquitectura Recomendada

Se recomienda una **arquitectura única paramétrica** (`CIRYNTransformer`) con dos perfiles activos para la fase local:
- **Perfil de validación rápida (`micro`):** `CIRYN-1-Micro` (7.41M) para Fases 4 y 5.
- **Perfil principal de entrenamiento local (`small`):** **`CIRYN-1-Small` (10.62M, $L=8, d=256, n_h=4, n_{kv}=4, d_{ff}=704, T=512, V=16{,}384$)**.

**Justificación clave:**
- Sigue el principio *"deep-and-thin"* validado por **MobileLLM** (Liu et al., 2024) para modelos sub-billón: 8 capas con $d=256$ logran mejor capacidad composicional que 6 capas más anchas a igual presupuesto de FLOPs.
- Duplica el contexto respecto a la hipótesis inicial ($256 \to 512$ tokens), imprescindible para albergar un mensaje de sistema + 2–3 turnos conversacionales bilingües.
- Mantiene el consumo de RAM por debajo de 2.2 GB en CPU FP32 y permite completar un régimen Chinchilla-óptimo (~212M tokens) en sesiones reanudables realistas sobre la laptop disponible.

```mermaid
flowchart TD
    IN["Input Token IDs (B, T) int64"] --> EMB["Token Embedding W_e (V=16384, d=256)"]
    EMB --> BLK["Transformer Block x L (L=8 en Small)"]
    subgraph BLOCK["Bloque Decoder-Only Pre-RMSNorm"]
        direction TB
        R1["Input h (B, T, d)"] --> N1["RMSNorm 1"]
        N1 --> QKV["Proyecciones Q, K, V (sin bias)"]
        QKV --> ROPE["Rotary Position Embeddings (RoPE en Q y K)"]
        ROPE --> SDPA["Causal Scaled Dot-Product Attention + KV Cache opcional"]
        SDPA --> WO["Proyeccion W_o"]
        WO --> ADD1["Suma Residual: h1 = h + Attn"]
        R1 --> ADD1
        ADD1 --> N2["RMSNorm 2"]
        N2 --> SWI["SwiGLU FFN: W_down(SiLU(W_gate(x)) * W_up(x))"]
        SWI --> ADD2["Suma Residual: h2 = h1 + FFN"]
        ADD1 --> ADD2
    end
    BLK --> NF["Final RMSNorm (d=256)"]
    NF --> LMH["LM Head Linear (Weight Tied con W_e^T)"]
    LMH --> OUT["Logits (B, T, V=16384) FP32"]
```

---

## 9. Especificaciones Técnicas del Modelo (`CIRYN-1-Small`)

### 9.1. Dimensiones y flujo de tensores
Para un micro-batch de tamaño $B$, longitud de secuencia $T \le 512$, $d=256$, $n_h=4$, $n_{kv}=4$, $d_h=64$, $d_{ff}=704$, $V=16{,}384$:

| Paso | Operación | Forma de entrada | Forma de salida | Parámetros |
| :--- | :--- | :---: | :---: | :---: |
| 1 | `tok_emb(x)` | `(B, T)` | `(B, T, 256)` | $16{,}384 \times 256 = 4{,}194{,}304$ |
| 2 | `RMSNorm_1` (×8) | `(B, T, 256)` | `(B, T, 256)` | $256 \times 8 = 2{,}048$ |
| 3 | `W_q, W_k, W_v` (×8) | `(B, T, 256)` | `3 × (B, 4, T, 64)` | $3 \times 256^2 \times 8 = 1{,}572{,}864$ |
| 4 | `RoPE(Q, K)` | `(B, 4, T, 64)` | `(B, 4, T, 64)` | $0$ (buffers $\cos/\sin$) |
| 5 | `Causal SDPA` + `W_o` (×8) | `(B, 4, T, 64)` | `(B, T, 256)` | $256^2 \times 8 = 524{,}288$ |
| 6 | `RMSNorm_2` (×8) | `(B, T, 256)` | `(B, T, 256)` | $256 \times 8 = 2{,}048$ |
| 7 | `SwiGLU (W_gate, W_up, W_down)` (×8) | `(B, T, 256)` | `(B, T, 704) -> (B, T, 256)` | $3 \times 256 \times 704 \times 8 = 4{,}325{,}376$ |
| 8 | `Final RMSNorm` | `(B, T, 256)` | `(B, T, 256)` | $256$ |
| 9 | `LM Head` (tied a `W_e`) | `(B, T, 256)` | `(B, T, 16384)` | $0$ (compartidos) |
| **Total** | **`CIRYN-1-Small`** | **`(B, T)`** | **`(B, T, 16384)`** | **`10,621,184`** |

### 9.2. Formulación matemática
- **RMSNorm:**
  $$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}} \odot g, \quad \epsilon = 10^{-6}$$
- **Atención Causal Escalonada:**
  $$\text{Attn}(Q, K, V) = \text{softmax}\!\left(\frac{\text{RoPE}(Q)\,\text{RoPE}(K)^T}{\sqrt{d_h}} + M\right)V, \quad M_{ij} = \begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases}$$
- **SwiGLU:**
  $$\text{SwiGLU}(x) = \big(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\big) W_{\text{down}}, \quad \text{SiLU}(z) = z \cdot \sigma(z)$$
- **Función de pérdida autoregresiva (Cross-Entropy desplazada):**
  $$\mathcal{L}(\theta) = -\frac{1}{\sum_t m_t} \sum_{t=1}^{T-1} m_t \log P_\theta(x_{t+1} \mid x_{1:t})$$
  donde $m_t = 1$ para todos los tokens válidos en pretraining, y en SFT $m_t = 1$ únicamente sobre los tokens de respuesta del asistente (y su `<|im_end|>`), ignorando tokens de sistema, usuario y `<|pad|>` mediante `ignore_index = -100`.
- **Inicialización de pesos (estabilidad en profundidad, GPT-2 / Llama):**
  - Pesos de embeddings y proyecciones lineales: $\mathcal{N}(0, 0.02^2)$.
  - Proyecciones de salida residuales (`W_o` y `W_down`): escaladas por $\frac{0.02}{\sqrt{2L}}$ (para $L=8$, $\sigma = 0.005$) para controlar la varianza de la rama residual al inicio del entrenamiento.
  - Pesos de RMSNorm $g$: inicializados en $1.0$.

---

## 10. Estrategia Multilingüe

### 10.1. Prioridad de idiomas y balanceo
- **Fase inicial (CIRYN-1 v1):** **Español (55% de tokens)** e **Inglés (45% de tokens)** tanto en entrenamiento del tokenizador como en pretraining y SFT. Dar una ligera mayoría al español (55/45) compensa la mayor riqueza morfológica/flexiva del español (conjugaciones verbales, género, número y tildes) y garantiza que no sea un idioma secundario.
- **Expansión futura (v2+):** Al emplear Byte-Level BPE sobre UTF-8 normalizado (NFC), el modelo ya puede codificar cualquier idioma latino (portugués, francés, alemán, italiano) sin `[UNK]`. En futuras generaciones se podrá ampliar el vocabulario a 32,768 tokens e incluir corpus de nuevos idiomas.

### 10.2. Comparación de tokenización y decisión recomendada **[RECOMENDACIÓN]**

| Criterio | Byte-Level BPE (`tokenizers`) | Unigram LM (`tokenizers` / SentencePiece) |
| :--- | :--- | :--- |
| **Manejo de Unicode / tildes / `¿¡ñ`** | 100% lossless vía fallback a 256 bytes base; preserva exactamente mayúsculas, espacios y tildes en NFC. | Requiere byte-fallback explícito; más sensible a reglas de normalización. |
| **Tokens `[UNK]`** | **Cero** (imposible generar `[UNK]` sobre UTF-8). | Posible si no se configura byte-fallback correctamente. |
| **Reversibilidad exacta** | Exacta (`decode(encode(s)) == s` tras NFC). | Puede alterar espacios según configuración. |
| **Eficiencia morfológica ES/EN** | Excelente si se entrena en corpus balanceado 55% ES / 45% EN y con pre-tokenización que no corte letras acentuadas. | Ligeramente superior en lenguas altamente aglutinantes, pero marginal en ES/EN a 16K. |
| **Ecosistema GPT / Llama** | Estándar moderno en modelos autoregresivos (GPT-2/3/4, Llama 3, SmolLM). | Más común en modelos encoder-decoder (T5, XLM-R). |
| **Decisión** | **SELECCIONADO (`V = 16,384`)** | Descartado como primario (evaluar solo en investigación futura si se agregan lenguas no latinas). |

### 10.3. Especificación preliminar del tokenizador propio (`CIRYN-Tok-v1`)
- **Normalización:** Unicode **NFC** (unifica secuencias compuestas como `a` + tilde combinante en `á` único, evitando fragmentación por encoding inconsistente). **Sin** `lowercase` ni eliminación de acentos.
- **Pre-tokenización:** Regex consciente de letras Unicode (incluyendo acentos y `ñ`), dígitos agrupados (1–3 dígitos) y espacios prefijados estilo ByteLevel (`add_prefix_space=False`), evitando mezclar puntuación con palabras.
- **Vocabulario total:** **$16{,}384$ tokens** ($2^{14}$):
  - IDs `0–15`: Reservados para **tokens especiales** (`<|pad|>`, `<|bos|>`, `<|eos|>`, `<|system|>`, `<|user|>`, `<|assistant|>`, `<|im_start|>`, `<|im_end|>`, más 8 slots reservados `<|reserved_0|>..7` para futura extensibilidad sin romper compatibilidad).
  - IDs `16–271`: Alfabeto base de 256 bytes UTF-8.
  - IDs `272–16383`: 16,112 fusiones BPE aprendidas exclusivamente sobre nuestro corpus curado balanceado (55% ES / 45% EN).
- **Métricas obligatorias de validación (Fase 2):** Fertilidad (tokens/palabra) separada en ES y EN (objetivo de paridad: relación $\text{fertilidad}_{ES} / \text{fertilidad}_{EN} \le 1.15$), tasa de compresión (bytes/token), 100% round-trip exacto en suite con tildes, `ñ`, `¿¡`, código y emojis.

---

## 11. Estrategia de Datasets

### 11.1. Fuentes candidatas verificadas y estado legal **[HECHO VERIFICADO]**
Ninguna fuente se descarga aún (Regla 20). Cada fuente deberá verificarse nuevamente al momento de la ingesta en Fase 3 y registrarse en `Documentacion/03_Datasets/`.

| Categoría | Fuente candidata | Idioma | Licencia verificada | Uso previsto | Riesgos / Condiciones |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **A. Conocimiento general** | `wikimedia/wikipedia` (dumps ES y EN) | ES / EN | **CC BY-SA 3.0 / 4.0 + GFDL** | Pretraining (núcleo factual limpio) | Exige atribución; revisar cláusula ShareAlike si se redistribuyen datos derivados. |
| **B. Contenido educativo** | `HuggingFaceFW/fineweb-edu` (muestra EN) y `HuggingFaceTB/cosmopedia` (EN) | EN | **ODC-By 1.0** / **Apache 2.0** | Pretraining (alta densidad pedagógica) | Predominantemente inglés; no sobrerrepresentar para no desplazar al español. |
| **B/A. Web filtrada ES** | `HuggingFaceFW/fineweb-2` (subconjunto `spa_Latn`, streaming muestreado) | ES | **ODC-By 1.0** (+ términos Common Crawl) | Pretraining (columna vertebral de español natural moderno) | Dataset masivo (>1 TB completo): **OBLIGATORIO streaming** y muestreo controlado (~100–150M tokens máx.). |
| **C. Literatura / Lenguaje natural** | `PleIAs/Spanish-PD-Books` (libros dominio público ES) y Project Gutenberg EN/ES | ES / EN | **Dominio Público (PD / CC0)** | Pretraining (prosa coherente, narrativa) | Posible español arcaico o errores OCR en textos antiguos: requiere filtro de calidad estricto y baja proporción (≤15%). |
| **D. Documentación técnica** | Documentación abierta (ej. Python docs PSF / licencias CC BY / MIT / Apache 2.0 verificadas) | EN / ES | **CC BY / MIT / PSF** | Pretraining (estructura lógica y técnica, ≤10%) | Verificar licencia individual de cada repositorio antes de incluir. |
| **E. Conversaciones (SFT)** | `OpenAssistant/oasst2` (filtrado ES + EN, ramas mejor puntuadas) | ES / EN | **Apache 2.0** | SFT multi-turno | Filtrar respuestas de baja puntuación, toxicidad o conversaciones truncadas. |
| **F. Instrucciones (SFT)** | `CohereLabs/aya_dataset` (subconjuntos ES + EN, anotación humana) y `databricks/databricks-dolly-15k` (EN) | ES / EN | **Apache 2.0** / **CC BY-SA 3.0** | SFT seguimiento de instrucciones | Evitar datasets sintéticos derivados de OpenAI GPT-3.5/4 con restricciones de términos de servicio (ej. clones no autorizados de ShareGPT/Alpaca). |
| **F. Identidad CIRYN-1** | Corpus propio curado internamente por CIRYN (~300–500 ejemplos ES/EN) | ES / EN | **Propiedad de CIRYN** | SFT identidad, límites honestos y respuestas de rechazo ante sinsentidos | Revisión humana 100% para consistencia y evitar contradicciones. |
| **G. Evaluación** | Conjuntos reservados *held-out* (Wikipedia ES/EN no vistos + FineWeb-2 ES no vistos + Tatoeba CC BY + suite conversacional interna CIRYN) | ES / EN | **CC BY / ODC-By / Interno** | Evaluación lingüística, multilingüe y conversacional | **Separación estricta y deduplicación cruzada** contra entrenamiento para cero contaminación. |

### 11.2. Presupuesto de volumen para CIRYN-1 v1 (Pretraining + SFT) **[RECOMENDACIÓN]**
- **Pretraining objetivo:** **~250M tokens totales** (~212M+ para `train`, ~10M `val`, ~10M `test`, margen de filtrado) con proporción **55% Español (~137.5M tokens) / 45% Inglés (~112.5M tokens)**:
  - Español (55%): FineWeb-2 `spa_Latn` filtrado (~35%), Wikipedia ES (~15%), Literatura PD limpia / Wikibooks ES (~5%).
  - Inglés (45%): FineWeb-Edu (~25%), Wikipedia EN (~12%), Cosmopedia / documentación abierta (~8%).
- **Tamaño en disco tokenizado (`uint16`):** $250\text{M} \times 2\text{ bytes} \approx \mathbf{500\text{ MB}}$!
- **SFT Conversacional objetivo:** **~15,000 a 30,000 conversaciones/instrucciones limpias** (~8M–15M tokens, 55% ES / 45% EN) incluyendo `OASST2`, `Aya Dataset`, `Dolly-15k` y el set propio de identidad CIRYN-1.

---

## 12. Pipeline de Preparación de Datos

```mermaid
flowchart LR
    S1["1. Ingesta streaming y Manifiesto de Licencias"] --> S2["2. Extraccion y Normalizacion UTF-8 NFC"]
    S2 --> S3["3. Deteccion de Idioma (fast-langdetect ES/EN)"]
    S3 --> S4["4. Limpieza Heuristica y Calidad"]
    S4 --> S5["5. Deduplicacion Exacta (SHA256) y Aproximada (MinHash)"]
    S5 --> S6["6. Filtrado PII y Contenido Sensible"]
    S6 --> S7["7. Split Determinista (Train / Val / Test) + Anticontaminacion"]
    S7 --> S8["8. Tokenizacion BPE-16K y Empaquetado uint16 mmap"]
    S8 --> S9["9. Verificacion Estadistica y Manifiesto de Version"]
```

### Reglas del pipeline (Regla 11)
1. **Inmutabilidad por capas:** `data/raw/` (datos originales o manifiestos de descarga con hash), `data/processed/` (Parquet/JSONL limpio y deduplicado), `data/tokenized/` (binarios `train.bin`, `val.bin`, `test.bin` en `np.uint16` + `meta.json`). Nunca sobrescribir `raw/`.
2. **Filtros de calidad deterministas:** Longitud mínima de documento, proporción alfabética, tasa máxima de símbolos/mayúsculas/URLs, eliminación de boilerplate repetitivo y líneas duplicadas.
3. **Deduplicación en dos niveles:** Exacta por hash SHA-256 del documento normalizado + aproximada mediante **MinHash LSH** (n-gramas de 5 palabras, umbral Jaccard 0.8), ejecutada **cruzadamente** para garantizar que ningún documento de `val`/`test` aparezca en `train`.
4. **Control de PII:** Expresiones regulares auditables para detectar/enmascarar o descartar correos electrónicos, teléfonos, direcciones IP, tarjetas de crédito y documentos identificativos.
5. **Reproducibilidad sin subir datos a Git:** Los scripts deterministas y los manifiestos (`dataset_manifest.yaml` con URLs, commits/revisiones de Hugging Face, semillas de muestreo y checksums) sí se versionan en Git; los binarios en `data/` se excluyen en `.gitignore`.

---

## 13. Metodología de Pretraining

```mermaid
flowchart TD
    D["train.bin / val.bin (np.memmap uint16)"] --> DL["Batch Sampler Determinista (micro_batch=4, T=512)"]
    DL --> FWD["Forward Pass FP32 (CIRYNTransformer)"]
    FWD --> LOSS["Cross-Entropy Loss / grad_accum_steps"]
    LOSS --> BWD["Backward Pass (acumulacion de gradientes)"]
    BWD --> CHK{"Paso modulo K == 0?"}
    CHK -- No --> DL
    CHK -- Si --> CLIP["Gradient Clipping (max_norm=1.0)"]
    CLIP --> OPT["AdamW Step + Cosine LR Schedule con Warmup"]
    OPT --> ZERO["optimizer.zero_grad(set_to_none=True)"]
    ZERO --> EVAL{"Intervalo de eval o checkpoint?"}
    EVAL -- Si --> VAL["Validacion ES/EN + Guardado Atomico Checkpoint + Logs JSONL"]
    VAL --> THERM["Control RAM (psutil) y limite de pasos por sesion"]
    EVAL -- No --> THERM
    THERM --> DL
```

### Hiperparámetros iniciales propuestos para `CIRYN-1-Small` (10.62M) **[RECOMENDACIÓN / HIPÓTESIS A VALIDAR EN FASE 5]**
- **Precisión:** **`torch.float32` (FP32)**. *Justificación verificada:* El i5-1135G7 carece de `AVX512_BF16`; FP16 no tiene soporte eficiente de acumulación en CPU x86 y sufre underflow. Se validará empíricamente en Fase 5 antes de considerar cualquier otro dtype.
- **Optimizador:** `AdamW` ($\beta_1 = 0.9$, $\beta_2 = 0.95$, $\epsilon = 10^{-8}$, `weight_decay = 0.1` aplicado únicamente a matrices 2D, excluyendo embeddings si se verifica mejor estabilidad y siempre excluyendo pesos 1D de RMSNorm).
- **Learning Rate Schedule:** Linear Warmup durante el 2%–5% inicial de pasos hasta `lr_max = 6e-4`, seguido de Cosine Decay hasta `lr_min = 6e-5` (10% del máximo).
- **Batch size efectivo:** Micro-batch `B = 4`, contexto `T = 512` (2,048 tokens/micro-paso), `grad_accum_steps = 16` $\implies$ **32,768 tokens por paso de optimización** (ajustable tras benchmark de Fase 5).
- **Gradient Clipping:** Norma global máxima `1.0`.
- **Hilos CPU y estabilidad térmica:** `torch.set_num_threads(4)` (modo dedicado) o `3` (modo concurrente con uso normal de Windows); `num_workers = 0` en Windows `DataLoader` (evita sobrecarga de `spawn` y duplicación de RAM en Windows; lectura `memmap` en NVMe es instantánea).
- **Entrenamiento por sesiones y checkpoints atómicos:**
  - Guardado atómico: escribir primero a archivo temporal (`.tmp`), calcular SHA-256, validar lectura básica y renombrar atómicamente (`os.replace`).
  - Cada checkpoint guarda: `model.safetensors` (pesos limpios), `trainer_state.pt` (estado AdamW, scheduler, `global_step`, `tokens_seen`, estados RNG de `python`/`numpy`/`torch`), `config.yaml` y `checksums.json`.
  - Retención: últimos 3 checkpoints rotativos + checkpoints de hitos permanentes (p. ej. 25M, 50M, 100M, 150M, 212M tokens).
  - Manejador de señal `SIGINT`/`SIGTERM` para finalizar el paso actual y guardar un checkpoint limpio antes de salir.

---

## 14. Metodología de Ajuste Conversacional (SFT)

El pretraining enseña distribución del lenguaje; el **Supervised Fine-Tuning (SFT)** enseña estructura de diálogo, seguimiento de instrucciones simples y la identidad de CIRYN-1.

### 14.1. Formato estructurado de conversación (`CIRYN ChatML v1`)
```text
<|im_start|><|system|>
Eres CIRYN-1, un modelo de lenguaje experimental desarrollado por CIRYN. Respondes de forma clara y honesta en español o inglés.<|im_end|>
<|im_start|><|user|>
¿Qué es un Transformer?<|im_end|>
<|im_start|><|assistant|>
Un Transformer es una arquitectura de red neuronal basada en mecanismos de atención...<|im_end|><|eos|>
```
- **Enmascaramiento de pérdida (`loss_mask`):** Los tokens de `<|system|>` y `<|user|>` reciben etiqueta `-100` en `CrossEntropyLoss`; el modelo **solo** calcula gradiente sobre las respuestas del `<|assistant|>` y su `<|im_end|>`, evitando que desperdicie capacidad memorizando preguntas.
- **Control de calidad del corpus SFT:** Eliminación de respuestas vacías (<10 tokens salvo sí/no justificados), respuestas contradictorias, bucles repetitivos, truncamientos sin cierre de oración y pares idioma-incoherentes (salvo instrucciones explícitas de traducción).
- **Hiperparámetros SFT preliminares **[HIPÓTESIS]**:** `lr_max = 5e-5` a `1e-4` (5–10× menor que pretraining), 2–3 épocas con early stopping estricto sobre pérdida de validación SFT para prevenir *catastrophic forgetting*, `weight_decay = 0.01`, evaluación periódica en el set de pretraining (`val_pretrain`) para medir olvido.

### 14.2. Metas realistas de evaluación conversacional (Regla 16)
Las capacidades listadas en la Sección 9.4 (presentarse como CIRYN-1, responder preguntas simples, mantener 2–3 turnos breves, responder en ES y EN, seguir instrucciones simples, reconocer entradas sin sentido) se establecen como **rúbricas de evaluación medibles**, nunca como garantías previas al experimento.

---

## 15. Arquitectura de Inferencia

```mermaid
flowchart LR
    PROMPT["Prompt / Historial de Chat"] --> FMT["Formateador CIRYN ChatML"]
    FMT --> TOK["Tokenizador Byte-Level BPE (16K)"]
    TOK --> PREF["Prefill Forward Pass (T_prompt tokens) -> Inicializa KV-Cache"]
    PREF --> LOOP["Bucle Autoregresivo (1 token/paso con KV-Cache)"]
    subgraph DEC["Decodificacion Controlada"]
        direction TB
        LOG["Logits del ultimo token"] --> REP["Repetition Penalty (sobre ventana reciente)"]
        REP --> TEMP["Escala Temperature (T > 0)"]
        TEMP --> TOPK["Filtrado Top-K y Top-P (Nucleus)"]
        TOPK --> SAMP["Muestreo / Greedy (T=0)"]
    end
    LOOP --> DEC
    DEC --> STOP{"Token == im_end / eos o max_new_tokens?"}
    STOP -- No --> STREAM["Emitir token incremental (CLI / SSE)"] --> LOOP
    STOP -- Si --> END["Finalizar turno y registrar metricas (tok/s, RAM)"]
```

- **Carga segura:** Exclusivamente desde `.safetensors` + `tokenizer.json` + `config.yaml` (cero `pickle`).
- **KV-Cache:** Obligatorio para que la generación escale en $O(T)$ en lugar de $O(T^2)$ por token; para `CIRYN-1-Small` ($L=8, d=256, T=512$) ocupa solo **~8.4 MB** en FP32.
- **Controles anti-bucle:** `repetition_penalty` (defecto `1.15`), `no_repeat_ngram_size` opcional (`3` o `4`), `max_new_tokens` acotado al espacio libre de la ventana de contexto (`512 - len(prompt)`), y lista explícita de `stop_token_ids` (`<|im_end|>`, `<|eos|>`).
- **Evolución en dos pasos (Fase 9):**
  1. Motor central en `inference/` + **CLI interactiva** (`ciryn-chat`) para validación directa sin sobrecarga web.
  2. **API local FastAPI** (`api/`) con endpoints `/health`, `/model/info`, `/v1/chat/completions` (con streaming SSE), validación Pydantic y límite de concurrencia (`1` generación activa simultánea para proteger la CPU).

---

## 16. Arquitectura de Aplicación

```mermaid
flowchart LR
    USER["Usuario Local (Navegador)"] <--> UI["Frontend Local: Next.js + React + TypeScript"]
    UI <--> |"HTTP JSON + SSE Streaming (localhost)"| API["Backend Local: FastAPI + Uvicorn"]
    API --> ENG["Motor de Inferencia CIRYN-1 (PyTorch CPU + KV-Cache)"]
    ENG --> ART["Artefactos Locales: model.safetensors + tokenizer.json + config.yaml"]
    UI <--> LS["Persistencia Local (IndexedDB / localStorage o JSON local)"]
```

- **Principio de no-sobreingeniería (Regla 14):** La aplicación web se construye **únicamente en Fase 10**, después de validar el modelo entrenado y la inferencia CLI/API en Fases 7–9.
- **Independencia total:** 100% ejecución local en `127.0.0.1`; prohibida cualquier llamada a APIs de LLMs externos.
- **Funcionalidades obligatorias:** Chat multi-turno con streaming de tokens, indicador de generación y botón de cancelación (*abort*), historial local de conversaciones, panel de parámetros (`temperature`, `top_p`, `top_k`, `repetition_penalty`, `max_new_tokens`), selector de idioma de sistema (ES/EN), tarjeta de estado con nombre/versión exacta del modelo (`CIRYN-1-...`), parámetros cargados, uso de RAM y tokens/segundo medidos.

---

## 17. Estructura del Repositorio

Unifica la estructura técnica del Prompt Maestro con las carpetas obligatorias del Reglamento General (**eliminando `docs/` duplicado**, en favor de `Documentacion/` y `Fases de implementacion/`).

```text
CIRYN-1/
├── Documentacion/                    # [REGLA 1] Documentacion oficial permanente
│   ├── 00_Gobierno_del_Proyecto/     # Reglamento, Project Charter, Vision, Requisitos
│   ├── 01_Arquitectura/              # Arquitectura modelo, inferencia, app
│   ├── 02_Investigacion/             # Viabilidad, hardware, benchmarks, literatura
│   ├── 03_Datasets/                  # Fuentes, licencias, manifiestos, reportes calidad
│   ├── 04_Entrenamiento/             # Especificacion y manual de entrenamiento
│   ├── 05_Evaluacion/                # Protocolo y reportes de evaluacion
│   ├── 06_Registro_de_Experimentos/  # Fichas y tablas comparativas de experimentos
│   ├── 07_Registro_de_Incidencias/   # Registro de incidencias y soluciones
│   ├── 08_Decisiones_Tecnicas/       # ADRs (Architecture Decision Records)
│   ├── 09_Informes_de_Fases/         # Informes de cierre de Fase 00..11
│   └── 10_Versiones_y_Cambios/       # Changelog, versionado y Model Card
├── Fases de implementacion/          # [REGLA 3] Plan Maestro + Planes Fase 01..11
│   ├── 00_Plan_Maestro/
│   ├── 01_Preparacion_del_Entorno/
│   └── ... (hasta 11_CIRYN_1_Beta/)
├── configs/                          # Unica fuente de verdad YAML (model/, train/, data/, sft/, infer/)
├── src/
│   └── ciryn/
│       ├── config/                   # Esquemas Pydantic de validacion de configuracion
│       ├── tokenizer/                # Entrenamiento, carga y evaluacion del tokenizador
│       ├── data/                     # Ingesta, limpieza, dedup, PII, empaquetado memmap
│       ├── model/                    # RMSNorm, RoPE, Attention, SwiGLU, CIRYNTransformer
│       ├── training/                 # Loop pretraining/SFT, AdamW, scheduler, checkpointing
│       ├── evaluation/               # Perplejidad ES/EN, suite conversacional, bench CPU
│       ├── inference/                # KV-cache, samplers, motor local y CLI
│       └── api/                      # Servidor FastAPI local con SSE
├── frontend/                         # Aplicacion web Next.js + React + TypeScript (Fase 10)
├── scripts/                          # Puntos de entrada CLI reproducibles por fase
├── tests/                            # Pruebas unitarias, integracion, regresion y rendimiento
├── data/                             # [GITIGNORED] raw/, processed/, tokenized/ (configurable por env var)
├── checkpoints/                      # [GITIGNORED] Checkpoints locales (configurable por env var)
├── experiments/                      # Metadatos ligeros y metricas JSONL/CSV por experimento
├── logs/                             # [GITIGNORED] Logs de ejecucion local
├── .env.example                      # Plantilla de variables (CIRYN_DATA_DIR, CIRYN_CHECKPOINT_DIR, etc.)
├── .gitignore                        # Exclusiones estrictas (Regla 12)
├── pyproject.toml                    # Dependencias separadas por extras + config pytest/ruff/mypy
└── README.md                         # Guia de entrada del proyecto
```

> **Nota crítica sobre OneDrive:** Se recomienda ubicar la raíz del repositorio fuera de OneDrive (p. ej. `C:\Projects\CIRYN-1`) o, como mínimo, apuntar `CIRYN_DATA_DIR`, `CIRYN_CHECKPOINT_DIR` y el `.venv` fuera de OneDrive mediante `.env`.

---

## 18. Estrategia de Testing

Cumpliendo la **Regla 8**, ninguna funcionalidad se declara terminada solo porque corre sin excepción; debe pasar pruebas automatizadas con `pytest`:

| Tipo de prueba | Alcance específico en CIRYN-1 | Fase de introducción |
| :--- | :--- | :---: |
| **Unitarias de Tokenizador** | Round-trip lossless ES/EN (`áéíóúüñ¿¡`), cero `[UNK]`, IDs de tokens especiales fijos, determinismo, fertilidad. | Fase 2 |
| **Unitarias de Datos** | Normalización NFC, filtrado idioma, deduplicación exacta/MinHash, enmascaramiento PII, lectura `uint16` `memmap` sin desbordamiento de índices. | Fase 3 |
| **Unitarias de Modelo** | Dimensiones exactas de tensores `(B, T, V)`, conteo exacto de parámetros (`10,621,184`), **invarianza causal estricta** (modificar token $t+1$ produce cambio `0.0` en logits $\le t$), equivalencia RoPE, weight tying (`id(emb.weight) == id(lm_head.weight)`), no NaN/Inf en forward y backward, actualización real de gradientes. | Fase 4 |
| **Integración de Entrenamiento** | Overfit controlado sobre 1–4 batches (loss baja de $\ln(16384) \approx 9.70$ a $< 0.5$), paridad exacta al guardar y reanudar checkpoint (loss y pesos idénticos al continuar), cálculo correcto de `grad_accum`, máscara de pérdida SFT (`-100`). | Fases 5 y 8 |
| **Inferencia y Regresión** | Equivalencia numérica exacta entre generación con KV-cache y sin KV-cache (`atol=1e-5`), determinismo en greedy (`T=0`), parada correcta en `<|im_end|>`, efecto verificable de `repetition_penalty`. | Fase 9 |
| **Rendimiento y Recursos** | Benchmark medido de tokens/s en entrenamiento e inferencia, memoria RAM pico medida con `psutil`, tiempo de carga desde `.safetensors`. | Fases 4, 5, 7, 9 |
| **Integración API / App** | Endpoints FastAPI (`/health`, `/model/info`, streaming SSE), validación de entradas malformadas y límites de longitud, pruebas E2E básicas en frontend. | Fases 9 y 10 |

---

## 19. Sistema de Evaluación

Los resultados se reportan siempre con el formato **métrica + experimento + dataset + idioma**, sin inventar metas numéricas arbitrarias antes del benchmark local (Regla 16 y Sección 14).

### 19.1. Cuatro ejes obligatorios
1. **Evaluación Lingüística (Pretraining y post-SFT):**
   - Cross-Entropy Loss y Perplejidad ($\text{PPL} = e^{\mathcal{L}}$) sobre conjuntos `val` y `test` **never-seen**.
   - Tasa de repetición de n-gramas (`rep-2`, `rep-3`, `rep-4`) y diversidad léxica (`distinct-1`, `distinct-2`) sobre muestras generadas con prompts fijos.
2. **Evaluación Multilingüe Independiente:**
   - Reporte separado para **`test_es`** y **`test_en`** en cada hito.
   - Brecha de rendimiento ($\Delta \text{PPL} = \text{PPL}_{ES} - \text{PPL}_{EN}$) para detectar sesgo hacia un idioma.
3. **Evaluación Conversacional (Suite fija `CIRYN-Eval-Chat-v1`, 60–100 prompts curados, 50% ES / 50% EN):**
   - 8 categorías separadas: (1) Identidad CIRYN-1, (2) Preguntas simples, (3) Instrucciones sencillas, (4) Diálogo multi-turno (2–3 turnos), (5) Memoria de contexto inmediato, (6) Cambio de idioma explícito, (7) Entradas sin sentido / corruptas, (8) Casos ambiguos.
   - Evaluación con rúbrica humana estructurada (0–2 por dimensión: relevancia, idioma correcto, formato de turno, no repetición, coherencia) + comprobaciones automáticas (cierre en `<|im_end|>`, idioma detectado, longitud).
4. **Evaluación Técnica (medida en hardware real):**
   - RAM RSS pico (MB), utilización CPU (%), tokens/s de entrenamiento, latencia al primer token (TTFT, ms), velocidad de generación (tokens/s), tiempo de carga del modelo (s), tamaño del checkpoint (MB) y estabilidad sin caídas en 100 generaciones consecutivas.

---

## 20. Gestión de Experimentos

Cumpliendo la **Regla 9**, cada ejecución de entrenamiento o evaluación relevante recibe un ID único:
`EXP-<FASE>-<YYYYMMDD>-<NNN>` (ej. `EXP-05-20261205-001`).

### Protocolo de registro
1. Carpeta de experimento: `experiments/EXP-.../` conteniendo copia inmutable de `config_resolved.yaml`, `metrics.jsonl`, `hardware_snapshot.json`, `git_commit.txt` y `summary.json`.
2. Tabla maestra consolidada en `Documentacion/06_Registro_de_Experimentos/REGISTRO_EXPERIMENTOS.md` con todos los campos exigidos por la Regla 9 (ID, fecha, commit, config, semilla, arquitectura, parámetros, tokenizador, dataset+versión, hiperparámetros, hardware, tiempo medido, métricas ES/EN, checkpoints, observaciones).
3. **Prohibición estricta:** Nunca modificar parámetros de un experimento en curso; cualquier cambio crea un nuevo `EXP-ID` independiente.
4. **Versionado del modelo (Regla 17):** `CIRYN-1-<variante>-v<major>.<minor>.<patch>-<etapa>` (ej. `CIRYN-1-small-v0.1.0-dev`, `CIRYN-1-small-v0.5.0-alpha`, `CIRYN-1-small-v1.0.0-beta`), vinculado siempre a su registro de experimento, dataset, tokenizador y evaluación.

---

## 21. Seguridad y Licencias

- **Seguridad del repositorio (Regla 12):** `.gitignore` estricto bloqueando `data/`, `checkpoints/`, `*.safetensors`, `*.pt`, `*.bin`, `.venv*/`, `.env`, `logs/`, `node_modules/`. Revisión obligatoria de `git status` y `git diff --staged` antes de cada commit y push.
- **Seguridad en ejecución:** Cero uso de `torch.load` sobre artefactos externos no confiables; inferencia exclusivamente vía `safetensors`; límites estrictos de tamaño de prompt y tasa de peticiones en FastAPI; enlace exclusivo en `127.0.0.1` (no exponer a red pública por defecto).
- **Gobierno de licencias (Regla 11):** Ningún dataset entra al pipeline sin ficha en `Documentacion/03_Datasets/INVENTARIO_FUENTES_Y_LICENCIAS.md` (origen, URL, licencia, restricciones de atribución/ShareAlike, fecha de verificación). Se prohíben datasets de procedencia desconocida o restringidos por términos de terceros (como destilaciones no autorizadas de APIs propietarias).
- **Privacidad (PII):** Filtrado automático de correos, teléfonos, IPs y patrones identificativos antes de tokenizar; nunca introducir datos privados personales en corpus ni en el repositorio.
- **Respaldo y recuperación (Regla 18):** Código y documentación respaldados en GitHub; checkpoints de hitos y manifiestos de datasets respaldados en copia externa al disco local del proyecto (unidad USB/externa o carpeta de respaldo explícita en nube separada del directorio de ejecución).

---

## 22. Hoja de Ruta por Fases

La hoja de ruta consta de **12 fases numeradas (Fase 0 a Fase 11)** con compuertas obligatorias de aprobación humana entre cada fase (Regla 5).

```mermaid
flowchart TD
    F0["Fase 0: Investigacion y Planificacion (Actual)"] --> F1["Fase 1: Preparacion del Entorno y Git"]
    F1 --> F2["Fase 2: Tokenizador Propio (BPE 16K)"]
    F1 --> F3A["Fase 3 (Parte A): Ingesta, Limpieza y Dedup de Corpus"]
    F2 --> F3B["Fase 3 (Parte B): Tokenizacion uint16 y Splits"]
    F3A --> F3B
    F1 --> F4["Fase 4: Arquitectura del Modelo Transformer"]
    F3B --> F5["Fase 5: Primer Entrenamiento y Benchmarks CPU"]
    F4 --> F5
    F5 --> F6["Fase 6: Pretraining Autoregresivo ES/EN"]
    F6 --> F7["Fase 7: Evaluacion Linguistica, Multilingue y Tecnica"]
    F7 --> F8["Fase 8: Ajuste Conversacional (SFT)"]
    F7 --> F9["Fase 9: Motor de Inferencia Local (CLI + API)"]
    F8 --> F9
    F9 --> F10["Fase 10: Aplicacion Conversacional Web Local"]
    F8 --> F11["Fase 11: Integracion Final y CIRYN-1 Beta"]
    F10 --> F11
```

| Fase | Nombre | Objetivo principal | Hito verificable |
| :---: | :--- | :--- | :--- |
| **00** | Investigación y Planificación | Auditar hardware, investigar stack/arquitectura/datos y emitir Plan Maestro + planes preliminares. | Plan Maestro aprobado por humano. |
| **01** | Preparación del Entorno | Resolver ubicación fuera de OneDrive, inicializar Git/GitHub, `.venv` Python 3.11 + PyTorch CPU, estructura y CI local. | `pytest` + smoke check PyTorch AVX-512 verdes; repo sincronizado. |
| **02** | Tokenizer | Entrenar y validar `CIRYN-Tok-v1` (Byte-Level BPE, 16,384 tokens, 55% ES / 45% EN). | 100% round-trip ES/EN, 0 `[UNK]`, paridad de fertilidad medida. |
| **03** | Pipeline de Datos | Construir ingesta auditable, limpieza, dedup, PII, splits y binarios `uint16` `mmap`. | Datasets `train/val/test.bin` verificados con 0 contaminación cruzada. |
| **04** | Arquitectura del Modelo | Implementar `CIRYNTransformer` modular (RoPE, RMSNorm, SwiGLU, Weight Tying) y pruebas matemáticas. | Conteo exacto `10,621,184` params, prueba causal estricta y bench forward/backward. |
| **05** | Primer Entrenamiento | Validar loop completo en `CIRYN-1-Micro` (overfit + humo 5–10M tokens + resume checkpoint + benchmark real en `Small`). | Loss desciende consistentemente, resume idéntico, tiempos CPU reales medidos. |
| **06** | Pretraining | Entrenar `CIRYN-1-Small` desde cero por sesiones reanudables (Hito 1: 100M tokens; Objetivo: ~212M tokens). | Checkpoint base (`CIRYN-1-small-alpha`) con pérdida/PPL convergida ES/EN y respaldo externo. |
| **07** | Evaluación | Evaluar cuantitativamente el modelo base (PPL ES/EN, repetición, benchmarks técnicos, análisis de errores). | Reporte completo de evaluación y decisión Go/No-Go para SFT. |
| **08** | Ajuste Conversacional | Curar corpus SFT bilingüe + identidad CIRYN-1 y ejecutar SFT con `loss_mask`. | Modelo SFT supera rúbrica conversacional básica sin colapso de PPL base. |
| **09** | Inferencia | Implementar motor optimizado con KV-cache, samplers anti-bucle, CLI interactiva y API FastAPI con SSE. | Paridad KV-cache, generación fluida local medida y tests API en verde. |
| **10** | Aplicación | Construir interfaz web local CIRYN-1 (Next.js + React + TS) conectada a la API local. | Chat multi-turno funcional 100% local con streaming y controles. |
| **11** | CIRYN-1 Beta | Integración total, evaluación final completa, Model Card, manuales, respaldos y release `v1.0.0-beta`. | Cumplimiento 100% criterios Beta y aprobación humana final. |

---

## 23. Desglose de Tareas y Subtareas

Cada fase cuenta con su **plan independiente completo (con los 18 apartados obligatorios de la Regla 3)** en `Fases de implementacion/`:
- [PLAN_FASE_01_PREPARACION_ENTORNO.md](../01_Preparacion_del_Entorno/PLAN_FASE_01_PREPARACION_ENTORNO.md) — Tareas obligatorias: estructura de paquetes, Git/GitHub, `.gitignore`, `.env.example`, entorno `uv` Python 3.11 + PyTorch CPU, verificación de hilos/AVX-512/RAM. *(Opcional: configurar pre-commit hooks).*
- [PLAN_FASE_02_TOKENIZER.md](../02_Tokenizer/PLAN_FASE_02_TOKENIZER.md) — Tareas obligatorias: muestra balanceada ES/EN, entrenamiento Byte-Level BPE 16K, tokens especiales ChatML, suite de pruebas lingüísticas y reporte de fertilidad. *(Opcional: comparativa experimental contra Unigram 16K).*
- [PLAN_FASE_03_PIPELINE_DATOS.md](../03_Pipeline_de_Datos/PLAN_FASE_03_PIPELINE_DATOS.md) — Tareas obligatorias: manifiesto de licencias, streaming ES/EN, limpieza NFC/calidad, detección de idioma, deduplicación SHA-256 + MinHash, filtro PII, splits anti-contaminación y empaquetado `uint16` `mmap`. *(Opcional: métricas avanzadas de toxicidad).*
- [PLAN_FASE_04_ARQUITECTURA_MODELO.md](../04_Arquitectura_del_Modelo/PLAN_FASE_04_ARQUITECTURA_MODELO.md) — Tareas obligatorias: esquemas Pydantic de config, módulos `RMSNorm`, `RoPE`, `CausalAttention` (MHA/GQA), `SwiGLU`, `CIRYNTransformer`, inicialización, pruebas de causalidad/gradientes y perfilado de memoria/tiempo. *(Opcional: exportación ONNX experimental).*
- [PLAN_FASE_05_PRIMER_ENTRENAMIENTO.md](../05_Primer_Entrenamiento/PLAN_FASE_05_PRIMER_ENTRENAMIENTO.md) — Tareas obligatorias: loop de entrenamiento, `AdamW` + Cosine Warmup, acumulación de gradientes, checkpointing atómico + resume exacto, test de overfit, corrida humo `Micro` y benchmark medido de `Small`. *(Opcional: visor TensorBoard).*
- [PLAN_FASE_06_PRETRAINING.md](../06_Pretraining/PLAN_FASE_06_PRETRAINING.md) — Tareas obligatorias: plan de sesiones seguras, ejecución progresiva hasta hitos (50M / 100M / ~212M tokens), monitoreo térmico/RAM, validación periódica ES/EN y respaldo externo de checkpoints. *(Opcional: corrida exploratoria en `CIRYN-1-Plus` si benchmarks lo permiten).*
- [PLAN_FASE_07_EVALUACION.md](../07_Evaluacion/PLAN_FASE_07_EVALUACION.md) — Tareas obligatorias: evaluación PPL en `test_es`/`test_en`, métricas de repetición/diversidad, análisis cualitativo de muestras, benchmarks técnicos y diagnóstico de brechas.
- [PLAN_FASE_08_AJUSTE_CONVERSACIONAL.md](../08_Ajuste_Conversacional/PLAN_FASE_08_AJUSTE_CONVERSACIONAL.md) — Tareas obligatorias: curaduría SFT (`OASST2`, `Aya`, `Dolly-15k`, set CIRYN-1), formateo ChatML, enmascaramiento de pérdida `-100`, SFT con monitoreo de olvido y evaluación en `CIRYN-Eval-Chat-v1`.
- [PLAN_FASE_09_INFERENCIA.md](../09_Inferencia/PLAN_FASE_09_INFERENCIA.md) — Tareas obligatorias: KV-cache optimizado, estrategias de muestreo y anti-repetición, carga `.safetensors`, CLI interactiva y servidor FastAPI local con SSE. *(Opcional: cuantización dinámica INT8 en inferencia CPU si no degrada calidad).*
- [PLAN_FASE_10_APLICACION.md](../10_Aplicacion/PLAN_FASE_10_APLICACION.md) — Tareas obligatorias: inicialización Next.js/TS, UI de chat con streaming, historial local, panel de parámetros y estado del modelo, manejo de errores y pruebas de integración.
- [PLAN_FASE_11_CIRYN_1_BETA.md](../11_CIRYN_1_Beta/PLAN_FASE_11_CIRYN_1_BETA.md) — Tareas obligatorias: integración end-to-end, evaluación integral final, Model Card, manuales de instalación/entrenamiento, auditoría de licencias/seguridad, backups verificados y etiquetado `v1.0.0-beta`.

---

## 24. Dependencias entre Actividades

- **Ruta crítica secuencial:** `Fase 0 → Fase 1 → Fase 2 → Fase 3 (Parte B) → Fase 5 → Fase 6 → Fase 7 → Fase 8 → Fase 11`.
- **Paralelismo permitido tras aprobar Fase 1 (con control de archivos, Regla 13):**
  - `Fase 4` (Arquitectura del modelo con tests sobre tensores sintéticos) puede diseñarse/implementarse en paralelo a `Fase 2` (Tokenizador) y `Fase 3 Parte A` (limpieza de texto), siempre que ambas respeten la única fuente de verdad (`configs/` y contrato `vocab_size = 16,384`), respetando igualmente las aprobaciones humanas por fase (Regla 5).
  - En `Fase 9` (Motor de inferencia) el contrato de la API puede prepararse tras Fase 7 con el modelo base y conectarse al checkpoint SFT al cerrar Fase 8.
- **Dependencias bloqueantes externas al código:**
  1. Decisión humana sobre la ubicación fuera de OneDrive.
  2. Configuración del repositorio remoto en GitHub para cumplir Regla 4.
  3. Definición del destino de respaldo externo para checkpoints grandes (Regla 18).

---

## 25. Entregables y Criterios de Aceptación

Toda fase solo se cierra siguiendo los **13 pasos obligatorios de la Regla 19** y verificando:
1. **Entregables de código/artefactos** especificados en el plan individual de fase.
2. **Suite de pruebas** ejecutada y 100% aprobada (o excepciones documentadas explícitamente, Regla 8).
3. **Documentación actualizada** en `Documentacion/` (incluyendo ADRs, registro de incidencias, registro de experimentos e informe de cierre con los 18 puntos de la Regla 1).
4. **Control de versiones:** Commits atómicos Conventional Commits, sin secretos ni binarios prohibidos, `git push` exitoso y verificado (Reglas 2, 4, 12).
5. **Aprobación humana explícita** antes de iniciar la fase siguiente (Regla 5).

---

## 26. Estimaciones de Recursos y Esfuerzo

> Todas las cifras de tiempo son **[ESTIMACIÓN]** basadas en cómputo teórico en Intel Core i5-1135G7; los tiempos de entrenamiento se recalibrarán obligatoriamente con el benchmark real de la Fase 5.

| Recurso | Presupuesto estimado v1 | Margen respecto al hardware real |
| :--- | :--- | :--- |
| **RAM durante entrenamiento (`Small` 10.6M)** | 1.7 – 2.2 GB RSS (límite operativo: 3.0 GB) | Holgado frente a 4.65–6+ GB libres (16 GB totales) |
| **RAM durante inferencia + API + navegador** | ~0.5 GB (modelo + Python) + ~0.5 GB (Next.js/UI) | Muy holgado en 16 GB RAM |
| **Almacenamiento SSD NVMe total** | 14 – 25 GB (raw 4–8 GB, proc 2–4 GB, tok 0.6–1.5 GB, ckpts 3–5 GB, venvs 3–4 GB) | < 8% de los 313.15 GiB libres |
| **Esfuerzo de ingeniería asistida (Fases 1–5, 7, 9–11)** | ~10 – 16 sesiones estructuradas de ingeniería y pruebas | Progresivo por fases con aprobación humana |
| **Tiempo de CPU en entrenamiento (Fase 6 Pretraining)** | Hito 1 (100M tok): ~18–35 h / Objetivo (212M tok): ~37–75 h | Ejecutado en bloques reanudables de 2–6 h (1–2 semanas calendario) |
| **Tiempo de CPU en SFT (Fase 8)** | ~4 – 12 h (10M–20M tokens, 2–3 épocas) | Ejecutado en 1–3 sesiones reanudables |

---

## 27. Riesgos y Mitigaciones

| ID | Riesgo | Prob. | Impacto | Mitigación preventiva y contingencia |
| :---: | :--- | :---: | :---: | :--- |
| **R-01** | **Corrupción de `.git/`, bloqueos y llenado de cuota por estar en OneDrive** | Alta | Crítico | Mover el proyecto fuera de OneDrive antes de Fase 1 (recomendado) o externalizar `data/`, `checkpoints/` y `.venv` vía variables de entorno. |
| **R-02** | **Throttling térmico o sobrecalentamiento de laptop en entrenamientos largos** | Alta | Alto | Entrenar por sesiones de 2–4 h con pausas, limitar hilos CPU (`3` o `4`), guardar checkpoints frecuentes y monitorear estabilidad. |
| **R-03** | **Velocidad CPU real menor a 50 GFLOP/s (p. ej. 20–30 GFLOP/s)** | Media | Alto | Benchmark obligatorio en Fase 5 antes de comprometer Fase 6. Contingencia: reducir hito local a 100M tokens en `Small` o usar `Micro` (7.41M) como Alpha y escalar con GPU externa si se aprueba. |
| **R-04** | **Agotamiento de RAM (OOM / thrashing a `pagefile.sys`)** | Media | Alto | Mantener micro-batch pequeño (`B=4`, `grad_accum=16`), `num_workers=0`, datasets `uint16` `memmap`, monitoreo `psutil` y cierre de aplicaciones pesadas durante entrenamiento. |
| **R-05** | **Contaminación o licencias incompatibles en corpus** | Media | Alto | Manifiesto obligatorio de licencias antes de descargar, exclusión de datasets sintéticos con restricciones ToS, deduplicación cruzada `train` vs `val/test`. |
| **R-06** | **Desequilibrio ES/EN (modelo débil en español)** | Media | Medio | Proporción 55% ES / 45% EN en tokenizador, pretraining y SFT; evaluación separada obligatoria `test_es` y `test_en` en cada hito. |
| **R-07** | **Inestabilidad numérica (NaN/loss spikes) o colapso conversacional en SFT** | Media | Medio | Pre-RMSNorm, inicialización escalada, FP32, gradient clipping `1.0`, LR conservador en SFT, `loss_mask`, monitoreo de `val_pretrain` y checkpoints rotativos para rollback. |
| **R-08** | **Pérdida de progreso ante apagón o fallo de disco** | Baja | Alto | Guardado atómico (`.tmp` + SHA-256 + `os.replace`) y respaldo externo periódico de hitos (Regla 18). |
| **R-09** | **Incompatibilidad de dependencias en Windows sin compilador C++** | Media | Medio | Fijar Python 3.11.9, instalar exclusivamente wheels precompilados vía `uv`, evitar `torch.compile` Inductor mientras no exista MSVC. |
| **R-10** | **Desalineación arquitectónica entre agentes Antigravity** | Media | Alto | Única fuente de verdad en `configs/` y `Documentacion/01_Arquitectura/`, revisión central obligatoria y prohibición de cambios unilaterales de interfaz (Regla 13). |

---

## 28. Metodología de Trabajo con Agentes Antigravity

Cumpliendo la **Regla 13** y la Sección 17, en lugar de fragmentar en 9 agentes (lo que incrementaría la fricción de coordinación), se agrupan las responsabilidades en **5 roles coordinados bajo un Agente Coordinador Principal**:

| Rol de Agente | Responsabilidades agrupadas | Fases activas | Restricciones estrictas |
| :--- | :--- | :---: | :--- |
| **1. Coordinador / Arquitecto Principal** *(agente principal)* | Dueño de la arquitectura, ADRs, `configs/`, integración final, revisión de código/pruebas, control Git/GitHub y entrega al humano. | Todas (0–11) | Único autorizado para integrar ramas, modificar contratos compartidos y cerrar fases. |
| **2. Ingeniero de Datos y NLP** | Tokenizador (`tokenizer/`), ingesta, licencias, limpieza, deduplicación, PII, empaquetado `memmap` (`data/`) y corpus SFT. | Fases 2, 3, 8 | No modifica `model/` ni `training/`; entrega manifiestos y contratos `uint16` verificados. |
| **3. Ingeniero de Modelo y Entrenamiento** | Arquitectura Transformer (`model/`), loop de pretraining/SFT (`training/`), checkpoints, optimización CPU y experimentos. | Fases 4, 5, 6, 8 | No altera `vocab_size` ni formato `memmap` sin ADR aprobado por el Coordinador. |
| **4. Ingeniero de Inferencia y Evaluación (QA/Eval)** | Suite `tests/`, protocolo de evaluación ES/EN (`evaluation/`), motor KV-cache y CLI (`inference/`). | Fases 4–9, 11 | Valida de forma independiente los entregables de Datos y Entrenamiento; reporta métricas reales sin maquillar. |
| **5. Ingeniero Full-Stack Local** | Servidor FastAPI local (`api/`) e interfaz conversacional Next.js/React/TS (`frontend/`). | Fases 9, 10, 11 | Consume exclusivamente el contrato de `inference/`; prohibido modificar pesos o agregar APIs externas. |

### Protocolo de operación coordinada
- **Contexto compartido:** Todo subagente recibe antes de actuar los enlaces al Reglamento, ADRs relevantes, `configs/` y el plan de la fase en curso.
- **Propiedad exclusiva de archivos:** Nunca se asigna la edición del mismo archivo a dos agentes en paralelo.
- **Reporte obligatorio de cada subagente (8 puntos de Regla 13):** qué investigó, qué modificó, archivos creados, archivos modificados, pruebas ejecutadas, problemas encontrados, decisiones tomadas y pendientes.
- **Escalado humano obligatorio:** Cambios de arquitectura, cambio de perfil de modelo, selección final de datasets con licencias `CC BY-SA`, uso de cómputo externo, y transición entre cualquier par de fases (Regla 5).

---

## 29. Documentación Requerida (Matriz de los 20 Documentos Obligatorios)

Todos los documentos se almacenan en `Documentacion/` conforme a la Regla 1:

| # | Documento obligatorio (Sección 18) | Ruta destino en `Documentacion/` | Fase de creación | Fase de actualización |
| :-: | :--- | :--- | :---: | :---: |
| 1 | Project Charter | `00_Gobierno_del_Proyecto/PROJECT_CHARTER_Y_VISION.md` | **Fase 0** (creado) | Fase 1, 11 |
| 2 | Documento de Visión | `00_Gobierno_del_Proyecto/PROJECT_CHARTER_Y_VISION.md` | **Fase 0** (creado) | Fase 11 |
| 3 | Requisitos Funcionales y No Funcionales | `00_Gobierno_del_Proyecto/PROJECT_CHARTER_Y_VISION.md` | **Fase 0** (creado) | Fase 1, 10 |
| 4 | Estudio de Viabilidad | `02_Investigacion/ESTUDIO_DE_VIABILIDAD_Y_HARDWARE.md` | **Fase 0** (creado) | Fase 5 (post-benchmark) |
| 5 | Documento de Arquitectura del Modelo | `01_Arquitectura/ARQUITECTURA_MODELO_CIRYN_1.md` | Fase 4 | Fase 6, 11 |
| 6 | Especificación del Tokenizador | `01_Arquitectura/ESPECIFICACION_TOKENIZADOR.md` | Fase 2 | Fase 11 |
| 7 | Estrategia de Datos | `03_Datasets/ESTRATEGIA_Y_INVENTARIO_DATOS.md` | Fase 3 | Fase 8, 11 |
| 8 | Especificación de Entrenamiento | `04_Entrenamiento/ESPECIFICACION_ENTRENAMIENTO.md` | Fase 5 | Fase 6, 8 |
| 9 | Diseño del Pipeline de Entrenamiento | `04_Entrenamiento/DISENO_PIPELINE_ENTRENAMIENTO.md` | Fase 5 | Fase 6 |
| 10 | Estrategia de Experimentación | `06_Registro_de_Experimentos/ESTRATEGIA_EXPERIMENTACION.md` | Fase 5 | Fase 6–8 |
| 11 | Protocolo de Evaluación | `05_Evaluacion/PROTOCOLO_EVALUACION.md` | Fase 7 | Fase 8, 11 |
| 12 | Arquitectura de Inferencia | `01_Arquitectura/ARQUITECTURA_INFERENCIA.md` | Fase 9 | Fase 11 |
| 13 | Arquitectura de la Aplicación | `01_Arquitectura/ARQUITECTURA_APLICACION.md` | Fase 10 | Fase 11 |
| 14 | Plan de Pruebas | `05_Evaluacion/PLAN_DE_PRUEBAS.md` | Fase 1 | Fases 2–11 |
| 15 | Gestión de Riesgos | `00_Gobierno_del_Proyecto/GESTION_DE_RIESGOS.md` | Fase 0 (en Plan Maestro) / Fase 1 | Cada cierre de fase |
| 16 | Manual de Instalación | `00_Gobierno_del_Proyecto/MANUAL_INSTALACION.md` | Fase 1 | Fase 10, 11 |
| 17 | Manual de Entrenamiento | `04_Entrenamiento/MANUAL_ENTRENAMIENTO.md` | Fase 5 | Fase 6, 8, 11 |
| 18 | Model Card de CIRYN-1 | `10_Versiones_y_Cambios/MODEL_CARD_CIRYN_1.md` | Fase 7 (borrador) | Fase 8, **Fase 11 (final)** |
| 19 | Registro de Experimentos | `06_Registro_de_Experimentos/REGISTRO_EXPERIMENTOS.md` | Fase 5 | Fases 6, 7, 8, 11 |
| 20 | Registro de Versiones y Cambios | `10_Versiones_y_Cambios/CHANGELOG_Y_VERSIONADO.md` | **Fase 0** (creado) | Cada fase |

---

## 30. Criterios Técnicos para Declarar CIRYN-1 Alpha y Beta como Terminados

En estricto cumplimiento de la **Regla 17**, las etiquetas Alpha y Beta dependen de **evidencia técnica verificable**, nunca solo del cierre de una fase.

### 30.1. Criterios para **CIRYN-1 Alpha** (`v0.x.0-alpha`, al cierre de Fase 7)
1. **Entrenamiento genuino desde cero:** Pesos inicializados aleatoriamente y entrenados al menos hasta el Hito 1 (≥100M tokens bilingües reales) sobre el tokenizador propio `CIRYN-Tok-v1`.
2. **Aprendizaje lingüístico medido:** Reducción consistente y documentada de la pérdida y perplejidad respecto al modelo aleatorio ($\text{PPL}_{\text{init}} \approx 16{,}384$) tanto en `test_es` como en `test_en` sin divergencia ni NaN.
3. **Paridad multilingüe verificada:** Ambas evaluaciones (`test_es` y `test_en`) documentadas con análisis de brecha y muestras generadas sintácticamente legibles en ambos idiomas.
4. **Reproducibilidad y seguridad:** Experimento registrado completo (Regla 9), checkpoint exportado en `.safetensors` con SHA-256, backup externo confirmado (Regla 18) y pruebas unitarias/integración al 100%.

### 30.2. Criterios para **CIRYN-1 Beta** (`v1.0.0-beta`, al cierre de Fase 11)
1. **Todos los criterios de Alpha superados**, con pretraining completado hasta el objetivo aprobado (ej. ~212M tokens en `CIRYN-1-Small`) y ajuste conversacional SFT validado.
2. **Capacidad conversacional evaluada honestamente:** Ejecución completa de `CIRYN-Eval-Chat-v1` (ES y EN) demostrando: (a) uso correcto del formato de turno y parada en `<|im_end|>` en ≥90% de los prompts de prueba, (b) identificación correcta como CIRYN-1, (c) respuestas en el idioma solicitado, (d) control efectivo contra bucles infinitos repetitivos, y (e) documentación transparente de errores y limitaciones reales.
3. **Inferencia y aplicación local funcionales:** CLI, API FastAPI y aplicación Next.js operando 100% localmente en la laptop objetivo sin APIs externas, con velocidad, latencia y consumo de RAM medidos y estables en prueba de resistencia (100 generaciones consecutivas sin fallo).
4. **Integridad documental y legal:** Los 20 documentos obligatorios completos (incluyendo Model Card de CIRYN-1), auditoría de licencias cerrada, cero secretos en repositorio y sincronización completa con GitHub verificada.

---

## 31. Recomendaciones Finales y Referencias

### 31.1. Decisiones críticas requeridas del equipo humano antes de aprobar Fase 1
1. **Ubicación del proyecto respecto a OneDrive:** Autorizar mover la carpeta del repositorio fuera de `C:\Users\eduem\OneDrive\Desktop\Ciryn AI` (p. ej. `C:\Projects\CIRYN-1`) o aprobar externalizar `data/`, `checkpoints/` y `.venv` fuera de OneDrive.
2. **Control de versiones y GitHub:** Confirmar si se inicializa Git local y proporcionar la URL del repositorio remoto de GitHub para cumplir la Regla 4 desde Fase 1 (y decidir si la Fase 0 se incluye en el commit inicial).
3. **Destino de respaldo externo (Regla 18):** Definir dónde se respaldarán los checkpoints de hitos (unidad externa, carpeta de respaldo dedicada en la nube, etc.).
4. **Confirmación de perfil de modelo objetivo:** Aprobar `CIRYN-1-Small` (**10.62M**, $L=8, d=256, T=512, V=16{,}384$) como objetivo principal en CPU local y `CIRYN-1-Micro` (7.41M) para desarrollo/humo.
5. **Licencia del proyecto y aceptación de datasets `CC BY-SA`:** Confirmar si el uso de Wikipedia (`CC BY-SA`) y Dolly-15k (`CC BY-SA 3.0`) es compatible con la estrategia comercial futura de CIRYN, o si se prefiere restringir estrictamente a licencias permisivas (`ODC-By 1.0`, `Apache 2.0`, `Dominio Público`).

### 31.2. Fuentes y referencias técnicas verificadas
1. **PyTorch Documentation (Windows CPU, SDPA, `torch.compile`, `safetensors`):** `https://pytorch.org/get-started/locally/`, `https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html`, `https://pytorch.org/docs/stable/torch.compiler_troubleshooting.html`.
2. **Intel Architecture & Tiger Lake i5-1135G7 Specifications (AVX-512F/VNNI sin `AVX512_BF16`, Iris Xe):** `https://www.intel.com/content/www/us/en/products/sku/208658/intel-core-i51135g7-processor-8m-cache-up-to-4-20-ghz/specifications.html`.
3. **Hugging Face Tokenizers & Safetensors:** `https://huggingface.co/docs/tokenizers/`, `https://huggingface.co/docs/safetensors/`.
4. **Datasets y Licencias:** `https://huggingface.co/datasets/HuggingFaceFW/fineweb-2`, `https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu`, `https://huggingface.co/datasets/HuggingFaceTB/cosmopedia`, `https://huggingface.co/datasets/wikimedia/wikipedia`, `https://huggingface.co/datasets/OpenAssistant/oasst2`, `https://huggingface.co/datasets/CohereLabs/aya_dataset`, `https://huggingface.co/datasets/databricks/databricks-dolly-15k`, `https://huggingface.co/datasets/PleIAs/Spanish-PD-Books`.
5. **Literatura científica fundamental:**
   - Vaswani et al. (2017), *Attention Is All You Need*, NeurIPS.
   - Radford et al. (2018 / 2019), *Improving Language Understanding by Generative Pre-Training (GPT-1)* & *Language Models are Unsupervised Multitask Learners (GPT-2)*.
   - Press & Wolf (2017), *Using the Output Embedding to Improve Language Models* (Weight Tying).
   - Zhang & Sennrich (2019), *Root Mean Square Layer Normalization* (RMSNorm).
   - Shazeer (2020), *GLU Variants Improve Transformer* (SwiGLU).
   - Xiong et al. (2020), *On Layer Normalization in the Transformer Architecture* (Pre-LN).
   - Su et al. (2021), *RoFormer: Enhanced Transformer with Rotary Position Embedding* (RoPE).
   - Hoffmann et al. (2022), *Training Compute-Optimal Large Language Models* (Chinchilla).
   - Ainslie et al. (2023), *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*.
   - Eldan & Li (2023), *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?*
   - Liu et al. (2024), *MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases*, ICML 2024.
