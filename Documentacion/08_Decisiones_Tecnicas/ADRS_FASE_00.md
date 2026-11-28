# REGISTRO DE DECISIONES TÉCNICAS Y ARQUITECTÓNICAS (ADRs) — FASE 0
## CIRYN-1 — `Documentacion/08_Decisiones_Tecnicas/`

Este documento registra las decisiones arquitectónicas fundamentales tomadas en la Fase 0 conforme a la **Regla 6** y la **Regla 7**.

- **Actualización (2026-11-28 — Aprobación Humana):** Todas las decisiones `ADR-001` a `ADR-005` fueron **APROBADAS** por la dirección humana junto con las 5 decisiones operativas de arranque de Fase 01:
  1. Migración del repositorio de trabajo fuera de OneDrive hacia `C:\Projects\CIRYN-1`.
  2. Inicialización de Git local y creación del repositorio privado en GitHub (`https://github.com/eduardoevz/CIRYN-1`).
  3. Respaldo externo de checkpoints de hitos en carpeta dedicada de Google Drive (`CIRYN-1-Backups`) — Regla 18.
  4. Aprobación de ambos perfiles: `CIRYN-1-Small` (10.62M) y `CIRYN-1-Micro` (7.41M).
  5. Aceptación de fuentes con licencia `CC BY-SA` (Wikipedia, Dolly-15k) con atribución documentada en Fase 03 y Fase 08.

---

## ADR-001: Selección de Stack Base (Python 3.11.9 + `uv` + PyTorch CPU FP32)
- **Estado:** Aprobada (2026-11-28) — En implementación (Fase 01)
- **Contexto:** El equipo dispone de Windows 11 x64, Intel Core i5-1135G7 (AVX-512F sin `AVX512_BF16`), Intel Iris Xe no soportada por PyTorch XPU, sin compilador C/C++ (`cl.exe`/`gcc`), y tiene preinstalados Python 3.11.9, Python 3.14.7 y `uv 0.13.6`.
- **Alternativas evaluadas:**
  1. Python 3.14 + PyTorch nightly: alto riesgo de incompatibilidad de wheels (`pyarrow`, `fast-langdetect`, `tokenizers`).
  2. `torch-directml` sobre Iris Xe: cobertura incompleta de operadores autograd e inestabilidad documentada en RAM compartida.
  3. **Python 3.11.9 + `uv` + PyTorch CPU estable (FP32):** wheels oficiales maduros, kernels oneDNN/MKL con AVX-512, estabilidad máxima y portabilidad futura directa a CUDA.
- **Decisión:** Adoptar **Python 3.11.9 + `uv` + PyTorch CPU (FP32)** con grupos de dependencias separados (`core`, `data`, `api`, `dev`) y sin depender de `torch.compile` Inductor mientras no exista MSVC.
- **Consecuencias:** Instalación limpia sin compilación local; entrenamiento acotado a FP32; transición futura a GPU requiere solo cambiar índice de PyTorch y parámetro `device: cuda`.

---

## ADR-002: Tokenizador Propio Byte-Level BPE (`V = 16,384`, 55% ES / 45% EN)
- **Estado:** Aprobada y validada empíricamente (`EXP-02-20261128-001`, 2026-11-28)
- **Evidencia experimental (Fase 02):** Sobre 60.03 MB (54.98% ES / 45.02% EN) y 4.05 MB *held-out*, Byte-Level BPE entrenó en `10.15 s` con fertilidad ES=`1.5304`, EN=`1.5983` (`ratio=0.9575`), `0` UNK y `210/210 (100.0%)` round-trip exacto, frente a Unigram (`183.53 s`, `38` UNK en eval y `99.05%` round-trip con pérdida de espacios/emojis).
- **Contexto:** CIRYN-1 debe ser bilingüe con prioridad en español, sin depender de vocabularios de modelos preentrenados y minimizando el peso de la matriz de embeddings en un modelo pequeño.
- **Alternativas evaluadas:**
  1. Vocabulario 8,192: reduce embeddings pero fragmenta excesivamente conjugaciones y tildes del español, consumiendo contexto de 512 tokens.
  2. Vocabulario 32,768: excelente compresión pero la tabla de embeddings consumiría 8.39M parámetros ($d=256$), más del 56% de un modelo de ~15M.
  3. Unigram LM vs. Byte-Level BPE: Byte-Level BPE sobre UTF-8 NFC garantiza 0 `[UNK]`, reversibilidad exacta y estándar directo en modelos autoregresivos.
- **Decisión:** Entrenar **Byte-Level BPE** propio con Hugging Face `tokenizers` (Rust wheel) con **$V = 16{,}384$** ($2^{14}$), normalización Unicode NFC, 16 slots reservados para tokens especiales ChatML y balance 55% ES / 45% EN.
- **Consecuencias:** Todos los IDs caben en `np.uint16` (2 bytes/token); el vocabulario queda fijado como contrato inmutable entre Fases 2, 3, 4, 6, 8 y 9.

---

## ADR-003: Arquitectura Decoder-Only Moderna (`CIRYN-1-Small`, 10.62M) y Perfiles Escalonados
- **Estado:** Aprobada (2026-11-28)
- **Contexto:** La hipótesis inicial (6 capas, $d=256$, $T=256$, $V=12\text{K}$, Learned PosEmb + LayerNorm + GELU = 7.86M) presenta contexto muy corto para conversación multi-turno y componentes heredados de 2018.
- **Alternativas evaluadas:**
  1. Hipótesis clásica 7.86M ($T=256$): contexto insuficiente para diálogos bilingües.
  2. `CIRYN-1-Plus` 18.88M / `CIRYN-1-Exp` 42.22M: requieren ~138–277 h y ~600–1,200 h en CPU respectivamente.
  3. **`CIRYN-1-Small` 10.62M (`L=8, d=256, n_h=4, n_kv=4, d_ff=704, T=512`) + `CIRYN-1-Micro` 7.41M para desarrollo:** adopta RoPE, Pre-RMSNorm, SwiGLU, Weight Tying y diseño deep-and-thin (MobileLLM).
- **Decisión:** Implementar una única clase `CIRYNTransformer` parametrizada por YAML con soporte `n_kv_heads` (MHA en `Small`, GQA en perfiles mayores). Perfil objetivo local: **`CIRYN-1-Small` (10.62M)**; perfil de humo: **`CIRYN-1-Micro` (7.41M)**.
- **Consecuencias:** RAM en entrenamiento ~1.7–2.2 GB; Chinchilla-óptimo (~212M tokens) ejecutable en sesiones reanudables en CPU; arquitectura lista para escalar a 42M/113M+ en GPU sin reescritura.

---

## ADR-004: Formato de Datos `uint16` `memmap` y Checkpointing Dual (`safetensors` + Estado de Reanudación)
- **Estado:** Aprobada (2026-11-28)
- **Contexto:** Con 16 GB RAM (4.65 GB libres) y requisito de seguridad/recuperación (Reglas 10, 12 y 18), cargar datasets completos en RAM o exponer archivos pickle en inferencia introduce riesgos severos.
- **Decisión:**
  1. Almacenar datasets tokenizados en binarios contiguos `np.uint16` accedidos por `np.memmap`.
  2. Separar artefactos de checkpoint: pesos del modelo siempre en **`model.safetensors`** (usado en inferencia y releases), y estado de optimizador/scheduler/RNG en `trainer_state.pt` (solo lectura local verificada por SHA-256).
  3. Escritura atómica obligatoria (`.tmp` + verificación + `os.replace`).
- **Consecuencias:** 4× menos disco/RAM para corpus (~500 MB por 250M tokens); cero riesgo de RCE en inferencia; protección ante cortes de energía.

---

## ADR-005: Unificación Documental y Mitigación de OneDrive
- **Estado:** Aprobada e implementada (2026-11-28 — migrado a `C:\Projects\CIRYN-1`)
- **Contexto:** El Prompt Maestro proponía `docs/` en contradicción con las Reglas 1 y 3 (`Documentacion/` y `Fases de implementacion/`). Además, la ruta actual del workspace reside dentro de `OneDrive`.
- **Decisión:**
  1. Consolidar toda la documentación en `Documentacion/` y todos los planes en `Fases de implementacion/`, descartando `docs/`.
  2. Recomendar mover el repositorio de trabajo fuera de OneDrive (ej. `C:\Projects\CIRYN-1`) antes de Fase 1, o externalizar `data/`, `checkpoints/` y `.venv/` mediante variables de entorno, usando OneDrive/almacenamiento externo únicamente como respaldo explícito de hitos (Regla 18).
- **Consecuencias:** Elimina duplicidad documental y previene corrupción de Git y bloqueos de E/S durante entrenamiento.
