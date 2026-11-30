# ESTUDIO DE VIABILIDAD Y AUDITORÍA DE HARDWARE — CIRYN-1
## Documento Obligatorio #4 — Investigación Fase 0

- **Fecha de auditoría:** 2026-11-28
- **Modalidad:** Inspección estrictamente de solo lectura (Regla 20) + investigación en documentación oficial y literatura científica (Regla 6)
- **Estado:** Actualizado en Fase 05 con benchmarks reales cronometrados (`EXP-04-20261128-001`, `EXP-05-BENCH-SMALL` y corrida sostenida `EXP-05-HUMO-MICRO`)

---

## 1. Inventario Verificado del Entorno Local **[HECHO VERIFICADO]**

Comandos de solo lectura ejecutados vía PowerShell (`Get-CimInstance`, `Get-PhysicalDisk`, `Get-Volume`, `IsProcessorFeaturePresent`, consultas de versión):

### 1.1. Hardware
- **Equipo:** Dell Inc. Inspiron 15 3520.
- **BIOS:** Dell Inc. `1.44.0` (fecha de lanzamiento reportada: `2026-08-24`).
- **Sistema Operativo:** Microsoft Windows 11 Home Single Language, Arquitectura `64 bits`, versión `10.0.26300`, Build `26300`.
  - *Aclaración sobre campos heredados:* Windows 11 conserva internamente el prefijo de versión `10.0.*` en WMI/CIM; el Build `26300` confirma Windows 11 reciente.
- **Procesador:** `11th Gen Intel(R) Core(TM) i5-1135G7 @ 2.40GHz` (microarquitectura Tiger Lake, 10nm SuperFin):
  - Núcleos físicos: **4**.
  - Procesadores lógicos: **8** (Hyper-Threading).
  - Caché L2: **5,120 KB** (5 MB total; 1.25 MB/núcleo).
  - Caché L3: **8,192 KB** (8 MB Intel Smart Cache).
  - Extensiones SIMD verificadas en el equipo mediante `kernel32.dll!IsProcessorFeaturePresent`: `SSE2`, `SSE3`, `SSSE3`, `SSE4.1`, `SSE4.2`, `AVX`, `AVX2` y **`AVX512F`** = `True`.
  - Extensiones ausentes verificadas en documentación oficial de Intel para Tiger Lake: **no posee `AVX512_BF16` ni Intel AMX** (introducidos en servidores Cooper Lake / Sapphire Rapids). Sí cuenta con `AVX512VNNI` (útil en inferencia INT8 futura).
- **Memoria RAM:**
  - 2 módulos físicos instalados: `DIMM A` (8,589,934,592 bytes = 8 GiB) + `DIMM B` (8,589,934,592 bytes = 8 GiB), tipo `SMBIOSMemoryType = 26` (**DDR4**), velocidad configurada **`3200 MHz`** (dual-channel, ~51.2 GB/s teóricos).
  - Memoria visible para Windows: `16,509,736 KB` (~15.74 GiB; la diferencia se reserva para la GPU integrada y firmware).
  - Memoria física libre en el instante de la auditoría: `4,872,232 KB` (**~4.65 GiB** / 4.87 GB).
  - Archivo de paginación (`C:\pagefile.sys`): asignado `8,192 MB` (uso actual `307 MB`, pico `3,252 MB`).
- **GPU Integrada:**
  - `Intel(R) Iris(R) Xe Graphics` (80 Execution Units, arquitectura Gen12 LP), driver `32.0.101.7088`, memoria compartida con RAM del sistema.
  - **Sin GPU dedicada NVIDIA/AMD.** No hay CUDA disponible.
- **Almacenamiento:**
  - Disco físico único: `KINGSTON SFYRSK1000G` — **SSD NVMe 1 TB** (`1,000,204,886,016 B`), estado `Healthy`.
  - Volumen `C:` (NTFS): capacidad `998.99 GB` (`930.39 GiB`), espacio libre **`336.24 GB` (`313.15 GiB`)**.
- **Plan de energía activo:** `Equilibrado`.

### 1.2. Software preinstalado relevante y brechas detectadas
- `Git`: `2.55.0.windows.4` (instalado; aún no hay repositorio inicializado en la carpeta del proyecto).
- `Python`: **`Python 3.11.9`** y `Python 3.14.7` (por defecto) instalados mediante launcher `py`.
- `uv`: `0.13.6` (instalado; gestor de entornos y paquetes recomendado).
- `Node.js`: `v24.19.0` y `npm`: `11.17.0` (instalados; suficientes para el frontend en Fase 10).
- `WSL 2`: habilitado (distribución predeterminada `docker-desktop`).
- **Brecha crítica #1 — Sin compilador C/C++ ni Rust:** `cl.exe`, `gcc` y `cargo` no se encuentran instalados. Consecuencia directa:
  - Todas las dependencias Python deben instalarse desde **wheels binarios precompilados (`.whl`)**.
  - **`torch.compile` (TorchInductor CPU en Windows)** requiere `cl.exe` (MSVC Build Tools) para compilar kernels C++; no funcionará sin instalar Visual Studio Build Tools. Por tanto, el entrenamiento inicial usará **PyTorch CPU eager con kernels oneDNN/MKL/AVX-512**.
- **Brecha crítica #2 — Ruta dentro de OneDrive:** El directorio actual es `C:\Users\eduem\OneDrive\Desktop\Ciryn AI` (`$env:OneDrive = C:\Users\eduem\OneDrive`). Almacenar `.git/`, `.venv/`, `data/` y `checkpoints/` dentro de OneDrive genera conflictos de sincronización, bloqueos de escritura en checkpoints, tráfico innecesario y riesgo de llenar la cuota en la nube.

---

## 2. Análisis de Aceleración en Hardware Disponible **[HECHO VERIFICADO]**

1. **PyTorch XPU (Intel SYCL/oneAPI):** Las compilaciones oficiales de PyTorch XPU soportan GPUs Intel Arc (Alchemist/Battlemage) y procesadores Intel Core Ultra (Meteor Lake y posteriores). **Intel Tiger Lake Iris Xe (11.ª Gen) no está soportado oficialmente.**
2. **DirectML (`torch-directml`):** Aunque opera sobre DirectX 12, su cobertura de operadores para autograd personalizado (RoPE, RMSNorm, SDPA, SwiGLU) es incompleta y en iGPUs Tiger Lake con RAM compartida provoca errores de asignación (`DML allocator out of memory`) o reinicios de controlador (`VIDEO_TDR_FAILURE`). **Descartado** para entrenamiento por violar Regla 10 (estabilidad del equipo).
3. **Precisión numérica en CPU:**
   - **FP32 (Recomendado para entrenamiento):** Soporta vectorización nativa AVX2/AVX-512 en Tiger Lake con estabilidad numérica completa.
   - **BF16 (Descartado para entrenamiento en i5-1135G7):** Sin `AVX512_BF16`, las operaciones se emulan convirtiendo a FP32, lo que suele penalizar rendimiento sin ganancia real en un modelo de 42 MB.
   - **INT8 (Opcional futuro en inferencia Fase 9):** Tiger Lake sí tiene `AVX512VNNI`; puede evaluarse cuantización dinámica solo en inferencia si fuera necesario, aunque a 10.62M parámetros FP32 ya supera ampliamente la velocidad de lectura humana.

---

## 3. Cálculos Exactos de Parámetros, Memoria y Cómputo

### 3.1. Desglose de parámetros por arquitectura
Fórmula para Transformer Decoder-only moderno (`RoPE + Pre-RMSNorm + SwiGLU + Weight Tying`, `bias=False`):
$$N = V \cdot d + L \cdot \big(2 d^2 + 2 d \cdot n_{kv} \cdot d_h + 3 d \cdot d_{ff} + 2d\big) + d$$

| Modelo | $V$ | $L$ | $d$ | $n_h / n_{kv}$ | $d_{ff}$ | $T$ | Emb | Bloques ($L$) | Final Norm | **Total exacto** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Hipótesis clásica (LN+GELU+Pos) | 12,000 | 6 | 256 | 4 / 4 | 1,024 | 256 | 3,137,536* | 4,724,736 | 512 | **7,862,784** |
| **CIRYN-1-Micro** | 16,384 | 4 | 256 | 4 / 4 | 704 | 256 | 4,194,304 | 3,213,312 | 256 | **7,407,872** |
| **CIRYN-1-Small (Objetivo)** | **16,384** | **8** | **256** | **4 / 4** | **704** | **512** | **4,194,304** | **6,426,624** | **256** | **10,621,184** |
| **CIRYN-1-Plus (GQA)** | 16,384 | 8 | 384 | 6 / 2 | 1,024 | 512 | 6,291,456 | 12,589,056 | 384 | **18,880,896** |
| **CIRYN-1-Exp (GQA)** | 16,384 | 12 | 512 | 8 / 2 | 1,408 | 1,024 | 8,388,608 | 33,828,864 | 512 | **42,217,984** |
| **CIRYN-1-Scale (GPU futura)** | 16,384 | 16 | 768 | 12 / 4 | 2,048 | 1,024 | 12,582,912 | 100,687,872 | 768 | **113,271,552** |

*\*Incluye 65,536 parámetros de positional embeddings aprendidos ($256 \times 256$).*

### 3.2. Desglose de RAM en entrenamiento para `CIRYN-1-Small` (10.62M, FP32, $B=4, T=512$) **[ESTIMACIÓN]**
- **Pesos FP32:** $10.62\text{M} \times 4\text{ B} = 42.5\text{ MB}$.
- **Gradientes FP32:** $42.5\text{ MB}$.
- **Estados AdamW ($m, v$ en FP32):** $85.0\text{ MB}$.
- **Activaciones intermedias (8 capas):** $\approx 428\text{ MB}$.
- **Logits y gradiente de logits ($4 \times 512 \times 16{,}384 \times 4\text{ B} \times 2$):** $\approx 268\text{ MB}$.
- **Runtime Python + PyTorch + buffers + `memmap`:** $\approx 800\text{–}1{,}200\text{ MB}$.
- **Total RAM RSS estimada en entrenamiento:** **~1.7 – 2.2 GB** (seguro dentro de los 4.65+ GB libres).

### 3.3. Estimación de tiempos y criterio de recalibración **[ESTIMACIÓN]**
- Con 4 núcleos Tiger Lake a ~2.4 GHz sostenidos: pico teórico FP32 $\approx 307.2\text{ GFLOP/s}$.
- Rango realista de eficiencia en PyTorch CPU eager (15%–35% MFU): **45–105 GFLOP/s**.
- Para `CIRYN-1-Small` (10.62M):
  - 100M tokens (Hito 1 / Alpha): $C \approx 6.37 \times 10^{15}\text{ FLOPs} \implies$ **~18–35 horas** acumuladas.
  - 212M tokens (Óptimo Chinchilla $20N$ / Beta): $C \approx 1.35 \times 10^{16}\text{ FLOPs} \implies$ **~37–75 horas** acumuladas (p. ej. 10–15 sesiones de 4–5 horas).
- **Regla de validación (Regla 10 y 16):** Estas cifras iniciales eran estrictamente teóricas y han sido recalibradas con mediciones reales en la Sección 3.4.

### 3.4. Recalibración con Benchmarks Reales en CPU (Fase 05) **[HECHO MEDIDO]**

Mediciones ejecutadas en esta misma laptop (`Intel Core i5-1135G7`, `torch 2.9.1+cpu` FP32 + AVX-512, `dataset_v1/train.bin` vía `np.memmap uint16`, `AdamW` completo, `clip_grad_norm_(1.0)` y E/S real de checkpoints):

#### A. Bucle completo de entrenamiento (`EXP-05-BENCH-SMALL`)

| Perfil | $B$ | $T$ | `accum` | Hilos | `tok/s` medidos | GFLOP/s reales | RAM RSS pico | 100M tok (+5%*) | 212M tok (+5%*) | 230M tok (+5%*) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `CIRYN-1-Micro` (7.41M) | `4` | `256` | `8` | `4` | `2,370.7` | `112.83` | `653.7 MB` | `12.30 h` | `26.08 h` | `28.30 h` |
| `CIRYN-1-Small` (10.62M) | `2` | `512` | `8` | `3` | `1,309.5` | `99.93` | `868.3 MB` | `22.27 h` | `47.22 h` | `51.23 h` |
| `CIRYN-1-Small` (10.62M) | `2` | `512` | `8` | `4` | `1,498.6` | `114.36` | `886.4 MB` | `19.46 h` | `41.26 h` | `44.77 h` |
| **`CIRYN-1-Small` (Óptimo)** | **`2`** | **`512`** | **`32`** | **`4`** | **`1,525.2`** | **`116.39`** | **`977.3 MB`** | **`19.12 h`** | **`40.54 h`** | **`43.99 h`** |
| `CIRYN-1-Small` (10.62M) | `4` | `512` | `8` | `4` | `1,483.1` | `113.17` | `1,245.0 MB` | `19.67 h` | `41.69 h` | `45.24 h` |

*\*El factor `+5%` cubre evaluaciones periódicas (`val_es`/`val_en`) y guardado atómico de checkpoints.*

#### B. Costo real de E/S de checkpointing (`CIRYN-1-Small` con momentos `AdamW`)
- **Tamaño en disco por checkpoint (`model.safetensors` + `trainer_state.pt` + metadatos):** **`121.63 MB`**.
- **Guardado atómico + cálculo SHA-256:** **`0.297 s`**.
- **Verificación SHA-256 + recarga completa en memoria:** **`0.440 s`**.

#### C. Comportamiento térmico y memoria sostenida (`EXP-05-HUMO-MICRO`, 33.7 min continuos)
- En `5,005,312` tokens (`611` pasos en 2 sesiones reanudadas), `CIRYN-1-Micro` sostuvo **`2,589.1 tok/s`** acumulados (`2,665.9 tok/s` en los 24.7 minutos continuos de Sesión 2) sin caída térmica severa ni fugas de RAM (pico estable **`915.2 MB`**, menos de un tercio del tope de `3.0 GB`).
- **Conclusión operativa para Fase 06:** El perfil **`CIRYN-1-Small` (`B=2, T=512, grad_accum=32, 4 hilos`)** es **plenamente viable** en CPU local:
  - **Hito Alpha (100M tokens):** **`~19.1 – 22.0 horas`** acumuladas (5–6 sesiones cómodas de ~3.5–4 h).
  - **Óptimo Chinchilla / Beta (212M tokens):** **`~40.5 – 46.0 horas`** acumuladas (10–12 sesiones de ~4 h; la cota superior incorpora un margen conservador de 10–15% para variaciones de carga de fondo en Windows).
  - **Fallback silencioso (`3 hilos`):** Disponible con ~14% menos velocidad (`~22.3 h` a 100M / `~47.2 h` a 212M) si se requiere reducir temperatura o ruido del ventilador.

#### D. Validación final en pretraining real de 212M tokens (Fase 06 — `EXP-06-PRETRAIN-SMALL-001`) **[HECHO MEDIDO]**
- El ciclo completo de **`212,008,960` tokens (`6,470` pasos)** en **`CIRYN-1-Small`** se completó exitosamente en esta laptop en **`31.59 horas`** de cómputo neto repartidas en **12 sesiones** (`11` reanudaciones exactas), con velocidad sostenida media de **`1,864.1 tok/s`** (~22% mejor que el escenario conservador de `40.5 h`), pico máximo histórico de RAM **`1,106.8 MB`** y `851.4 MB` totales en `checkpoints/`. Queda empíricamente demostrada la viabilidad completa del proyecto en hardware local.

---

## 4. Veredicto de Viabilidad y Estrategia de Escalamiento Futuro

| Objetivo | Viabilidad en hardware actual | Estrategia recomendada |
| :--- | :---: | :--- |
| Tokenizador propio ES/EN 16K | **Alta** | Ejecutar localmente en CPU (minutos). |
| Pipeline de datos ~250M tokens | **Alta** | Streaming + `uint16` `memmap` (~500 MB disco). |
| Entrenamiento `CIRYN-1-Micro` (7.41M) | **Alta** | Usar para validación completa en Fases 4–5. |
| Entrenamiento `CIRYN-1-Small` (10.62M) | **Media-Alta (con disciplina térmica)** | Sesiones reanudables con checkpoints atómicos; perfil objetivo de CIRYN-1 Beta. |
| Entrenamiento `CIRYN-1-Exp` (42M+) | **Inviable en CPU local** | Diferir a fase futura con GPU dedicada (≥8 GB VRAM) o nube, reutilizando el 100% del código. |
| Asistente conversacional básico bilingüe | **Viable con expectativas acotadas** | Demuestra formato de chat, identidad, coherencia breve y seguimiento simple; no equivale a LLMs 1B–70B+. |
| Inferencia local + UI web | **Muy alta** | >40 tokens/s estimados en FP32 con KV-cache y <1 GB RAM total. |
