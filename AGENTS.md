# CIRYN-1 — Instrucciones Permanentes y Memoria del Proyecto

Estas instrucciones son **obligatorias y permanentes** para cualquier agente que trabaje en `C:\Projects\CIRYN-1` durante todo el ciclo de vida del proyecto **CIRYN-1** (CIRYN Artificial Intelligence Research & Development).

El documento normativo completo e íntegro reside en `Documentacion/00_Gobierno_del_Proyecto/REGLAMENTO_GENERAL_DE_DESARROLLO.md`. **Estas 20 reglas tienen prioridad absoluta sobre instrucciones particulares de cada tarea o fase.** Si una instrucción posterior contradice este reglamento, respétalo y señala la contradicción antes de actuar.

---

## Estado Actual del Proyecto y Decisiones Aprobadas (Memoria Viva)

> Actualizar esta sección al cerrar cada fase para preservar la continuidad entre conversaciones.

- **Última actualización:** 2026-12-01
- **Estado del proyecto:** **CICLO BASE `CIRYN-1` CERTIFICADO (`v1.0.0-beta`, intacto y activo por defecto) · EXTENSIÓN CPU `v1.1.0-beta` EN CURSO (`Fases 12, 13 y 14` CERRADAS; `ADRs 006–009` APROBADOS; última fase: `Fase 15`).**
- **Fase cerrada más reciente:** **Fase 14 — SFT v2 Extractivo, Abstención Honesta y `language_switch`** (`INFORME_CIERRE_FASE_14.md`, `REPORTE_EVALUACION_SFT_V2.md`, `REGISTRO_INCIDENCIAS_FASE_14.md`): plantilla compartida `[Contexto local]` (`chat_manager.py`), suite fija `CIRYN-Eval-Factual-RAG-v1` (`40` prompts, `0` fuga), 2 curados en Git (`ciryn_abstention_es_en.jsonl` `300` + `ciryn_basics_and_switch_es_en.jsonl` `440`), 4 fuentes QA Parquet (`INC-020`), `EXP-14-SFT-V2-001..003` (`0` NaN, pico `1,528 MB` RSS) + Model Soup convexo (`0.30*v0.8.1 + 0.70*step_402`, `merge_sft2_soup.py`) → ganador **`CIRYN-1-small-v0.8.3-sft2`** (`42,492,232` B, SHA-256 `451c91e4302b0ac9eb1c47346f7865a6380f513e899e60d174803571c1d646cd`, Drive `04_Checkpoints_SFT/CIRYN-1-small-v0.8.3-sft2/` `folder_id: 1UEIF1x-ml8pOlQ7z-MmlIW9phXklY6hx`, `model ID: 10eY8ejk0DMLjyYeQ4SrNhmU61mt4nDUd`, SHA-256 físico `true`). Métricas `EXP-14-EVAL-SFT2-FINAL` (`v1.0.0-beta` → `v0.8.3-sft2`, decod. Fase 12): **`ext 20%→80%`** (`100%` ES), **`sw_strict 10%→100%`** (`chat_sw 30%→90%`), **`im_end 100%`**, **`rep-4 0.00%`**, **`false_ref 8.0%`** (`<10%`), **`test_es/en PPL 56.11/63.75`** (`drift +0.1708 <= 0.35`, mejor que Beta `61.36/69.16`), **`abs 0%→50%`** (6/7 puertas; frontera Pareto lista para umbral BM25 en Fase 15). `v0.5.0-alpha` y `v1.0.0-beta` intactos (`default.yaml` en `v1.0.0-beta` hasta certificar `v1.1.0-beta`), `84/84` `pytest`.
- **Siguiente fase:** **Fase 15 — Mini-RAG Local (SQLite FTS5 / BM25) y Certificación `CIRYN-1-small-v1.1.0-beta`** sobre **`CIRYN-1-small-v0.8.3-sft2`** según `Fases de implementacion/15_Mini_RAG_y_Beta_v1_1/PLAN_FASE_15_MINI_RAG_BETA_V1_1.md` (`ADR-009` aprobado). **NO iniciar Fase 15 sin aprobación humana explícita (Regla 5).**
- **Fases 12 y 13 cerradas (Extensión `v1.1.0-beta`):** **Fase 12** (`EXP-12-DECODE-CALIB-001`): `T=0.45, k=20, p=0.85, min_p=0.08` + caché KV sistema (`60/60` paridad, TTFT `-28%` `18.24→13.14 ms`, `im_end 96.25%`, `rep-4 0%`, anomalías `-75%`). **Fase 13** (`EXP-13-ANNEAL-DATA/SMALL/EVAL-001`): `anneal_v1` (`43.77M` tok, shards impares por `INC-019`), `1,220` pasos (`6.40 h`, `0` NaN), puerta estricta `ADR-007` → **`KEEP_V0_5_0_ALPHA`** (`Alpha 47.43/53.58` vs `v0.7.0-anneal 48.71/53.88`, Drive `1fBolt8hiMpZXF434kluMx1CIGc_YxU0b`).
- **Release Beta certificado (`CIRYN-1-small-v1.0.0-beta`, Fase 11 — ACTIVO POR DEFECTO):** `checkpoints/releases/CIRYN-1-small-v1.0.0-beta/model.safetensors` (gitignored, `40.52 MB` / `42,492,304` B, SHA-256 `4098affbec386f84f5b843f8561b480611e257a26da048666b71a2fb519d9869`, paridad tensorial bit-a-bit con `v0.6.1-sft`; todas las versiones previas `v0.5.0-pretrain`, `v0.5.0-alpha`, `v0.6.0-sft`, `v0.6.1-sft` preservadas intactas). Respaldo verificado en Google Drive `05_Releases_Safetensors/CIRYN-1-small-v1.0.0-beta/` (`folder_id: 16m6R9kyfU9OUXQXLhOdwxFInqVNO6Etv`, `model.safetensors ID: 1vXvpeNtQ09na9WSKg6boCe_D7QWxtzKf`). Métricas producción `EXP-11-EVAL-BETA-FINAL` (`no_repeat_ngram_size=4`): **`im_end = 92.50%`**, **`rep-4 = 0.00%`** en las 8 categorías, `rep-2 = 2.96%`, `distinct-2 = 97.04%`, `123.02 tok/s`, `TTFT 19.66 ms`, `test_es/en PPL 60.60 / 68.14` (drift `+0.2426` nats).
- **Aplicación web local (`frontend/`, Fases 10–11):** Next.js `15.5` App Router + React `19` + TypeScript `strict` + Tailwind v4 + `Geist`/`Geist Mono` (`next/font`) + `@phosphor-icons/react`, especificada en `frontend/DESIGN.md` (*Architectural Dark Studio* `#0E1116` + `#2FB3A4` con conmutador Claro `#F7F7F5`). Lanzadores locales: `.\scripts\start_ciryn.ps1` (1 comando PowerShell con apertura automática de navegador) y `uv run python scripts/start_ciryn_local.py` (`FastAPI` `127.0.0.1:8000` + `next start` `127.0.0.1:3000`, `571.2 MB` RSS combinados en E2E Beta). Fix `INC-018` en `src/ciryn/api/app.py` (`anyio.CancelScope(shield=True)`).
- **Motor de inferencia local y API (`src/ciryn/inference/` + `src/ciryn/api/`, Fases 09 y 12):** Config oficial `configs/infer/default.yaml` (`CIRYN-1-small-v1.0.0-beta`, `temperature=0.45`, `top_k=20`, `top_p=0.85`, **`min_p=0.08`**, `repetition_penalty=1.15`, `no_repeat_ngram_size=4`, `use_prefix_cache=true`, `max_new_tokens=128`, `127.0.0.1:8000`, CORS `localhost:3000`/`127.0.0.1:3000`). Entrypoints: `uv run ciryn-chat` y `uv run ciryn-api`. Métricas `EXP-09` + `EXP-12`: carga+SHA-256 `0.363 s`, pre-calentamiento caché KV sistema `31.7 ms`, TTFT **`13.1 ms`** (`-28%`), KV-cache `165.9 tok/s`, `100/100` sin fugas, `KEEP_FP32`.
- **Release SFT ganador (`CIRYN-1-small-v0.6.1-sft`, Fase 08):** `checkpoints/releases/CIRYN-1-small-v0.6.1-sft/model.safetensors` (gitignored, `40.52 MB`, SHA-256 `12b864fade8b1c973396f5e53d5fc75513c13be20547dbea39b350cc01914119`; entrenado desde `v0.5.0-alpha` → Stage-1 `v0.6.0-sft` [`ff43339c...`] → Stage-2 + `15%` replay). Métricas `EXP-08-EVAL-CHAT-002` (`CIRYN-Eval-Chat-v1`, 80 prompts): **`95.0%` cierre `<|im_end|>`** (`95% ES / 95% EN`), **`90.0%` idioma** (`language_switch 0% → 30%`), **`30.0%` `keyword_hit` (3×)**, **`rep-2 = 4.80%` (3.16× menor)**, `distinct-2 = 95.19%`, drift `test_es/test_en` **`+0.2426` nats**. Respaldo Drive `04_Checkpoints_SFT/CIRYN-1-small-v0.6.1-sft/` (`1Rinevwb8-RLVnObY8Wazo9GndmHOmOrZ`).
- **Release Alpha certificado (`CIRYN-1-small-v0.5.0-alpha`, Fases 06–07 — INTACTO):** `checkpoints/releases/CIRYN-1-small-v0.5.0-alpha/model.safetensors` (gitignored, `40.52 MB`, SHA-256 `2fbc89cf65e8d450592cdc5db73ec2915e6af227c25f24046b2462486a1ede67`; `test_es PPL = 47.43`, `test_en PPL = 53.58`, `143.8 tok/s` KV-cache, `448.8 MB` RSS). Respaldo Drive `05_Releases_Safetensors/CIRYN-1-small-v0.5.0-alpha/` (`1h-aQ3MYiiknWcbo30LbC-bDzLBejZYNE`) e hitos `50M/100M/150M/212M` en `03_Checkpoints_Pretraining/EXP-06-PRETRAIN-SMALL-001/` (`1ZlzGuu3so9ZDB-1tigrFrH9u-eWUcNPC`).
- **Corpus SFT congelados (`sft_v1` + `sft_v1_stage2`, gitignored en `data/sft/`):** `sft_v1` (`12,273` conv. train `54.65% ES / 45.35% EN`, `val_es=300`, `val_en=300`, `test=400`, `0` fuga) y `sft_v1_stage2` (`8,411` conv. concisas `51.41% ES / 48.59% EN`, `0` fuga), construidos desde `OASST2` (`Apache 2.0`), `Aya` (`Apache 2.0`), `Dolly-15k` (`CC BY-SA 3.0`) y `data_curated/ciryn_identity_es_en.jsonl` (`320` conv., versionado en Git).
- **Tokenizador congelado (`CIRYN-Tok-v1`, v1.0.0):** `artifacts/tokenizer/ciryn_tok_v1/` (`tokenizer.json` SHA-256 `7ae9dbf6ac511e3b4a996cd05419a745a6873f77d6a3cf504deb95ba9c80ca29`, `vocab_size=16,384`, IDs `0..15` ChatML fijos, fertilidad ES `1.5304` / EN `1.5983`, ratio `0.9575`, `0 UNK`, `210/210` round-trip; respaldo Drive `01_Tokenizer/`).
- **Dataset pretraining congelado (`dataset_v1`, `np.uint16` `memmap`):** `data/tokenized/v1/` (gitignored; `1.44 GB` total; **`250,530,899` tokens**: `train.bin` = **`230,015,443`** en **`54.86% ES / 45.14% EN`**, `val_es/test_es/val_en/test_en` ~`5.1M` c/u; `0` contaminación; manifiestos en Drive `02_Dataset_Manifests/`).
- **Arquitectura verificada (`src/ciryn/model/`, PyTorch puro):** `CIRYNTransformer` (`Micro=7,407,872`, `Small=10,621,184`, `Plus=18,880,896`, `Exp=42,217,984`; RoPE, Pre-RMSNorm, SwiGLU, SDPA MHA/GQA + KV-cache, Weight Tying + `.safetensors` atómico).
- **Motor de entrenamiento y calibración real CPU (`src/ciryn/training/`, Fase 05):** `49/49` tests `pytest` verdes (overfit `<0.25`, `grad_accum`, resume bit-a-bit, SHA-256 1-byte, rotación), `0` errores `ruff`/`mypy`.
  - **`EXP-05-BENCH-SMALL` (`AdamW` + `memmap` real):** `CIRYN-1-Small` óptimo (`B=2, T=512, grad_accum=32, 4 hilos`) = **`1,525.2 tok/s`** (`116.4 GF/s`, **`977.3 MB` RSS**), ckpt `121.6 MB` (`0.30 s` save / `0.44 s` load). Proyección calibrada Fase 06 (+5% eval/ckpt): **100M tok ≈ `19.1–22.0 h`**; **212M tok (Chinchilla) ≈ `40.5–46.0 h`**; fallback `3 hilos` (`1,309.5 tok/s`).
  - **`EXP-05-HUMO-MICRO` (`5,005,312` tokens, 2 sesiones reanudadas `--resume latest`):** `val_es 9.751 → 5.794` (`PPL 328.4`), `val_en 9.763 → 6.060` (`PPL 428.6`), **`2,589.1 tok/s`** sostenidos (`32.2 min` neto), **`915.2 MB` RSS**, `0` NaN; prueba de respaldo verificada en Drive `06_Experiment_Archives/EXP-05-HUMO-MICRO/`.
- **Repositorio local y remoto:** `C:\Projects\CIRYN-1` (fuera de OneDrive) ↔ `https://github.com/eduardoevz/CIRYN-1` (privado, rama `main`).
- **Hardware local verificado:** Dell Inspiron 15 3520, Windows 11 x64 (Build 26300), **Intel Core i5-1135G7** (4 núcleos físicos / 8 hilos, `AVX2` + `AVX512F` activos, **sin `AVX512_BF16`** ni AMX), **16 GB DDR4-3200 dual-channel** (15.74 GiB visibles; presupuesto RAM entrenamiento ≤ 3.0 GB), **Intel Iris Xe** (no soportada por PyTorch XPU; **entrenamiento 100% CPU FP32**), SSD NVMe Kingston 1 TB (~313 GiB libres), **sin compilador C/C++ (`cl.exe`/`gcc`)**.
- **Stack verificado (Fases 01–02):** `Python 3.11.9` + `uv 0.13.6` + `torch==2.9.1+cpu` (Intel MKL + MKL-DNN v3.7.1 + OpenMP + **AVX-512**), `tokenizers==0.23.3`, `datasets==4.8.5`, `pyarrow==21.0.0`, `fast-langdetect==0.3.2`, `datasketch==1.10.0`, `numpy`, `pydantic`, `pyyaml`, `safetensors`, `psutil`, `pytest`, `ruff`, `mypy`. Comandos de verificación:
  - `uv run python scripts/check_env.py`
  - `uv run pytest -v`
  - `uv run ruff check src tests scripts`
  - `uv run mypy src`
- **Decisiones arquitectónicas aprobadas (`ADRS_FASE_00.md`):**
  1. **ADR-001:** Python 3.11.9 + `uv` + PyTorch CPU FP32 (wheels binarios, extras separados: `tokenizer`, `data`, `api`, `dev`; sin `torch.compile` Inductor mientras no exista MSVC).
  2. **ADR-002:** Tokenizador propio **Byte-Level BPE** (`tokenizers`, Rust wheel), **$V = 16{,}384$**, Unicode NFC, 0 `[UNK]`, 16 tokens especiales ChatML (`0..15`), balance **55% Español / 45% Inglés**.
  3. **ADR-003:** Arquitectura Decoder-only moderna (`RoPE + Pre-RMSNorm + SwiGLU + MHA/GQA + Weight Tying`, `bias=False`):
     - `CIRYN-1-Micro`: **7,407,872** params ($L=4, d=256, n_h=4, n_{kv}=4, d_{ff}=704, T=256$) — humo y desarrollo.
     - `CIRYN-1-Small`: **10,621,184** params ($L=8, d=256, n_h=4, n_{kv}=4, d_{ff}=704, T=512$) — objetivo principal CPU local (Alpha/Beta).
  4. **ADR-004:** Corpus tokenizados en `np.uint16` `memmap`; pesos de modelo siempre en `.safetensors` (inferencia/releases) y estado de entrenamiento en `trainer_state.pt` con escritura atómica `.tmp → SHA-256 → os.replace`.
  5. **ADR-005:** Única raíz documental en `Documentacion/` y planes en `Fases de implementacion/` (no crear `docs/`).
- **Licencias aprobadas:** Se acepta incluir fuentes `CC BY-SA` (Wikipedia, Dolly-15k) junto a `ODC-By 1.0`, `Apache 2.0` y Dominio Público, siempre con atribución y ficha documental en `Documentacion/03_Datasets/`. Prohibidos datasets sin licencia verificable o destilaciones que violen ToS de APIs propietarias.
- **Respaldo externo en Google Drive (Regla 18):** Carpeta privada `CIRYN-1-Backups` (ID: `1H46rb4R5OS96CT1sQU5Qfb5UfU_UmofP`, >5 TB disponibles) con subcarpetas `01_Tokenizer`, `02_Dataset_Manifests`, `03_Checkpoints_Pretraining`, `04_Checkpoints_SFT`, `05_Releases_Safetensors` y `06_Experiment_Archives` (operar mediante el CLI `gdrive` del plugin oficial).

---

## Reglamento General de Desarrollo (20 Reglas Obligatorias)

### Regla 1. Documentación obligatoria y permanente
- Toda documentación oficial vive en `Documentacion/` (`00_Gobierno_del_Proyecto` a `10_Versiones_y_Cambios`).
- Por cada fase documentar los **18 puntos obligatorios**: objetivos establecidos, actividades planificadas, realizadas y no realizadas, funcionalidades implementadas, cambios realizados, problemas/errores, causas, soluciones aplicadas, problemas sin resolver, pruebas ejecutadas, resultados obtenidos, resultados esperados no alcanzados, decisiones técnicas, desviaciones del plan, recursos utilizados, conclusiones y recomendaciones para la siguiente fase.
- Nunca omitir un problema aunque esté resuelto; nunca declarar trabajo ejecutado sin evidencia; distinguir entre terminado, parcial, pendiente y bloqueado; actualizar durante el desarrollo y emitir informe de cierre en `Documentacion/09_Informes_de_Fases/`.

### Regla 2. Commits atómicos y control de versiones
- Usar Git durante todo el desarrollo con commits atómicos por unidad coherente de trabajo y formato **Conventional Commits** (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `perf:`, `build:`, `chore:`, `experiment:`).
- Antes de cada commit: revisar archivos modificados, descartar cambios accidentales, comprobar ausencia de secretos/archivos sensibles, ejecutar pruebas y validar atomicidad.
- Nunca reescribir historial ni eliminar commits sin autorización expresa.

### Regla 3. Planificación individual de cada fase
- Todos los planes residen en `Fases de implementacion/`.
- Cada plan debe contener los **18 apartados obligatorios**: identificación/nombre, objetivo general, objetivos específicos, alcance, actividades, tareas, subtareas, dependencias, orden de ejecución, tecnologías/herramientas, archivos/módulos involucrados, estrategia de implementación, pruebas previstas, criterios de aceptación, riesgos, plan de contingencia, entregables y condiciones de cierre.
- Nunca comenzar a implementar una fase sin su plan revisado ni improvisar arquitectura durante la programación.

### Regla 4. Sincronización obligatoria con GitHub
- Al completar una fase: verificar tareas → ejecutar pruebas → corregir errores → actualizar docs → revisar `git status` → crear commits → verificar `git log` → `git push` → comprobar sincronización remota (`git ls-remote`) → registrar resultado en el informe de cierre.
- Prohibido `git push --force` o sobrescribir ramas remotas sin autorización expresa. Prohibido hacer push de código sin verificar o declarar sincronizada una fase si el push falló.

### Regla 5. Aprobación obligatoria entre fases
- **Nunca avanzar automáticamente a la siguiente fase.**
- Al cerrar una fase entregar informe con los **10 puntos**: qué se terminó, qué quedó pendiente, pruebas superadas, errores encontrados, cambios hechos, commits generados, estado de GitHub, estado de documentación, cumplimiento de criterios de aceptación y riesgos para la siguiente fase.
- Solo iniciar la siguiente fase (o cambios de alcance/arquitectura transversales) tras **autorización humana explícita**.

### Regla 6. Investigación antes de tomar decisiones técnicas
- Priorizar documentación oficial, publicaciones científicas, repos oficiales y benchmarks verificables.
- Comparar alternativas (problema, ventajas, desventajas, compatibilidad, hardware, complejidad, rendimiento, justificación) y registrar decisiones en `Documentacion/08_Decisiones_Tecnicas/`.
- Distinguir hechos comprobados, recomendaciones, hipótesis y decisiones pendientes; nunca inventar benchmarks.

### Regla 7. Protección de la arquitectura del proyecto
- Evaluar impactos antes de cambiar arquitectura, Transformer, tokenizador, formato de datasets, entrenamiento, inferencia, interfaces o dependencias principales.
- Mantener única fuente de verdad en `configs/`, respetar separación de módulos y evitar duplicación, dependencias innecesarias o parches temporales.

### Regla 8. Calidad del código y pruebas
- Código modular, tipado estricto (`mypy`), limpio (`ruff`), con manejo de errores, validación de entradas, logging estructurado y configuraciones externas.
- Pruebas unitarias, integración, regresión, rendimiento, compatibilidad y reproducibilidad (`pytest`), con foco especial en tokenizador, dimensiones de tensores, atención causal estricta, pérdidas, gradientes, checkpoints y generación autoregresiva.
- Una funcionalidad no está terminada solo porque corre sin error; debe verificar comportamiento esperado. Si una prueba no se ejecuta, indicar explícitamente que no está verificada.

### Regla 9. Reproducibilidad de experimentos
- Registrar cada experimento (`EXP-<FASE>-<YYYYMMDD>-<NNN>`) en `Documentacion/06_Registro_de_Experimentos/` y `experiments/` con: ID, fecha, commit, config, semilla, arquitectura, parámetros, tokenizador, dataset+versión, hiperparámetros, hardware, tiempo medido, métricas, checkpoints y observaciones.
- Nunca modificar silenciosamente parámetros de un experimento en ejecución ni mezclar resultados de corridas distintas.

### Regla 10. Uso responsable del hardware
- Respetar las limitaciones reales del i5-1135G7 (4C/8T, 16 GB RAM, sin GPU dedicada, ~313 GB libres). No asumir CUDA ni BF16 nativo.
- Antes de un experimento significativo: estimar memoria, evaluar CPU, verificar disco, hacer prueba pequeña, medir rendimiento y escalar progresivamente. Implementar checkpoints y reanudación; priorizar estabilidad térmica y del equipo.

### Regla 11. Gestión de datasets y licencias
- Verificar antes de incorporar cualquier dataset: origen, licencia, permisos, restricciones de redistribución, idioma, tamaño, calidad, duplicados, PII y adecuación.
- No descargar masivamente sin control ni usar fuentes de licencia desconocida. Separar `data/raw/`, `data/processed/` y `data/tokenized/`; no alterar `raw/` irreversiblemente; mantener `val`/`test` estrictamente aislados de `train`.

### Regla 12. Seguridad y protección del repositorio
- Nunca exponer contraseñas, API keys, tokens, credenciales, secretos ni datos personales innecesarios.
- Mantener `.gitignore` y `.env.example` actualizados. Prohibido subir a GitHub: datasets grandes, temporales, checkpoints grandes, modelos entrenados, `.venv/`, cachés o configuraciones privadas. Revisar siempre antes de cada push.

### Regla 13. Gestión de agentes de Antigravity
- Coordinación central: cada subagente tiene responsabilidad, alcance, contexto arquitectónico, entregables, restricciones y criterios claros; prohibida edición simultánea sin coordinación del mismo archivo y cambios arquitectónicos unilaterales.
- Todo subagente debe reportar: qué investigó, qué modificó, archivos creados, archivos modificados, pruebas realizadas, problemas encontrados, decisiones tomadas y pendientes.

### Regla 14. Protección contra el alcance innecesario
- Evitar sobreingeniería y funcionalidades fuera de fase; registrar mejoras opcionales como propuestas futuras. Priorizar implementaciones pequeñas, funcionales, verificables y mantenibles.

### Regla 15. Registro de incidencias y cambios
- Registrar todo problema relevante en `Documentacion/07_Registro_de_Incidencias/` con: ID, fecha, descripción, contexto, gravedad, causa/hipótesis, solución aplicada, estado, archivos afectados y pruebas posteriores. Nunca ocultar ni borrar incidencias resueltas.

### Regla 16. Integridad de los resultados
- Distinguir siempre entre implementado, probado, validado, medido, estimado, propuesto y pendiente.
- Nunca afirmar capacidades sin pruebas, nunca inventar métricas/tiempos/benchmarks, nunca presentar ejecuciones interrumpidas como exitosas ni confundir baja pérdida de entrenamiento con alta capacidad conversacional.

### Regla 17. Control de versiones del modelo
- Versionar según `CIRYN-1-<variante>-v<MAJOR>.<MINOR>.<PATCH>-<etapa>` vinculando arquitectura, parámetros, tokenizador, dataset, configuración, experimentos, checkpoints, evaluaciones y documentación.
- No sobrescribir pesos previos sin copia recuperable. Las etiquetas `alpha` y `beta` requieren cumplir criterios técnicos verificables (Plan Maestro Sección 30).

### Regla 18. Backups y recuperación
- Respaldar código/docs en GitHub y artefactos clave (tokenizador congelado, manifiestos, checkpoints de hitos y releases `.safetensors`) externamente en Google Drive (`CIRYN-1-Backups`).
- Prohibido ejecutar operaciones destructivas o eliminar/sobrescribir archivos importantes sin verificar copia recuperable.

### Regla 19. Proceso de cierre obligatorio de cada fase
1. Revisar entregables.
2. Comprobar criterios de aceptación.
3. Ejecutar pruebas.
4. Registrar resultados.
5. Resolver errores bloqueantes.
6. Documentar pendientes no bloqueantes.
7. Actualizar planes, docs afectados y `AGENTS.md`.
8. Revisar cambios de Git.
9. Generar commits atómicos.
10. Ejecutar `git push` a GitHub.
11. Comprobar sincronización remota.
12. Generar informe de cierre.
13. Presentar resultado para revisión humana y detenerse.

### Regla 20. Protocolo especial de planificación inicial
- Cumplida y cerrada en Fase 0. Aplica de nuevo si en el futuro se abre una nueva etapa formal de planificación estratégica antes de modificar arquitectura o código.

---

## Principio General
Priorizar siempre un sistema real, técnicamente correcto, reproducible, documentado, evaluable y escalable sobre la velocidad de generación de código. **No avanzar nunca sacrificando la calidad, la trazabilidad o la integridad técnica de CIRYN-1.**
