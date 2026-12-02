# REGISTRO DE DECISIONES TÉCNICAS Y ARQUITECTÓNICAS (ADRs) — EXTENSIÓN `v1.1.0-beta`
## CIRYN-1 — `Documentacion/08_Decisiones_Tecnicas/`

Este documento registra las decisiones arquitectónicas propuestas para las **Fases 12 a 15 (`CIRYN-1 v1.1.0-beta`)** conforme a la **Regla 6**, la **Regla 7** y la **Regla 20**.

- **Estado general:** **COMPLETADO Y CERTIFICADO (`CIRYN-1-small-v1.1.0-beta`, 2026-12-01)** — Bloque completo `ADR-006` a `ADR-009` aprobado y ejecutado íntegramente en las Fases 12 a 15 (`EXP-15-EVAL-V1_1-FINAL`, etiqueta Git `v1.1.0-beta`).

---

## ADR-006: Adopción de Muestreo `min_p`, Calibración de Defaults y Caché KV del `system_prompt` (Fase 12)
- **Estado:** Aprobada e implementada (Fase 12 — 2026-12-01)
- **Contexto:** En `CIRYN-1-small-v1.0.0-beta` (`10.62M` parámetros), la configuración `temperature = 0.7`, `top_k = 40`, `top_p = 0.9` permite que en distribuciones planas se muestreen sub-tokens de cola larga de bajísima probabilidad relativa, generando neologismos rotos (p. ej. `"Zelticatedcht"`). Además, cada turno re-procesa el `system_prompt` (~35–40 tokens) en el prefill.
- **Alternativas evaluadas:**
  1. Bajar `temperature` a `0.0` (greedy puro) por defecto: elimina neologismos pero reduce drásticamente la variedad conversacional y favorece respuestas repetitivas cortas.
  2. Mantener solo `top_p` + `top_k` muy bajos (`top_k = 5`): poda demasiado cuando existen 8–10 continuaciones legítimas y poda poco cuando 1 token domina al 95 %.
  3. **`min_p` sampling (Nguyen et al., 2024) + `temperature = 0.40`, `top_k = 20`, `top_p = 0.85` + caché KV del `system_prompt`:** escala el umbral de corte proporcionalmente a la probabilidad máxima ($p_{\text{umbral}} = \text{min\_p} \cdot p_{\max}$), eliminando la cola ruidosa en tokens inciertos sin sacrificar diversidad en tokens genuinamente abiertos.
- **Decisión propuesta:** Implementar `apply_min_p_filter` en `src/ciryn/inference/sampling.py` (única fuente de verdad compartida entre CLI, API y evaluación), añadir caché opcional in-memory del prefijo KV del `system_prompt` en `CIRYNGenerator`, exponer `min_p` en FastAPI y en el Inspector de CIRYN-1 Studio, y calibrar los valores por defecto mediante `EXP-12-DECODE-CALIB-001`.
- **Consecuencias:** Cambio retrocompatible (`min_p = 0.0` lo desactiva), costo de cómputo despreciable (`< 0.1 ms/token`), reducción medible de neologismos y menor TTFT.

---

## ADR-007: Fase de Enfriamiento Educativo (*Mid-Training Annealing*) de `~40M` Tokens en CPU (Fase 13)
- **Estado:** Aprobada y ejecutada (Fase 13 — 2026-12-01; puerta estricta ejecutada en `EXP-13-ANNEAL-EVAL-001` → veredicto **`KEEP_V0_5_0_ALPHA`**, `v0.7.0-anneal` archivado y respaldado en Drive, `v0.5.0-alpha` conservado como base de Fase 14)
- **Contexto:** El modelo base `CIRYN-1-small-v0.5.0-alpha` se entrenó con `212M` tokens de mezcla web general (`FineWeb-2`, `FineWeb-Edu`, `Wikipedia`, `Cosmopedia`). En la literatura de modelos pequeños (*MiniCPM*, *SmolLM*, *Phi*), una etapa corta de enfriamiento (*annealing*) al final del pretraining sobre datos educativos ultra-limpios con tasa de aprendizaje decreciente hasta un mínimo bajo produce mejoras desproporcionadas en perplejidad y coherencia sin cambiar el tamaño del modelo.
- **Alternativas evaluadas:**
  1. Saltar el *annealing* e ir directo a SFT v2 sobre `v0.5.0-alpha`: más rápido, pero el modelo base mantiene ruido léxico de la web general.
  2. Entrenar un modelo nuevo más grande (`CIRYN-1-Plus` 18.88M / `Exp` 42.22M) desde cero en CPU: inviable por tiempo (~140–600 h) y desgaste térmico en portátil (Regla 10).
  3. **Mid-training *annealing* acotado (`~35M – 45M` tokens, `~1,100 – 1,400` pasos, 2–3 sesiones `.bat` de ~2.5–3 h c/u) partiendo de `v0.5.0-alpha`:** reutiliza al 100 % el motor `CIRYNTrainer` y los lanzadores seguros de Fase 06, usando exclusivamente datos educativos limpios con `0` solapamiento frente a `val`/`test`.
- **Decisión propuesta:** Ejecutar `EXP-13-ANNEAL-SMALL-001` con una puerta cuantitativa estricta: el release `CIRYN-1-small-v0.7.0-anneal` solo sustituye a `v0.5.0-alpha` como base de la Fase 14 si logra **menor perplejidad real en ambos splits `test_es` y `test_en`** sin degradación cualitativa. Si no mejora, se conserva `v0.5.0-alpha` (contingencia sin desperdicio).
- **Consecuencias:** Inversión acotada de ~6–9 h en 2–3 sesiones térmicamente seguras; preserva intacto `v0.5.0-alpha`.

---

## ADR-008: SFT v2 Orientado a Lectura Extractiva, Abstención Honesta y `language_switch` (Fase 14)
- **Estado:** Aprobada y ejecutada (Fase 14 — 2026-12-01; release ganador **`CIRYN-1-small-v0.8.3-sft2`** exportado y respaldado físicamente en Drive con `ext=80%`, `sw=100%`, `im_end=100%`, `rep-4=0%`, `false_ref=8%`, `drift=+0.1708` nats y `abs=50%` vs `0%` Beta; `v1.0.0-beta` conservado como default hasta integración Mini-RAG en Fase 15)
- **Contexto:** `v1.0.0-beta` domina el formato `<|im_end|>` (`92.5 %–95.0 %`) pero obtuvo `30 %` en `language_switch`, `40 %` en `context_memory` y tiende a inventar datos con seguridad ante preguntas factuales desconocidas.
- **Alternativas evaluadas:**
  1. Entrenar al modelo de `10.62M` a memorizar millones de hechos enciclopédicos por SFT: físicamente imposible (~2 bits/parámetro) y provoca olvido catastrófico severo.
  2. Solo añadir RAG sin entrenar SFT extractivo: con `context_memory = 40 %`, el modelo ignoraría con frecuencia el fragmento inyectado o mezclaría alucinaciones con el contexto.
  3. **SFT v2 balanceado (`sft_v2`) con 4 pilares + `15 %` replay:** (a) lectura comprensiva extractiva ES/EN (`SQuAD v2` `CC BY-SA 4.0`, `MLQA` `CC BY-SA 3.0`, `TyDiQA`/`XQuAD` `Apache 2.0`), (b) abstención honesta ante preguntas no respondibles (`SQuAD v2 unanswerable` + ejemplos propios CIRYN), (c) núcleo de hechos fundamentales + `language_switch` + identidad CIRYN, y (d) núcleo limpio de `sft_v1_stage2` + `15 %` replay del corpus base.
- **Decisión propuesta:** Construir `sft_v2` con descontaminación estricta (`0` overlap frente a `val`/`test`/`CIRYN-Eval-Chat-v1` y la nueva suite fija `CIRYN-Eval-Factual-RAG-v1`) y entrenar `EXP-14-SFT-V2-001` (~1.5–2.5 h en CPU) produciendo `CIRYN-1-small-v0.8.0-sft2`.
- **Consecuencias:** Transforma a CIRYN-1 de un "alucinador fluido" en un asistente pequeño disciplinado que extrae datos fiables del contexto y admite incertidumbre cuando carece de evidencia.

---

## ADR-009: Mini-RAG 100 % Local con SQLite FTS5 / BM25 Sin GPU ni Modelos Externos (Fase 15)
- **Estado:** Aprobada, implementada y certificada (Fase 15 — 2026-12-01; `ciryn_kb_v1.sqlite` `25,272` fichas `16.41 MB`, latencia `p95 = 3.52 ms` / `6.24 ms`, precisión factual RAG ON **`85.0 %`** [`100 %` ES], `CIRYN-1-small-v1.1.0-beta` promovido, respaldado en Drive y etiquetado como `v1.1.0-beta`)
- **Contexto:** Para responder preguntas factuales concretas (*"¿Cuál es la capital de Francia?"*) o consultar documentos del usuario sin GPU y preservando el principio de **cero modelos preentrenados de terceros**, se requiere un motor de recuperación ultrarrápido y ligero.
- **Alternativas evaluadas:**
  1. RAG vectorial con embeddings preentrenados (`sentence-transformers` / `bge` / `nomic-embed` + `FAISS`/`Chroma`): **viola el espíritu de autonomía de CIRYN-1** (introduciría un modelo preentrenado de terceros de 100M–500M parámetros mucho mayor que el propio CIRYN-1) y añadiría +400–800 MB de RAM.
  2. Búsqueda externa en Internet (DuckDuckGo / APIs web): rompe la garantía **100 % offline y privada** de CIRYN-1 Studio.
  3. **SQLite FTS5 (`bm25()`) nativo de Python + normalización bilingüe ES/EN + fragmentos breves (`60–90` tokens):** incluido en la biblioteca estándar `sqlite3` de Python 3.11, cero dependencias pesadas, cero pesos ajenos, latencia `< 5 ms`, memoria `< 50 MB`, base auditable en `data/rag/ciryn_kb_v1.sqlite` (fichas breves Wikipedia ES/EN con atribución `CC BY-SA 4.0` + carpeta `data/rag/user_docs/` para archivos `.md`/`.txt` locales del usuario).
- **Decisión propuesta:** Implementar el módulo `src/ciryn/rag/` basado en SQLite FTS5/BM25 con inyección presupuestada en tokens (`<= 140` tokens para proteger la ventana `T = 512`), umbral mínimo de relevancia (si no hay coincidencia fiable, no inyecta ruido y deja actuar la abstención de Fase 14), integración opcional en `/v1/chat` (`rag_enabled`) y toggle + visor de fuentes citadas en **CIRYN-1 Studio**.
- **Consecuencias:** Salto drástico en utilidad práctica y precisión factual manteniendo **100 % soberanía tecnológica**, `< 700 MB` RAM combinada y operación completamente offline.
