# ANEXO AL PLAN MAESTRO — EXTENSIÓN `CIRYN-1 v1.1.0-beta` (FASES 12 A 15)
## Hoja de Ruta de Mejoras de Calidad e Inteligencia Práctica 100 % en CPU Local

- **Proyecto:** CIRYN-1 (CIRYN Artificial Intelligence Research & Development)
- **Versión objetivo:** **`CIRYN-1-small-v1.1.0-beta`** *(preservando intacto `CIRYN-1-small-v1.0.0-beta` y tag `v1.0.0-beta` — Regla 17)*
- **Fecha de elaboración:** 2026-12-01
- **Estado:** **Planificación formal completada — PENDIENTE DE APROBACIÓN HUMANA (Reglas 3, 5 y 20)**
- **Documento base:** `PLAN_MAESTRO_CIRYN_1.md` (`Fases 00–11` completadas y certificadas)
- **Decisiones técnicas asociadas:** [ADRS_EXTENSION_V1_1.md](../../Documentacion/08_Decisiones_Tecnicas/ADRS_EXTENSION_V1_1.md) (`ADR-006` a `ADR-009`)

---

## 1. Motivación Empírica y Diagnóstico (Regla 16)

Durante la validación interactiva en vivo de `CIRYN-1-small-v1.0.0-beta` (`10.62M` parámetros, `212M` tokens pretraining + SFT Stage-2, `T = 0.7`, `top_k = 40`, `top_p = 0.9`, `no_repeat_ngram_size = 4`), se observó con evidencia directa un comportamiento esperado por la escala del modelo:
- Ante *"¿Cuál es la capital de Francia?"*, el modelo produjo español fluido con cierre limpio `<|im_end|>` a `64.4 tok/s`, pero **inventó el topónimo `"Zelticatedcht"`** y datos falsos (*"15 de agosto de 2019, distrito de los Andes, España"*).

### Causas raíz comprobadas
1. **Decodificación demasiado permisiva para `10.62M`:** Con `temperature = 0.7` y `top_k = 40`, sub-tokens de muy baja probabilidad entran al muestreo y disparan cadenas de neologismos.
2. **Techo físico de memoria paramétrica sin GPU:** De `10.62M` parámetros, `4.19M` corresponden a embeddings (`V=16,384 × d=256`); solo `6.43M` residen en las 8 capas Transformer. No es realista comprimir toda la enciclopedia en `6.43M` pesos ni entrenar un modelo de `100M+` parámetros en CPU portátil.
3. **Ausencia de calibración de abstención y lectura extractiva en SFT v1:** Los corpus SFT generales (`OASST2`/`Dolly`/`Aya`) enseñan a responder *siempre* con tono seguro, sin entrenar al modelo a abstenerse (*"No tengo certeza"*) ni a extraer hechos exactos de un fragmento de contexto inyectado.
4. **Falta de memoria externa local (Mini-RAG):** El equipo dispone de **>300 GiB libres en NVMe**, pero el motor de inferencia depende únicamente de sus `40.5 MB` de pesos paramétricos.

---

## 2. Arquitectura de la Extensión `v1.1.0-beta` (4 Fases Secuenciales)

El orden de las **Fases 12 a 15** respeta estrictamente las dependencias matemáticas del ciclo de vida de un LLM (primero mejorar el decodificador, luego refinar los pesos base con *annealing*, después alinear SFT v2 sobre la mejor base disponible y, por último, acoplar la recuperación local SQLite FTS5/BM25 e integrarla en CIRYN-1 Studio):

```mermaid
flowchart LR
    V10["CIRYN-1 v1.0.0-beta<br/>(Intacto — Linea Base)"] --> F12["Fase 12<br/>Decodificacion min_p +<br/>KV-Cache Sistema"]
    V05["v0.5.0-alpha Base<br/>(212M tok, Intacto)"] --> F13["Fase 13<br/>Mid-Training Annealing<br/>Educativo ~40M tok CPU"]
    F13 -->|"Puerta PPL: mejor base"| F14["Fase 14<br/>SFT v2 Extractivo +<br/>Abstencion + Switch + 15% Replay"]
    F12 --> F15["Fase 15<br/>Mini-RAG SQLite FTS5/BM25 +<br/>Studio UI + Certificacion v1.1.0-beta"]
    F14 --> F15
    F15 --> V11["CIRYN-1-small-v1.1.0-beta<br/>(Tag Git v1.1.0-beta + Drive)"]
```

---

## 3. Mapa Consolidado de las Fases 12 a 15

| Fase | Nombre Oficial | Carpeta y Plan Individual (18 apartados) | Esfuerzo CPU estimado *(estimación)* | Artefacto / Release Principal |
| :-: | :--- | :--- | :---: | :--- |
| **12** | Optimización de Decodificación (`min_p`) y Caché de Sistema | `12_Optimizacion_Inferencia/PLAN_FASE_12_OPTIMIZACION_INFERENCIA.md` | ~1 – 2 h (sin entrenamiento) | `sampling.py` (`min_p`), KV-cache de sistema, defaults calibrados, control UI `Min-P` |
| **13** | Enfriamiento Educativo (*Mid-Training Annealing*) | `13_Annealing_Educativo/PLAN_FASE_13_ANNEALING_EDUCATIVO.md` | ~6 – 9 h (2–3 sesiones `.bat` CPU) | Corpus `anneal_v1` (`~40M` tok) + **`CIRYN-1-small-v0.7.0-anneal`** |
| **14** | SFT v2: Lectura Extractiva, Abstención y `language_switch` | `14_SFT_v2_Extractivo_Abstencion/PLAN_FASE_14_SFT_V2.md` | ~1.5 – 2.5 h (1 sesión CPU) | Corpus `sft_v2` + suite `CIRYN-Eval-Factual-RAG-v1` + **`CIRYN-1-small-v0.8.0-sft2`** |
| **15** | Mini-RAG Local (SQLite FTS5/BM25) y Certificación `v1.1.0-beta` | `15_Mini_RAG_y_Beta_v1_1/PLAN_FASE_15_MINI_RAG_BETA_V1_1.md` | ~3 – 4 h (indexado CPU < 5 min) | `src/ciryn/rag/`, `ciryn_kb_v1.sqlite`, toggle RAG + citas en Studio, **`CIRYN-1-small-v1.1.0-beta`** |

---

## 4. Restricciones Inmutables de Hardware, Arquitectura y Gobernanza

1. **Cero dependencias de GPU ni modelos externos:** Todo el entrenamiento, recuperación e inferencia se ejecuta **100 % en local sobre Intel Core i5-1135G7 (CPU FP32, 16 GB RAM)** sin embeddings de terceros, sin APIs externas y sin pesos preentrenados ajenos.
2. **Contratos congelados (Regla 7):**
   - Tokenizador **`CIRYN-Tok-v1`** (`V = 16,384`, SHA-256 `7ae9dbf6...`) y arquitectura **`CIRYN-1-Small`** (`10,621,184` parámetros, `T = 512`) permanecen **100 % intactos**.
   - El contrato HTTP existente de `/health`, `/model/info` y `/v1/chat` mantiene **retrocompatibilidad total** (los nuevos campos `min_p`, `rag_enabled`, `rag_top_k` y `sources` serán estrictamente opcionales con valores por defecto seguros).
3. **Presupuesto de recursos (Regla 10):**
   - RAM pico entrenamiento (Fases 13–14): `<= 2.5 GB` RSS (límite duro `3.0 GB`).
   - RAM combinada producción (FastAPI + SQLite FTS5 + Next.js `start`): `<= 700 MB` RSS.
   - Huella total adicional en disco (`anneal_v1` + `sft_v2` + `ciryn_kb_v1.sqlite` + nuevos releases): `<= 2.5 GB` (manteniendo el repositorio local muy por debajo de `10 GB`, frente al techo RNF-02 de `30 GB`).
4. **Inmutabilidad de releases y respaldos (Reglas 17 y 18):**
   - `CIRYN-1-small-v0.5.0-alpha`, `v0.6.1-sft` y `v1.0.0-beta` **nunca se sobrescriben**.
   - Cada nuevo release (`v0.7.0-anneal`, `v0.8.0-sft2`, `v1.1.0-beta`) se respalda con verificación física SHA-256 en Google Drive (`CIRYN-1-Backups`).

---

## 5. Criterios Oficiales de la Puerta `CIRYN-1 v1.1.0-beta` (§30.3 — Extensión)

Para certificar y etiquetar **`v1.1.0-beta`** al cierre de la Fase 15 deberán superarse **5/5 criterios objetivos** medidos frente a la línea base `v1.0.0-beta`:

1. **Integridad lingüística y anti-olvido:** `test_es` / `test_en` PPL sin degradación superior a `+0.35` nats respecto a la base elegida (`v0.7.0-anneal` o `v0.5.0-alpha`), `im_end_closure_rate >= 90 %` y `mean_rep_4 == 0.00 %` en `CIRYN-Eval-Chat-v1` (80 prompts).
2. **Mejora verificada en muestreo y fluidez:** Reducción medible de tokens rotos/neologismos con `min_p` y preservación de `>= 90 tok/s` en CPU FP32 + TTFT reducido mediante caché de `system_prompt`.
3. **Mejora medible en habilidades SFT v2 (sin RAG):**
   - `context_memory` / lectura extractiva superior a la línea base `v1.0.0-beta` (`40 %` → objetivo `>= 70 %` en `CIRYN-Eval-Factual-RAG-v1`).
   - `language_switch` superior a la línea base `v1.0.0-beta` (`30 %` → objetivo `>= 55 %`).
   - Tasa de abstención honesta en preguntas imposibles/fuera de conocimiento `>= 60 %` (frente a `~0 %` en `v1.0.0-beta`).
4. **Precisión factual verificada con Mini-RAG local ON:** Sobre la suite `CIRYN-Eval-Factual-RAG-v1` (incluyendo capitales, geografía, ciencia básica e identidad CIRYN-1), precisión factual con **RAG ON `>= 80 %`** con latencia de recuperación SQLite FTS5 `< 15 ms` y citas trazables en API y UI.
5. **Calidad de software, documentación y seguridad:** `100 %` pruebas `pytest` + `frontend` verdes, `0` errores `ruff`/`mypy`/`tsc`/`eslint`, `0` secretos/binarios en historial Git, `MODEL_CARD_CIRYN_1.md` y documentación actualizados a `1.1.0-beta`, y respaldo físico SHA-256 verificado en Google Drive.

---

## 6. Protocolo de Aprobación (Regla 5 y Regla 20)

Ninguna línea de código, descarga de datos ni entrenamiento de las Fases 12 a 15 comenzará hasta que el responsable humano revise y apruebe esta extensión (y posteriormente cada fase al inicio y cierre correspondiente).
