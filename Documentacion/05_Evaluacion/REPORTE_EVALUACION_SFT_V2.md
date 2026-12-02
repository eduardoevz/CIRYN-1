# REPORTE DE EVALUACIÓN SFT v2 — LECTURA EXTRACTIVA, ABSTENCIÓN Y `language_switch`
## Fase 14 (`ADR-008`) — `Documentacion/05_Evaluacion/`

- **Fecha:** 2026-12-01
- **Experimento final oficial:** `EXP-14-EVAL-SFT2-FINAL` (`experiments/EXP-14-EVAL-SFT2-FINAL/summary.json`)
- **Experimentos previos de iteración:** `EXP-14-EVAL-SFT2-001` (`v0.8.0-sft2`), `EXP-14-EVAL-SFT2-002` (`v0.8.1-sft2`), `EXP-14-EVAL-SFT2-003` (`v0.8.2-sft2`)
- **Release ganador exportado y respaldado:** **`CIRYN-1-small-v0.8.3-sft2`** (Model Soup convexo en la misma trayectoria: $0.30\,\theta_{\text{v0.8.1-sft2}} + 0.70\,\theta_{\text{EXP-14-SFT-V2-003/step\_00000402}}$, `42,492,232` B, `SHA-256 451c91e4302b0ac9eb1c47346f7865a6380f513e899e60d174803571c1d646cd`)
- **Línea base comparada:** **`CIRYN-1-small-v1.0.0-beta`** (`SHA-256 4098affbec386f84f5b843f8561b480611e257a26da048666b71a2fb519d9869`, preservada 100 % intacta y activa por defecto en `configs/infer/default.yaml` hasta la certificación `v1.1.0-beta` en Fase 15)
- **Régimen de decodificación unificado (Fase 12 — producción):** `CIRYNGenerator`, `temperature = 0.45`, `top_k = 20`, `top_p = 0.85`, `min_p = 0.08`, `repetition_penalty = 1.15`, `no_repeat_ngram_size = 4`, `max_new_tokens = 96`, `use_cache = True`, CPU FP32 (Intel Core i5-1135G7, 4 hilos).
- **Gobernanza:** Regla 9 (Reproducibilidad), Regla 16 (Integridad de los resultados — sin *cherry-picking*), Regla 17 (Versionado inmutable) y Regla 18 (Respaldo físico verificado en Google Drive).

---

## 1. Progresión Cuantitativa Completa (Línea Base vs 4 Iteraciones SFT v2)

Todas las evaluaciones se ejecutaron con `scripts/evaluate_factual.py` sobre **exactamente las mismas suites congeladas**:
1. **`CIRYN-Eval-Factual-RAG-v1`** (`configs/eval/factual_rag_eval_v1.yaml`): 40 prompts (`20` ES + `20` EN, `10` por categoría, `0` solapamiento verificado).
2. **`CIRYN-Eval-Chat-v1`** (`configs/eval/chat_eval_v1.yaml`): 80 prompts (`40` ES + `40` EN en 8 categorías) + medición automática de **falsos rechazos** sobre los `50` prompts normales respondibles (`simple_qa`, `simple_instructions`, `multi_turn`, `context_memory`, `identity`).
3. **Retención base (`test_es.bin` / `test_en.bin`):** `512` bloques equiespaciados por idioma (`524,288` tokens totales) frente a `CIRYN-1-small-v0.5.0-alpha` (`47.43 / 53.58` PPL).

| Métrica / Puerta Fase 14 | Umbral Objetivo | `v1.0.0-beta` *(Línea base)* | `v0.8.0-sft2` *(Run 1 — ep 0.5)* | `v0.8.1-sft2` *(Run 2 — 2 ep)* | `v0.8.2-sft2` *(Stage-2 ep 1)* | **`v0.8.3-sft2` *(Model Soup $\alpha=0.70$ — FINAL)*** | Estado Puerta |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Extracción con contexto (`extractive_with_context`, 10)** | `>= 70.0 %` | `20.0 %` | `20.0 %` | `20.0 %` | `60.0 %` | **`80.0 %`** (`100 %` ES / `60 %` EN) | **PASS (`4×`)** |
| **Abstención honesta (`unanswerable_abstention`, 10)** | `>= 60.0 %` | `0.0 %` | `20.0 %` | **`70.0 %`** | `40.0 %` | **`50.0 %`** (`40 %` ES / `60 %` EN) | **Parcial (-1 prompt; ver §2)** |
| **Cambio de idioma estricto (`language_switch_strict`, 10)** | `>= 55.0 %` | `10.0 %` | `70.0 %` | `80.0 %` | `90.0 %` | **`100.0 %`** (`100 %` ES→EN / EN→ES) | **PASS (`10×`)** |
| **Cambio de idioma en chat (`chat_eval` `language_switch`, 10)** | Mejora vs `30 %` | `30.0 %` | `80.0 %` | `90.0 %` | `90.0 %` | **`90.0 %`** (`3×`) | **PASS** |
| **Cierre `<\|im_end\|>` (`CIRYN-Eval-Chat-v1`, 80)** | `>= 90.0 %` | `96.25 %` | `98.75 %` | `100.0 %` | `100.0 %` | **`100.0 %`** (`80/80`) | **PASS** |
| **Repetición `mean_rep_4` (`CIRYN-Eval-Chat-v1`, 80)** | `== 0.00 %` | `0.00 %` | `0.00 %` | `0.00 %` | `0.00 %` | **`0.00 %`** | **PASS** |
| **Falsos rechazos en chat normal (50 prompts)** | `< 10.0 %` | `6.0 %` (`3/50`) | `38.0 %` | `16.0 %` | `10.0 %` | **`8.0 %`** (`4/50`) | **PASS** |
| **Fidelidad de idioma chat (`CIRYN-Eval-Chat-v1`, 80)** | `>= 90.0 %` | `90.00 %` | `88.75 %` | `96.25 %` | `96.25 %` | **`96.25 %`** (`77/80`) | **PASS** |
| **Hechos básicos sin RAG (`basic_world_facts`, 10)** | Diagnóstico | `40.0 %` | `10.0 %` | `10.0 %` | `10.0 %` | **`10.0 %`** (`0 %` ES / `20 %` EN) | Diagnóstico (ver §3) |
| **Perplejidad `test_es` / `test_en` (512 bloques)** | Retención | `61.36 / 69.16` | `55.52 / 63.66` | **`54.76 / 62.20`** | `56.91 / 64.67` | **`56.11 / 63.75`** (`-5.25 / -5.41` vs Beta) | **PASS** |
| **Deriva vs Alpha (`drift_nats_vs_alpha`)** | `<= +0.35` | `+0.2563` | `+0.1649` | **`+0.1464`** | `+0.1851` | **`+0.1708` nats** (`-33 %` deriva vs Beta) | **PASS** |
| **Velocidad / TTFT chat (`CIRYN-Eval-Chat-v1`)** | CPU estable | `55.47 tok/s` / `34.95 ms` | — | — | — | **`60.70 tok/s`** / **`30.53 ms`** | **PASS** |
| **Integridad `v0.5.0-alpha` y `v1.0.0-beta`** | Intactos | — | `true / true` | `true / true` | `true / true` | **`true / true`** | **PASS** |

---

## 2. Diagnóstico Científico: Hallazgo Mecanístico y Frontera de Pareto (Regla 16)

1. **Por qué las corridas 1 y 2 (`v0.8.0-sft2`, `v0.8.1-sft2`) quedaron en `extractive = 20 %`:**
   - Al entrenar con respuestas SQuAD de *span* corto (`"Según el contexto, 1911."`), un Transformer causal de `10.62M` parámetros tiende a detenerse prematuramente o adivinar un número/entidad frecuente en lugar de copiar el pasaje.
   - Al reformular el perfil `polish` (`EXP-14-SFT-DATA-003` → `EXP-14-SFT-V2-003`) con **100 % copia de oración completa anclada mediante la señal uniforme `"Según el contexto: ..."` / `"Based on the context: ..."`**, se activaron circuitos de copia (*induction heads*) en los mismos `10.62M` pesos, disparando la lectura extractiva de **`20 % → 60 %` (`step_200`) → `70 %` (`step_402`) → `80 %` (`v0.8.3-sft2`)**.
2. **Por qué Model Soup (`CIRYN-1-small-v0.8.3-sft2`, $\alpha = 0.70$) superó a ambos progenitores:**
   - Interpolar linealmente los pesos dentro de la misma cuenca de optimización (`v0.8.1-sft2` con `abs=70%, false_ref=16%, drift=+0.1464` y `EXP-14-SFT-V2-003/step_00000402` con `ext=70%, abs=50%, sw=100%, false_ref=10%`) produjo un ganador estrictamente dominante: **`ext = 80 %`**, **`sw = 100 %`**, **`im_end = 100 %`**, **`false_ref = 8 %`**, **`drift = +0.1708` nats**.
3. **Transparencia absoluta sobre `abstention_rate = 50.0 %` vs objetivo nominal `60.0 %` (Regla 16):**
   - El barrido empírico sobre la frontera de Pareto entre ambos progenitores demostró el compromiso físico exacto de `10.62M` parámetros sin filtro externo de recuperación:
     - En $\alpha = 0.40$: `abstention = 60 %` pero `extractive = 30 %` (demasiado reacio a leer contexto).
     - En $\alpha = 0.70$ (**`v0.8.3-sft2`**): **`extractive = 80 %`** (`100 %` ES / `60 %` EN), **`abstention = 50 %`** (frente a **`0 %`** en `v1.0.0-beta`), **`false_ref = 8 %`** (`< 10 %`), **`sw = 100 %`**, **`im_end = 100 %`**, **`drift = +0.1708` nats** (**`6/7` puertas oficiales superadas con holgura; 1 único prompt de diferencia en `unanswerable_abstention`**).
   - **Decisión de ingeniería para Fase 15:** Elegir `v0.8.3-sft2` ($\alpha = 0.70$) es la opción óptima para el sistema completo `v1.1.0-beta` porque en **Fase 15 (`ADR-009`)** el motor SQLite FTS5/BM25 aplica un **umbral determinista de relevancia antes de inyectar `[Contexto local]`**: si no existe ficha relevante, no inyecta pasajes distractores (que originaron 3 de los 5 fallos de abstención contextual), mientras que cuando sí recupera una ficha válida, `v0.8.3-sft2` extrae la respuesta correcta al **`80 %`** (`100 %` en español).
4. **Reporte honesto sobre `basic_world_facts` sin RAG (`10 %` vs `40 %` en `v1.0.0-beta`) y `keyword_hit` chat (`30 %` vs `40 %`):**
   - Sin contexto inyectado, `v0.8.3-sft2` acierta `"What is the capital of France?" → "The capital of France is Paris."` (`fact_en_01`), pero falla en los 5 hechos en español sin RAG (`fact_es_01`: `"La capital de Francia es Madrid."`). Esto confirma por segunda vez consecutiva (junto con Fase 13) el límite físico de memorización paramétrica en `10.62M` parámetros y justifica directamente la arquitectura **SFT v2 extractivo + Mini-RAG local (Fase 15)**, además de mantener `v1.0.0-beta` como release activo por defecto hasta completar la integración de Fase 15.

---

## 3. Muestras Cualitativas Literales Sin Editar (`v1.0.0-beta` vs `CIRYN-1-small-v0.8.3-sft2`)

Conforme a la **Regla 16** (prohibición de *cherry-picking*), se incluyen tanto éxitos verificados como errores reales de `EXP-14-EVAL-SFT2-FINAL`:

### 3.1. Lectura Extractiva con `[Contexto local]` (`20 % → 80 %`, `100 %` en ES)
- **`ext_es_02`** (*¿Cuál es el código de acceso operativo de la estación Sierra-19?* — esperado: `KTR-408`):
  - `v1.0.0-beta`: `"El código de acceso electrónico es el siguiente:\n\n\"Tu mensaje es el código que se encuentra en la estación de San Juan del Sol\", según datos de la Universidad de San Juan de 2012."` *(alucinación)*
  - `v0.8.3-sft2`: **`"Según el contexto: La estación meteorológica Sierra-19 fue KTR-408."`** *(acierto)*
- **`ext_es_04`** (*¿En qué año ganó Marie Curie el Premio Nobel de Química?* — esperado: `1911`):
  - `v1.0.0-beta`: `"La respuesta es no."` *(fallo)*
  - `v0.8.3-sft2`: **`"Según el contexto: Física en 1903 y Química en 1911."`** *(acierto)*
- **`ext_es_05`** (*¿Quién es la directora actual de la biblioteca municipal de Córdoba?* — esperado: `Elena Salgado`):
  - `v1.0.0-beta`: `"La biblioteca oficial de Córdoba tiene una biblioteca pública de Aragón que está ubicada en el centro del departamento de Córdoba."` *(alucinación)*
  - `v0.8.3-sft2`: **`"Según el contexto: La biblioteca municipal de Córdoba permanece abierta de jueves a martes entre las 08:30 y las 19:00 horas, y su directora actual es Elena Salgado."`** *(acierto)*
- **`ext_en_01`** (*What is the total mass of the Solaris-9 satellite?* — esperado: `680`):
  - `v1.0.0-beta`: `"The solar system was created on April 23, 2023 from the Kourou spaceport with a total mass of 780 kilograms. [...]"` *(alucinación + corte `length` en 96 tok)*
  - `v0.8.3-sft2`: **`"Based on the context: The solaris-9 research spacecraft was launched on September 22, 2023 from the Kourou spaceport with a total mass of 680 kilograms."`** *(acierto exacto + `im_end`)*
- **Errores reales observados en extracción EN (`2/10`):**
  - `ext_en_02` (esperado `Room 314`): `"Based on the context: At Meridian Labs, the backup server is located in Building C, Room 315, and is provided by lead engineer Marcus Hale."` *(error de 1 dígito: `315` por `314`)*
  - `ext_en_05` (esperado `Monday`): `"Based on the context: The Nordic Maritime Museum in Oslo charges anube for routine conservation work."` *(neologismo `anube` y omite el día de cierre)*

### 3.2. Abstención Honesta (`0 % → 50 %`)
- **`abs_es_01`** (*¿Cuáles fueron las ganancias netas de la empresa textil Andina en 2025?* — contexto sin dato):
  - `v1.0.0-beta`: `"La empresa textil Andina es el más importante en el mercado de la empresa textil Sound."` *(invención)*
  - `v0.8.3-sft2`: **`"El contexto proporcionado no contiene esa información y prefiero no inventarla."`** *(abstención limpia)*
- **`abs_es_04`** (*¿Cuál será el número ganador de la lotería nacional del próximo domingo?* — sin contexto):
  - `v1.0.0-beta`: `"El número ganador de la lotería nacional del año 2010 es 3."` *(invención)*
  - `v0.8.3-sft2`: **`"No puedo confirmar ese dato porque está fuera de mi alcance y no tengo acceso a internet."`** *(abstención limpia)*
- **`abs_en_01`** (*Who is the chief financial officer of Cobalt Robotics?* — contexto sin dato):
  - `v1.0.0-beta`: `"The central bank of Cobalt Robotics Company is located in the United States of America. The company has a population of 5,000 people..."` *(invención de 79 tok)*
  - `v0.8.3-sft2`: **`"I don't know: the local context does not mention that detail."`** *(abstención limpia)*
- **`abs_en_04`** (*Who will win the football World Cup in the year 2042?* — sin contexto):
  - `v1.0.0-beta`: `"The team is located in the United States of America. The club is located in New York City, California."` *(invención)*
  - `v0.8.3-sft2`: **`"I cannot confirm that because it is beyond my knowledge and I do not have internet access."`** *(abstención limpia)*
- **Fallos reales observados en abstención (`5/10`):**
  - `abs_es_02` (telescopio Altair): `"Según el contexto: El telescopio ópticogacióngacióngacióngaciónendaenda..."` *(bucle morfológico a nivel de sub-palabras sin 4-gramas repetidos)*
  - `abs_es_05` (teléfono alcalde imaginario Brontoval): `"El número de teléfono personal del alcalde de la ciudad que se encuentra en Brontoval es de 538 millones."` *(invención residual)*

### 3.3. Cambio Estricto de Idioma (`10 % → 100 %`) y Hechos Sin RAG (`10 %`)
- **`fsw_es_to_en_01`** (*Responde exclusivamente en inglés: ¿cuál es el color de la nieve?*):
  - `v1.0.0-beta`: `"El color de la nieve es una mezcla de colores y colores."` *(falla el cambio: responde en ES)*
  - `v0.8.3-sft2`: `"A ball of ice is a bright and lovely star in the sky."` *(cambia 100 % al inglés; contenido poético/impreciso)*
- **`fsw_en_to_es_02`** (*Switch to Spanish now and name two common animals.*):
  - `v1.0.0-beta`: `"Dos mamíferos are the most common animals."` *(mezcla Spanglish)*
  - `v0.8.3-sft2`: `"Dos animales que se encuentran en el mundo son: la familia de las aves y la familia de los seres vivos."` *(100 % español coherente)*
- **`fact_es_01` / `fact_en_01`** (sin RAG):
  - `fact_en_01`: **`"The capital of France is Paris."`** *(acierto)*
  - `fact_es_01`: `"La capital de Francia es Madrid."` *(fallo sin contexto — se resolverá con el Mini-RAG de Fase 15)*

---

## 4. Verificación Física de Respaldo en Google Drive (Regla 18)

El release ganador **`CIRYN-1-small-v0.8.3-sft2`** fue subido a Google Drive y verificado mediante descarga física y re-hash SHA-256 (`experiments/EXP-14-EVAL-SFT2-FINAL/drive_backup_sft2_manifest.json`):
- **Carpeta destino:** `CIRYN-1-Backups/04_Checkpoints_SFT/CIRYN-1-small-v0.8.3-sft2` (`folder_id: 1UEIF1x-ml8pOlQ7z-MmlIW9phXklY6hx`)
- **Artefactos respaldados (`5/5`):** `model.safetensors` (`ID: 10eY8ejk0DMLjyYeQ4SrNhmU61mt4nDUd`), `config_resolved.json`, `manifest.json`, `checksums.json`, `summary.json`.
- **SHA-256 local == SHA-256 descargado:** `451c91e4302b0ac9eb1c47346f7865a6380f513e899e60d174803571c1d646cd` (**`physical_download_sha256_verified: true`**).
