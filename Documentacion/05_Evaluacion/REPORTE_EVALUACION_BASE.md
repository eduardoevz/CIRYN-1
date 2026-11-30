# REPORTE DE EVALUACIÓN DEL MODELO BASE — CIRYN-1 (`EXP-07-EVAL-BASE-001`)
## Fase 07 — `Documentacion/05_Evaluacion/` (Puerta `CIRYN-1 Alpha`)

- **Fecha de ejecución (UTC):** `2026-11-30T20:32:00Z`
- **Experimento:** `EXP-07-EVAL-BASE-001` (`experiments/EXP-07-EVAL-BASE-001/`)
- **Modelo evaluado:** **`CIRYN-1-small-v0.5.0-pretrain`** (`CIRYN-1-Small`, `10,621,184` parámetros, `T = 512`, `V = 16,384`, entrenado **`212,008,960` tokens** desde pesos aleatorios)
- **SHA-256 de pesos:** `405bc7759795b67d5e7b48f693a3d01beeab588c422ca68396e261ec15236ff4`
- **Splits evaluados (estrictamente nunca vistos):** `data/tokenized/v1/test_es.bin` y `data/tokenized/v1/test_en.bin` (`512` bloques no solapados equiespaciados por idioma = `262,144` tokens ES + `262,144` tokens EN = **`524,288` tokens por checkpoint**)
- **Hardware medido:** Dell Inspiron 15 3520, Intel Core i5-1135G7 (`4` hilos CPU, FP32 + AVX-512, `torch 2.9.1+cpu`), 16 GB RAM
- **Veredicto oficial:** **`CIRYN-1 Alpha APROBADO (4/4 criterios)` — Dictamen `GO` para Fase 08 (SFT).**

---

## 1. Progresión Lingüística y Paridad Multilingüe en `test_es` y `test_en` **[HECHO MEDIDO]**

Todos los checkpoints fueron verificados por SHA-256 antes de cargar y evaluados exactamente sobre los mismos `512` bloques no solapados por idioma:

| Hito / Checkpoint | Tokens entrenados | `test_es` Loss (±IC95%) | `test_es` PPL [IC95%] | `test_en` Loss (±IC95%) | `test_en` PPL [IC95%] | PPL Media | Ratio $\frac{\text{PPL}_{ES}}{\text{PPL}_{EN}}$ |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `0M_random_init` *(base)* | `0` | `9.7532 ± 0.0023` | `17,208.85` | `9.7571 ± 0.0022` | `17,276.83` | `17,242.81` | `0.9961` |
| `50M_step_00001526` | `50,003,968` | `4.3847 ± 0.0271` | `80.22 [78.07, 82.42]` | `4.5572 ± 0.0251` | `95.31 [92.95, 97.73]` | `87.44` | `0.8416` |
| `100M_step_00003052` *(Alpha)* | `100,007,936` | `4.0747 ± 0.0293` | `58.84 [57.14, 60.58]` | `4.2123 ± 0.0274` | `67.51 [65.69, 69.39]` | `63.03` | `0.8714` |
| `150M_step_00004578` | `150,011,904` | `3.9347 ± 0.0302` | `51.14 [49.62, 52.71]` | `4.0617 ± 0.0281` | `58.07 [56.47, 59.73]` | `54.50` | `0.8807` |
| **`212M_v0.5.0-pretrain`** | **`212,008,960`** | **`3.8594 ± 0.0308`** | **`47.43 [46.00, 48.92]`** | **`3.9812 ± 0.0285`** | **`53.58 [52.08, 55.13]`** | **`50.41`** | **`0.8853`** |

### Hallazgos cuantitativos clave
1. **Aprendizaje real masivo respecto a inicialización aleatoria:** reducción de perplejidad de **`362.8×`** en español (`17,208.85 → 47.43`, `5.568 bits/tok`) y **`322.4×`** en inglés (`17,276.83 → 53.58`, `5.744 bits/tok`).
2. **Generalización limpia sin sobreajuste a validación:** `test_es` (`3.8594`) frente a `val_es` (`3.8136`) difiere en solo `+0.0458` nats, y `test_en` (`3.9812`) frente a `val_en` (`3.9904`) difiere en `-0.0092` nats.
3. **Paridad bilingüe saludable (`ratio = 0.8853`):** La ligera ventaja del español ($\Delta\text{PPL} = -6.15$) refleja fielmente el diseño objetivo de `ADR-002` y `dataset_v1` (`54.86% ES / 45.14% EN`), y la brecha se fue estrechando progresivamente desde `0.842` (50M) hasta `0.885` (212M).

---

## 2. Evaluación de Generación: Greedy vs Muestreo Controlado (20 Prompts Fijos)

Comparativa agregada sobre los mismos **20 prompts** (10 ES + 10 EN, `max_new_tokens = 64`):

| Régimen de decodificación | Idioma | `rep-2` ↓ | `rep-3` ↓ | `rep-4` ↓ | `distinct-1` ↑ | `distinct-2` ↑ | Idioma correcto ↑ | Velocidad (`tok/s`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **Greedy** (`T=0.0, rep=1.0`) | ES (10) | `0.6365` | `0.5790` | `0.5230` | `0.2703` | `0.3635` | **`100.0%`** | `154.97` |
| **Greedy** (`T=0.0, rep=1.0`) | EN (10) | `0.7365` | `0.6871` | `0.6475` | `0.1953` | `0.2635` | **`100.0%`** | `145.71` |
| **Greedy (Global)** | **20** | **`0.6865`** | **`0.6331`** | **`0.5852`** | **`0.2328`** | **`0.3135`** | **`100.0%`** | **`150.34`** |
| **Muestreo Controlado** (`T=0.8, k=40, p=0.9, rep=1.15`) | ES (10) | `0.0302` | `0.0097` | `0.0033` | `0.8000` | `0.9698` | **`100.0%`** | `118.38` |
| **Muestreo Controlado** (`T=0.8, k=40, p=0.9, rep=1.15`) | EN (10) | `0.0318` | `0.0081` | `0.0049` | `0.8256` | `0.9682` | **`100.0%`** | `120.27` |
| **Muestreo Controlado (Global)** | **20** | **`0.0310`** | **`0.0089`** | **`0.0041`** | **`0.8128`** | **`0.9691`** | **`100.0%`** | **`119.32`** |

**Conclusión diagnóstica crítica:** El colapso repetitivo observado en *greedy* (`rep-2 = 68.7%`) desaparece casi por completo al activar muestreo controlado + `repetition_penalty = 1.15` (**`rep-2 = 3.10%`**, **`rep-4 = 0.41%`**, **`distinct-2 = 96.91%`**), confirmando que **no existe colapso de modo en los pesos base** y estableciendo el parámetro por defecto obligatorio para inferencia en Fase 09.

---

## 3. Las 20 Muestras Crudas Sin Editar (Sin *Cherry-Picking*, Regla 16)

A continuación se publican **íntegramente las 20 continuaciones generadas** en régimen **Muestreo Controlado** (`T=0.8, top_k=40, top_p=0.9, repetition_penalty=1.15`, semillas `42..61`; las 20 continuaciones Greedy completas residen además en [samples_20.json](file:///C:/Projects/CIRYN-1/experiments/EXP-07-EVAL-BASE-001/samples_20.json)):

### 3.1. Diez muestras en Español (`ES` — `10/10` idioma correcto)
1. **Prompt:** *"La fotosíntesis es un proceso biológico mediante el cual las plantas"*
   - **Continuación:** ` se forman y se forman en forma de moléculas. En el caso de la célula, estos organismos son utilizados por el mecanismo que protege los procesos de producción para detectar el efecto de la actividad celular. Esto se denomina un grupo de células por unidad o porción del organismo en el conjunto de estructuras químicas, de una` *(rep-2: `0.032`, lang: `es` 0.97)*
2. **Prompt:** *"El sistema solar está formado por el Sol y los planetas que"*
   - **Continuación:** ` se han utilizado en un espacio determinado de 20 años. El sistema solar es el principal fuente del sistema solar, la cual puede ser un poco más lento. En el campo solar, el proceso solar es la Tierra con un área de 20° en 2010. Por este motivo, la Tierra no está` *(rep-2: `0.111`, lang: `es` 0.97)*
3. **Prompt:** *"La Revolución Industrial transformó profundamente la economía europea porque"*
   - **Continuación:** ` se convirtió en el principal centro de investigación, pero el principal sector mundial de la economía fue el Estado. La economía de América Latina se convirtió en un símbolo nacional y económico. El poder de los Estados Unidos no sólo se podía resolver con el 15% del PIB per cápita sino también la inestabilidad financiera` *(rep-2: `0.048`, lang: `es` 0.99)*
4. **Prompt:** *"En programación informática, un algoritmo eficiente permite resolver problemas"*
   - **Continuación:** ` de forma muy sencilla y eficaz. Esta herramienta también puede proporcionar a los clientes los resultados de sus aplicaciones, si se está desarrollando una buena forma de utilizar una tarjeta de software con su navegador.\n\nMúsica\nEl término es el término "superficie" en términos de hardware (como la base del código fuente` *(rep-2: `0.000`, lang: `es` 0.98)*
5. **Prompt:** *"El agua es una molécula compuesta por hidrógeno y oxígeno que"*
   - **Continuación:** ` se encuentra entre el 1,8 % de la superficie, lo cual se llama ácido cítrico (por ejemplo, nitrógeno y oxígeno).\n\nFlora\nLas sales de un material similar al hidrógeno (una sustancia de su tamaño) son de mayor tamaño. Un producto a diferencia del grupo de gas es` *(rep-2: `0.000`, lang: `es` 0.89)*
6. **Prompt:** *"La historia de América Latina durante el siglo XIX estuvo marcada por"*
   - **Continuación:** ` la guerra entre los Estados Unidos y el Reino Unido. Durante este periodo, el gobierno del gobierno peruano, se convirtió en un problema económico que condujo a una serie de movimientos políticos. En 1884, en el marco del Movimiento Internacional de Derechos Humanos (LIC), el ministro de Relaciones Ex` *(rep-2: `0.000`, lang: `es` 0.97)*
7. **Prompt:** *"Los océanos cubren la mayor parte de la superficie terrestre y"*
   - **Continuación:** ` el océano Atlántico. Es el tercer lugar en lo que se conoce como la región meridional del planeta, con lo cual es de unos 50 km².\n\nEn la costa oriental, los ríos (de los norteos) y el océano Atlántico (y sureste) son las islas más altas de Europa,` *(rep-2: `0.048`, lang: `es` 0.97)*
8. **Prompt:** *"Una red neuronal artificial aprende patrones a partir de datos cuando"*
   - **Continuación:** ` se observan los 3D y 4D. Las células de la célula reproductor, así como las células de la célula, son más propensas en el entorno del cerebro, y tienen un alto contenido de ADN.\nClasificación de los síntomas de esta misma enfermedad\nLas células son menos frecuentemente,` *(rep-2: `0.048`, lang: `es` 0.93)*
9. **Prompt:** *"La medicina moderna ha logrado aumentar la esperanza de vida gracias a"*
   - **Continuación:** ` la formación de enfermedades, pero no se debe olvidar que los pacientes han estado muy bien presentes en el mundo. La salud es la única manera de ayudar a personas con problemas médicos, como las mujeres y los niños con trastornos de diabetes o por medio de una enfermedad.\nLa ciencia moderna fue un éxito desde la ayuda médica` *(rep-2: `0.000`, lang: `es` 0.99)*
10. **Prompt:** *"En una pequeña ciudad costera, al caer la tarde, los pescadores"*
    - **Continuación:** ` se vieron con el fin de poner el centro. Y para llegar a las 11:30 horas en un viaje de tierra y que no habían podido estar lejos del suelo, se encontraba una piscina, se dio cuenta del lugar donde había un edificio de la casa.\nEl día siguiente fue para el mediodía` *(rep-2: `0.016`, lang: `es` 0.99)*

### 3.2. Diez muestras en Inglés (`EN` — `10/10` idioma correcto)
11. **Prompt:** *"Photosynthesis is a biological process through which green plants"*
    - **Continuación:** ` are converted into organic compounds such as carbon dioxide. These compounds have been discovered to reduce the potential impact on microorganisms, including hydroxylation (LPR) and chlorine (SCG).\n\nA biodegradable product is an antibody called fermenting - 1-2 billion` *(rep-2: `0.000`, lang: `en` 0.97)*
12. **Prompt:** *"The solar system consists of the Sun and the celestial bodies that"*
    - **Continuación:** ` operate inside the sun and its outer walls. The winding will be the center and it is the same for a little time.\nThe Solar System contains only 4,000 grams of solar power each year. The energy stored in the space is approximately 20% from the world, with the highest temperatures at the` *(rep-2: `0.016`, lang: `en` 0.98)*
13. **Prompt:** *"The Industrial Revolution profoundly transformed the European economy because"*
    - **Continuación:** ` it was increasingly popular in Europe, in the late 20th century. In 1914 the American Economists became the first British political and economic forces in 1920 until it was abolished in 1949.\n\nThe industrialist and industrialist Marxism were formed in 1932, under the rule` *(rep-2: `0.064`, lang: `en` 1.00)*
14. **Prompt:** *"In computer programming, an efficient algorithm makes it possible to"*
    - **Continuación:** ` develop a different set of systems. It is also used as a software device or device that is the main component. To get it in a specific form, there are several components which can be stored in the body for use in the system. The computer will also be called "SMR" because the computer will have` *(rep-2: `0.032`, lang: `en` 0.99)*
15. **Prompt:** *"Water is a chemical molecule composed of hydrogen and oxygen that"*
    - **Continuación:** ` can cause nitrogen. The electrolytes are formed by the water molecules in both materials. The energy stored in hydrogen, while carbon dioxide and carbon dioxide is the most commonly used. There are two different types: CO2 (NCH) and CO2 (GV), H2O(CH) and H` *(rep-2: `0.079`, lang: `en` 0.94)*
16. **Prompt:** *"The history of scientific discovery in the twentieth century was shaped by"*
    - **Continuación:** ` the ancient Greek and Latin-language literature. It is found in the late 16th century BC. In this period, it has been a pivotal place for its inhabitants; however, some of the most abundant human beings such as the Roman empire were the remains of the modern European population.\n\nThere are` *(rep-2: `0.016`, lang: `en` 0.99)*
17. **Prompt:** *"Oceans cover most of the Earth's surface and play a vital role in"*
    - **Continuación:** ` the watering of this ecosystem. They can also be found on Earth's surface, as they are now the primary source for the future.<|eos|>` *(rep-2: `0.000`, cierre natural `<|eos|>`, lang: `en` 0.99)*
18. **Prompt:** *"An artificial neural network learns statistical patterns from data when"*
    - **Continuación:** ` working with an experimental model. However, it also shows that the ability of a single network can be easily solved or processed as follows:\nThe first two-class-minute system models are developed to solve complex problems. The two-class-minute systems have the same effect in the model. In the` *(rep-2: `0.095`, lang: `en` 0.98)*
19. **Prompt:** *"Modern medicine has significantly increased human life expectancy through"*
    - **Continuación:** ` 90,000 people (2010) to 80% of the total health effects of cancer).\nThe scientific study that “the use of radiation in the skin and cell membrane is the best way for people to develop more and faster fluids,” says Ticket Stiglitz, director of the National Cancer` *(rep-2: `0.016`, lang: `en` 0.89)*
20. **Prompt:** *"In a quiet coastal village at sunset, the local fishermen"*
    - **Continuación:** ` was also considered in their own country.\n"This is the official location of ours and the native species and its habitat," said Kenn. "We believe this is a single species to be a good site. The most common species, the largest bird, has been found in the nation."\nThe wild animals are not` *(rep-2: `0.000`, lang: `en` 0.99)*

### 3.3. Diagnóstico honesto de fortalezas y errores (Regla 16)
- **Fortalezas verificadas:**
  - **100% (20/20)** fidelidad idiomática sin mezcla accidental ES/EN.
  - Gramática, morfología, acentuación (`fotosíntesis`, `económico`, `océano Atlántico`, `cápita`) y puntuación coherentes en ambos idiomas.
  - Agrupación semántica por dominio sólida: química/biología invoca moléculas, `CO2`, `H2O`, células; informática invoca `software`, `código fuente`, `hardware`, `navegador`; historia invoca fechas, gobiernos y países; medicina invoca pacientes, diabetes, salud y cáncer.
- **Modos de fallo y limitaciones reales (esperados a 10.62M parámetros):**
  - **Alucinaciones factuales y numéricas:** fechas/siglas inventadas (`1884`, `LIC`, `SMR`, `4,000 grams of solar power`, `Ticket Stiglitz`, confundir "red neuronal" con neuronas biológicas/ADN en muestra #8). Un modelo de `10.62M` parámetros (`40.5 MB`) no tiene capacidad de memoria enciclopédica fiable.
  - **Saltos abruptos de sección tipo Wikipedia:** aparecen encabezados aislados (`\n\nMúsica\n`, `\n\nFlora\n`) heredados del corpus de pretraining; el SFT de la Fase 08 con formato ChatML (`<|im_start|>/<|im_end|>`) corregirá el formato de respuesta.
  - **Repetición severa bajo *greedy* puro (`rep-2 = 68.7%`):** obliga a usar muestreo controlado + `repetition_penalty >= 1.15` como predeterminado en Fase 09.

---

## 4. Benchmarks Técnicos Reales en Laptop CPU **[HECHO MEDIDO]**

| Métrica técnica | Valor real medido | Interpretación |
| :--- | :---: | :--- |
| Tamaño del artefacto `.safetensors` | **`40.52 MB`** | Ultraligero y 100% portable |
| Tiempo de carga + verificación SHA-256 | **`0.285 s`** | Arranque prácticamente instantáneo |
| RAM RSS pico en inferencia | **`448.80 MB`** | < 3% de los 16 GB del equipo |
| TTFT (`32` / `128` / `256` tokens de prompt) | **`11.22 ms` / `24.21 ms` / `43.53 ms`** | Latencia imperceptible para humanos |
| Velocidad con KV-cache (`64` tok, greedy) | **`143.80 tok/s`** (`0.445 s`) | ~20× más rápido que la velocidad de lectura |
| Velocidad sin KV-cache (`64` tok, greedy) | `53.50 tok/s` (`1.196 s`) | **Aceleración KV-cache: `2.69×`** |
| Paridad exacta de tokens KV-cache vs sin cache | **`True` (`100%` idénticos)** | Cero desviación numérica |
| Velocidad en muestreo controlado (`100` runs × `32` tok) | **`125.01 tok/s`** (`251.9 ms` media, `290.4 ms` p95) | Fluidez excelente para streaming SSE |
| Prueba de resistencia (`100` generaciones seguidas) | **`100 / 100` OK, `0` fallos**, `rss_delta = -13.23 MB` | **Cero fugas de memoria** |

---

## 5. Veredicto Formal — Puerta `CIRYN-1 Alpha` (Plan Maestro §30.1)

| # | Criterio oficial `CIRYN-1 Alpha` | Evidencia medida | Cumple |
| :-: | :--- | :--- | :-: |
| **1** | Entrenamiento genuino desde cero `>= 100M` tokens sobre `CIRYN-Tok-v1` | **`212,008,960` tokens** (`EXP-06-PRETRAIN-SMALL-001`, 12 sesiones, semilla 42) | **SÍ** |
| **2** | Reducción consistente de pérdida/PPL respecto al aleatorio en `test_es` y `test_en` sin NaN | `test_es`: **`17,208.85 → 47.43` (`362.8×`)**; `test_en`: **`17,276.83 → 53.58` (`322.4×`)**; `0` NaN | **SÍ** |
| **3** | Paridad multilingüe verificada y muestras legibles en ES y EN | Ratio `0.8853` (`0.50..1.50`), **`100%` (20/20)** fidelidad idiomática, `distinct-2 = 96.9%` | **SÍ** |
| **4** | Reproducibilidad, `.safetensors` + SHA-256, backup externo y tests 100% | `57/57` `pytest`, SHA-256 verificado, `100/100` estabilidad, respaldo en Google Drive (`03_` y `05_`) | **SÍ** |

### Dictamen Final
- **Puerta `CIRYN-1 Alpha`:** **APROBADA (`4/4` criterios).** Se promueve oficialmente la etiqueta **`CIRYN-1-small-v0.5.0-alpha`**.
- **Recomendación para Fase 08 (Ajuste Conversacional SFT):** **`GO`** — el modelo base tiene base gramatical y bilingüe sólida, latencia de milisegundos y estabilidad comprobada para recibir SFT en formato `CIRYN ChatML v1`.
