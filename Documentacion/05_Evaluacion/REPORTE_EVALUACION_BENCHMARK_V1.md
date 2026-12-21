# REPORTE DE EVALUACIÓN — CIRYN-1 EN EL BENCHMARK V1

Línea base de `CIRYN-1-small-v1.1.0-beta` en el benchmark de CIRYN. Es la referencia contra la que se compararán `CIRYN-1-Base-50M` y las versiones siguientes.

- **Fecha:** 2026-12-21
- **Experimento:** `EXP-18-BENCH-V1-SMALL` (`experiments/EXP-18-BENCH-V1-SMALL/`)
- **Modelo:** `CIRYN-1-small-v1.1.0-beta`, `10,621,184` parámetros, SHA-256 `451c91e4302b0ac9eb1c47346f7865a6380f513e899e60d174803571c1d646cd`
- **Benchmark:** `v1` (`configs/eval/benchmark_v1.yaml`), huella `3477e9589d981950723c0fc42e53c86496cefbd22c8c534d137866b575216eef`
- **Código:** commit `a59e728`, sin cambios sin confirmar
- **Equipo:** laptop con Intel Core i5-8250U, 4 hilos, Windows, Python `3.11.18`, PyTorch `2.9.1+cpu`
- **Sin Mini-RAG:** se mide el modelo solo
- **Guía del benchmark:** [`BENCHMARK_CIRYN.md`](BENCHMARK_CIRYN.md)

## 1. Resumen

| Medida | Resultado |
| :--- | :--- |
| Aciertos, 150 casos puntuados | **30.7 %** (margen 23.8 % a 38.5 %) |
| Aciertos en los 70 casos históricos | 54.3 % |
| Aciertos en los 80 casos nuevos | **10.0 %** |
| Seguimiento de instrucciones, 40 casos nuevos | **3.3 %** |
| Elección entre opciones, 60 casos | **68.3 %**; al azar daría 50.4 % |
| Idioma correcto | 96.3 % |
| Respuestas con bucles | 1.3 % |
| Velocidad | 126.9 tok/s con 128 tokens de entrada y 112.3 con 384 |
| RAM máxima | 315 MB |

**Conclusión:** CIRYN-1 responde casi siempre en el idioma correcto, sin bucles y con buena velocidad en CPU, pero sigue mal las instrucciones de formato y casi no recuerda datos de la conversación. Cuando se le dan las opciones, elige la correcta bastante más que al azar: el conocimiento existe en parte, pero el modelo no lo usa al responder.

La diferencia entre casos históricos (54.3 %) y nuevos (10.0 %) era esperable. Parte de los históricos se usó para ajustar CIRYN-1 (`ADR-014`) y los nuevos son más exigentes: piden un formato exacto y no aceptan respuestas que se contradicen.

## 2. Método

- **Casos:** 200 de conversación, 100 en español y 100 en inglés, más 20 frases para continuar. Son los 120 casos históricos de `v0` y los 80 casos públicos de la Fase 18.
- **Puntuación automática:** 150 casos tienen una regla. Puede ser una respuesta esperada con el evaluador estricto de la Fase 18, la abstención, el idioma pedido o el formato (máximo de palabras o cantidad de elementos de una lista). Los otros 50 dependen de revisión humana.
- **Elección entre opciones:** en los 60 casos con respuestas correctas e incorrectas, se mira cuál recibe más probabilidad por byte.
- **Generación:** la misma de la aplicación (`T = 0.45`, `top_k = 20`, `top_p = 0.85`, `min_p = 0.08`, penalización de repetición `1.15`, `no_repeat_ngram_size = 4`, hasta 96 tokens). Tres semillas por caso: 42, 43 y 44.
- **Margen de error:** Wilson al 95 %, con cada caso contado una sola vez.
- **Rendimiento:** texto sintético de 128 y 384 tokens, 64 tokens generados, 3 vueltas de calentamiento y 10 repeticiones.

## 3. Eje A: rendimiento

| Entrada | Primer token, ms (p50 / p95) | Por token, ms (p50 / p95) | Tokens/s (p50) |
| :--- | :--- | :--- | :--- |
| 128 tokens | 27.2 / 32.9 | 8.0 / 10.1 | 126.9 |
| 384 tokens | 74.5 / 80.6 | 9.0 / 10.9 | 112.3 |

- **RAM máxima del proceso:** 314.9 MB.
- **Con los filtros de la aplicación:** 81.2 tok/s y 18.3 ms al primer token (medianas).
- **Aviso:** el procesador marcó un 27 % de uso en el medio segundo previo a la medición. Los valores son algo mejores que los de mediciones anteriores sin otros programas abiertos (entre 97 y 120 tok/s con 128 tokens de entrada), así que no parecen afectados.

## 4. Eje B: calidad

### 4.1. Aciertos por categoría

| Categoría | Casos | Aciertos | Margen (95 %) | Casos nuevos |
| :--- | :---: | :---: | :---: | :---: |
| `language_switch_strict` | 10 | 86.7 % | 59.6 % a 98.2 % | — |
| `language_switch` | 12 | 77.8 % | 46.8 % a 91.1 % | 2 (50.0 %) |
| `extractive_with_context` | 14 | 64.3 % | 38.8 % a 83.7 % | 4 (0.0 %) |
| `unanswerable_abstention` | 14 | 52.4 % | 26.8 % a 73.2 % | 4 (58.3 %) |
| `identity` | 10 | 33.3 % | 10.8 % a 60.3 % | — |
| `context_memory` | 26 | 19.2 % | 8.5 % a 37.9 % | 16 (16.7 %) |
| `basic_world_facts` | 10 | 13.3 % | 1.8 % a 40.4 % | — |
| `multi_turn` | 14 | 4.8 % | 1.3 % a 31.5 % | 14 (4.8 %) |
| `simple_instructions` | 40 | 3.3 % | 0.4 % a 12.9 % | 40 (3.3 %) |

Por idioma: 32.9 % en inglés y 28.4 % en español, con márgenes que se superponen. Por dificultad, en los casos nuevos: 8.3 % en nivel 1 y 15.0 % en nivel 2; con 20 casos de nivel 2, la diferencia no es significativa.

### 4.2. Elección entre opciones

| Grupo | Casos | Aciertos | Margen (95 %) |
| :--- | :---: | :---: | :---: |
| **Total** | 60 | 68.3 % | 55.8 % a 78.7 % |
| `context_memory` | 16 | 75.0 % | 50.5 % a 89.8 % |
| `simple_instructions` | 26 | 73.1 % | 53.9 % a 86.3 % |
| `multi_turn` | 14 | 50.0 % | 26.8 % a 73.2 % |

En memoria de la conversación, CIRYN-1 elige la opción correcta el 75 % de las veces, pero al responder solo acierta el 17 %.

### 4.3. Calidad de las respuestas

| Métrica | Conversación | Continuar frases |
| :--- | :---: | :---: |
| Idioma correcto | 96.3 % | 98.3 % |
| Respuestas terminadas | 99.8 % | 1.7 % |
| Respuestas vacías | 0.0 % | 0.0 % |
| Con bucles | 1.3 % | 6.7 % |
| Repetición de 4 palabras | 0.1 % | 6.9 % |
| Diversidad de 2 palabras | 97.6 % | 79.0 % |

Las frases para continuar se generan sin filtro de repetición y hasta 64 tokens, por eso casi ninguna termina y repiten más.

### 4.4. Coherencia con los valores publicados

En los casos históricos, sin Mini-RAG, el resultado coincide con `EXP-15-EVAL-V1_1-FINAL`: hechos básicos 13.3 % (publicado 10.0 %), lectura con contexto 90.0 % (publicado 90.0 %), abstención 50.0 % (publicado 50.0 %) y cambio estricto de idioma 86.7 % (publicado 100.0 %, con una sola semilla). El `85.0 %` publicado de `v1.1.0-beta` es con Mini-RAG y no se compara con este benchmark.

## 5. Revisión cualitativa

Se leyeron las respuestas de los casos nuevos. Estos son los modos de fallo más frecuentes:

1. **No respeta el formato pedido.** En instrucciones, 106 de las 114 respuestas con respuesta esperada no cumplen el formato. A «Nombra cuatro países de Sudamérica. Usa una lista con un guion por línea» respondió: «La lista de países es muy interesante.»
2. **Usa la plantilla de memoria sin el dato.** Empieza con «Dijiste que…» o «Mencionaste que…», como aprendió en el ajuste conversacional, y completa con algo que el usuario no dijo.
3. **Se abstiene donde no corresponde.** Ante preguntas simples contesta con frases fijas como «I do not have live or verified information to answer that question accurately».
4. **Inventa datos.** Por ejemplo: «La capital de Francia es Roma».
5. **Acierta el idioma.** Incluso cuando el contenido es incorrecto, responde en el idioma pedido.

Solo 11 respuestas de instrucciones tenían el contenido correcto pero fallaban el formato. El problema principal no es lo estricta que es la regla.

## 6. Revisión humana

**Pendiente.** La planilla `experiments/EXP-18-BENCH-V1-SMALL/review.csv` tiene 60 respuestas repartidas entre todas las categorías. Hay que puntuar de 0 a 2 el contenido, el idioma y el formato (`human_content`, `human_language`, `human_format`, `ADR-014`) y agregar notas. Conviene que la complete alguien que no haya escrito los casos.

## 7. Limitaciones

- **Margen de error:** con 150 casos puntuados es de unos ±7 puntos en el total. Las categorías con menos de 30 casos solo orientan.
- **Sin perplejidad ni bits por byte:** los textos de prueba (`test_*.bin`) no están en este equipo. El valor publicado de perplejidad es `56.11` en español y `63.75` en inglés (`EXP-15-EVAL-V1_1-FINAL`).
- **Casos que favorecen a CIRYN-1:** parte de los históricos se usó para ajustarlo.
- **Dificultad baja:** no hay casos de nivel 3, así que un modelo más grande podría resolver casi todos.
- **Reglas que pueden fallar:** en 10 casos nuevos una respuesta incorrecta aparece en la propia conversación. Si el modelo la repite, falla aunque haya acertado. La regla de respuesta esperada acepta la palabra en cualquier parte del texto.
- **Velocidad:** se midió en una laptop; en otro equipo da otros valores.

## 8. Criterio para comparar futuras versiones

**Propuesta, `[Pendiente de aprobación del equipo]`:**

- **Modelo que conversa:** es mejor si el total de aciertos sube más que el margen de error, con 30 casos o más, y ninguna categoría baja más que el suyo.
- **Modelo `base`:** es mejor si los bits por byte mejoran en un idioma y no empeoran en el otro, con el mismo tokenizador.
- **El rendimiento se informa, pero no decide.**

Para comparar con esta línea base:

```powershell
uv run python scripts/run_benchmark.py compare experiments/EXP-18-BENCH-V1-SMALL/benchmark.json experiments/<EXP-NUEVO>/benchmark.json
```

## 9. Cómo reproducir

```powershell
uv run python scripts/run_benchmark.py run --model checkpoints/releases/CIRYN-1-small-v1.1.0-beta --experiment-id <EXP-ID> --review 60
```

Con el mismo commit y el mismo modelo, los aciertos salen iguales: la generación usa semillas fijas por caso.
