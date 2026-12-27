# Benchmark CIRYN v1-blind: CIRYN-1-small-v1.1.0-beta

- **Modelo:** CIRYN-1-Small, 10,621,184 parámetros, 40.5 MB en float32, evaluado como `chat`
- **SHA-256 del modelo:** `451c91e4302b0ac9eb1c47346f7865a6380f513e899e60d174803571c1d646cd`
- **Huella del benchmark:** `d580dda9523787212864162616b23330f8fcb77ca15604d86052f4d6893bd1b2`

## Eje A. Rendimiento

Equipo: arm (cpu, 4 hilos), PyTorch 2.9.1. 10 repeticiones de 64 tokens, después de 3 vueltas de calentamiento.

| Entrada | Primer token, ms (p50 / p95) | Por token, ms (p50 / p95) | Tokens/s (p50) |
| :--- | :--- | :--- | :--- |
| 128 tokens | 4.9 / 5.2 | 1.4 / 1.6 | 688.3 |
| 384 tokens | 12.5 / 12.9 | 1.5 / 1.7 | 657.4 |

- **RAM máxima del proceso:** 338.2 MB
- **Con los filtros de la aplicación:** 569.67 tok/s y 3.67 ms al primer token (medianas)

## Eje B. Calidad

Semillas: 42, 43, 44.

### Aciertos

| Grupo | Casos | Aciertos | Margen (95 %) |
| :--- | :--- | :--- | :--- |
| **Total** | 100 | 20.7 % | 14.2 % a 30.0 % |
| en | 45 | 28.9 % | 17.7 % a 43.4 % |
| es | 55 | 13.9 % | 7.6 % a 26.2 % |
| blind | 100 | 20.7 % | 14.2 % a 30.0 % |
| factual_recall | 20 | 5.0 % | 0.9 % a 23.6 % |
| multi_turn_degradation | 20 | 8.3 % | 2.8 % a 30.1 % |
| rag_irrelevant_context | 15 | 35.6 % | 15.2 % a 58.3 % |
| reading_multi_sentence | 30 | 12.2 % | 5.3 % a 29.7 % |
| unanswerable_abstention | 15 | 60.0 % | 35.8 % a 80.2 % |
| 1 | 53 | 25.2 % | 14.9 % a 37.6 % |
| 2 | 34 | 17.6 % | 8.3 % a 33.5 % |
| 3 | 13 | 10.3 % | 1.4 % a 33.3 % |

### Elección entre opciones

Acertar al azar daría 46.6 %.

| Grupo | Casos | Aciertos | Margen (95 %) |
| :--- | :--- | :--- | :--- |
| **Total** | 81 | 53.1 % | 42.3 % a 63.6 % |
| en | 36 | 61.1 % | 44.9 % a 75.2 % |
| es | 45 | 46.7 % | 32.9 % a 60.9 % |
| blind | 81 | 53.1 % | 42.3 % a 63.6 % |
| factual_recall | 20 | 45.0 % | 25.8 % a 65.8 % |
| multi_turn_degradation | 20 | 65.0 % | 43.3 % a 81.9 % |
| rag_irrelevant_context | 11 | 100.0 % | 74.1 % a 100.0 % |
| reading_multi_sentence | 30 | 33.3 % | 19.2 % a 51.2 % |
| 1 | 38 | 47.4 % | 32.5 % a 62.7 % |
| 2 | 30 | 60.0 % | 42.3 % a 75.4 % |
| 3 | 13 | 53.8 % | 29.1 % a 76.8 % |

### Calidad de las respuestas

| Métrica | Conversación |
| :--- | :--- |
| Idioma correcto | 99.3 % |
| Respuestas terminadas | 99.7 % |
| Respuestas vacías | 0.0 % |
| Con bucles | 1.0 % |
| Repetición de 2 palabras | 1.8 % |
| Repetición de 4 palabras | 0.4 % |
| Diversidad de 2 palabras | 97.9 % |

### Alcance

- 0 casos no tienen regla automática y dependen de revisión humana.
- 0 casos u opciones se omitieron por no entrar en el contexto.
