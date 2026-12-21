# Benchmark CIRYN v1: CIRYN-1-small-v1.1.0-beta

- **Modelo:** CIRYN-1-Small, 10,621,184 parámetros, 40.5 MB en float32, evaluado como `chat`
- **SHA-256 del modelo:** `451c91e4302b0ac9eb1c47346f7865a6380f513e899e60d174803571c1d646cd`
- **Huella del benchmark:** `3477e9589d981950723c0fc42e53c86496cefbd22c8c534d137866b575216eef`

## Eje A. Rendimiento

Equipo: Intel64 Family 6 Model 142 Stepping 10, GenuineIntel (cpu, 4 hilos), PyTorch 2.9.1+cpu. 10 repeticiones de 64 tokens, después de 3 vueltas de calentamiento.

**Aviso:** el procesador ya estaba al 27 % antes de medir. Cerrá los demás programas y repetí la medición.

| Entrada | Primer token, ms (p50 / p95) | Por token, ms (p50 / p95) | Tokens/s (p50) |
| :--- | :--- | :--- | :--- |
| 128 tokens | 27.2 / 32.9 | 8.0 / 10.1 | 126.9 |
| 384 tokens | 74.5 / 80.6 | 9.0 / 10.9 | 112.3 |

- **RAM máxima del proceso:** 314.9 MB
- **Con los filtros de la aplicación:** 81.18 tok/s y 18.31 ms al primer token (medianas)

## Eje B. Calidad

Semillas: 42, 43, 44.

### Aciertos

| Grupo | Casos | Aciertos | Margen (95 %) |
| :--- | :--- | :--- | :--- |
| **Total** | 150 | 30.7 % | 23.8 % a 38.5 % |
| en | 75 | 32.9 % | 23.7 % a 44.6 % |
| es | 75 | 28.4 % | 19.1 % a 39.0 % |
| chat_v1 | 30 | 46.7 % | 30.2 % a 63.9 % |
| factual_v1 | 40 | 60.0 % | 44.6 % a 73.7 % |
| v1_ext | 80 | 10.0 % | 5.1 % a 18.5 % |
| basic_world_facts | 10 | 13.3 % | 1.8 % a 40.4 % |
| context_memory | 26 | 19.2 % | 8.5 % a 37.9 % |
| extractive_with_context | 14 | 64.3 % | 38.8 % a 83.7 % |
| identity | 10 | 33.3 % | 10.8 % a 60.3 % |
| language_switch | 12 | 77.8 % | 46.8 % a 91.1 % |
| language_switch_strict | 10 | 86.7 % | 59.6 % a 98.2 % |
| multi_turn | 14 | 4.8 % | 1.3 % a 31.5 % |
| simple_instructions | 40 | 3.3 % | 0.4 % a 12.9 % |
| unanswerable_abstention | 14 | 52.4 % | 26.8 % a 73.2 % |
| 1 | 60 | 8.3 % | 3.6 % a 18.1 % |
| 2 | 20 | 15.0 % | 5.2 % a 36.0 % |

### Elección entre opciones

Acertar al azar daría 50.4 %.

| Grupo | Casos | Aciertos | Margen (95 %) |
| :--- | :--- | :--- | :--- |
| **Total** | 60 | 68.3 % | 55.8 % a 78.7 % |
| en | 30 | 73.3 % | 55.5 % a 85.8 % |
| es | 30 | 63.3 % | 45.5 % a 78.1 % |
| v1_ext | 60 | 68.3 % | 55.8 % a 78.7 % |
| context_memory | 16 | 75.0 % | 50.5 % a 89.8 % |
| extractive_with_context | 4 | 75.0 % | 30.1 % a 95.4 % |
| multi_turn | 14 | 50.0 % | 26.8 % a 73.2 % |
| simple_instructions | 26 | 73.1 % | 53.9 % a 86.3 % |
| 1 | 46 | 65.2 % | 50.8 % a 77.3 % |
| 2 | 14 | 78.6 % | 52.4 % a 92.4 % |

### Calidad de las respuestas

| Métrica | Conversación | Continuar frases |
| :--- | :--- | :--- |
| Idioma correcto | 96.3 % | 98.3 % |
| Respuestas terminadas | 99.8 % | 1.7 % |
| Respuestas vacías | 0.0 % | 0.0 % |
| Con bucles | 1.3 % | 6.7 % |
| Repetición de 2 palabras | 1.6 % | 21.1 % |
| Repetición de 4 palabras | 0.1 % | 6.9 % |
| Diversidad de 2 palabras | 97.6 % | 79.0 % |

### Alcance

- 50 casos no tienen regla automática y dependen de revisión humana.
- 0 casos u opciones se omitieron por no entrar en el contexto.
