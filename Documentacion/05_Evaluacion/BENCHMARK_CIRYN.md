# BENCHMARK DE CIRYN

Mide cualquier modelo CIRYN con las mismas pruebas y compara dos versiones. Sirve para `CIRYN-1-Small`, para `CIRYN-1-Base-50M` y para los modelos que vengan.

- **Estado:** aprobado por Hernán el 2026-12-21. La regla de la sección 7 sigue pendiente del equipo
- **Código:** `src/ciryn/benchmark/` y `scripts/run_benchmark.py`
- **Versión actual:** `v1` (`configs/eval/benchmark_v1.yaml`): 200 casos de conversación, 100 en español y 100 en inglés, y 20 frases para continuar. `v0` (`benchmark_v0.yaml`) tiene solo los 120 casos históricos y se conserva sin cambios
- **Pruebas:** `tests/test_benchmark.py`

Tiene **dos ejes independientes**. El rendimiento nunca decide si un modelo es mejor.

| Eje | Qué responde | Depende de |
| :--- | :--- | :--- |
| **A. Rendimiento** | ¿Qué tan rápido es y cuánta memoria usa? | El modelo y el equipo |
| **B. Calidad** | ¿Qué tan bien predice, responde y escribe? | Solo el modelo |

## 1. Uso

Contar los casos y ver cuántos faltan para las metas:

```powershell
uv run python scripts/run_benchmark.py cases
```

Medir un modelo. Lee la arquitectura de la carpeta del checkpoint, que necesita `model.safetensors`, `config_resolved.json` y `checksums.json`:

```powershell
uv run python scripts/run_benchmark.py run --model checkpoints/releases/CIRYN-1-small-v1.1.0-beta --experiment-id <EXP-ID>
```

Comparar dos resultados, primero la referencia y después el candidato:

```powershell
uv run python scripts/run_benchmark.py compare experiments/<EXP-A>/benchmark.json experiments/<EXP-B>/benchmark.json
```

| Opción de `run` | Para qué |
| :--- | :--- |
| `--axis system` o `--axis quality` | Medir un solo eje. Por defecto mide los dos |
| `--kind base` | Modelo solo preentrenado, que todavía no conversa (Fase 19) |
| `--device cuda` | Usar la GPU. Si no hay, se detiene con un error |
| `--text-dir <carpeta>` | Medir bits por byte con `test_es` y `test_en` (`.bin` o `.jsonl`) |
| `--limit N` | Probar con N casos. El resultado es parcial y no se puede comparar |

Cada corrida guarda en `experiments/<EXP-ID>/`: `summary.md` (informe), `benchmark.json` (resultado), `replies.jsonl` (respuestas) y `review.csv` (planilla para revisión humana).

## 2. Eje A: rendimiento

| Métrica | Cómo se mide |
| :--- | :--- |
| Tiempo al primer token (TTFT) | Procesar toda la entrada y producir el primer token |
| Tiempo por token (TPOT) | Entre un token y el siguiente, sin contar el primero |
| Tokens por segundo | Solo la generación, con caché KV |
| Memoria | RAM máxima; en GPU, VRAM usada y VRAM reservada |

**Condiciones, iguales para todos los modelos:** entradas de 128 y 384 tokens, 64 tokens generados, 3 vueltas de calentamiento que se descartan y 10 repeticiones. Se informan mediana (p50) y percentil 95. En GPU se espera a que termine cada paso antes de leer el reloj.

Solo se comparan dos mediciones hechas en el mismo equipo, con las mismas versiones y condiciones.

**Cerrá los demás programas antes de medir.** Con otras tareas abiertas, CIRYN-1 bajó a 54 tok/s; sin ellas da entre 88 y 118. El informe avisa si el procesador ya estaba ocupado.

## 3. Eje B: calidad

| Métrica | Cómo se mide |
| :--- | :--- |
| Bits por byte y perplejidad | Sobre textos que el modelo no vio. Menos es mejor |
| Elección entre opciones | Si el modelo da más probabilidad a una respuesta correcta que a las incorrectas |
| Aciertos | Evaluador estricto de la Fase 18, abstención, idioma pedido o formato, según el caso |
| Idioma correcto | Detector de idioma; no cuenta las respuestas de menos de 25 caracteres |
| Repetición, diversidad y bucles | Sobre palabras, no sobre tokens |

**Bits por byte** = suma de nats ÷ (bytes UTF-8 del texto original × ln 2). Cada documento se mide completo, con ventana deslizante si no entra en el contexto. Con archivos `.bin` se agrega `ppl_blocks_512`, que usa el método de los valores publicados de CIRYN-1.

**Margen de error, al 95 %:** Wilson para los aciertos, con cada caso contado una sola vez aunque se ejecute con tres semillas; remuestreo de documentos para los bits por byte. En una comparación se calcula sobre la diferencia caso por caso o documento por documento.

**Un modelo `base` no conversa.** Se mide con bits por byte, elección entre opciones y frases para continuar.

## 4. Formato de los casos

Un archivo YAML con una lista `items`. Es el mismo nombre que usa la suite ciega, así que `build_dataset.py --extra-eval-file` puede leer el archivo para excluir los casos de `dataset_v2`:

```yaml
items:
  - id: "inst_es_101"
    category: "simple_instructions"
    language: "es"
    difficulty: 2
    question: "Enumera tres frutas, una por línea y con guion."
    list_items: 3
  - id: "mem_es_101"
    category: "context_memory"
    language: "es"
    messages:
      - {role: "user", content: "Mi perro se llama Toby y mi gato, Simón."}
      - {role: "assistant", content: "¡Qué lindos nombres!"}
      - {role: "user", content: "¿Cómo se llama mi gato?"}
    expected_answers: ["Simón"]
    forbidden_answers: ["Toby"]
```

| Campo | Obligatorio | Significado |
| :--- | :---: | :--- |
| `id` | Sí | Único en todo el benchmark |
| `language` | Sí | Idioma esperado de la respuesta: `es` o `en` |
| `question` o `messages` | Sí | La pregunta, o la conversación completa terminada en un mensaje del usuario |
| `category` | Recomendado | Agrupa los resultados y cuenta para las metas |
| `expected_answers` | Según el caso | Basta con que aparezca una |
| `forbidden_answers` | Recomendado | Si aparece una, la respuesta es incorrecta. Con ambas listas el caso también sirve para modelos `base` |
| `max_words`, `list_items` | No | Máximo de palabras y cantidad exacta de elementos de una lista |
| `check` | No | `answer`, `abstention`, `language`, `format` o `none`. Si falta, se deduce |
| `context` | No | Texto que el modelo debe leer para responder |
| `input_lang` | No | Idioma de la pregunta, si es distinto al de la respuesta |
| `difficulty` | No | De 1 (fácil) a 3 (difícil) |
| `min_context` | No | Tokens de contexto que necesita. Si el modelo no llega, el caso se omite y se informa |

**Un caso sin ninguna regla no se puntúa solo** y depende de revisión humana. Para comprobar un archivo antes de incluirlo:

```powershell
uv run python scripts/run_benchmark.py cases --extra <archivo.yaml>
```

## 5. Versiones y modelos nuevos

- **Una versión cerrada no se modifica.** Los casos nuevos van en una versión nueva.
- **Solo se compara la calidad con la misma huella.** La huella cambia si cambian los casos, las semillas, la generación o la forma de puntuar, y el script se niega a comparar.
- **`v0` favorece a CIRYN-1:** algunos de sus casos se usaron para ajustarlo (`ADR-014`).
- **`v1`** suma a `v0` los 80 casos públicos de la Fase 18 (`configs/eval/eval_v1_extension.yaml`), que hay que excluir de `dataset_v2`. Cumple las metas del objetivo 3: 100 casos por idioma, 50 de instrucciones y 50 de coherencia.
- **Otro tamaño de CIRYN** (500 M, 1,000 M): no hay que cambiar nada.
- **Un modelo que no sea CIRYN:** se escribe otra clase con los métodos de `ModelAdapter` (`src/ciryn/benchmark/runner.py`). El resto no cambia.

## 6. Suite ciega

Usa el mismo programa con las preguntas privadas. Comprueba el sello SHA-256 y guarda las respuestas solo en `--private-dir`, que tiene que estar fuera del repositorio:

```powershell
uv run python scripts/run_benchmark.py run --axis quality --model <carpeta> --experiment-id <EXP-ID> --blind-suite <suite privada> --seal-metadata configs/eval/blind_eval_v1.yaml --private-dir <carpeta privada>
```

El archivo `<EXP-ID>_responses.json` tiene el formato que lee `scripts/evaluate_blind.py`. En `experiments/` solo quedan las métricas, los identificadores y la huella.

## 7. Cuándo una versión es mejor

**Regla propuesta, `[Pendiente de aprobación del equipo]`:**

- **Modelo que conversa:** el total de aciertos sube más que el margen de error, con 30 casos o más, y ninguna categoría baja más que el suyo.
- **Modelo `base`:** los bits por byte mejoran en algún idioma y no empeoran en el otro. Solo decide si los dos modelos usan el mismo tokenizador.

`compare` la aplica y muestra el resultado.

## 8. En qué se basa

| Afirmación | Resultado | Fuente |
| :--- | :--- | :--- |
| En GPU hay que sincronizar antes de medir el tiempo | **Confirmada** | [PyTorch, CUDA semantics](https://docs.pytorch.org/docs/2.9/notes/cuda.html) |
| Memoria usada y reservada son cosas distintas, y `nvidia-smi` muestra también la que PyTorch retiene | **Confirmada** | [PyTorch, CUDA semantics](https://docs.pytorch.org/docs/2.9/notes/cuda.html) |
| `inference_mode` acelera más que `no_grad` | **Confirmada** | [PyTorch, Autograd mechanics](https://docs.pytorch.org/docs/2.9/notes/autograd.html) |
| TTFT, y TPOT sin contar el primer token | **Confirmada**; no todas las herramientas lo definen igual | [NVIDIA, Metrics](https://docs.nvidia.com/nim/benchmarking/llm/metrics.md) |
| Descartar el calentamiento | **Confirmada** la idea. La fuente pide descartar la primera vuelta; «de 3 a 5» es una convención | [Hoefler y Belli, 2015](https://htor.inf.ethz.ch/publications/img/hoefler-scientific-benchmarking.pdf) |
| Repetir e informar mediana y p95 | **Confirmada** la idea. «De 5 a 10» también es una convención: lo correcto es repetir hasta que el margen sea chico | [Hoefler y Belli, 2015](https://htor.inf.ethz.ch/publications/img/hoefler-scientific-benchmarking.pdf) |
| La perplejidad no se compara entre tokenizadores distintos | **Confirmada** | [EleutherAI, 2024](https://arxiv.org/abs/2405.14782) |
| Fórmula de bits por byte | **Confirmada** | [The Pile, 2020](https://arxiv.org/abs/2101.00027) |
| Los bits por byte comparan cualquier modelo en igualdad de condiciones | **En parte.** También dependen del tokenizador, y menos bits no siempre es un modelo mejor | [Tokenizer Myths, 2026](https://arxiv.org/abs/2611.04215) |
| Ventana deslizante para textos largos | **Confirmada** | [Hugging Face, Perplexity](https://github.com/huggingface/transformers/blob/main/docs/source/en/perplexity.md) |
| A 50 M, MMLU da como el azar | **Confirmada** con Pythia de 70 M: 25.3 % sin ejemplos y 24.7 % con cinco; el azar es 25 % | [Resultados de Pythia](https://github.com/EleutherAI/pythia/tree/main/evals/pythia-v1/pythia-70m) |
| A 50 M, GSM8K da como el azar | **Sin comprobar:** no se encontraron datos de un modelo de ese tamaño | — |

La media de MMLU se calculó sobre las 57 materias publicadas para el paso 143,000. En ese mismo modelo otras pruebas sí dan señal: SciQ 60 % (azar 25 %), ARC-Easy 37 % (azar 25 %) y PIQA 59 % (azar 50 %).

**Herramientas externas,** para más adelante:

- [`lm-evaluation-harness`](https://github.com/EleutherAI/lm-evaluation-harness) (MIT, activa): más de 60 pruebas estándar, también en español (`spanish_bench`). Admite modelos propios con un complemento. Sirve para compararse con modelos públicos.
- [`optimum-benchmark`](https://github.com/huggingface/optimum-benchmark) (Apache 2.0, activa): velocidad, memoria y energía. Sirve para comparar motores o cuantizaciones.

## 9. Limitaciones

- Con 100 casos el margen es de unos ±10 puntos y con 200, de ±7. Las categorías con menos de 30 casos solo orientan.
- La velocidad varía entre corridas. En una laptop y sin otros programas, tres mediciones de CIRYN-1 dieron entre 97 y 120 tok/s con 128 tokens de entrada, y entre 88 y 118 con 384. Antes de sacar una conclusión hay que repetir la medición.
- El Eje A usa generación voraz y un texto sintético. La velocidad con los filtros de la aplicación se informa aparte.
- La repetición en conversación sale baja porque la generación usa un filtro. Las frases para continuar se generan sin ese filtro.
- No evalúa el Mini-RAG: mide solo el modelo. El `85.0 %` publicado de `v1.1.0-beta` es con Mini-RAG; el valor comparable es el `50.0 %` sin él (`EXP-15-EVAL-V1_1-FINAL`).
- `expected_answers` acepta la respuesta si aparece en cualquier parte del texto. Una frase sin sentido puede contar como acierto si contiene la palabra buscada.
- La elección entre opciones necesita casos con `forbidden_answers`: en `v1` los tienen 60 de los 80 casos nuevos y ninguno de los históricos.
- Los casos de `v1` son de dificultad 1 y 2. Un modelo más grande puede resolverlos casi todos; la próxima versión debería sumar casos difíciles.
- Los bits por byte necesitan textos que el modelo no haya visto: los `test_*.bin` de `dataset_v1` o de `dataset_v2`.
- `--device cuda` todavía no se probó en una GPU, y no mide consumo de energía.
- Un modelo `base` y uno `chat` no se comparan entre sí.
