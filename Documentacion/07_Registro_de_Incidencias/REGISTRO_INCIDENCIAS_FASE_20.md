# REGISTRO DE INCIDENCIAS — FASE 20 (SFT V3 Y ENDURECIMIENTO DEL RAG)
## CIRYN-1 — `Documentacion/07_Registro_de_Incidencias/`

Registro auditable conforme a la **Regla 15** del Reglamento General de Desarrollo. Ninguna incidencia resuelta se oculta ni se elimina.

---

## INC-031: El SFT v3 copia una oración del contexto sin usar la pregunta
- **Fecha:** 2026-12-29
- **Contexto:** Diagnóstico preliminar de Owen sobre `CIRYN-1-Base-50M-v0.2.0-sft` (`EXP-20-SFT-V3-001`, entrenado con `sft_v3`). **No es la evaluación oficial del criterio 5** y no tiene artefacto en el repositorio.
- **Gravedad:** Alta. El release no es apto para usarse: con menos de `50 %` de abstención, el criterio 5 pide ajustar y reentrenar.
- **Síntomas:** con contexto, el modelo responde "Según el contexto:" y copia una oración, aunque no conteste la pregunta.

| Medición preliminar | Resultado |
| :--- | ---: |
| Abstención en `val_sft_dev` | `0/80` |
| Abstención en ejemplos de entrenamiento | `2/140` |
| Abstención en la suite fácil de la Fase 14 | `0/10` |
| Lectura con contexto, ES | `24/80` |
| Lectura con contexto, EN | `26/80` |

- **Comprobación aparte (Claude Code, en la PC de Hernán, 2026-12-29):** en CPU y sin muestreo, el release se abstuvo en `0/80` casos de `val_sft_dev` y las `80` respuestas empezaron por "Según el contexto" o "Based on the context". Tampoco es oficial. Las demás cifras no se repitieron.
- **Causa raíz:** atajo de copia aprendido de `sft_v3`. Se deduce de los datos; falta confirmarla con `EXP-20-SFT-V3-002` y `EXP-20-SFT-V3-003`.
  - Había pocas abstenciones frente a extractivas: `1:3.9` en filas y `1:10.2` en tokens supervisados.
  - Las extractivas empezaban siempre con el mismo prefijo por idioma y las abstenciones usaban varias plantillas, así que copiar era lo más fácil de aprender.
  - Aparte de la copia, las fichas de identidad solo se repetían `3` veces, y el modelo falla a veces en "¿Quién eres?" (causa inferida).
- **Solución aplicada:** corpus `sft_v3_1` (`EXP-20-SFT-DATA-002`, commit `4fe3180`), con pares contrastivos (el contexto de un pasaje con la pregunta de otro), una sola frase de abstención por idioma, sin conversaciones de `train` que mencionen a Open Assistant e identidad con factor `8`. Falta entrenar `EXP-20-SFT-V3-003` (`sft_v3_1` con la configuración nueva) y después `EXP-20-SFT-V3-002` (`sft_v3` con esa misma configuración, solo como control), para separar el efecto de los datos del de los hiperparámetros.
- **Archivos afectados:** `scripts/prepare_sft_v3_1.py`, `configs/sft/sft_base_50m_v3_1.yaml`, `configs/sft/sft_v3_1_excluded_pairs.txt`, `configs/sft/sft_v3_1_excluded_rows.txt`, `tests/test_prepare_sft_v3_1.py`.
- **Pruebas posteriores:**
  1. **Corridas `EXP-20-SFT-V3-003` (`sft_v3_1`, `879` pasos) y `EXP-20-SFT-V3-002` (`sft_v3`, `795` pasos, solo control por `7` filas que comparten texto con `val_sft_dev`):** completadas en Kaggle (`6d987b5`, 1× T4, FP32, deriva `+0.099` y `+0.097`). **Ninguna sirve como candidata.**
  2. **Medición final en `val_sft_dev`** (`hernanjirontorres/exp-20-sft-v3-medicion-final`, greedy, `max_new_tokens=128`, **no es la evaluación oficial del criterio 5 ni usa `CIRYN-Eval-Blind-v1`**; `001` medida en CPU):

| Experimento y checkpoint | Abstención (`/80`, ES / EN) | Copias (`/80`) | Lectura (`/160`, ES / EN) | Rechazos con respuesta (`/160`, ES / EN) |
| :--- | :---: | :---: | :---: | :---: |
| `001` release (`v0.2.0-sft`, paso `530`, CPU) | `0/80` | `80` | `48/160` | `1/160` |
| `002` release (`v0.2.1-sft`, paso `660`, control) | `1/80` (`0/40`, `1/40`) | `79` | `47/160` (`26/80`, `21/80`) | `0/160` (`0/80`, `0/80`) |
| `002` final (paso `795`, control) | `2/80` (`0/40`, `2/40`) | `78` | `42/160` (`22/80`, `20/80`) | `1/160` (`0/80`, `1/80`) |
| `003` release (`v0.2.2-sft`, paso `292`) | `4/80` (`0/40`, `4/40`) | `76` | `41/160` (`22/80`, `19/80`) | `3/160` (`0/80`, `3/80`) |
| `003` final (paso `879`) | `25/80` (`11/40`, `14/40`) | `55` | `40/160` (`21/80`, `19/80`) | `29/160` (`14/80`, `15/80`) |
| **Umbrales criterio 5** | **`≥ 60 %` (`≥ 48/80`)** | – | **`≥ 70 %` (`≥ 112/160`)** | **`< 10 %` (`< 16/160`)** |

  - **Hallazgos de la medición final:** la subida de abstención vino de los datos de `sft_v3_1` (`002` final `2/80` vs `003` final `25/80` con la misma receta), pero con poco entrenamiento tampoco bastó (`003` paso `292`: `4/80`). Exportar por `best_step` (menor pérdida en `val_sft_dev`) eligió mal en `003` (paso `292` en vez de `879`) porque `val_sft_dev` conserva `6` frases de abstención por idioma frente a la única frase de `sft_v3_1`. La lectura no mejoró en ningún modelo (`40–48/160`) y `003` final disparó los rechazos indebidos a `29/160` (`18 %`).
  3. **Muestra de `train` de `sft_v3_1` en `003` paso `879` (CPU, diagnóstico no oficial):**
     - Abstención: **`190/240` (`79 %`) en `train`** contra `25/80` (`31 %`) en `val_sft_dev` (aprende los ejemplos de entrenamiento pero no generaliza).
     - Lectura: **`58/120` (`48 %`) en `train`** contra `40/160` (`25 %`) en `val_sft_dev` (con contextos unidos `21/60` en `train`).
  4. **Probe A/B de orden del prompt (`EXP-20-SFT-PROBE-ORDEN`, `owensang/exp-20-sft-probe-orden`, commit `6d987b5`, `250` pasos/variante sobre `4,000` ejemplos estratificados de `sft_v3_1`, greedy `max_new_tokens=128`, no oficial, sin suite ciega):**
     - **A** (contexto antes de la pregunta): abstención `16/80` (ES `0/40`, EN `16/40`), copias `64/80`, lectura `31/160` (ES `18/80`, EN `13/80`), rechazos con respuesta `32/160` (todos EN).
     - **B** (pregunta también antes del contexto): abstención `9/80` (ES `0/40`, EN `9/40`), copias `71/80`, lectura `36/160` (ES `18/80`, EN `18/80`), rechazos con respuesta `9/160` (todos EN).
     - **Veredicto:** sin diferencia clara. En EN, A rechaza `~40 %` con y sin respuesta (no discrimina); ninguna variante se abstiene en ES (`0/40`); la copia sigue dominando. **El orden del prompt no es la causa principal y se descarta para la `004`.**
   5. **Probe A/B de pares del mismo pasaje (`EXP-20-SFT-PROBE-PARES`, `owensang/exp-20-sft-probe-pares`, commit `6d987b5`, `250` pasos/variante sobre `4,000` ejemplos, de los cuales `1,000` son nuevos de SQuAD v2; greedy `max_new_tokens=128`, no oficial, sin suite ciega):**
      - **A** (abstenciones nuevas con contexto no relacionado): abstención `11/80` (ES `1/40`, EN `10/40`), copias `69/80`, lectura `49/160` (ES `23/80`, EN `26/80`), rechazos con respuesta `6/160` (todos EN).
      - **B** (abstenciones nuevas con su mismo pasaje): abstención `8/80` (ES `0/40`, EN `8/40`), copias `71/80`, lectura `42/160` (ES `22/80`, EN `20/80`), rechazos con respuesta `13/160` (todos EN).
      - **Veredicto:** sin diferencia clara (B − A: lectura `−7`, abstención `−3`, rechazos `+7`). Resultado **no concluyente**, no una refutación: ninguna variante se abstiene de forma significativa en `250` pasos (en español, A `1/40` y B `0/40`), y `EXP-20-SFT-V3-003` necesitó `879` pasos para llegar a `25/80`. **La hipótesis de los pares del mismo pasaje no queda confirmada ni descartada con esta duración.**
      - **Pista (confundida):** la lectura subió respecto a `EXP-20-SFT-PROBE-ORDEN` (A: `49/160` frente a `31/160`; B: `42/160` frente a `36/160`), posiblemente porque esta muestra agrega `500` ejemplos de `extractive_multi`; como cambiaron `1,000` ejemplos (`500` de lectura y `500` de abstención), el efecto no está aislado.
      - **Siguientes pruebas posibles (por decidir con Hernán y Eduardo):** repetir el mismo probe con entrenamiento completo (`~800` pasos); un probe de peso de la pérdida; y una prueba que aísle el efecto de `extractive_multi`.
   6. **Probe A/B largo de pares del mismo pasaje (`EXP-20-SFT-PROBE-PARES-LARGO`, [`owensang/exp-20-sft-probe-pares-largo`](https://www.kaggle.com/code/owensang/exp-20-sft-probe-pares-largo), commit `6d987b5`, `750` pasos/variante: `6` épocas, calentamiento `45`; mismos datos que la prueba 5; pasos fijos `250/500/750` en `val_sft_dev`, no oficial, sin selección por pérdida de validación, sin suite ciega):**
      - **Paso 250:** **A** abstención `14/80` (ES `8/40`, EN `6/40`), copias `66/80`, lectura `41/160` (ES `20/80`, EN `21/80`), rechazos con respuesta `14/160`; **B** abstención `41/80` (ES `12/40`, EN `29/40`), copias `39/80`, lectura `29/160` (ES `21/80`, EN `8/80`), rechazos con respuesta `68/160`.
      - **Paso 500:** **A** abstención `13/80` (ES `9/40`, EN `4/40`), copias `67/80`, lectura `46/160` (ES `20/80`, EN `26/80`), rechazos con respuesta `11/160`; **B** abstención `6/80` (ES `4/40`, EN `2/40`), copias `74/80`, lectura `46/160` (ES `20/80`, EN `26/80`), rechazos con respuesta `4/160`.
      - **Paso 750:** **A** abstención `10/80` (ES `7/40`, EN `3/40`), copias `70/80`, lectura `44/160` (ES `18/80`, EN `26/80`), rechazos con respuesta `12/160`; **B** abstención `21/80` (ES `8/40`, EN `13/40`), copias `58/80`, lectura `36/160` (ES `18/80`, EN `18/80`), rechazos con respuesta `38/160`.
      - **Veredicto:** **B no gana.** B oscila (abstención `41 → 6 → 21/80` en los pasos `250/500/750`) y en el paso `750` se abstiene en ~`26 %` de las preguntas sin respuesta (`21/80`) frente a ~`24 %` de rechazos indebidos en las que sí tienen respuesta (`38/160`): no discrimina. La separación (abstención en preguntas sin respuesta menos rechazos en preguntas con respuesta) es ≈ `2` puntos en B y ≈ `5` puntos en A (`10/80` = `12.5 %` frente a `12/160` = `7.5 %`). Los datos de pares con distractores parecidos no rompen el atajo del solapamiento de palabras; **se descartan como palanca**. El detector y el criterio amplio dieron resultados idénticos.
   7. **Medición de checkpoints intermedios de `EXP-20-SFT-V3-003` (Hernán, [`hernanjirontorres/exp-20-sft-v3-003-intermedios`](https://www.kaggle.com/code/hernanjirontorres/exp-20-sft-v3-003-intermedios), `val_sft_dev`, no oficial, mismo código y criterios que la medición final):** además del release del paso `292`, se guardaron los checkpoints `584`, `730`, `876` y `879`; los pasos `146` y `438` no existen.
      - **Paso `292` (release):** abstención `4/80`, copias `76/80`, lectura `41/160`, rechazos con respuesta `3/160`.
      - **Paso `584`:** abstención `23/80` (ES `2`, EN `21`), copias `57/80`, lectura `34/160`, rechazos con respuesta `34/160`.
      - **Paso `730`:** abstención `28/80` (ES `11`, EN `17`), copias `52/80`, lectura `42/160`, rechazos con respuesta `34/160`.
      - **Paso `876`:** abstención `22/80` (ES `8`, EN `14`), copias `58/80`, lectura `41/160`, rechazos con respuesta `24/160`.
      - **Paso `879` (final):** abstención `25/80` (ES `11`, EN `14`), copias `55/80`, lectura `40/160`, rechazos con respuesta `29/160`.
      - **Conclusión:** el criterio amplio dio lo mismo que el detector. La abstención se estanca en ~`22–28/80` desde el paso `584`; **elegir otro checkpoint no lo resuelve** (techo ~`30 %`).

- **Auditoría cuantitativa de causas (`H1`–`H6`, 2026-12-30, solo lectura sobre `sft_v3`, `sft_v3_1`, `val_sft_dev`, `medicion_final` e históricos del repo; sin texto de ejemplos ni desgloses prohibidos):**

| Hipótesis | Veredicto | Evidencia medida principal |
| :--- | :---: | :--- |
| **H1.** Los datos de lectura (`train` y `val`) premian el atajo de palabras en común | **CONFIRMADA** | En lectura de `sft_v3_1` (`train`), la oración correcta alcanza el máximo de palabras de contenido compartidas en `83.7 %` (`>0`) / `92.7 %` (`incl. 0`; en contextos de `≥2` oraciones: `82.6 %` / `91.1 %` vs azar `39.0 %`), y `extractive_joined` (`1,197` ej.) facilita aún más el atajo (`85.1 %` / `94.2 %`, distractor medio `0.49` palabras). En `val_sft_dev` (`160` casos): `86.2 %` / `91.2 %` vs azar `34.4 %` (un heurístico puro de palabras en común acierta `78.8 %`, `126/160`). |
| **H2a.** En los fallos de la medición, el modelo elige la oración con más palabras en común | **DESCARTADA** | El modelo ni siquiera logra aplicar el atajo léxico para elegir oración: en copias de `abstention_multi` elige `max_cw` solo `51.9 %–54.1 %` frente a `48.3 %–54.0 %` al azar ajustado por empates (`z = -0.08` a `+0.58` en `003` final y `002`); en lectura copiada acierta la oración gold `37.0 %–41.0 %` vs `33.6 %–34.5 %` al azar (`< 50 %` en `2` oraciones). Predomina el sesgo posicional (`first = 56.7 %` en `003` paso `292`; `last = 50.0 %–54.8 %` en abstención en `003` final y `002` release; `002` y `003` coinciden en la misma oración en `70.6 %–76.0 %`). |
| **H2b.** Abstenciones correctas y rechazos indebidos dependen del solapamiento léxico Q–C | **CONFIRMADA** | En `003` final (`879`): en `abstention_multi` abstiene `83.3 %` (`10/12`) con `0` palabras de contenido compartidas vs `14.3 %` (`7/49`) con `≥2` (`q_cov` `AUC = 0.786, z = +4.08`, más efecto del largo del contexto `AUC = 0.786`). En `extractive_multi` rechaza `50.0 %` (`4/8`) con `0` palabras vs `12.5 %` (`12/96`) con `≥3` (`q_cov` `AUC = 0.721, z = +3.72`; `40.0 %` en `q_cov ≤ 0.4` vs `10.8 %` en `> 0.4`; largo de contexto `AUC = 0.493`). |
| **H3.** La abstención pesa poco en la pérdida por tokens supervisados (`sft_trainer.py`) | **CONFIRMADA** | `accumulation_weights` + `F.cross_entropy` asignan igual peso a cada token supervisado SFT (`20 %` replay fijo). En gradiente simulado (`seed=42`), la abstención contextual pesa solo `3.69 %` del total en `sft_v3` (`4.24 %` del SFT, media `16.05` tok) y `5.67 %` en `sft_v3_1` (`6.80 %` del SFT, media `14.46` tok), frente a `39.21 %` y `37.65 %` de la lectura (media `42.91` tok): razón `10.63×` (`v3`) y `6.64×` (`v3_1`). En `val_sft_dev`, `abstention_multi` pesa solo `8.67 %` de `val_sft_mean_loss`. |
| **H4.** Los `350` pares difíciles de `abstention_contrast` son difíciles para ese atajo | **DESCARTADA** | Aunque tienen media `2.17` palabras compartidas, su cobertura `q_cov` es `0.382` (`30.3 %` ≥ `0.5`) frente a `0.467` (`61.2 %` ≥ `0.5`) en `val/abstention_multi`; solo `27.0 %` comparten todas las entidades de la pregunta (vs `50.0 %` en `val`); `20.3 %` (`71/350`) comparten solo `1` palabra; `21.4 %` se concentran en solo dos entidades de SQuAD v2; `32.3 %` son contextos de `1` sola oración; y se mezclan con `349` pares al azar (`0.07` palabras). |
| **H5a.** El detector de abstención de la medición mide bien | **CONFIRMADA** | `0/960` discrepancias entre `is_abstention_response` y el criterio amplio en `002` y `003`; `65/65` salidas sin prefijo son abstenciones reales; `0/960` copias con abstención oculta. |
| **H5b.** El criterio de lectura de la medición mide bien | **DESCARTADA** | Aplica subcadena normalizada de la oración completa con punto final (`640/640` verificados) porque `val_sft_dev` no guarda `expected_answers`. En `28` casos auditados a mano produce falsos negativos por variaciones mínimas (`5–7` en `003` final, `17–18` en `002`) y algún falso positivo por sufijos que omiten el dato pedido (`2` en `002`). El sesgo máximo es de `+4.4` a `+10.6 pp`: no explica el `25 %–29 %` frente al umbral del `70 %`. |
| **H6.** El límite es la capacidad del modelo (`50M`) y no los datos | **NO VERIFICABLE** | En `10.6M` sí hubo caída fuerte al pasar a `2` oraciones (`EXP-18-BENCH-V1-SMALL`: `90.0 %` en `1` or. → `18.8 %` en `2` or.) y frontera de Pareto en Fase 14 (`abs_con_ctx = 3/6` con `ext = 8/10` en `1` or.). Sin embargo, `50M` tiene `6.58×` pesos no-embedding y mitad de PPL base (`25.05/26.59` vs `47.43/53.58`) y hoy opera cerca del azar por causas ya confirmadas en `H1`/`H2b`/`H3`; el límite de `50M` no puede verificarse sin corregirlas antes. |

- **Propuesta de solución derivada de la auditoría (*propuesta no probada*, pendiente de decisión del equipo — Regla 16):**
  - *Nota:* la parte que proponía anteponer la pregunta al contexto ya se aisló en `EXP-20-SFT-PROBE-ORDEN` y quedó **descartada** como causa principal.
  - *Nota:* la parte de pares del mismo pasaje se probó solo en parte con `EXP-20-SFT-PROBE-PARES` (`250` pasos, `1,000` ejemplos reemplazados) y el resultado no fue concluyente; el conjunto completo de la propuesta sigue **no probado**.
  - *Nota:* con `EXP-20-SFT-PROBE-PARES-LARGO` (`750` pasos), la variante de pares con distractores parecidos no logró discriminar entre preguntas con y sin respuesta; esos datos se descartan como palanca. El conjunto completo de la propuesta sigue **no probado**.
  - **Propuesta principal (no probada):** reconstruir los datos de lectura/abstención con pasajes reales de `2–6` oraciones de `squad-es-v2`, `squad_v2`, `mlqa_es` y `xquad` en proporción `~1:1` (pares del mismo pasaje con respuesta y sin respuesta real `is_impossible`, eliminando `extractive_qa` de 1 oración, `extractive_joined` y `abstention_contrast` al azar), probar respuesta extractiva breve directa (`qa.answer`) + pérdida promediada por ejemplo en `sft_trainer.py`, añadir `expected_answers` a `val_sft_dev` y seleccionar el checkpoint por medición generativa (nunca por `val_sft_mean_loss`), validando antes con un piloto `< 15 min` en `1× T4`.
  - **Alternativa de contingencia (no probada):** si con respuesta breve el modelo alucina spans (como ocurrió en `10.6M`, `INC-021`), mantener copia de oración completa con índices explícitos `[1]..[N]` y refuerzo de peso en los tokens de decisión iniciales, con los mismos datos multi-oración reales y selección por medición generativa.

- **Archivos afectados (actualizado):** `scripts/prepare_sft_v3_1.py`, `scripts/make_probe_orden.py`, `configs/sft/sft_base_50m_v3_1.yaml`, `configs/sft/sft_v3_1_excluded_pairs.txt`, `configs/sft/sft_v3_1_excluded_rows.txt`, `tests/test_prepare_sft_v3_1.py`, `experiments/EXP-20-SFT-V3-002/`, `experiments/EXP-20-SFT-V3-003/`, `experiments/EXP-20-SFT-PROBE-ORDEN-{A,B}/`, `scripts/make_probe_pares.py`, `experiments/EXP-20-SFT-PROBE-PARES-{A,B}/`, `experiments/EXP-20-SFT-PROBE-PARES-LARGO-{A,B}/`.
- **Estado:** **Abierta.** `EXP-20-SFT-V3-001`, `002` y `003` se conservan sin cambios para comparar; ninguna es candidata. Siguiente paso (`EXP-20-SFT-V3-004`) por decidir con Hernán y Eduardo.
