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
- **Pruebas posteriores:** pendientes: entrenar `EXP-20-SFT-V3-003` y `EXP-20-SFT-V3-002`, compararlos por sus respuestas en `val_sft_dev` y evaluar la 003 con los umbrales del criterio 5.
- **Estado:** **Abierta.** `EXP-20-SFT-V3-001` y su release se conservan sin cambios para comparar.
