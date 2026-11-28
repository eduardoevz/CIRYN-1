# PLAN DE IMPLEMENTACIÓN — FASE 07: EVALUACIÓN DEL MODELO BASE
## CIRYN-1 — `Fases de implementacion/07_Evaluacion/`

- **Estado:** Plan preliminar elaborado en Fase 0 (NO iniciar sin aprobación humana — Regla 5 y Regla 20)

---

## 1. Identificación y Nombre de la Fase
**FASE 07 — Evaluación Lingüística, Multilingüe y Técnica del Modelo Base (Puerta CIRYN-1 Alpha).**

## 2. Objetivo General
Implementar un sistema de evaluación objetiva y reproducible para medir la calidad lingüística, el equilibrio español/inglés, los modos de fallo y el rendimiento técnico real del modelo preentrenado en Fase 06, determinando con evidencia si cumple los criterios técnicos de **CIRYN-1 Alpha** y si está listo para SFT.

## 3. Objetivos Específicos
1. Implementar `src/ciryn/evaluation/` para calcular Cross-Entropy y Perplejidad ($\text{PPL}$) sobre conjuntos `test_es` y `test_en` estrictamente no vistos.
2. Evaluar métricas de degeneración/calidad de texto generado (`rep-2`, `rep-3`, `rep-4`, `distinct-1`, `distinct-2`) sobre prompts fijos bilingües.
3. Realizar análisis de brecha multilingüe ($\Delta\text{PPL}$ entre ES y EN) y diagnóstico de errores frecuentes.
4. Ejecutar benchmarks técnicos completos en la laptop real (RAM RSS, CPU%, tiempo de carga, tokens/s, tamaño de checkpoint, estabilidad).
5. Producir `PROTOCOLO_EVALUACION.md` (#11), el borrador inicial de `MODEL_CARD_CIRYN_1.md` (#18) y la recomendación Go/No-Go para Fase 08 y etiqueta Alpha (Regla 17).

## 4. Alcance
- **Obligatorio:** Paquete `ciryn.evaluation`, scripts reproducibles de evaluación, evaluación cuantitativa y cualitativa de los hitos de Fase 06 (comparando evolución entre hitos 50M / 100M / 212M), protocolo de evaluación (#11), borrador Model Card (#18) y pruebas unitarias de métricas.
- **Opcional:** Comparación de perplejidad contra un baseline trivial (modelo n-grama o inicialización aleatoria) para cuantificar la ganancia real de aprendizaje.
- **Fuera de alcance:** Entrenar SFT (Fase 08) o evaluar capacidades conversacionales avanzadas que aún no se han entrenado (no confundir pretraining con capacidad conversacional, Regla 16).

## 5. Actividades, 6. Tareas y 7. Subtareas
- **Act. 7.1 — Implementación de métricas de evaluación (Obligatoria)**
  - **T7.1.1:** Implementar `perplexity.py` (evaluación determinista por ventanas deslizantes o bloques sin solapamiento sobre `test_es.bin` y `test_en.bin`).
  - **T7.1.2:** Implementar `generation_metrics.py` (`rep-n`, `distinct-n`, longitud media, idioma detectado de la continuación).
  - **T7.1.3:** Implementar `tech_bench.py` (medición de RAM RSS, tiempo de carga `.safetensors`, velocidad de forward/generación y tamaño de artefactos).
- **Act. 7.2 — Pruebas del módulo de evaluación (Obligatoria)**
  - **T7.2.1:** Crear `tests/test_evaluation.py` validando cálculo exacto de PPL sobre logits sintéticos conocidos (`loss = ln(V)` para distribución uniforme) y cálculo exacto de `rep-n`/`distinct-n`.
- **Act. 7.3 — Ejecución de evaluación de hitos de Fase 06 (Obligatoria)**
  - **T7.3.1:** Evaluar checkpoints de hitos (p. ej. 50M, 100M y final) registrando experimento `EXP-07-EVAL-BASE-001`.
  - **T7.3.2:** Documentar 20 muestras generadas sin editar (10 ES + 10 EN) con análisis honesto de aciertos, repeticiones y limitaciones.
- **Act. 7.4 — Documentación y veredicto Alpha (Obligatoria)**
  - **T7.4.1:** Redactar `PROTOCOLO_EVALUACION.md` (#11), `REPORTE_EVALUACION_BASE.md`, borrador de `MODEL_CARD_CIRYN_1.md` (#18) e `INFORME_CIERRE_FASE_07.md`.
  - **T7.4.2:** Verificar los 4 criterios de **CIRYN-1 Alpha** (Sección 30.1 del Plan Maestro) y emitir dictamen Go/No-Go para Fase 08.

## 8. Dependencias
- Cierre y aprobación de **Fase 06** (checkpoint base `.safetensors` y splits `test_es.bin`/`test_en.bin` de Fase 03).

## 9. Orden de Ejecución
`Act. 7.1 (Módulo eval) → Act. 7.2 (Tests métricas) → Act. 7.3 (Ejecución sobre checkpoints) → Act. 7.4 (Reportes, dictamen Alpha y cierre Regla 19)`.

## 10. Tecnologías y Herramientas
PyTorch CPU (`torch.no_grad`), `safetensors`, `numpy`, `fast-langdetect` / `lingua-language-detector`, `psutil`, `pytest`.

## 11. Archivos y Módulos Involucrados
`configs/eval/base_eval.yaml`, `src/ciryn/evaluation/perplexity.py`, `src/ciryn/evaluation/generation_metrics.py`, `src/ciryn/evaluation/tech_bench.py`, `scripts/evaluate_base.py`, `tests/test_evaluation.py`, `Documentacion/05_Evaluacion/PROTOCOLO_EVALUACION.md`, `Documentacion/05_Evaluacion/REPORTE_EVALUACION_BASE.md`, `Documentacion/10_Versiones_y_Cambios/MODEL_CARD_CIRYN_1.md`.

## 12. Estrategia de Implementación
Separar estrictamente la lógica de cálculo de métricas (testeable con tensores sintéticos) del script de ejecución sobre checkpoints reales. Registrar siempre las muestras sin seleccionar solo las mejores (*no cherry-picking*, Regla 16).

## 13. Pruebas Previstas
Tests unitarios de PPL matemática exacta, `rep-n`, `distinct-n`, verificación de modo `model.eval()` (sin dropout ni actualización de gradientes) y verificación de reproducibilidad con semilla fija.

## 14. Criterios de Aceptación
1. `tests/test_evaluation.py` 100% aprobado.
2. Reporte cuantitativo completo publicado con PPL separada en `test_es` y `test_en`, métricas de repetición, 20 muestras crudas analizadas y benchmarks técnicos medidos.
3. Dictamen técnico documentado sobre cumplimiento de criterios **CIRYN-1 Alpha** y viabilidad de pasar a SFT.
4. `PROTOCOLO_EVALUACION.md` y borrador de `MODEL_CARD_CIRYN_1.md` completos y sincronizados.

## 15. Riesgos
- **R7.1:** Brecha severa de PPL entre español e inglés por desbalance no detectado.
- **R7.2:** El modelo base presenta colapso repetitivo severo o pérdida demasiado alta para beneficiarse de SFT.

## 16. Plan de Contingencia
- **Ante R7.1:** Documentar causa raíz y planificar iteración correctiva de datos/entrenamiento (nuevo `EXP-ID`) antes de SFT si el español quedó severamente degradado.
- **Ante R7.2:** Recomendar al humano ampliar pasos de pretraining o revisar calidad del corpus en lugar de forzar un SFT improductivo (Regla 16).

## 17. Entregables
Paquete `ciryn.evaluation`, `scripts/evaluate_base.py`, `tests/test_evaluation.py`, `experiments/EXP-07-.../`, `PROTOCOLO_EVALUACION.md`, `REPORTE_EVALUACION_BASE.md`, borrador `MODEL_CARD_CIRYN_1.md` e informe de cierre.

## 18. Condiciones para Considerar Terminada la Fase
Cumplimiento de los 13 pasos de la **Regla 19**, verificación de criterios Alpha y **aprobación humana explícita** para iniciar Fase 08 (SFT).
