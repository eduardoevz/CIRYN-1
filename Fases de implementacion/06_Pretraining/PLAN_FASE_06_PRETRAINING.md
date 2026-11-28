# PLAN DE IMPLEMENTACIÓN — FASE 06: PRETRAINING AUTOREGRESIVO
## CIRYN-1 — `Fases de implementacion/06_Pretraining/`

- **Estado:** Plan preliminar elaborado en Fase 0 (NO iniciar sin aprobación humana — Regla 5 y Regla 20)

---

## 1. Identificación y Nombre de la Fase
**FASE 06 — Pretraining Autoregresivo Bilingüe de CIRYN-1 desde Pesos Aleatorios.**

## 2. Objetivo General
Ejecutar el pretraining completo desde pesos aleatorios del perfil aprobado (`CIRYN-1-Small`, 10.62M) sobre `dataset_v1` (55% ES / 45% EN) mediante sesiones controladas y reanudables en CPU, logrando convergencia estable y checkpoints verificados con respaldo externo.

## 3. Objetivos Específicos
1. Congelar la configuración definitiva `configs/train/pretrain_small_v1.yaml` calibrada con los benchmarks reales de la Fase 05.
2. Ejecutar el pretraining progresivamente en hitos verificables: Hito 1 (**50M tokens**), Hito 2 (**100M tokens**, candidato mínimo Alpha) y Hito 3 (**~212M tokens**, régimen Chinchilla $20N$).
3. Monitorear continuamente `train_loss`, `val_es`, `val_en`, norma de gradientes, tokens/s y RAM RSS en cada sesión.
4. Ejecutar respaldo externo verificado (Regla 18) de cada checkpoint de hito.
5. Exportar el checkpoint base limpio en `.safetensors` (`CIRYN-1-small-v0.5.0-pretrain`) listo para evaluación exhaustiva en Fase 07.

## 4. Alcance
- **Obligatorio:** Ejecución controlada por sesiones de `EXP-06-PRETRAIN-SMALL-001`, bitácora de sesiones y métricas, checkpoints de hitos + respaldo externo, actualización de `REGISTRO_EXPERIMENTOS.md` y `MANUAL_ENTRENAMIENTO.md`.
- **Opcional:** Si los benchmarks de Fase 05 demuestran holgura o se aprueba hardware adicional, ejecutar corrida exploratoria adicional de `CIRYN-1-Plus` (18.88M) bajo un `EXP-ID` separado.
- **Fuera de alcance:** Ajuste conversacional SFT (Fase 08), inferencia web/API (Fases 9–10) o modificar silenciosamente hiperparámetros de una corrida en curso (prohibido por Regla 9).

## 5. Actividades, 6. Tareas y 7. Subtareas
- **Act. 6.1 — Preparación y congelación del experimento (Obligatoria)**
  - **T6.1.1:** Crear `configs/train/pretrain_small_v1.yaml` con hiperparámetros fijados tras Fase 05 y calendario de sesiones (p. ej. bloques de 2–4 horas).
  - **T6.1.2:** Verificar espacio libre en disco (>20 GB), destino de respaldo externo operativo y cierre de procesos consumidores de RAM.
- **Act. 6.2 — Ejecución progresiva por hitos reanudables (Obligatoria)**
  - **T6.2.1:** Ejecutar sesiones hasta Hito 1 (50M tokens); verificar tendencia de `val_es`/`val_en` y muestras cualitativas tempranas.
  - **T6.2.2:** Continuar reanudando desde checkpoint hasta Hito 2 (100M tokens); respaldar checkpoint en medio externo (Regla 18).
  - **T6.2.3:** Continuar hasta Hito 3 (~212M tokens o criterio de convergencia/early stopping aprobado); respaldar checkpoint final.
- **Act. 6.3 — Verificación de artefactos y cierre (Obligatoria)**
  - **T6.3.1:** Validar integridad SHA-256 de `model.safetensors` y `trainer_state.pt` del mejor checkpoint por `val_loss`.
  - **T6.3.2:** Consolidar curvas de entrenamiento, incidencias térmicas/operativas (Regla 15) e `INFORME_CIERRE_FASE_06.md`.

## 8. Dependencias
- Cierre y aprobación de **Fase 05** (motor validado, benchmark real de `Small`, pronóstico de tiempo aceptado por el humano).
- Destino de respaldo externo de checkpoints habilitado (Regla 18).

## 9. Orden de Ejecución
`Act. 6.1 (Congelar config y pre-checks) → Act. 6.2 (Hito 1 → Hito 2 → Hito 3 con backups) → Act. 6.3 (Verificación SHA-256 y cierre Regla 19)`.

## 10. Tecnologías y Herramientas
`scripts/train.py`, PyTorch CPU, `safetensors`, `psutil`, herramientas de verificación SHA-256, medio externo de backup.

## 11. Archivos y Módulos Involucrados
`configs/train/pretrain_small_v1.yaml`, `experiments/EXP-06-.../*`, `checkpoints/pretrain_small_v1/*` (gitignored), `Documentacion/06_Registro_de_Experimentos/REGISTRO_EXPERIMENTOS.md`, `Documentacion/07_Registro_de_Incidencias/`, `Documentacion/09_Informes_de_Fases/INFORME_CIERRE_FASE_06.md`.

## 12. Estrategia de Implementación
Disciplina estricta de sesiones cortas/medias (2–4 h) con `--max-session-minutes` o `--max-session-steps`, pausas de enfriamiento para la laptop, verificación de integridad al final de cada sesión y respaldo externo en cada hito principal. Cualquier anomalía (spike de pérdida, NaN, throttling severo) se registra inmediatamente en `07_Registro_de_Incidencias/`.

## 13. Pruebas Previstas
- Validación periódica automática sobre `val_es.bin` y `val_en.bin` cada $N$ pasos.
- Verificación de integridad SHA-256 de todos los checkpoints de hito.
- Prueba de carga limpia del checkpoint final `.safetensors` en modo evaluación sin errores.

## 14. Criterios de Aceptación
1. Entrenamiento genuino desde pesos aleatorios completado hasta al menos el objetivo aprobado (100M mínimo; 212M objetivo) sin NaN ni corrupción de checkpoints.
2. Descenso sostenido, medido y documentado de `train_loss`, `val_es` y `val_en`.
3. Mejor checkpoint exportado en `.safetensors` con hash verificado y **copia de respaldo externa confirmada** (Regla 18).
4. Experimento registrado con todos los campos de la Regla 9 e informe de cierre sincronizado en GitHub (sin subir pesos al repositorio, Regla 12).

## 15. Riesgos
- **R6.1:** Sobrecalentamiento o caída de frecuencia sostenida por sesiones excesivamente largas.
- **R6.2:** Picos de pérdida (loss spikes) o estancamiento prematuro de la curva de validación.
- **R6.3:** Interrupción eléctrica o reinicio automático de Windows Update durante una sesión.

## 16. Plan de Contingencia
- **Ante R6.1:** Reducir `torch.set_num_threads` de 4 a 3, acortar sesiones a 2 horas y garantizar ventilación del portátil.
- **Ante R6.2:** Retroceder al último checkpoint sano anterior al spike, documentar incidencia (Regla 15) y abrir un nuevo `EXP-ID` si se ajusta el learning rate.
- **Ante R6.3:** Guardado atómico cada 30–45 minutos limita la pérdida máxima de progreso a menos de una hora y protege contra archivos truncados.

## 17. Entregables
Checkpoints de hitos locales + respaldo externo verificado, `experiments/EXP-06-.../` (metadatos, curvas y métricas ligeras versionadas), `REGISTRO_EXPERIMENTOS.md` actualizado e `INFORME_CIERRE_FASE_06.md`.

## 18. Condiciones para Considerar Terminada la Fase
Cumplimiento de los 13 pasos de la **Regla 19**, verificación de backup externo y **aprobación humana explícita** para avanzar a Fase 07 (Evaluación).
