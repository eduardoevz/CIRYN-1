# PLAN DE IMPLEMENTACIÓN — FASE 11: CIRYN-1 BETA
## CIRYN-1 — `Fases de implementacion/11_CIRYN_1_Beta/`

- **Estado:** Plan preliminar elaborado en Fase 0 (NO iniciar sin aprobación humana — Regla 5 y Regla 20)

---

## 1. Identificación y Nombre de la Fase
**FASE 11 — Integración Final, Auditoría Integral, Model Card y Liberación de `CIRYN-1 Beta`.**

## 2. Objetivo General
Integrar y auditar de extremo a extremo todos los componentes del ecosistema CIRYN-1 (tokenizador, datos reproducibles, modelo entrenado desde cero + SFT, inferencia CLI/API, aplicación web y los 20 documentos obligatorios), verificar el cumplimiento objetivo de todos los criterios de **CIRYN-1 Beta** (Regla 17) y emitir la primera versión experimental formal `v1.0.0-beta`.

## 3. Objetivos Específicos
1. Ejecutar la suite completa de pruebas automatizadas del repositorio (regresión integral desde tokenizador hasta API/UI).
2. Ejecutar la evaluación final consolidada de `CIRYN-1 Beta` (lingüística ES/EN, conversacional `CIRYN-Eval-Chat-v1` y técnica de estabilidad/recursos).
3. Completar y auditar los **20 documentos técnicos obligatorios**, especialmente la **Model Card final de CIRYN-1** (#18) con resultados reales, riesgos, sesgos y limitaciones honestas.
4. Ejecutar auditoría final de licencias (Regla 11), seguridad del repositorio (Regla 12) y verificación de copias de seguridad externas (Regla 18).
5. Etiquetar formalmente la versión `v1.0.0-beta` en Git y GitHub (solo si todos los criterios técnicos Beta se cumplen) y elaborar la hoja de ruta de evolución hacia CIRYN-2 / escalamiento en GPU.

## 4. Alcance
- **Obligatorio:** Pruebas de integración/regresión completa, evaluación final consolidada, auditoría de los 20 documentos, auditoría de licencias/seguridad/backups, `MODEL_CARD_CIRYN_1.md` final, `CHANGELOG_Y_VERSIONADO.md` actualizado, etiquetado `v1.0.0-beta` y reporte ejecutivo final.
- **Opcional:** Empaquetado de un script lanzador local único (`scripts/start_ciryn.ps1`) para iniciar backend + frontend localmente con un solo comando.
- **Fuera de alcance:** Añadir nuevas funcionalidades arquitectónicas no probadas, reentrenar un nuevo modelo de mayor escala dentro de esta fase o declarar la versión como "producción estable".

## 5. Actividades, 6. Tareas y 7. Subtareas
- **Act. 11.1 — Verificación integral de calidad y pruebas (Obligatoria)**
  - **T11.1.1:** Ejecutar toda la suite `pytest`, `ruff`, `mypy` y build del frontend sobre una instalación limpia verificada contra `MANUAL_INSTALACION.md`.
  - **T11.1.2:** Ejecutar prueba de extremo a extremo: arranque limpio → verificación `/health` y `/model/info` → conversación bilingüe multi-turno en UI → comprobación de RAM y logs.
- **Act. 11.2 — Evaluación final consolidada y Model Card (Obligatoria)**
  - **T11.2.1:** Consolidar métricas definitivas de `CIRYN-1-small-v1.0.0-beta` (`EXP-11-EVAL-BETA-FINAL`): PPL ES/EN, repetición, `CIRYN-Eval-Chat-v1` (8 categorías), TTFT, tok/s, RAM pico y tamaño de artefactos.
  - **T11.2.2:** Publicar `Documentacion/10_Versiones_y_Cambios/MODEL_CARD_CIRYN_1.md` (#18) con transparencia total sobre arquitectura, entrenamiento desde cero, datos/licencias, métricas reales, casos de fallo y limitaciones.
- **Act. 11.3 — Auditoría documental, legal, de seguridad y backups (Obligatoria)**
  - **T11.3.1:** Auditar que los 20 documentos obligatorios de la Sección 18 existen, están actualizados y no contienen afirmaciones sin evidencia (Regla 16).
  - **T11.3.2:** Auditar historial Git y árbol de trabajo confirmando 0 secretos, 0 credenciales y 0 binarios prohibidos (Regla 12).
  - **T11.3.3:** Verificar físicamente la legibilidad y checksum SHA-256 de las copias de respaldo externas de checkpoints y manifiestos (Regla 18).
- **Act. 11.4 — Liberación formal Beta y cierre del proyecto (Obligatoria)**
  - **T11.4.1:** Verificar lista de criterios Beta (Sección 30.2 del Plan Maestro). Si alguno falla, NO asignar etiqueta Beta y documentar estado exacto (Regla 17).
  - **T11.4.2:** Actualizar `CHANGELOG_Y_VERSIONADO.md`, crear tag Git anotado `v1.0.0-beta` tras aprobación humana, sincronizar con GitHub y entregar `INFORME_CIERRE_FASE_11.md` + recomendaciones para CIRYN-2 / GPU.

## 8. Dependencias
- Cierre y aprobación de todas las fases previas (**Fases 00 a 10**).

## 9. Orden de Ejecución
`Act. 11.1 (QA integral) → Act. 11.2 (Eval final y Model Card) → Act. 11.3 (Auditoría docs/licencias/seguridad/backups) → Act. 11.4 (Verificación Beta, tag y cierre Regla 19)`.

## 10. Tecnologías y Herramientas
`pytest`, `ruff`, `mypy`, `npm run build`, herramientas de verificación SHA-256, Git/GitHub, sistema de evaluación CIRYN-1.

## 11. Archivos y Módulos Involucrados
Todos los módulos de `src/ciryn/`, `frontend/`, `tests/`, `configs/` y el árbol completo de `Documentacion/`, en especial `MODEL_CARD_CIRYN_1.md`, `CHANGELOG_Y_VERSIONADO.md`, `README.md` e `INFORME_CIERRE_FASE_11.md`.

## 12. Estrategia de Implementación
Enfoque estrictamente de auditoría, verificación y consolidación (*feature freeze*). Si se descubre un defecto bloqueante, se registra como incidencia en `07_Registro_de_Incidencias/`, se corrige con commit atómico `fix:` y se re-ejecuta la suite completa.

## 13. Pruebas Previstas
- Regresión completa del repositorio (`pytest` 100% verde).
- Reproducción limpia de instalación siguiendo `MANUAL_INSTALACION.md`.
- Prueba E2E completa (API + UI + 100 generaciones + métricas medidas).
- Auditoría de integridad de backups externos (SHA-256) y escaneo de secretos en Git.

## 14. Criterios de Aceptación
1. Cumplimiento verificado del 100% de criterios de **CIRYN-1 Beta** (Sección 30.2 del Plan Maestro).
2. 0 errores bloqueantes abiertos; pendientes no bloqueantes documentados explícitamente.
3. Los 20 documentos obligatorios completos y coherentes entre sí.
4. Auditoría de licencias, seguridad y backups aprobada con evidencia.
5. Sincronización completa con GitHub verificada y aprobación humana final.

## 15. Riesgos
- **R11.1:** Descubrir discrepancias entre métricas documentadas en fases anteriores y la evaluación integrada final.
- **R11.2:** Detectar un archivo sensible o artefacto pesado rastreado accidentalmente en el historial Git.
- **R11.3:** Expectativas desalineadas respecto a lo que un modelo de 10.62M parámetros puede responder.

## 16. Plan de Contingencia
- **Ante R11.1:** Corregir la causa técnica o re-ejecutar la medición; prevalece siempre el dato real verificado (Regla 16).
- **Ante R11.2:** Detener inmediatamente el push, registrar incidencia crítica y seguir protocolo seguro con autorización humana (Regla 12).
- **Ante R11.3:** Dejar documentadas con precisión las capacidades reales medidas y presentar el plan cuantitativo de escalamiento hacia `CIRYN-1-Exp` (42M) / `CIRYN-1-Scale` (113M+) en GPU.

## 17. Entregables
Sistema integrado `CIRYN-1 v1.0.0-beta`, reporte final de evaluación consolidada, `MODEL_CARD_CIRYN_1.md` definitiva, los 20 documentos obligatorios completos, respaldos externos verificados, `CHANGELOG_Y_VERSIONADO.md`, tag `v1.0.0-beta` (tras aprobación) e `INFORME_CIERRE_FASE_11.md`.

## 18. Condiciones para Considerar Terminada la Fase
Cumplimiento íntegro de los 13 pasos de la **Regla 19**, validación positiva de los criterios técnicos de **CIRYN-1 Beta** (Regla 17) y **aprobación humana final de liberación**.
