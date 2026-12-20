# PLAN DE IMPLEMENTACIÓN — FASE 21: EVALUACIÓN CIEGA INTEGRAL, INTEGRACIÓN STUDIO, BACKLOG NO BLOQUEANTE Y CERTIFICACIÓN HITO 2 (`v0.2`)
## CIRYN-1 Hito 2 (`CIRYN-1-Base-50M` / `v0.2` en rama `features`) — `Fases de implementacion/21_Evaluacion_Ciega_Integracion_y_Certificacion_v2/`

- **Estado:** **Aprobado por el equipo el 2026-12-19 (acuerdos cerrados `#2 C`, `#11 A+B`, `#15 A`, `#16 A` — Reglas 3, 5, 16, 17 y 20)**
- **Referencia arquitectónica:** [ANEXO_HITO_2_ESCALADO_50M_COLAB.md](../00_Plan_Maestro/ANEXO_HITO_2_ESCALADO_50M_COLAB.md) y `ADR-010` a `ADR-014` ([ADRS_HITO_2_50M_COLAB.md](../../Documentacion/08_Decisiones_Tecnicas/ADRS_HITO_2_50M_COLAB.md))
- **Responsables:** Equipo completo — Owen (evaluación ciega, rúbrica humana y Model Card), Hernán (E2E, verificación física del respaldo triple `#2 C` y release), Francisco (backlog frontend, higiene legal/documental y pruebas multi-OS)
- **Hallazgos cubiertos:** Verificación integral de `Lim 1–13` y `L-01–L-24`, más cierre explícito del **backlog no bloqueante movido fuera de Fase 16**: `Lim 2`/`L-02` (manifiesto RAG único), `Lim 13`/`L-19`/`L-20` (consistencia documental y versiones), `L-05` (rúbrica humana), `L-18` (`LICENSE`/`NOTICE`, rutas personales), `L-22` (límite 32 mensajes frontend), `L-23` (prompts de inicio), `L-24` (confirmación borrado, inspector `< 1280px`, `npm audit`), `G-06`, `G-08`, `G-09`.

---

## 1. Identificación y Nombre de la Fase
**FASE 21 — Evaluación Ciega Integral (`CIRYN-Eval-Blind-v1`), Integración en CLI/API/Studio, Cierre del Backlog No Bloqueante y Certificación del Hito 2.**

## 2. Objetivo General
Ejecutar por única vez la evaluación ciega completa (automática + rúbrica humana) del modelo escalado **`CIRYN-1-Base-50M`** comparándolo honestamente contra la línea base ciega de `CIRYN-1-small-v1.1.0-beta`, integrarlo en CLI/API/Studio verificando inferencia local en **CPU FP32** (y CUDA opcional), cerrar el backlog no bloqueante diferido desde Fase 16 (frontend, `LICENSE`/`NOTICE`, limpieza documental y `npm audit`) y presentar el paquete completo de certificación Hito 2 para aprobación humana.

## 3. Objetivos Específicos
1. Ejecutar **`EXP-21-EVAL-HITO2-FINAL`** sobre la suite ciega congelada **`CIRYN-Eval-Blind-v1`** (verificando integridad del **sellado SHA-256 y custodia de 1 persona `#11 A+B`**, múltiples semillas, intervalos de Wilson al 95 %, evaluador estricto sin `in`, métricas separadas de contenido, idioma, formato, multi-turno 0/4/10, RAG ON/OFF y revisión humana 0–2 puntos) comparando frente a la línea base ciega `EXP-18-BASELINE-BLIND-V1_1` de `v1.1.0-beta`, más PPL `test_es`/`test_en` sobre `CIRYN-Tok-v1` (`16,384`, `#15 A`).
2. Integrar `CIRYN-1-Base-50M` en `configs/infer/`, CLI (`ciryn-chat`), FastAPI (`POST /v1/chat`, `/model/info`) y **CIRYN-1 Studio**, midiendo de forma real la latencia (`TTFT`, `tok/s`), RAM RSS en CPU FP32 (y VRAM si corre en CUDA) sin inventar cifras.
3. Cerrar el **backlog no bloqueante movido fuera del camino crítico de Fase 16** (o publicarlo como parche paralelo sin haber retrasado el entrenamiento en Kaggle):
   - **Frontend (`frontend/`):** limitar historial enviado a `max_messages_per_request = 32` en `CirynApp.tsx` (`L-22`), añadir diálogo de confirmación antes de borrar en `Sidebar.tsx` (`L-24`), iniciar con `inspectorOpen` cerrado en viewports `< 1280px` (`InspectorPanel.tsx`/`storage.ts`, `L-24`), actualizar los prompts sugeridos de `ChatWorkspace.tsx` (`L-23`) validándolos sobre el modelo final, y revisar vulnerabilidades reportadas por `npm audit` (`L-24`).
   - **Higiene legal y de repositorio (`L-18`):** crear `LICENSE` (licencia elegida por el equipo) y `NOTICE` con atribuciones completas de datasets/corpus (`CC BY-SA`, `ODC-By 1.0`, `Apache 2.0`), y depurar rutas personales (`C:\Users\eduem\…`) e identificadores sensibles expuestos en documentos activos (sin alterar informes históricos cerrados si se opta por mantener inmutabilidad, documentando el alcance exacto).
   - **Consistencia documental y de artefactos (`Lim 2`, `Lim 13`, `L-02`, `L-19`, `L-20`):** unificar versiones en `pyproject.toml`, `schema.py`, `base.yaml`, `api/app.py` y `frontend/package.json`; corregir `<|im_end|> (ID = 4)` en `ESPECIFICACION_ENTRENAMIENTO.md`, cifras del `README.md` y encabezados residuales; eliminar o cablear `max_concurrent_generations`; establecer única fuente de verdad para hashes RAG; y reforzar el auditor documental para validar coherencia además de existencia de archivos.
4. Actualizar `MODEL_CARD_CIRYN_1.md` (o Model Card del release Hito 2), `AUDITORIA_FINAL_BETA.md` (o nueva auditoría Hito 2), `CHANGELOG_Y_VERSIONADO.md`, `README.md` y `AGENTS.md`, verificar físicamente los SHA-256 en el **respaldo triple Kaggle + Google Drive + Hugging Face privado (`#2 C`)**, ejecutar auditoría de seguridad Git (`0` secretos/binarios prohibidos) y solicitar aprobación humana final del cierre de **`v0.2` en rama `features`** (Regla 17).

## 4. Alcance
- **Obligatorio:** `EXP-21-EVAL-HITO2-FINAL` (automática + rúbrica humana), integración CLI/API/Studio + pruebas E2E multi-OS, cierre del backlog no bloqueante (frontend `L-22/L-23/L-24`, legal `L-18`, consistencia docs/hashes `Lim 2/Lim 13/L-02/L-19/L-20`), actualización documental completa, verificación física SHA-256 del respaldo triple (`#2 C`), auditoría de seguridad Git e `INFORME_CIERRE_FASE_21.md`.
- **Opcional:** Publicar las correcciones de frontend/legal/docs como PR independiente si Francisco las completa en paralelo durante las Fases 19–20, integrándolas formalmente antes del cierre de Fase 21.
- **Fuera de alcance:** Alterar archivos de las Fases 00–15, sobrescribir releases previos (`v0.5.0-alpha` a `v1.1.0-beta`) o añadir embeddings de terceros al RAG (`ADR-009`).

## 5. Actividades, 6. Tareas y 7. Subtareas
- **Act. 21.1 — Evaluación Ciega Integral `EXP-21-EVAL-HITO2-FINAL` (Obligatoria)**
  - **T21.1.1:** Ejecutar el evaluador estricto sobre `CIRYN-Eval-Blind-v1` (múltiples semillas, Wilson 95 %, RAG OFF y RAG ON, multi-turno 0/4/10) comparando el candidato `CIRYN-1-Base-50M` frente a `EXP-18-BASELINE-BLIND-V1_1` (`v1.1.0-beta`).
  - **T21.1.2:** Completar la revisión humana ciega (rúbrica 0–2 puntos separando contenido, idioma y formato) documentando ejemplos literales tanto exitosos como fallidos (Regla 16).
  - **T21.1.3:** Medir rendimiento real de inferencia en CPU FP32 (`tok/s`, `TTFT`, RAM RSS, latencia RAG p50/p95) y en GPU CUDA (opcional), sin extrapolar ni inventar cifras.
- **Act. 21.2 — Integración Studio y Cierre del Backlog No Bloqueante (Obligatoria)**
  - **T21.2.1:** Integrar el perfil `CIRYN-1-Base-50M` en `configs/infer/`, verificar carga y streaming SSE en FastAPI + CIRYN-1 Studio.
  - **T21.2.2:** Aplicar y probar los fixes de frontend (`CirynApp.tsx` recorte a 32 mensajes, `Sidebar.tsx` confirmación al borrar, `InspectorPanel.tsx`/`storage.ts` panel cerrado `< 1280px`, prompts sugeridos validados en `ChatWorkspace.tsx` y actualización/revisión `npm audit`).
  - **T21.2.3:** Crear `LICENSE` y `NOTICE`, unificar versiones y corregir inconsistencias documentales/hashes (`Lim 2`, `Lim 13`, `L-02`, `L-18`, `L-19`, `L-20`).
- **Act. 21.3 — Auditoría de Seguridad, Respaldo Triple y Puerta de Certificación Hito 2 (Obligatoria)**
  - **T21.3.1:** Verificar que `100 %` de los releases históricos (`v0.5.0-alpha` a `v1.1.0-beta`) siguen intactos y validar físicamente por SHA-256 los artefactos del nuevo release **`v0.2`** en el **respaldo triple Kaggle + Google Drive (`CIRYN-1-Backups`) + Hugging Face privado (`#2 C`)**.
  - **T21.3.2:** Ejecutar auditoría completa de seguridad Git (`0` secretos, `0` `.safetensors`/`.bin`/`.sqlite`/`.pt` rastreados), verificar CI verde en Linux y Windows, actualizar `MODEL_CARD`, `README.md`, `CHANGELOG_Y_VERSIONADO.md` y `AGENTS.md`.
  - **T21.3.3:** Emitir `INFORME_CIERRE_FASE_21.md` con los 10 puntos de la Regla 5 (declarando honestamente qué criterios se superaron y cualquier limitación restante — Regla 16) y esperar aprobación humana antes de publicar el cierre de **`v0.2` en rama `features`**.

## 8. Dependencias
- Cierre y aprobación humana de **Fase 18** (`CIRYN-Eval-Blind-v1` custodiada y sellada `#11 A+B` + línea base honesta `v1.1.0-beta`), **Fase 19** (`CIRYN-1-Base-50M-v0.2`) y **Fase 20** (candidato SFT v3 + Mini-RAG endurecido).
- Aprobación del equipo el `2026-12-19` de este `PLAN_FASE_21` (versión objetivo `v0.2` en rama `features`).

## 9. Orden de Ejecución
`Act. 21.1 (EXP-21-EVAL-HITO2-FINAL + rúbrica humana + bench CPU) ∥ Act. 21.2 (Integración Studio + backlog frontend/legal/docs) → Act. 21.3 (Auditoría Git, verificación física del respaldo triple #2 C, Model Card/AGENTS.md, informe cierre Regla 19 y aprobación humana de tag)`.

## 10. Tecnologías y Herramientas
Python `>= 3.11`, PyTorch (CPU FP32 + CUDA opcional), FastAPI SSE, Next.js `15.5` + React `19` + TypeScript `strict`, `npm` (`audit`, `test`, `build`), GitHub Actions CI, `gdrive` CLI, Kaggle y Hugging Face privado (`#2 C`), `pytest`, `ruff`, `mypy`.

## 11. Archivos y Módulos Involucrados
- Evaluación y release: `scripts/evaluate_blind.py`, `experiments/EXP-21-EVAL-HITO2-FINAL/`, `configs/infer/`.
- Frontend (backlog no bloqueante): `frontend/src/components/{CirynApp,Sidebar,InspectorPanel,ChatWorkspace}.tsx`, `frontend/src/lib/storage.ts`, `frontend/package.json`, `frontend/tests/`.
- Legal, configuración y docs: `LICENSE`, `NOTICE`, `pyproject.toml`, `src/ciryn/config/schema.py`, `src/ciryn/api/app.py`, `configs/base.yaml`, `scripts/fetch_release_assets.py`, `Documentacion/04_Entrenamiento/ESPECIFICACION_ENTRENAMIENTO.md`, `Documentacion/05_Evaluacion_y_Metricas/MODEL_CARD_CIRYN_1.md`, `Documentacion/10_Versiones_y_Cambios/CHANGELOG_Y_VERSIONADO.md`, `README.md`, `AGENTS.md`, `INFORME_CIERRE_FASE_21.md`.

## 12. Estrategia de Implementación
Separar la evaluación ciega final (sin ninguna re-optimización posterior sobre `CIRYN-Eval-Blind-v1`) del cierre del backlog de ingeniería (frontend/legal/docs). Aplicar con rigor la Regla 16: reportar la comparativa real `v1.1.0-beta` vs `CIRYN-1-Base-50M` con intervalos de Wilson y ejemplos literales de fallos, asignando la versión objetivo aprobada (**`v0.2` en rama `features`**, Regla 17).

## 13. Pruebas Previstas
1. Suite Python completa (`uv run pytest -v`, `ruff`, `mypy`) y CI en Linux y Windows.
2. Suite Frontend completa (`npm test`, `tsc`, `eslint`, `next build`, `npm audit`), incluyendo pruebas de conversación > 16 turnos (recorte a 32 mensajes), confirmación de borrado y comportamiento del inspector `< 1280px`.
3. Prueba E2E en vivo de CLI + FastAPI + CIRYN-1 Studio + `user_docs` con `CIRYN-1-Base-50M` en CPU FP32.
4. Verificación física SHA-256 de descarga desde Kaggle + Google Drive + Hugging Face privado (`#2 C`) y escaneo de seguridad Git.

## 14. Criterios de Aceptación
1. Evaluación ciega `EXP-21-EVAL-HITO2-FINAL` (automática + rúbrica humana + intervalos de Wilson) ejecutada de forma limpia y auditable frente a `EXP-18-BASELINE-BLIND-V1_1`.
2. Backlog no bloqueante cerrado y verificado: frontend (`L-22`, `L-23`, `L-24`), legal (`LICENSE`, `NOTICE`, `L-18`), consistencia documental/versiones/hashes (`Lim 2`, `Lim 13`, `L-02`, `L-19`, `L-20`).
3. `100 %` pruebas Python, Frontend y CI en verde; `0` secretos ni binarios pesados en Git; `100 %` releases históricos intactos; verificación física SHA-256 en Kaggle + Google Drive + Hugging Face privado (`#2 C`) completada.
4. Umbrales cuantitativos finales de aceptación para la Puerta Hito 2 (mejora mínima sobre línea base ciega en lectura multi-oración, abstención, multi-turno, rúbrica humana, inyección irrelevante RAG, `tok/s` y RAM pico CPU): **`[Pendiente de investigación — Owen y Hernán]`**.

## 15. Riesgos
- **R21.1 (Consumo de RAM/latencia de `50.68M` en CPU FP32 en portátil local):** `50.68M` parámetros ocupan `~202.7 MB` solo en pesos FP32 (`Estimado`) frente a `40.5 MB` de `Small`, reduciendo `tok/s` en CPU sin GPU.
- **R21.2 (Métricas ciegas inferiores a expectativas subjetivas):** La evaluación ciega estricta expondrá con crudeza cualquier debilidad remanente.
- **R21.3 (Restricción de tiempo al 2026-12-23 para actualizar `npm` o completar revisión humana):** Posibles conflictos de dependencias en `frontend/` o falta de tiempo para evaluar manualmente todas las muestras.

## 16. Plan de Contingencia
- **Ante R21.1:** Medir el rendimiento real en CPU FP32 y documentarlo honestamente en la Model Card (y habilitar inferencia opcional en CUDA); conservar `CIRYN-1-small-v1.1.0-beta` como alternativa ultraligera seleccionable en `configs/infer/`.
- **Ante R21.2:** No ajustar el modelo contra la suite ciega ni maquillar métricas (Regla 16); reportar el resultado real, registrar los hallazgos como entrada para el siguiente ciclo y etiquetar con honestidad (**`v0.2` en rama `features`**, Regla 17).
- **Ante R21.3:** Priorizar siempre la evaluación ciega + rúbrica humana sobre una muestra estratificada bien definida y dejar cualquier actualización mayor de dependencias frontend de alto riesgo en un PR separado tras el hito.

## 17. Entregables
Reporte `EXP-21-EVAL-HITO2-FINAL` (automática + rúbrica humana), integración CLI/API/Studio de `CIRYN-1-Base-50M`, fixes frontend (`L-22/L-23/L-24`), `LICENSE` y `NOTICE`, documentación y versiones unificadas, Model Card y `AGENTS.md` actualizados, respaldo con verificación SHA-256 en Kaggle + Google Drive + Hugging Face privado (`#2 C`) e `INFORME_CIERRE_FASE_21.md`.

## 18. Condiciones para Considerar Terminada la Fase
Cumplimiento íntegro de los 13 pasos de la **Regla 19**, verificación remota en GitHub con CI verde, entrega del informe de 10 puntos (Regla 5) y **aprobación humana explícita** antes de publicar el tag final del Hito 2.

