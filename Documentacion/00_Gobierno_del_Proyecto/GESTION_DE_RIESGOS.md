# GESTIÓN DE RIESGOS — CIRYN-1
## Documento Obligatorio #15 — `Documentacion/00_Gobierno_del_Proyecto/`

- **Versión:** `1.0.0-beta` *(Consolidado en Fase 01; cerrado al completar Fase 11 — 2026-12-01)*
- **Referencia:** Plan Maestro Sección 27 e incidencias `INC-001` a `INC-018` en `Documentacion/07_Registro_de_Incidencias/`

---

## Matriz Viva y Cierre de Riesgos (`Fases 00–11`)

| ID | Riesgo | Categoría | Prob. | Impacto | Estado Final (`v1.0.0-beta`) | Mitigación Ejecutada y Resultado Verificado |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **R-01** | Bloqueos y corrupción de `.git/`, `.venv/` o checkpoints por sincronización OneDrive | Operativo | Alta | Crítico | **Cerrado / Mitigado** | Repositorio migrado en Fase 01 a `C:\Projects\CIRYN-1` (fuera de OneDrive, `INC-002`); cero corrupciones durante las 11 fases. |
| **R-02** | Throttling térmico o sobrecalentamiento de la laptop en entrenamientos prolongados | Hardware | Alta | Alto | **Controlado y superado** | Pretraining 212M dividido en 12 sesiones de 2–4 h (`31.59 h` netas, `STOP_REQUESTED.flag`, 4 hilos); SFT en 2 sesiones cortas (`2.09 h` + `49 min`); `0` incidentes térmicos. |
| **R-03** | Rendimiento real CPU inferior a 50 GFLOP/s en `CIRYN-1-Small` | Rendimiento | Media | Alto | **Superado con holgura** | `EXP-05-BENCH-SMALL` midió `116.4 GFLOP/s` (`1,525 tok/s`); Fase 06 promedió `1,864.1 tok/s` en AVX-512 FP32; inferencia Beta alcanza `123–166 tok/s` con KV-cache. |
| **R-04** | Agotamiento de RAM (OOM / thrashing a `pagefile.sys`) en 16 GB totales | Hardware | Media | Alto | **Mitigado y verificado** | Picos reales muy por debajo de `3.0 GB`: `1,106.8 MB` pretraining, `1,589.6 MB` SFT, `408.6 MB` resistencia API y `571.2 MB` FastAPI + Next.js simultáneos. |
| **R-05** | Contaminación `train`/`val`/`test` o incumplimiento de licencias (incl. atribución `CC BY-SA`) | Datos / Legal | Media | Alto | **Mitigado y auditado** | `0` overlap 13-gramas en `dataset_v1`; `0` overlap en `sft_v1`/`sft_v1_stage2` vs `val`/`test`/`CIRYN-Eval-Chat-v1` (`INC-016` corregida); todas las fuentes y `CC BY-SA` atribuidas. |
| **R-06** | Sesgo lingüístico en perjuicio del español | Modelado | Media | Medio | **Mitigado y medido** | Mezcla `55% ES / 45% EN` aplicada en tokenizador (ratio fert. `0.9575`), pretraining (`54.86% ES`) y SFT; `test_es PPL` (`47.43` base / `60.60` Beta) incluso mejor que `test_en` (`53.58` / `68.14`). |
| **R-07** | Inestabilidad numérica (`NaN`/loss spikes) o olvido catastrófico en SFT | Entrenamiento | Media | Medio | **Mitigado y validado** | `0` NaN/Inf en 100% de corridas (`EXP-05`, `EXP-06`, `EXP-08`); Stage-2 + `15%` replay (`INC-015`) contuvo drift en `+0.2426` nats (`<= 0.35`) y elevó `im_end` a `92.5%–95.0%`. |
| **R-08** | Pérdida de checkpoints por fallo de disco o corte eléctrico | Recuperación | Baja | Alto | **Mitigado y verificado físicamente** | Escritura atómica `.tmp → SHA-256 → os.replace` + 6 carpetas respaldadas en Google Drive (`CIRYN-1-Backups`) con `3/3` descargas físicas SHA-256 verificadas (incluyendo `v1.0.0-beta`). |
| **R-09** | Dependencias que exigen compilación C++/Rust en Windows sin MSVC | Entorno | Media | Medio | **Cerrado / Mitigado** | Python `3.11.9` + wheels binarios en `uv.lock` (`torch==2.9.1+cpu`, `tokenizers`, `fastapi`); cero compilaciones nativas requeridas. |
| **R-10** | Desalineación arquitectónica entre agentes Antigravity o fugas de concurrencia | Gobernanza / Operativo | Media | Alto | **Controlado y cerrado** | Única fuente de verdad en `configs/`, `AGENTS.md` actualizado en cada fase y `INC-018` (`CancelScope(shield=True)` en SSE) corregida y probada E2E. |
| **R-11** | *(Residual aceptado para `CIRYN-2`)* Techo factual y de `language_switch` en `10.62M` parámetros | Capacidad | Alta | Medio | **Documentado (Regla 16)** | Transparentado en `MODEL_CARD_CIRYN_1.md` y disclaimers de API/UI; hoja de ruta cuantitativa a `CIRYN-1-Plus/Exp` y `CIRYN-2` GPU documentada en `AUDITORIA_FINAL_BETA.md`. |
