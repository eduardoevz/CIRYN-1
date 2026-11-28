# GESTIÓN DE RIESGOS — CIRYN-1
## Documento Obligatorio #15 — `Documentacion/00_Gobierno_del_Proyecto/`

- **Versión:** `0.1.0` (Consolidado en Fase 01; revisable en cada cierre de fase)
- **Referencia:** Plan Maestro Sección 27 e incidencias en `Documentacion/07_Registro_de_Incidencias/`

---

## Matriz Viva de Riesgos

| ID | Riesgo | Categoría | Prob. | Impacto | Estado actual (Fase 01) | Mitigación activa / Contingencia |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **R-01** | Bloqueos y corrupción de `.git/`, `.venv/` o checkpoints por sincronización OneDrive | Operativo | Alta | Crítico | **Mitigado** (repo migrado a `C:\Projects\CIRYN-1`) | Mantener todo el desarrollo activo en `C:\Projects\CIRYN-1` fuera de OneDrive. |
| **R-02** | Throttling térmico o sobrecalentamiento de la laptop en entrenamientos prolongados | Hardware | Alta | Alto | Activo (monitorear en Fases 05–06) | Sesiones acotadas de 2–4 h, límite `CIRYN_CPU_THREADS=3..4`, checkpoints frecuentes y pausas térmicas. |
| **R-03** | Rendimiento real CPU inferior a 50 GFLOP/s en `CIRYN-1-Small` | Rendimiento | Media | Alto | Pendiente de medición (Fase 05) | Benchmark obligatorio en Fase 05; contingencia de hito 100M tokens, fallback `Micro` o GPU externa aprobada. |
| **R-04** | Agotamiento de RAM (OOM / thrashing a `pagefile.sys`) en 16 GB totales | Hardware | Media | Alto | Controlado por diseño | Presupuesto máximo `3.0 GB` RSS, `B=4` + `grad_accum=16`, `num_workers=0`, `np.memmap uint16`, monitoreo `psutil`. |
| **R-05** | Contaminación `train`/`val`/`test` o incumplimiento de licencias (incl. atribución `CC BY-SA`) | Datos / Legal | Media | Alto | Política aprobada (`CC BY-SA` aceptado) | Manifiesto de fuentes/licencias antes de descargar, atribución formal y deduplicación cruzada obligatoria en Fase 03. |
| **R-06** | Sesgo lingüístico en perjuicio del español | Modelado | Media | Medio | Mitigado por diseño | Balance `55% ES / 45% EN` en tokenizador, pretraining y SFT; evaluación separada `test_es` y `test_en`. |
| **R-07** | Inestabilidad numérica (`NaN`/loss spikes) o olvido catastrófico en SFT | Entrenamiento | Media | Medio | Mitigado por diseño | FP32, Pre-RMSNorm, inicialización escalada, `grad_clip=1.0`, `loss_mask` en SFT, checkpoints rotativos para rollback. |
| **R-08** | Pérdida de checkpoints por fallo de disco o corte eléctrico | Recuperación | Baja | Alto | **Mitigado** (Google Drive `CIRYN-1-Backups` creado y verificado, >5 TB libres) | Escritura atómica `.tmp → SHA-256 → os.replace` + copia externa en Google Drive (`CIRYN-1-Backups`, Regla 18). |
| **R-09** | Dependencias que exigen compilación C++/Rust en Windows sin MSVC | Entorno | Media | Medio | **Mitigado** en Fase 01 | Python 3.11.9 fijado + índice explícito PyTorch CPU + wheels binarios vía `uv.lock`; sin `torch.compile` Inductor. |
| **R-10** | Desalineación arquitectónica entre agentes Antigravity | Gobernanza | Media | Alto | Controlado | Única fuente de verdad en `configs/` y ADRs; revisión central obligatoria antes de integrar (Regla 13). |
