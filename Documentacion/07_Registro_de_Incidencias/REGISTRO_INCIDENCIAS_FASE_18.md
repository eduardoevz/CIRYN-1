# REGISTRO DE INCIDENCIAS — FASE 18 (CORPUS LIMPIO Y EVALUACIÓN CIEGA)
## CIRYN-1 — `Documentacion/07_Registro_de_Incidencias/`

Registro auditable conforme a la **Regla 15** del Reglamento General de Desarrollo. Ninguna incidencia resuelta se oculta ni se elimina.

---

## INC-030: `build_dataset.py --help` falla con `TypeError`
- **Fecha:** 2026-12-21
- **Contexto:** Cierre de la Fase 18, `uv run python scripts/build_dataset.py --help`.
- **Gravedad:** Baja. Solo afecta a la ayuda.
- **Causa raíz:** el texto de ayuda de la línea 241 contiene `% de` sin escapar; `argparse` lo interpreta como formato (`TypeError: %d format: a real number is required, not dict`).
- **Solución aplicada:** el texto de ayuda escribe `%%`.
- **Archivos afectados:** `scripts/build_dataset.py`.
- **Pruebas posteriores:** `uv run python scripts/build_dataset.py --help` termina sin error, y `test_build_dataset_help_does_not_crash` lo comprueba.
- **Estado:** **Resuelta** el 2026-12-23.
