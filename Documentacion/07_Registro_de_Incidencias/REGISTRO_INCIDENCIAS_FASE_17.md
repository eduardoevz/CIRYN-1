# REGISTRO DE INCIDENCIAS — FASE 17 (ARQUITECTURA 50M Y MOTOR GPU)
## CIRYN-1 — `Documentacion/07_Registro_de_Incidencias/`

Registro auditable conforme a la **Regla 15** del Reglamento General de Desarrollo. Ninguna incidencia resuelta se oculta ni se elimina.

---

## INC-026: La atención GQA usaba la implementación más lenta en la T4
- **Fecha:** 2026-12-20
- **Contexto:** Prueba previa en Kaggle (`T17.4.1`, `EXP-17-PREVIA-KAGGLE-001`), con PyTorch `2.11.0+cu130`.
- **Gravedad:** Alta para el Hito 2. Con lote 4, `9,963 tok/s` y `5.03 GB` frente a `20,896 tok/s` y `3.01 GB`.
- **Causa raíz:** con `enable_gqa=True`, en la T4 solo funcionaba la implementación `MATH` de `scaled_dot_product_attention`.
- **Solución aplicada:** repetir K y V antes de la llamada. La caché KV los guarda sin repetir.
- **Archivos afectados:** `src/ciryn/model/attention.py`, `tests/test_model.py`.
- **Pruebas posteriores:** en CPU, misma pérdida y mismos logits; gradientes con diferencia máx. de `5.4e-08`.
- **Estado:** **Resuelta.** Medida en Kaggle desde `src/`: `39,234 tok/s` con lote 16 por GPU (`EXP-17-MOTOR-KAGGLE-001`).

## INC-027: `tokenizers 1.0.0` rompe el proyecto
- **Fecha:** 2026-12-20
- **Contexto:** Preparación del entorno de Kaggle, donde el proyecto se ejecuta sin instalarse y `pyproject.toml` no limita las versiones.
- **Gravedad:** Media. `ImportError` de `ByteLevel` y 9 errores al recolectar las pruebas.
- **Causa raíz:** el comando de la sección 9 de `MANUAL_INSTALACION.md` no fijaba la versión.
- **Solución aplicada:** el comando instala `tokenizers>=0.20.0,<1.0.0`, el mismo rango que `pyproject.toml`.
- **Pruebas posteriores:** 105 pruebas pasan en Kaggle con esa versión fijada en el notebook.
- **Estado:** **Resuelta.**

## INC-028: PyTorch 2.9.1 para Windows no puede comunicar dos procesos
- **Fecha:** 2026-12-20
- **Contexto:** Prueba de DDP en CPU (`tests/test_training_gpu.py`).
- **Gravedad:** Baja. No afecta a Kaggle ni al entrenamiento local de un proceso.
- **Causa raíz:** crear un dispositivo `gloo` falla con `unsupported gloo device`. Con PyTorch `2.14.1+cpu` en el mismo equipo funciona.
- **Solución aplicada:** la prueba se omite si `gloo` no está disponible.
- **Pruebas posteriores:** pasa en Windows con Python `3.13.17` y PyTorch `2.14.1+cpu`. En Linux la ejecutará el CI.
- **Estado:** **Abierta como limitación conocida del entorno local.**

## INC-029: `datasketch 2.0.0` hace fallar las pruebas de deduplicación
- **Fecha:** 2026-12-20
- **Contexto:** Ensayo local del notebook B3 con Python `3.13.17`, donde `pip install datasketch` instaló la `2.0.0`.
- **Gravedad:** Media. En Kaggle habrían fallado 3 pruebas de `tests/test_data_pipeline.py` (commit `4d01a7e`), aunque el entrenador funcionara.
- **Causa raíz:** el comando de Kaggle no fijaba la versión, y `pyproject.toml` admite solo `datasketch>=1.6.5,<2.0.0`. Con la `2.0.0` cambian los candidatos que devuelve MinHash LSH.
- **Solución aplicada:** el manual y el notebook B3 instalan `datasketch>=1.6.5,<2.0.0`.
- **Pruebas posteriores:** con `datasketch 1.10.0`, `tests/test_data_pipeline.py` pasa completo en Python `3.13.17`.
- **Estado:** **Resuelta.** Si se quiere admitir la `2.0`, hay que revisar la deduplicación por separado.
