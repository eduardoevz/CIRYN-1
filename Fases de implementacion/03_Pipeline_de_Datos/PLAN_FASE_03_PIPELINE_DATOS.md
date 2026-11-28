# PLAN DE IMPLEMENTACIÓN — FASE 03: PIPELINE DE DATOS
## CIRYN-1 — `Fases de implementacion/03_Pipeline_de_Datos/`

- **Estado:** Plan preliminar elaborado en Fase 0 (NO iniciar sin aprobación humana — Regla 5 y Regla 20)

---

## 1. Identificación y Nombre de la Fase
**FASE 03 — Pipeline Auditable de Ingesta, Limpieza, Deduplicación y Tokenización de Corpus.**

## 2. Objetivo General
Construir un pipeline modular, reproducible y de bajo consumo de RAM que ingeste corpus multilingües licenciados (55% ES / 45% EN), verifique su calidad e integridad y genere conjuntos binarios `uint16` `memmap` (`train`, `val_es`, `val_en`, `test_es`, `test_en`) sin contaminación cruzada.

## 3. Objetivos Específicos
1. Auditar y documentar formalmente todas las fuentes y licencias antes de descargar datos (Regla 11).
2. Implementar ingesta controlada por streaming y muestreo determinista sin llenar el disco.
3. Implementar etapas de normalización NFC, detección de idioma (`fast-langdetect`), filtrado heurístico de calidad, deduplicación exacta (SHA-256) y aproximada (MinHash LSH), y filtrado PII.
4. Garantizar separación estricta `train / val / test` con verificación anti-contaminación.
5. Tokenizar con `CIRYN-Tok-v1` y empaquetar en archivos binarios `np.uint16` (~250M tokens objetivo ≈ 500 MB) con manifiesto de versión.

## 4. Alcance
- **Obligatorio:** Inventario formal de fuentes/licencias, paquete `src/ciryn/data/`, manifiestos reproducibles en YAML, datasets procesados y tokenizados `uint16` (excluidos de Git), reporte de estadísticas y calidad, tests unitarios/integración.
- **Opcional:** Análisis estadístico ampliado de distribución de longitudes por dominio y filtro adicional de toxicidad léxica ligera.
- **Fuera de alcance:** Descargar volcados masivos completos de terabytes, curar corpus SFT conversacional (Fase 08) o entrenar el modelo.

## 5. Actividades, 6. Tareas y 7. Subtareas
- **Act. 3.1 — Gobierno de fuentes y licencias (Obligatoria)**
  - **T3.1.1:** Crear `Documentacion/03_Datasets/ESTRATEGIA_Y_INVENTARIO_DATOS.md` verificando origen, licencia, permisos y restricciones de cada fuente candidata.
  - **T3.1.2:** Definir `configs/data/pretrain_v1.yaml` con cuotas exactas por fuente e idioma (55% ES / 45% EN) y semillas de muestreo.
- **Act. 3.2 — Módulos de ingesta, limpieza y filtrado (Obligatoria)**
  - **T3.2.1:** Implementar conectores streaming (`src/ciryn/data/ingest.py`) guardando muestras inmutables en `data/raw/` con manifiestos SHA-256.
  - **T3.2.2:** Implementar `cleaning.py` (NFC, limpieza HTML/control chars, reglas heurísticas de longitud/ratio alfabético/repetición de líneas).
  - **T3.2.3:** Implementar `language.py` (`fast-langdetect` con umbral de confianza ≥0.80 para `es` y `en`).
  - **T3.2.4:** Implementar `dedup.py` (hash exacto SHA-256 + MinHash LSH por lotes con baja huella de RAM).
  - **T3.2.5:** Implementar `pii.py` (detección y enmascaramiento/descarte de emails, teléfonos, IPs, tarjetas).
- **Act. 3.3 — Separación anti-contaminación y empaquetado `uint16` (Obligatoria)**
  - **T3.3.1:** Implementar split determinista por documento (`train`, `val_es`, `val_en`, `test_es`, `test_en`) antes de la concatenación de secuencias.
  - **T3.3.2:** Ejecutar verificación cruzada de n-gramas / hashes confirmando 0 duplicados entre `train` y `val`/`test`.
  - **T3.3.3:** Tokenizar por bloques con `CIRYN-Tok-v1` (insertando `<|eos|>` entre documentos) y escribir binarios `np.uint16` + `meta.json` en `data/tokenized/v1/`.
- **Act. 3.4 — Validación, pruebas y reporte (Obligatoria)**
  - **T3.4.1:** Crear `tests/test_data_pipeline.py` sobre fixtures sintéticos reproducibles.
  - **T3.4.2:** Generar reporte de auditoría de `dataset_v1` (tokens por fuente, tokens ES vs EN, tasa de descarte por filtro, espacio en disco real).

## 8. Dependencias
- Cierre y aprobación de **Fase 01** y **Fase 02** (`CIRYN-Tok-v1` congelado).
- Instalación del grupo de dependencias `data` (`datasets`, `pyarrow`, `fast-langdetect`, `datasketch`) vía wheels Windows.
- Aprobación humana de la política de licencias (en particular aceptación o exclusión de `CC BY-SA`).

## 9. Orden de Ejecución
`Act. 3.1 (Licencias y cuotas) → Act. 3.2 (Código pipeline + tests sintéticos) → Act. 3.3 (Ejecución controlada + tokenización uint16) → Act. 3.4 (Auditoría estadística y cierre Regla 19)`.

## 10. Tecnologías y Herramientas
Hugging Face `datasets` (streaming), `pyarrow`, `fast-langdetect`, `datasketch`, `numpy` (`memmap`, `uint16`), `CIRYN-Tok-v1`, `pytest`, `psutil`.

## 11. Archivos y Módulos Involucrados
`configs/data/pretrain_v1.yaml`, `src/ciryn/data/ingest.py`, `src/ciryn/data/cleaning.py`, `src/ciryn/data/language.py`, `src/ciryn/data/dedup.py`, `src/ciryn/data/pii.py`, `src/ciryn/data/pack.py`, `scripts/build_dataset.py`, `tests/test_data_pipeline.py`, `Documentacion/03_Datasets/ESTRATEGIA_Y_INVENTARIO_DATOS.md`.

## 12. Estrategia de Implementación
Procesar siempre en streaming / chunks de documentos (p. ej. 5,000 documentos por lote) para mantener la RAM bajo 2.5 GB. Probar el pipeline completo primero sobre un mini-corpus de 1M tokens antes de procesar el corpus completo (~250M tokens). Nunca alterar `data/raw/` de forma irreversible.

## 13. Pruebas Previstas
- Pruebas unitarias de cada filtro (NFC, detección ES/EN, eliminación de duplicados exactos y casi-duplicados, enmascaramiento de emails/teléfonos/IPs).
- Prueba de integridad `uint16`: todos los token IDs están en `[0, 16383]`, existen delimitadores `<|eos|>`, decodificación aleatoria de ventanas produce texto coherente.
- Prueba de cero solapamiento de documentos entre `train` y `val`/`test`.
- Prueba de que `data/` permanece 100% ignorado por Git.

## 14. Criterios de Aceptación
1. 100% de las fuentes incorporadas cuentan con licencia verificada y ficha documental.
2. Corpora `train.bin`, `val_es.bin`, `val_en.bin`, `test_es.bin`, `test_en.bin` generados en `uint16` `memmap` con balance ~55% ES / ~45% EN y ≥220M tokens útiles en `train`.
3. Cero contaminación detectada entre `train` y `val`/`test`.
4. Espacio total ocupado en disco por `data/` ≤ 15 GB.
5. `pytest tests/test_data_pipeline.py` 100% aprobado y reporte de auditoría publicado.

## 15. Riesgos
- **R3.1:** Caída de red o throttling durante streaming de Hugging Face.
- **R3.2:** Consumo excesivo de RAM durante MinHash LSH si se acumulan millones de documentos en memoria.
- **R3.3:** Fuentes en español con ruido OCR o traducción automática de baja calidad.

## 16. Plan de Contingencia
- **Ante R3.1:** Descarga por shards reanudables con reintentos exponenciales y caché por lote en `data/raw/`.
- **Ante R3.2:** Aplicar deduplicación LSH por particiones temáticas/temporales o usar Bloom filter / particionado de bandas en disco.
- **Ante R3.3:** Inspeccionar muestras aleatorias humanas (50 documentos por fuente) antes de empaquetar; reemplazar o reducir peso de fuentes ruidosas.

## 17. Entregables
Paquete `ciryn.data`, `scripts/build_dataset.py`, `configs/data/pretrain_v1.yaml`, manifiestos reproducibles, datasets `v1` locales (`uint16` + `meta.json`), tests verdes, `ESTRATEGIA_Y_INVENTARIO_DATOS.md` e informe de cierre.

## 18. Condiciones para Considerar Terminada la Fase
Cumplimiento de los 13 pasos de la **Regla 19**, verificación de integridad del dataset y **aprobación humana explícita** para avanzar a Fase 04.
