# REGISTRO DE INCIDENCIAS Y HALLAZGOS — FASE 0
## CIRYN-1 — `Documentacion/07_Registro_de_Incidencias/`

Registro obligatorio conforme a la **Regla 15**. No se elimina el historial de incidencias aunque se resuelvan.

---

## INC-001: Contradicción documental entre Prompt Maestro (`docs/`) y Reglamento General (`Documentacion/` y `Fases de implementacion/`)
- **Fecha:** 2026-11-28
- **Descripción:** La Sección 13 del Prompt Maestro propone una carpeta conceptual `docs/` (`docs/vision/`, `docs/architecture/`, etc.), lo cual entra en conflicto con la Regla 1 (`Documentacion/`) y la Regla 3 (`Fases de implementacion/`).
- **Contexto:** Revisión inicial de requisitos y arquitectura del repositorio en Fase 0.
- **Gravedad:** Media (riesgo de duplicidad documental y pérdida de única fuente de verdad, Regla 7).
- **Causa identificada:** El borrador de la Sección 13 fue redactado con una estructura conceptual genérica previa al Reglamento.
- **Solución aplicada:** Aplicando la cláusula de prioridad del Reglamento General, se consolidó toda la documentación en `Documentacion/` y los planes en `Fases de implementacion/`, eliminando `docs/` en el Plan Maestro y registrándolo en `ADR-005`.
- **Estado:** Resuelta (aprobada el 2026-11-28; verificado en Fase 01 que no existe carpeta `docs/`).
- **Archivos afectados:** `Fases de implementacion/00_Plan_Maestro/PLAN_MAESTRO_CIRYN_1.md`, `Documentacion/08_Decisiones_Tecnicas/ADRS_FASE_00.md`.
- **Pruebas posteriores:** Verificación en Fase 01 de que no se cree carpeta `docs/` duplicada.

---

## INC-002: Ubicación actual del directorio del proyecto dentro de OneDrive
- **Fecha:** 2026-11-28
- **Descripción:** La ruta activa del proyecto (`C:\Users\eduem\OneDrive\Desktop\Ciryn AI`) se encuentra dentro del directorio sincronizado por OneDrive (`C:\Users\eduem\OneDrive`).
- **Contexto:** Auditoría de entorno de solo lectura en Fase 0.
- **Gravedad:** Alta / Bloqueante operativo para Fases 01–06.
- **Causa identificada:** Carpeta creada originalmente en el Escritorio sincronizado con OneDrive.
- **Solución aplicada:** Con aprobación humana del 2026-11-28, se copiaron todos los documentos de Fase 0 a `C:\Projects\CIRYN-1` con verificación SHA-256 (19/19 archivos, 0 discrepancias) y todo el desarrollo de Fase 01 se ejecuta fuera de OneDrive. La copia previa en OneDrive no se eliminó destructivamente (Regla 18) hasta que el usuario reabra su espacio de trabajo en `C:\Projects\CIRYN-1` y autorice su limpieza.
- **Estado:** Resuelta en el entorno activo (`C:\Projects\CIRYN-1`).
- **Archivos afectados:** Entorno del proyecto (sin cambios destructivos realizados por Regla 20).
- **Pruebas posteriores:** Verificar en Fase 01 que ninguna carpeta de trabajo pesada ni `.git/` esté sometida a bloqueo de sincronización OneDrive.

---

## INC-003: Ausencia de repositorio Git inicializado y de remoto en GitHub
- **Fecha:** 2026-11-28
- **Descripción:** El directorio del proyecto no cuenta con repositorio Git (`.git/`) ni remoto configurado en GitHub, impidiendo ejecutar commits y `git push` al cierre de la Fase 0 conforme a las Reglas 2, 4 y 19.
- **Contexto:** Cierre de Fase 0 bajo restricciones de Regla 20 (prohibición de configurar entorno o inicializar herramientas durante planificación inicial).
- **Gravedad:** Media (impide publicación remota inmediata en Fase 0; prevista su resolución en Fase 01).
- **Causa identificada:** Proyecto recién creado en carpeta vacía antes de iniciar Fase 01.
- **Solución aplicada:** Con aprobación humana del 2026-11-28, se inicializó Git en rama `main` dentro de `C:\Projects\CIRYN-1` y se creó automáticamente el repositorio privado `https://github.com/eduardoevz/CIRYN-1` configurado como remoto `origin`.
- **Estado:** Resuelta (verificada en Fase 01).
- **Archivos afectados:** Todo el repositorio local.
- **Pruebas posteriores:** Verificación de `git init`, commits atómicos y `git push` en Fase 01.

---

## INC-004: Ausencia de soporte hardware `AVX512_BF16`, ausencia de PyTorch XPU en Iris Xe y falta de compilador MSVC (`cl.exe`)
- **Fecha:** 2026-11-28
- **Descripción:** La auditoría verificó que: (1) el Intel Core i5-1135G7 posee `AVX512F` pero no `AVX512_BF16`/AMX; (2) Intel Iris Xe Tiger Lake no está soportada oficialmente por PyTorch XPU; (3) no existe compilador C/C++ (`cl.exe`/`gcc`), lo que impide usar `torch.compile` Inductor en Windows CPU o compilar paquetes desde fuente.
- **Contexto:** Auditoría real de hardware y software preinstalado en Fase 0.
- **Gravedad:** Media (condiciona decisiones de stack y precisión numérica).
- **Causa identificada:** Restricciones intrínsecas de hardware Tiger Lake (11.ª Gen) y configuración limpia de Windows 11 Home.
- **Solución aplicada:** Incorporada al diseño desde Fase 0 (`ADR-001`): uso de Python 3.11.9 (ya instalado), wheels binarios precompilados vía `uv`, entrenamiento FP32 en PyTorch CPU eager con kernels AVX-512/oneDNN, descarte de BF16 y `torch-directml`.
- **Estado:** Mitigada por diseño (sujeta a confirmación empírica en benchmarks de Fase 04 y Fase 05).
- **Archivos afectados:** `Documentacion/02_Investigacion/ESTUDIO_DE_VIABILIDAD_Y_HARDWARE.md`, `Documentacion/08_Decisiones_Tecnicas/ADRS_FASE_00.md`.
- **Pruebas posteriores:** Benchmark real de PyTorch CPU en Fase 01, Fase 04 y Fase 05.

---

## INC-005: Tensión entre prohibición de subir checkpoints a GitHub (Regla 12) y obligación de backup externo (Regla 18)
- **Fecha:** 2026-11-28
- **Descripción:** Los checkpoints de entrenamiento no pueden almacenarse en GitHub (Regla 12), pero tampoco pueden depender únicamente de una copia local (Regla 18), y aún no existe un destino de respaldo externo configurado.
- **Contexto:** Revisión de consistencia normativa y planificación de Fases 05–08.
- **Gravedad:** Media (no bloquea Fase 01–04; bloqueante antes de Fase 06).
- **Causa identificada:** Falta definir el medio de respaldo externo del equipo CIRYN.
- **Solución aplicada:** La dirección humana aprobó Google Drive como destino de respaldo externo (carpeta dedicada `CIRYN-1-Backups`, configurada en `configs/base.yaml` y `.env.example`). Al verificar plugins instalados se confirmó que el plugin oficial de Google Drive (`antigravity-plugins-official/plugin/gdrive`) aún no está conectado; se presenta la tarjeta del Marketplace al cierre de Fase 01 para que el usuario lo agregue y permita crear automáticamente la carpeta en Google Drive antes de la Fase 05/06.
- **Estado:** En curso — destino aprobado; pendiente conexión del plugin Google Drive por el usuario.
- **Archivos afectados:** Plan Maestro (Secciones 21 y 31) y Plan Fase 06.
- **Pruebas posteriores:** Prueba física de copia y verificación SHA-256 antes de cerrar Fase 06.
