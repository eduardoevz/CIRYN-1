# PLAN DE IMPLEMENTACIÓN — FASE 10: APLICACIÓN CONVERSACIONAL LOCAL
## CIRYN-1 — `Fases de implementacion/10_Aplicacion/`

- **Estado:** Plan preliminar elaborado en Fase 0 (NO iniciar sin aprobación humana — Regla 5 y Regla 20)

---

## 1. Identificación y Nombre de la Fase
**FASE 10 — Aplicación Conversacional Local de CIRYN-1 (Next.js + React + TypeScript).**

## 2. Objetivo General
Construir una interfaz web local limpia, profesional y autocontenida identificada como **CIRYN-1**, conectada exclusivamente al servidor FastAPI local de la Fase 09, que permita conversar con el modelo, controlar parámetros de generación, conservar historial local e inspeccionar la versión y estado del modelo en tiempo real.

## 3. Objetivos Específicos
1. Inicializar la aplicación aislada en `frontend/` con Next.js (App Router), React y TypeScript usando Node.js v24 (ya instalado).
2. Implementar la interfaz de chat multi-turno con visualización progresiva de tokens (SSE streaming), indicador de generación y cancelación (`AbortController`).
3. Implementar persistencia local del historial de conversaciones (IndexedDB / `localStorage`) sin servidor externo.
4. Implementar panel de configuración de generación (`temperature`, `top_p`, `top_k`, `repetition_penalty`, `max_new_tokens`), selector de idioma (ES/EN) y tarjeta de información de versión y estado de carga del modelo.
5. Verificar integración end-to-end contra la API local y redactar `ARQUITECTURA_APLICACION.md` (#13).

## 4. Alcance
- **Obligatorio:** Proyecto `frontend/` en Next.js + React + TypeScript, integración SSE con `http://127.0.0.1:8000`, historial local, controles de generación e idioma, estado/versión del modelo, pruebas de build/typecheck/integración y `ARQUITECTURA_APLICACION.md` (#13).
- **Opcional:** Exportación local de una conversación a Markdown/JSON para facilitar revisión de muestras.
- **Fuera de alcance:** Autenticación/cuentas de usuario, bases de datos remotas, conexión a OpenAI/Gemini/Claude/Groq o cualquier API externa de LLM, despliegue cloud público.

## 5. Actividades, 6. Tareas y 7. Subtareas
- **Act. 10.1 — Inicialización y estructura del frontend (Obligatoria)**
  - **T10.1.1:** Inicializar `frontend/` con TypeScript estricto y configuración mínima sin librerías redundantes (Regla 14).
  - **T10.1.2:** Configurar `.gitignore` para excluir `frontend/node_modules/` y `frontend/.next/`.
- **Act. 10.2 — Capa de cliente API y persistencia local (Obligatoria)**
  - **T10.2.1:** Implementar cliente tipado `src/lib/cirynApi.ts` para `/health`, `/model/info` y `/v1/chat` con lectura de SSE streaming y manejo de errores/desconexión del backend.
  - **T10.2.2:** Implementar almacenamiento local `src/lib/storage.ts` (crear, listar, renombrar y eliminar conversaciones locales).
- **Act. 10.3 — Componentes de interfaz CIRYN-1 (Obligatoria)**
  - **T10.3.1:** Barra lateral de conversaciones locales e identidad visual CIRYN-1.
  - **T10.3.2:** Área principal de chat multi-turno, indicador visual de generación, botón de detener generación y visualización clara de errores.
  - **T10.3.3:** Panel lateral/desplegable con parámetros de muestreo, selector de idioma de sistema (ES/EN) e indicador en vivo del estado de carga, nombre/versión del modelo (`CIRYN-1-...`) y métricas de la última respuesta (`tok/s`).
- **Act. 10.4 — Verificación, pruebas y documentación (Obligatoria)**
  - **T10.4.1:** Ejecutar `tsc --noEmit`, `npm run lint`, `npm run build` y pruebas de componentes/cliente API.
  - **T10.4.2:** Realizar verificación manual end-to-end (ES y EN, multi-turno, cancelación de stream, recarga de historial, desconexión controlada del backend).
  - **T10.4.3:** Redactar `Documentacion/01_Arquitectura/ARQUITECTURA_APLICACION.md` (#13), actualizar `MANUAL_INSTALACION.md` (#16) e `INFORME_CIERRE_FASE_10.md`.

## 8. Dependencias
- Cierre y aprobación de **Fase 09** (API FastAPI local validada y contratos JSON/SSE congelados).
- Node.js v24.19.0 / npm 11.17.0 (ya verificados en el equipo).

## 9. Orden de Ejecución
`Act. 10.1 (Setup frontend) → Act. 10.2 (Cliente API + Storage) → Act. 10.3 (UI CIRYN-1) → Act. 10.4 (Build, E2E y cierre Regla 19)`.

## 10. Tecnologías y Herramientas
Next.js, React, TypeScript, CSS moderno (Tailwind o CSS Modules según ligereza), Fetch SSE + `AbortController`, API local FastAPI.

## 11. Archivos y Módulos Involucrados
`frontend/package.json`, `frontend/tsconfig.json`, `frontend/src/app/*`, `frontend/src/components/*`, `frontend/src/lib/cirynApi.ts`, `frontend/src/lib/storage.ts`, `Documentacion/01_Arquitectura/ARQUITECTURA_APLICACION.md`, `Documentacion/00_Gobierno_del_Proyecto/MANUAL_INSTALACION.md`.

## 12. Estrategia de Implementación
Diseñar una interfaz sobria, clara y responsiva que comunique explícitamente al usuario que está interactuando con un modelo experimental local (mostrando versión exacta y parámetros). Cero dependencias pesadas innecesarias para mantener bajo consumo de RAM junto con el backend Python.

## 13. Pruebas Previstas
- Validación de tipos (`tsc --noEmit`), linting y compilación de producción (`npm run build`).
- Pruebas del cliente API ante respuestas válidas SSE, error `503/429` y timeout/desconexión del servidor local.
- Verificación manual E2E en navegador comprobando chat ES, chat EN, cambio de parámetros, recarga de página con persistencia local y consumo combinado de RAM (API + UI + navegador).

## 14. Criterios de Aceptación
1. `npm run build` y typecheck sin errores ni advertencias críticas.
2. Conversación multi-turno en tiempo real (streaming) funcionando 100% en local contra CIRYN-1 (sin llamadas a APIs externas).
3. Historial local, controles de generación, selector de idioma e indicador de versión/estado del modelo plenamente operativos.
4. `ARQUITECTURA_APLICACION.md`, `MANUAL_INSTALACION.md` actualizado e informe de cierre sincronizados en GitHub.

## 15. Riesgos
- **R10.1:** Consumo alto de RAM si se ejecutan simultáneamente `next dev`, navegador pesado y backend Python.
- **R10.2:** Problemas de CORS o buffering de SSE en localhost en Windows.

## 16. Plan de Contingencia
- **Ante R10.1:** Usar `next start` (build de producción ligero) durante sesiones largas de prueba en lugar de `next dev`.
- **Ante R10.2:** Configurar encabezados `Cache-Control: no-cache`, `X-Accel-Buffering: no` y CORS explícito para `http://localhost:3000` / `http://127.0.0.1:3000`.

## 17. Entregables
Aplicación completa en `frontend/`, scripts de arranque local documentados, evidencia de pruebas y verificación E2E, `ARQUITECTURA_APLICACION.md` e informe de cierre.

## 18. Condiciones para Considerar Terminada la Fase
Cumplimiento de los 13 pasos de la **Regla 19**, verificación E2E local completa y **aprobación humana explícita** para iniciar la Fase 11 (Integración Final y CIRYN-1 Beta).
