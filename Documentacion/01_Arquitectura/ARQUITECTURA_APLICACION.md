# ARQUITECTURA DE LA APLICACIÓN CONVERSACIONAL LOCAL — CIRYN-1 STUDIO
## Documento Obligatorio #13 — `Documentacion/01_Arquitectura/`

- **Versión:** `1.1.0-beta` *(Implementada en Fase 10; ampliada en Fase 12 con `Min-p` y en Fase 15 con Mini-RAG local SQLite FTS5/BM25, selector Top-k `1/2/3`, estado en vivo de `ciryn_kb_v1.sqlite` y visor colapsable de fuentes citadas)*
- **Fecha:** 2026-12-01
- **Gobernanza:** `ADR-001`, `ADR-005`, Regla 7, Regla 8, Regla 10, Regla 12, Regla 14 y Regla 16
- **Directorio aislado:** `frontend/` (Next.js `15.5` App Router + React `19` + TypeScript `5.8` `strict: true` + Tailwind CSS v4 + `@phosphor-icons/react`)
- **Sistema de diseño semántico:** `frontend/DESIGN.md` (formato nativo Google Stitch `stitch-design-taste`)
- **Backend acoplado:** Exclusivamente el servidor local FastAPI de Fase 09 (`http://127.0.0.1:8000`; cero APIs externas de LLM)

---

## 1. Arquitectura de Componentes y Flujo de Datos

```mermaid
flowchart TB
    subgraph NextApp["frontend/ — Next.js App Router (127.0.0.1:3000)"]
        Layout["app/layout.tsx (RSC)<br/>Geist + Geist Mono vía next/font"] --> Page["app/page.tsx"]
        Page --> Coordinator["CirynApp.tsx ('use client')<br/>Estado de conversaciones · AbortController · Polling /health"]
        Coordinator --> Sidebar["Sidebar.tsx (264px)<br/>Historial local · Renombrar/Eliminar · Export MD/JSON · Estado API"]
        Coordinator --> Chat["ChatWorkspace.tsx (1fr)<br/>Multi-turno · Streaming SSE · Fuentes RAG colapsables · Stop · Telemetría"]
        Coordinator --> Inspector["InspectorPanel.tsx (304px)<br/>Idioma ES/EN · Toggle RAG + Top-k (1-3) · 7 Sliders (incl. Min-p) · Modelo Activo"]
        Coordinator <--> Storage["lib/storage.ts<br/>localStorage v1 (ciryn1.conversations.v1)"]
        Coordinator <--> ApiClient["lib/cirynApi.ts<br/>Fetch SSE (sources/delta/done) · Errores tipados 429/503/network/aborted"]
    end
    ApiClient -->|HTTP/SSE localhost| FastAPI["FastAPI Local (127.0.0.1:8000)<br/>CIRYN-1-small-v1.1.0-beta (40.52 MB FP32 + Prefix KV-Cache + SQLite FTS5)"]
```

### Separación estricta de responsabilidades
1. **Server Component shell (`app/layout.tsx`, `app/page.tsx`):** carga tipografías `Geist` y `Geist Mono` con `next/font/google` (sin `<link>` externos) y metadata HTML; cero estado global en servidor.
2. **Capa de red pura (`src/lib/cirynApi.ts`):** agnóstica a React y comprobable con `node --test`. Implementa `parseSseBuffer()` resistente a particiones arbitrarias de chunks TCP/UTF-8, `fetchHealth()`, `fetchModelInfo()` y `streamChat()` con `AbortController` y mapeo tipado de `429` (`busy`), `503` (`unavailable`), `422` (`validation`), `network` y `aborted`.
3. **Capa de persistencia local (`src/lib/storage.ts`):** CRUD completo sobre `localStorage` (`ciryn1.conversations.v1` y `ciryn1.preferences.v1`) con recuperación segura ante JSON corrupto y exportación directa a Markdown y JSON.
4. **Componentes UI desacoplados (`src/components/`):** `Sidebar`, `ChatWorkspace`, `InspectorPanel` y `CirynApp` con colapso responsivo limpio a 1 columna + cajones deslizables en `< 768px` (`min-h-[100dvh]`, cero scroll horizontal).

---

## 2. Sistema de Diseño (`frontend/DESIGN.md`)

- **Dirección estética:** *Architectural Dark Studio* por defecto (`#0E1116` canvas grafito, `#151A22` superficies, `#1C232E` elevado, `#E6EAF0` texto, `#8A94A6` metadatos y acento único calibrado Teal `#2FB3A4`), con botón integrado para alternar a *Editorial Light Studio* (`#F7F7F5`, `#FFFFFF`, `#18181B`, `#0F766E`).
- **Tipografía e iconografía:** `Geist` para prosa conversacional (`max-w-[65ch]`), `Geist Mono` (`tabular-nums`) para `SHA-256`, parámetros, `tok/s`, `TTFT` y ventana de `512` tokens; iconografía exclusivamente de `@phosphor-icons/react` (cero emojis, cero gradientes morados neón).
- **Transparencia (Regla 16):** Muestra permanentemente la versión exacta servida (`CIRYN-1-small-v1.1.0-beta`), `10,621,184` parámetros, `SHA-256`, estado del índice local `ciryn_kb_v1.sqlite` (`25,272` fichas, `16.41 MB`), fuentes consultadas por turno (`SourcesDisclosure` colapsable con título, fuente, licencia, puntaje y latencia ms), RAM del backend y el aviso `disclaimer_es` / `disclaimer_en` recibido desde `/model/info`.

---

## 3. Verificación Automatizada y E2E en Vivo (Medidas Reales — `v1.1.0-beta`)

| Verificación | Comando / Flujo | Resultado medido (`Fase 15 / v1.1.0-beta`) |
| :--- | :--- | :--- |
| **Pruebas unitarias (`cirynApi` + `storage`)** | `npm run test` (`node --test`) | **`6/6` aprobadas** — SSE (`sources` + `delta` + `done`) UTF-8 partido, `429`/`503`/offline/`AbortController`, persistencia `ragEnabled`/`ragTopK` y recuperación `localStorage` |
| **Tipado estricto TypeScript** | `npm run typecheck` (`tsc --noEmit`) | **`0` errores** (`strict: true`, `noUncheckedIndexedAccess: true`) |
| **Linter ESLint Next.js** | `npm run lint` | **`0` errores, `0` advertencias** |
| **Build de producción optimizado** | `npm run build` (`next build`) | **Éxito (`10.6 s`)** — Ruta `/`: **`23.2 kB`**, First Load JS: **`126 kB`** |
| **E2E en vivo (`e2e_v1_1_verification.json`)** | FastAPI `v1.1.0-beta` + `next start` + CLI + `ciryn-rag-index` | SSR `200 OK`; CORS verificado; SSE ES `"Francia"` (`sources` antes de `delta`, `2.82 ms`, `"París"`, `97.7 tok/s`), EN `Water (H2O)` (`2.92 ms`, `113.8 tok/s`), saludo casual sin fuentes, `rag_enabled=false`, ciclo dinámico `user_docs` (`"Proyecto Orión-99"` → `"DELTA-7741"`) y `AbortController` (`lock_released_after_abort = true`) |
| **Consumo combinado de RAM (`<= 700 MB`)** | `psutil` sobre árboles `python` + `node` | FastAPI **`412.00 MB`** + Next.js `next start` **`175.05 MB`** = **`587.05 MB` totales** |

---

## 4. Arranque Local Recomendado

- **Un solo comando (recomendado, usa build ligero `next start`):**
  ```powershell
  uv run python scripts/start_ciryn_local.py
  ```
- **O en dos terminales independientes:**
  1. `uv run ciryn-api` (`http://127.0.0.1:8000`)
  2. `cd frontend && npm run start` (`http://127.0.0.1:3000`)
