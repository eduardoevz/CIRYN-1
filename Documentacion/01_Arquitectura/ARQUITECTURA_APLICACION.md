# ARQUITECTURA DE LA APLICACIÓN CONVERSACIONAL LOCAL — CIRYN-1 STUDIO
## Documento Obligatorio #13 — `Documentacion/01_Arquitectura/`

- **Versión:** `1.1.0` *(Implementada en Fase 10; ampliada en Fase 12 con control `Min-p` y defaults calibrados `T=0.45, k=20, p=0.85, min_p=0.08`)*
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
        Coordinator --> Chat["ChatWorkspace.tsx (1fr)<br/>Multi-turno · Streaming SSE · Stop · Telemetría · Aviso experimental"]
        Coordinator --> Inspector["InspectorPanel.tsx (304px)<br/>Idioma ES/EN · 7 Sliders (incl. Min-p) + Seed · Modelo Activo · Barra 512 tok"]
        Coordinator <--> Storage["lib/storage.ts<br/>localStorage v1 (ciryn1.conversations.v1)"]
        Coordinator <--> ApiClient["lib/cirynApi.ts<br/>Fetch SSE ReadableStream · Errores tipados 429/503/network/aborted"]
    end
    ApiClient -->|HTTP/SSE localhost| FastAPI["FastAPI Local (127.0.0.1:8000)<br/>CIRYN-1-small-v1.0.0-beta (40.52 MB FP32 + Prefix KV-Cache)"]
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
- **Transparencia (Regla 16):** Muestra permanentemente la versión exacta servida (`CIRYN-1-small-v0.6.1-sft`), `10,621,184` parámetros, `SHA-256`, RAM del backend y el aviso `disclaimer_es` / `disclaimer_en` recibido desde `/model/info`.

---

## 3. Verificación Automatizada y E2E en Vivo (Medidas Reales)

| Verificación | Comando / Flujo | Resultado medido |
| :--- | :--- | :--- |
| **Pruebas unitarias (`cirynApi` + `storage`)** | `npm run test` (`node --test`) | **`6/6` aprobadas (`201 ms`)** — SSE UTF-8, `429`/`503`/offline/`AbortController`, CRUD + corrupción `localStorage` |
| **Tipado estricto TypeScript** | `npm run typecheck` (`tsc --noEmit`) | **`0` errores** (`strict: true`, `noUncheckedIndexedAccess: true`) |
| **Linter ESLint Next.js** | `npm run lint` | **`0` errores, `0` advertencias** |
| **Build de producción optimizado** | `npm run build` (`next build`) | **Éxito (`19.0 s`)** — Ruta `/`: **`19.5 kB`**, First Load JS: **`122 kB`** |
| **E2E en vivo (`127.0.0.1:8000` + `127.0.0.1:3000`)** | FastAPI + `next start` + `cirynApi.ts` | SSR `200 OK`; CORS verificado (`localhost:3000` y `127.0.0.1:3000`); ES multi-turno (`107–111 tok/s`, memoria de color exacta); EN (`78.5 tok/s`); cancelación `AbortController` tras 3 deltas liberando el candado (`lock_released_after_abort = true`, tras fix `INC-018`) |
| **Consumo combinado de RAM (`R10.1`)** | `psutil` sobre árboles `python` + `node` | FastAPI **`370.55 MB`** + Next.js `next start` **`200.14 MB`** = **`570.69 MB` totales** |

---

## 4. Arranque Local Recomendado

- **Un solo comando (recomendado, usa build ligero `next start`):**
  ```powershell
  uv run python scripts/start_ciryn_local.py
  ```
- **O en dos terminales independientes:**
  1. `uv run ciryn-api` (`http://127.0.0.1:8000`)
  2. `cd frontend && npm run start` (`http://127.0.0.1:3000`)
