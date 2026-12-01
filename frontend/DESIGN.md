# Design System: CIRYN-1 Local Studio

> Semantic Design System specification authored following `stitch-design-taste` (Google Stitch native format) for **CIRYN-1** — a 100% local, from-scratch bilingual (ES/EN) 10.62M-parameter LLM workstation.

---

## 1. Visual Theme & Atmosphere

**Design Read:** Local experimental AI research workstation for bilingual technical builders, with a restrained architectural laboratory aesthetic — calm, instrument-grade precision without visual clutter, zero AI-hype clichés, and instant legibility across dark and light modes.

- **Density:** Daily App Balanced (`5 / 10`) — generous breathing room around conversation copy (`max-w-[65ch]`) paired with crisp, compact tabular telemetry in the right inspector.
- **Variance:** Structured Workstation (`5 / 10`) — three-pane asymmetric research layout (`260px` local history rail | fluid editorial chat canvas | `304px` collapsible telemetry & decoding inspector).
- **Motion:** Fluid CSS & Restrained Hardware Motion (`4 / 10`) — spring-damped transitions exclusively on `transform` and `opacity`; subtle live status pulse on connection indicator and streaming caret.

---

## 2. Color Palette & Roles

Calibrated strictly to **one singular accent color** (saturation `< 65%`, strictly banning AI purple/blue neon and pure `#000000`).

### Default Theme: Architectural Dark Studio (`data-theme="dark"`)
- **Graphite Canvas** (`#0E1116`) — Primary application canvas background (never pure black `#000000`).
- **Obsidian Surface** (`#151A22`) — Left sidebar, right inspector drawer, composer surface, and assistant reply containers.
- **Elevated Slate** (`#1C232E`) — Hover states, active conversation item, user message bubble fill, segmented controls.
- **Hairline Structural Border** (`rgba(226, 232, 240, 0.10)`) — `1px` spatial dividers separating panes, cards, and inputs.
- **Crisp Alabaster Ink** (`#E6EAF0`) — Primary headings, conversation prose, active labels.
- **Muted Instrument Gray** (`#8A94A6`) — Timestamps, token metrics, secondary hints, inactive controls.
- **Lab Signal Teal** (`#2FB3A4`) — **Singular accent** for primary Send action, active toggle states, slider track fills, focus rings, and streaming caret.
- **Lab Signal Teal Hover** (`#38C6B6`) — Hover elevation for primary CTA.
- **Operational Emerald** (`#34D399`) — Semantic `/health` online status indicator.
- **Thermal Amber** (`#F59E0B`) — Semantic `429` CPU-busy indicator and context-truncation notice.
- **Alert Coral** (`#F87171`) — Semantic offline/`503`/validation inline error state and Stop action highlight.

### Alternate Theme: Editorial Light Studio (`data-theme="light"`)
- **Warm Paper Canvas** (`#F7F7F5`) — Primary application background.
- **Pure Studio Surface** (`#FFFFFF`) — Sidebars, composer card, elevated controls.
- **Stone Wash** (`#EFEFED`) — Hover states, user message surface, segmented control track.
- **Whisper Ink Border** (`rgba(24, 24, 27, 0.10)`) — `1px` structural pane dividers.
- **Charcoal Ink** (`#18181B`) — Primary prose and headings.
- **Slate Steel** (`#52525B`) — Secondary metadata and labels.
- **Deep Laboratory Teal** (`#0F766E`) — Singular calibrated accent in light mode (WCAG AA contrast compliant).

---

## 3. Typography Rules

Loaded exclusively via `next/font/google` (zero external `<link>` tags, zero `Inter`, zero generic serifs).

- **Display & UI Sans:** `Geist` (`--font-geist-sans`) — Tight tracking (`-0.02em`) for brand header and empty-state title; clean weight-driven hierarchy (`500`/`600`) rather than oversized screaming headers.
- **Conversational Body:** `Geist` (`15px` / `0.9375rem`, relaxed line-height `1.65`, constrained to `65ch` max readable measure).
- **Technical Monospace:** `Geist Mono` (`--font-geist-mono`, `tabular-nums`) — Strictly required for model version (`CIRYN-1-small-v0.6.1-sft`), `SHA-256` prefix, parameter count (`10,621,184`), `tok/s`, `TTFT ms`, slider numeric readouts, and `512`-token context usage counter.

---

## 4. Component Stylings

- **Buttons:** Flat architectural finish with zero outer neon glow. Primary button fills with **Lab Signal Teal** (`#2FB3A4`, dark ink `#081412`), `10px` radius, tactile `active:scale-[0.98]`. Secondary/icon actions use transparent ghost surface transitioning to **Elevated Slate** (`#1C232E`) on hover. Minimum `44px × 44px` tap target on mobile.
- **Conversation Turns:** Clean vertical editorial rhythm separated by generous whitespace (`24px` gap). User messages sit in subtle right-aligned or bordered **Elevated Slate** capsules (`14px` radius, `1px` border); CIRYN-1 replies render left-aligned with a subtle teal monogram badge, crisp prose, and a quiet `Geist Mono` telemetry strip underneath (`134.3 tok/s · TTFT 19 ms · 32 tok · im_end`).
- **Composer Input:** Anchored dock at bottom of the chat canvas (`16px` radius, `1px` border, `2px` teal focus ring). Multi-line auto-growing textarea with inline character budget (`0 / 2000`), `Enter` to send / `Shift+Enter` newline, and morphing **Send** / **Stop** (`AbortController`) button.
- **Sliders & Inspector Controls:** Label on left, `Geist Mono` exact value on right, thin `4px` neutral track with teal fill and crisp circular thumb. Grouped by `1px` hairline top dividers (no heavy nested cards).
- **Context Window Bar:** Horizontal `6px` precision meter displaying `used / 512 tokens`, shifting to amber above `80%` utilization.
- **Loading & Streaming States:** Blinking `2px × 16px` Lab Signal Teal cursor at the end of streaming text plus subtle skeleton shimmer bars while awaiting first token (`TTFT`); never generic spinning circles.
- **Empty State:** Composed research welcome block featuring the CIRYN-1 geometric mark, concise bilingual subtitle, and an asymmetric 2×2 grid of real clickable ES/EN starter prompts.
- **Inline Error Banner:** Clean bordered status bar inside the chat dock with clear action button (`Reintentar` / `Retry`) for `429`, `503`, or offline backend states.

---

## 5. Layout Principles

- **Full-Viewport App Shell:** `min-h-[100dvh] h-[100dvh]` CSS Grid (`260px minmax(0, 1fr) 304px` on desktop `>= 1280px`; inspector collapses to toggleable drawer on `768px–1279px`; both sidebars collapse to clean slide-over drawers below `768px`).
- **Zero Overlapping Zones:** Strict spatial boundaries between top bar, scrollable message viewport, anchored composer, and permanent experimental disclaimer footer.
- **Zero Horizontal Overflow:** `overflow-x-hidden` on root and `break-words` on all long tokens/hashes.

---

## 6. Motion & Interaction

- Smooth panel collapse/open via `transform` and `opacity` (`180ms cubic-bezier(0.22, 1, 0.36, 1)`).
- Subtle status heartbeat animation on the green `/health` dot and streaming indicator (`prefers-reduced-motion` respected).
- Zero layout-thrashing animations on `width`, `height`, `top`, or `left`.

---

## 7. Anti-Patterns (Strictly Banned)

- **NO emojis** anywhere in code, headings, labels, or buttons (exclusively `@phosphor-icons/react` icons).
- **NO AI purple/violet/indigo neon gradients** or outer button glows.
- **NO pure black `#000000`** backgrounds.
- **NO `Inter` font** and **NO generic serif fonts**.
- **NO generic 3-equal-card marketing grids** or AI marketing clichés ("Supercharge", "Next-Gen", "Unleash", "Magic").
- **NO external LLM APIs, cloud telemetry, or fake placeholder metrics** — every displayed number (`version`, `SHA-256`, `RAM MB`, `tok/s`, `TTFT`) must come verbatim from `http://127.0.0.1:8000`.
