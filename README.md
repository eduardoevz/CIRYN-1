# CIRYN-1

**CIRYN-1** es la primera iniciativa formal de investigación y desarrollo de un modelo de lenguaje propio (**Decoder-only Transformer autoregresivo entrenado desde pesos aleatorios**) de **CIRYN — Artificial Intelligence Research & Development**.

## Principios clave

- **Entrenamiento genuino desde cero:** tokenizador propio (`Byte-Level BPE`, `16,384` tokens, balance `55% ES / 45% EN`), pipeline de datos auditable y pesos inicializados aleatoriamente.
- **Diseño realista para hardware local:** optimizado para ejecución inicial en **Windows 11 x64 CPU (Intel Core i5-1135G7, 16 GB RAM DDR4-3200, sin GPU dedicada)** con arquitectura escalable a GPU en generaciones futuras.
- **Ingeniería disciplinada y auditable:** todo el desarrollo se rige por las 20 reglas del [Reglamento General de Desarrollo](Documentacion/00_Gobierno_del_Proyecto/REGLAMENTO_GENERAL_DE_DESARROLLO.md).

## Perfiles de modelo aprobados

| Perfil | Capas ($L$) | $d_{\text{model}}$ | Cabezas ($Q / KV$) | $d_{\text{ff}}$ (SwiGLU) | Contexto ($T$) | Vocabulario ($V$) | Parámetros exactos | Uso |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :---: | :--- |
| `CIRYN-1-Micro` | 4 | 256 | 4 / 4 | 704 | 256 | 16,384 | **7,407,872** (7.41M) | Desarrollo y pruebas de humo (Fases 4–5) |
| `CIRYN-1-Small` | 8 | 256 | 4 / 4 | 704 | 512 | 16,384 | **10,621,184** (10.62M) | Objetivo principal en CPU local (Alpha/Beta) |

## Estructura principal

- `Documentacion/` — Documentación oficial permanente (Regla 1).
- `Fases de implementacion/` — Plan Maestro y planes individuales de las Fases 01–11 (Regla 3).
- `configs/` — Única fuente de verdad en YAML para perfiles de hardware, modelo, datos, entrenamiento e inferencia.
- `src/ciryn/` — Código fuente modular del proyecto.
- `scripts/` — Puntos de entrada reproducibles por fase.
- `tests/` — Suite automatizada de pruebas (`pytest`).

## Instalación rápida (Fase 01)

Consulta la guía completa en [MANUAL_INSTALACION.md](Documentacion/00_Gobierno_del_Proyecto/MANUAL_INSTALACION.md):

```powershell
uv sync --python 3.11 --extra dev
uv run python scripts/check_env.py
uv run pytest
```
