# PLAN DE IMPLEMENTACIÓN — FASE 04: ARQUITECTURA DEL MODELO
## CIRYN-1 — `Fases de implementacion/04_Arquitectura_del_Modelo/`

- **Estado:** Plan preliminar elaborado en Fase 0 (NO iniciar sin aprobación humana — Regla 5 y Regla 20)

---

## 1. Identificación y Nombre de la Fase
**FASE 04 — Implementación Modular y Verificación Matemática del Transformer `CIRYNTransformer`.**

## 2. Objetivo General
Implementar desde cero en PyTorch puro la arquitectura Decoder-only Transformer de CIRYN-1 (`RoPE`, `Pre-RMSNorm`, `SwiGLU`, atención causal con soporte MHA/GQA y KV-cache, `Weight Tying`), parametrizada por YAML para todos los perfiles (`Micro`, `Small`, `Plus`, `Exp`), y verificar su corrección matemática y rendimiento base en CPU.

## 3. Objetivos Específicos
1. Definir perfiles YAML oficiales en `configs/model/` (`micro_7m.yaml`, `small_10m.yaml`, `plus_19m.yaml`, `exp_42m.yaml`) validados por Pydantic.
2. Implementar los bloques modulares `RMSNorm`, `RotaryEmbedding` (RoPE), `CausalSelfAttention` (MHA/GQA + KV-cache opcional + `F.scaled_dot_product_attention`), `SwiGLU`, `TransformerBlock` y `CIRYNTransformer`.
3. Implementar inicialización controlada de pesos (escalado residual $\frac{0.02}{\sqrt{2L}}$) y cálculo exacto de Cross-Entropy con soporte `ignore_index=-100`.
4. Verificar mediante pruebas matemáticas estrictas: dimensiones, conteo exacto de parámetros (`10,621,184` en `Small`), **invarianza causal absoluta**, flujo de gradientes sin NaN/Inf y serialización en `.safetensors`.
5. Medir el primer micro-benchmark real de forward + backward en el Intel Core i5-1135G7 (tiempo/paso y RAM RSS) y redactar `ARQUITECTURA_MODELO_CIRYN_1.md` (#5).

## 4. Alcance
- **Obligatorio:** Paquete `src/ciryn/model/`, perfiles YAML, pruebas unitarias exhaustivas (`tests/test_model.py`), script de perfilado `scripts/benchmark_model.py`, documentación de arquitectura (#5).
- **Opcional:** Script de validación de compatibilidad con `torch.export` / ONNX para inferencia futura.
- **Fuera de alcance:** Entrenamiento sobre datos reales (Fase 05/06), decodificadores avanzados de texto (Fase 09) o modificación del tokenizador.

## 5. Actividades, 6. Tareas y 7. Subtareas
- **Act. 4.1 — Contratos de configuración del modelo (Obligatoria)**
  - **T4.1.1:** Definir esquema `ModelConfig` (validando divisibilidad `d_model % n_heads == 0`, `n_heads % n_kv_heads == 0`, `head_dim % 2 == 0` para RoPE).
  - **T4.1.2:** Crear archivos YAML para `Micro` (7.41M), `Small` (10.62M), `Plus` (18.88M) y `Exp` (42.22M).
- **Act. 4.2 — Implementación modular en `src/ciryn/model/` (Obligatoria)**
  - **T4.2.1:** Implementar `norm.py` (`RMSNorm` en FP32 estable).
  - **T4.2.2:** Implementar `rope.py` (precomputación de frecuencias $\cos/\sin$ con soporte de desplazamiento `pos_offset` para KV-cache).
  - **T4.2.3:** Implementar `attention.py` (`CausalSelfAttention` con `W_q, W_k, W_v, W_o` sin bias, soporte GQA y máscara causal explícita + `F.scaled_dot_product_attention`).
  - **T4.2.4:** Implementar `ffn.py` (`SwiGLU`: `W_gate`, `W_up`, `W_down` sin bias).
  - **T4.2.5:** Implementar `transformer.py` (`TransformerBlock`, `CIRYNTransformer`, `Weight Tying`, inicialización escalada, método `count_parameters()` y `save_safetensors` / `load_safetensors`).
- **Act. 4.3 — Verificación matemática y pruebas (Obligatoria)**
  - **T4.3.1:** Implementar `tests/test_model.py` cubriendo:
    - *ST4.3.1a:* Conteo exacto de parámetros por perfil (`7,407,872` Micro; `10,621,184` Small; `18,880,896` Plus; `42,217,984` Exp).
    - *ST4.3.1b:* Prueba de **atención causal estricta** (perturbar cualquier token en posición $> t$ debe alterar en `0.0` los logits en posiciones $\le t$).
    - *ST4.3.1c:* Prueba de **paridad KV-cache** (forward completo vs incremental token a token, `torch.allclose` con `atol=1e-5`).
    - *ST4.3.1d:* Prueba de **Weight Tying** (`model.tok_emb.weight.data_ptr() == model.lm_head.weight.data_ptr()`).
    - *ST4.3.1e:* Prueba de **backward y gradientes** (todos los parámetros entrenables reciben gradientes finitos no nulos; loss inicial aleatoria cercana a $\ln(16384) \approx 9.704$).
    - *ST4.3.1f:* Prueba de guardado/carga con `safetensors` preservando Weight Tying sin duplicar memoria.
- **Act. 4.4 — Micro-benchmark local en CPU y documentación (Obligatoria)**
  - **T4.4.1:** Ejecutar `scripts/benchmark_model.py` sobre `Micro` y `Small` (10 pasos sintéticos forward+backward, midiendo tokens/s, GFLOP/s reales y pico RAM con `psutil`, probando `threads=3` y `threads=4`).
  - **T4.4.2:** Redactar `Documentacion/01_Arquitectura/ARQUITECTURA_MODELO_CIRYN_1.md` e informe de cierre.

## 8. Dependencias
- Cierre y aprobación de **Fase 01** (entorno PyTorch CPU + `ciryn.config`).
- Contrato de vocabulario $V = 16{,}384$ definido en ADR-002 / Fase 02.

## 9. Orden de Ejecución
`Act. 4.1 (Configs) → Act. 4.2 (Módulos Transformer) → Act. 4.3 (Tests matemáticos) → Act. 4.4 (Benchmark real CPU y Docs) → Cierre Regla 19`.

## 10. Tecnologías y Herramientas
PyTorch CPU (`torch.nn`, `F.scaled_dot_product_attention`), `safetensors`, `pydantic`, `pytest`, `psutil`.

## 11. Archivos y Módulos Involucrados
`configs/model/*.yaml`, `src/ciryn/model/norm.py`, `src/ciryn/model/rope.py`, `src/ciryn/model/attention.py`, `src/ciryn/model/ffn.py`, `src/ciryn/model/transformer.py`, `scripts/benchmark_model.py`, `tests/test_model.py`, `Documentacion/01_Arquitectura/ARQUITECTURA_MODELO_CIRYN_1.md`.

## 12. Estrategia de Implementación
Diseño modular limpio sin dependencias de `transformers` (Hugging Face) para el modelo: todo el Transformer es código propio, auditable y educativo en PyTorch puro. Separar `forward` de entrenamiento (`use_cache=False`) y de inferencia (`use_cache=True`) bajo una misma interfaz limpia.

## 13. Pruebas Previstas
Todas las enumeradas en ST4.3.1a–f más prueba de `ignore_index=-100` en el cálculo de pérdida y prueba de determinismo bajo semilla fija.

## 14. Criterios de Aceptación
1. Conteo de parámetros coincide al entero exacto con las especificaciones del Plan Maestro.
2. 100% de pruebas en `tests/test_model.py` aprobadas (incluyendo invarianza causal estricta y paridad KV-cache).
3. Micro-benchmark real en `CIRYN-1-Small` confirma RAM RSS ≤ 3.0 GB y registra tokens/s reales sin suposiciones.
4. `ARQUITECTURA_MODELO_CIRYN_1.md` e informe de cierre completos.

## 15. Riesgos
- **R4.1:** Error sutil de fuga futura en la máscara causal al combinar `is_causal=True` con `past_key_values` (KV-cache).
- **R4.2:** `safetensors` rechaza tensores compartidos (Weight Tying) si no se maneja adecuadamente al serializar/deserializar.
- **R4.3:** Consumo de RAM inesperado en `Small` con `B=4, T=512`.

## 16. Plan de Contingencia
- **Ante R4.1:** Construir máscara explícita cuando `past_key_values is not None` y validar siempre con la prueba de perturbación causal.
- **Ante R4.2:** Guardar únicamente `tok_emb.weight` (o usar `save_model` de `safetensors.torch` / excluir `lm_head.weight` al guardar y re-enlazar el peso al cargar), verificado en test unitario.
- **Ante R4.3:** Reducir micro-batch a `B=2` con `grad_accum=32` o activar `torch.utils.checkpoint` (gradient checkpointing) tras medir impacto en velocidad.

## 17. Entregables
Paquete `ciryn.model`, perfiles `configs/model/*.yaml`, `tests/test_model.py`, `scripts/benchmark_model.py`, reporte de benchmark CPU real, `ARQUITECTURA_MODELO_CIRYN_1.md` e informe de cierre.

## 18. Condiciones para Considerar Terminada la Fase
Cumplimiento de los 13 pasos de la **Regla 19**, verificación de criterios de aceptación y **aprobación humana explícita** para iniciar Fase 05.
