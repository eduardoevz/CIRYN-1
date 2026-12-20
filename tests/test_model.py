"""Pruebas matemáticas exhaustivas de CIRYNTransformer (Fase 04, Regla 8)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import torch

from ciryn.config import ModelConfig, load_project_config
from ciryn.model import CIRYNTransformer
from ciryn.utils import set_global_seed

REPO_ROOT = Path(__file__).resolve().parent.parent


def _tiny_cfg(*, n_heads: int = 4, n_kv_heads: int = 4, tie: bool = True) -> ModelConfig:
    return ModelConfig(
        name="CIRYN-Test-Tiny",
        vocab_size=512,
        n_layers=2,
        d_model=64,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        d_ff=192,
        max_seq_len=32,
        tie_word_embeddings=tie,
        bias=False,
        dropout=0.0,
    )


@pytest.mark.parametrize(
    ("profile_rel", "expected_total"),
    [
        ("configs/model/micro_7m.yaml", 7_407_872),
        ("configs/model/small_10m.yaml", 10_621_184),
        ("configs/model/plus_19m.yaml", 18_880_896),
        ("configs/model/exp_42m.yaml", 42_217_984),
    ],
)
def test_all_four_profiles_exact_parameter_counts(profile_rel: str, expected_total: int) -> None:
    cfg = load_project_config(
        REPO_ROOT / "configs" / "base.yaml",
        override_paths=(REPO_ROOT / profile_rel,),
        env={},
    )
    assert cfg.model is not None
    assert cfg.model.expected_parameters() == expected_total

    model = CIRYNTransformer(cfg.model)
    assert model.count_parameters() == expected_total
    assert model.count_parameters(non_embedding=True) == (
        expected_total - cfg.model.vocab_size * cfg.model.d_model
    )
    assert model.tok_emb.weight.data_ptr() == model.lm_head.weight.data_ptr()


@pytest.mark.parametrize(("n_heads", "n_kv_heads"), [(4, 4), (4, 2)])
def test_strict_causal_invariance_mha_and_gqa(n_heads: int, n_kv_heads: int) -> None:
    set_global_seed(42)
    cfg = _tiny_cfg(n_heads=n_heads, n_kv_heads=n_kv_heads)
    model = CIRYNTransformer(cfg)
    model.eval()

    x_orig = torch.randint(0, cfg.vocab_size, (2, 16), dtype=torch.long)
    x_perturbed = x_orig.clone()
    # Perturbar todos los tokens a partir de la posición t=8
    x_perturbed[:, 8:] = (x_perturbed[:, 8:] + 137) % cfg.vocab_size

    with torch.no_grad():
        logits_orig = model(x_orig).logits
        logits_pert = model(x_perturbed).logits

    assert logits_orig.shape == (2, 16, cfg.vocab_size)
    # Invarianza causal estricta: diferencia exacta 0.0 en posiciones 0..7
    max_past_diff = (logits_orig[:, :8, :] - logits_pert[:, :8, :]).abs().max().item()
    assert max_past_diff == 0.0
    # Posiciones futuras sí deben cambiar
    max_future_diff = (logits_orig[:, 8:, :] - logits_pert[:, 8:, :]).abs().max().item()
    assert max_future_diff > 0.0


@pytest.mark.parametrize(("n_heads", "n_kv_heads"), [(4, 4), (4, 2)])
def test_kv_cache_parity_single_token_and_chunked(n_heads: int, n_kv_heads: int) -> None:
    set_global_seed(7)
    cfg = _tiny_cfg(n_heads=n_heads, n_kv_heads=n_kv_heads)
    model = CIRYNTransformer(cfg)
    model.eval()

    x = torch.randint(0, cfg.vocab_size, (2, 12), dtype=torch.long)
    with torch.no_grad():
        full_logits = model(x).logits

        # Régimen 1 + 2: prefill de 6 tokens + decodificación incremental 1 token a la vez
        out_prefill = model(x[:, :6], use_cache=True)
        cache = out_prefill.past_key_values
        assert cache is not None
        step_logits = [out_prefill.logits]
        for t in range(6, 12):
            out_step = model(x[:, t : t + 1], past_key_values=cache, use_cache=True)
            cache = out_step.past_key_values
            step_logits.append(out_step.logits)
        incremental_logits = torch.cat(step_logits, dim=1)

        # Régimen 3: continuación por bloques (T_q=4 sobre past_len=8)
        out_p8 = model(x[:, :8], use_cache=True)
        out_chunk = model(x[:, 8:12], past_key_values=out_p8.past_key_values, use_cache=True)
        chunked_logits = torch.cat([out_p8.logits, out_chunk.logits], dim=1)

    assert torch.allclose(full_logits, incremental_logits, atol=1.0e-5, rtol=1.0e-4)
    assert torch.allclose(full_logits, chunked_logits, atol=1.0e-5, rtol=1.0e-4)


def test_gqa_repeats_kv_heads_and_matches_native_sdpa(monkeypatch: pytest.MonkeyPatch) -> None:
    """GQA llega a SDPA con K/V repetidos, equivale a `enable_gqa=True` y no agranda la caché."""
    set_global_seed(42)
    model = CIRYNTransformer(_tiny_cfg(n_heads=4, n_kv_heads=2)).eval()
    sdpa = torch.nn.functional.scaled_dot_product_attention
    calls = 0

    def checked_sdpa(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor:
        nonlocal calls
        calls += 1
        assert q.shape[1] == k.shape[1] == v.shape[1] == 4
        assert not kwargs.get("enable_gqa", False)
        out = sdpa(q, k, v, **kwargs)
        native = sdpa(q, k[:, ::2], v[:, ::2], enable_gqa=True, **kwargs)
        torch.testing.assert_close(out, native, rtol=0.0, atol=1e-5)
        return out

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", checked_sdpa)
    ids = torch.randint(0, model.config.vocab_size, (2, 12))
    with torch.no_grad():
        prefix = model(ids[:, :6], use_cache=True)
        single = model(ids[:, 6:7], past_key_values=prefix.past_key_values, use_cache=True)
        model(ids[:, 7:], past_key_values=single.past_key_values, use_cache=True)

    assert calls == 3 * model.config.n_layers
    assert prefix.past_key_values is not None
    assert all(k.shape[1] == v.shape[1] == 2 for k, v in prefix.past_key_values)


def test_base_50m_is_causal_and_cache_exact_at_full_context() -> None:
    """Perfil real de 50 M a T = 1024: causalidad, GQA 4:1 y caché KV (Fase 17, prueba 1)."""
    cfg = load_project_config(
        REPO_ROOT / "configs" / "base.yaml",
        override_paths=(REPO_ROOT / "configs" / "model" / "base_50m.yaml",),
        env={},
    ).model
    assert cfg is not None
    assert (cfg.max_seq_len, cfg.n_heads // cfg.n_kv_heads) == (1024, 4)
    set_global_seed(11)
    model = CIRYNTransformer(cfg).eval()
    assert model.count_parameters() == 50_675_200
    assert model.count_parameters(non_embedding=True) == 42_286_592

    x = torch.randint(0, cfg.vocab_size, (1, 1024))
    changed = x.clone()
    changed[0, 900:] = (changed[0, 900:] + 1) % cfg.vocab_size
    with torch.no_grad():
        full = model(x).logits
        assert torch.equal(model(changed).logits[:, :900], full[:, :900])

        cached = model(x[:, :1000], use_cache=True)
        steps = [cached.logits[:, -1:]]
        past = cached.past_key_values
        for t in range(1000, 1023):
            out = model(x[:, t : t + 1], past_key_values=past, use_cache=True)
            past = out.past_key_values
            steps.append(out.logits)
    assert past is not None and past[0][0].shape == (1, 2, 1023, 64)
    torch.testing.assert_close(torch.cat(steps, dim=1), full[:, 999:1023], rtol=1e-4, atol=1e-4)


def test_loss_initial_value_ignore_index_and_gradients() -> None:
    set_global_seed(42)
    cfg = load_project_config(
        REPO_ROOT / "configs" / "base.yaml",
        override_paths=(REPO_ROOT / "configs" / "model" / "micro_7m.yaml",),
        env={},
    ).model
    assert cfg is not None
    model = CIRYNTransformer(cfg)
    model.train()

    x = torch.randint(0, cfg.vocab_size, (2, 16), dtype=torch.long)
    y = torch.randint(0, cfg.vocab_size, (2, 16), dtype=torch.long)

    out = model(x, targets=y)
    assert out.loss is not None
    expected_init_loss = math.log(cfg.vocab_size)  # ln(16384) ~= 9.704
    assert abs(float(out.loss.item()) - expected_init_loss) < 0.6

    out.loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Gradiente ausente en {name}"
        assert torch.isfinite(param.grad).all(), f"Gradiente no finito en {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Gradiente nulo en {name}"

    # Verificar ignore_index=-100 (enmascaramiento SFT exacto)
    y_masked = y.clone()
    y_masked[:, :8] = -100
    with torch.no_grad():
        out_masked = model(x, targets=y_masked)
        assert out_masked.loss is not None
        expected_tail_loss = torch.nn.functional.cross_entropy(
            out_masked.logits[:, 8:, :].reshape(-1, cfg.vocab_size),
            y[:, 8:].reshape(-1),
        )
        assert torch.allclose(out_masked.loss, expected_tail_loss, atol=1.0e-6)


def test_safetensors_roundtrip_preserves_weight_tying_and_detects_corruption(
    tmp_path: Path,
) -> None:
    set_global_seed(99)
    cfg = _tiny_cfg(tie=True)
    m1 = CIRYNTransformer(cfg)
    m1.eval()

    weights_path = tmp_path / "model.safetensors"
    sha = m1.save_safetensors(weights_path, extra_metadata={"phase": "04"})
    assert weights_path.exists()
    # Verificar que no se duplicó lm_head.weight (~4 bytes * params + cabecera JSON)
    expected_tensor_bytes = m1.count_parameters() * 4
    assert weights_path.stat().st_size < expected_tensor_bytes + 4096

    m2 = CIRYNTransformer(cfg)
    m2.load_safetensors(weights_path, expected_sha256=sha)
    m2.eval()
    assert m2.tok_emb.weight.data_ptr() == m2.lm_head.weight.data_ptr()

    x = torch.randint(0, cfg.vocab_size, (2, 10), dtype=torch.long)
    with torch.no_grad():
        assert torch.equal(m1(x).logits, m2(x).logits)

    # Detección de corrupción SHA-256
    with pytest.raises(ValueError, match="Corrupción detectada"):
        m2.load_safetensors(weights_path, expected_sha256="0" * 64)


def test_sequence_length_overflow_and_determinism() -> None:
    cfg = _tiny_cfg()
    set_global_seed(123)
    m1 = CIRYNTransformer(cfg).eval()
    set_global_seed(123)
    m2 = CIRYNTransformer(cfg).eval()

    x = torch.randint(0, cfg.vocab_size, (1, 10), dtype=torch.long)
    with torch.no_grad():
        assert torch.equal(m1(x).logits, m2(x).logits)

    too_long = torch.randint(0, cfg.vocab_size, (1, cfg.max_seq_len + 1), dtype=torch.long)
    with pytest.raises(ValueError, match="excede max_seq_len"):
        m1(too_long)
