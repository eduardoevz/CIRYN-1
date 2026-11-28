"""Modelo completo CIRYNTransformer (Decoder-only Pre-RMSNorm + RoPE + SwiGLU + Weight Tying)."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import safetensors.torch as st
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ciryn.config.schema import ModelConfig
from ciryn.model.attention import CausalSelfAttention, KVCache
from ciryn.model.ffn import SwiGLU
from ciryn.model.norm import RMSNorm
from ciryn.model.rope import RotaryEmbedding


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class CIRYNOutput:
    """Salida estructurada del forward de `CIRYNTransformer`."""

    logits: Tensor
    loss: Tensor | None = None
    past_key_values: tuple[KVCache, ...] | None = None


class TransformerBlock(nn.Module):
    """Bloque Transformer Decoder-only Pre-RMSNorm con conexiones residuales."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm_attn = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.norm_ffn = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.ffn = SwiGLU(cfg)

    def forward(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        *,
        past_kv: KVCache | None = None,
        use_cache: bool = False,
    ) -> tuple[Tensor, KVCache | None]:
        attn_out, present_kv = self.attn(
            self.norm_attn(x),
            cos,
            sin,
            past_kv=past_kv,
            use_cache=use_cache,
        )
        h = x + attn_out
        out = h + self.ffn(self.norm_ffn(h))
        return out, present_kv


class CIRYNTransformer(nn.Module):
    """Modelo de lenguaje autoregresivo propio de CIRYN-1 (ADR-003 y ADR-004)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.config = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.emb_dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity()
        self.rope = RotaryEmbedding(
            head_dim=cfg.head_dim,
            max_seq_len=cfg.max_seq_len,
            theta=cfg.rope_theta,
        )
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self._init_weights()
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.tok_emb.weight

    def _init_weights(self) -> None:
        base_std = 0.02
        residual_std = base_std / math.sqrt(2.0 * self.config.n_layers)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=base_std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=base_std)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)

        # Escalado de proyecciones de salida residuales (estabilidad en profundidad)
        for block in self.blocks:
            assert isinstance(block, TransformerBlock)
            nn.init.normal_(block.attn.w_o.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.ffn.w_down.weight, mean=0.0, std=residual_std)

    def count_parameters(self, *, non_embedding: bool = False) -> int:
        """Cuenta parámetros entrenables únicos (sin doble conteo en Weight Tying)."""
        seen_ptrs: set[int] = set()
        total = 0
        for param in self.parameters():
            if not param.requires_grad:
                continue
            ptr = param.data_ptr()
            if ptr in seen_ptrs:
                continue
            seen_ptrs.add(ptr)
            total += param.numel()
        if non_embedding:
            total -= self.tok_emb.weight.numel()
        return total

    def forward(
        self,
        input_ids: Tensor,
        *,
        targets: Tensor | None = None,
        past_key_values: Sequence[KVCache] | None = None,
        use_cache: bool = False,
        ignore_index: int = -100,
    ) -> CIRYNOutput:
        """Ejecuta forward causal con soporte de pérdida (pretraining/SFT) y KV-cache."""
        if input_ids.ndim != 2:
            raise ValueError(
                f"input_ids debe tener forma (B, T), se recibió: {tuple(input_ids.shape)}"
            )
        _, seq_len = input_ids.shape
        if seq_len < 1:
            raise ValueError("La longitud de secuencia T debe ser >= 1.")

        if past_key_values is not None:
            if len(past_key_values) != self.config.n_layers:
                raise ValueError(
                    f"past_key_values debe tener {self.config.n_layers} capas, "
                    f"se recibieron {len(past_key_values)}."
                )
            pos_offset = past_key_values[0][0].shape[2]
        else:
            pos_offset = 0

        x = self.emb_dropout(self.tok_emb(input_ids))
        cos, sin = self.rope.get_cos_sin(seq_len, pos_offset=pos_offset, dtype=x.dtype)

        next_cache: list[KVCache] = []
        for idx, block in enumerate(self.blocks):
            assert isinstance(block, TransformerBlock)
            layer_past = past_key_values[idx] if past_key_values is not None else None
            x, present_kv = block(
                x,
                cos,
                sin,
                past_kv=layer_past,
                use_cache=use_cache,
            )
            if use_cache:
                assert present_kv is not None
                next_cache.append(present_kv)

        x = self.final_norm(x)
        logits: Tensor = self.lm_head(x)

        loss: Tensor | None = None
        if targets is not None:
            if targets.shape != input_ids.shape:
                raise ValueError(
                    f"targets {tuple(targets.shape)} debe coincidir con "
                    f"input_ids {tuple(input_ids.shape)}."
                )
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=ignore_index,
            )

        return CIRYNOutput(
            logits=logits,
            loss=loss,
            past_key_values=tuple(next_cache) if use_cache else None,
        )

    def save_safetensors(
        self,
        path: Path,
        *,
        extra_metadata: dict[str, str] | None = None,
    ) -> str:
        """Guarda pesos atómicamente en `.safetensors` preservando Weight Tying sin duplicación."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, Tensor] = {
            name: tensor.detach().cpu().contiguous()
            for name, tensor in self.state_dict().items()
        }
        if self.config.tie_word_embeddings:
            tensors.pop("lm_head.weight", None)

        metadata = {
            "model_name": self.config.name,
            "vocab_size": str(self.config.vocab_size),
            "n_layers": str(self.config.n_layers),
            "d_model": str(self.config.d_model),
            "tie_word_embeddings": str(self.config.tie_word_embeddings).lower(),
            "parameters": str(self.count_parameters()),
        }
        if extra_metadata:
            metadata.update({str(k): str(v) for k, v in extra_metadata.items()})

        tmp_path = path.with_suffix(path.suffix + ".tmp")
        st.save_file(tensors, str(tmp_path), metadata=metadata)
        tmp_path.replace(path)
        return _sha256_file(path)

    def load_safetensors(
        self,
        path: Path,
        *,
        device: str | torch.device = "cpu",
        expected_sha256: str | None = None,
    ) -> None:
        """Carga pesos `.safetensors`, valida SHA-256 opcional y re-enlaza Weight Tying."""
        if not path.exists():
            raise FileNotFoundError(f"Archivo safetensors no encontrado: {path}")
        if expected_sha256 is not None:
            actual = _sha256_file(path)
            if actual != expected_sha256:
                raise ValueError(
                    f"Corrupción detectada en {path.name}: "
                    f"esperado {expected_sha256}, obtenido {actual}."
                )

        tensors = st.load_file(str(path), device=str(device))
        if self.config.tie_word_embeddings and "lm_head.weight" not in tensors:
            tensors["lm_head.weight"] = tensors["tok_emb.weight"]

        self.load_state_dict(tensors, strict=True)
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.tok_emb.weight
