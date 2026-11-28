"""Esquemas Pydantic v2 para la configuración de CIRYN-1."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ProjectMetadata(BaseModel):
    """Metadatos generales del proyecto CIRYN-1."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(default="CIRYN-1", min_length=1)
    version: str = Field(default="0.1.0-env", min_length=1)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    languages: tuple[str, ...] = Field(default=("es", "en"), min_length=1)


class PathsConfig(BaseModel):
    """Rutas de trabajo del proyecto, resolubles respecto a la raíz o absolutas."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    data_dir: Path = Field(default=Path("data"))
    checkpoint_dir: Path = Field(default=Path("checkpoints"))
    experiments_dir: Path = Field(default=Path("experiments"))
    logs_dir: Path = Field(default=Path("logs"))

    def resolve_from(self, root: Path) -> PathsConfig:
        """Devuelve una copia con todas las rutas relativas resueltas desde `root`."""
        base = root.resolve()
        return PathsConfig(
            data_dir=self.data_dir if self.data_dir.is_absolute() else base / self.data_dir,
            checkpoint_dir=(
                self.checkpoint_dir
                if self.checkpoint_dir.is_absolute()
                else base / self.checkpoint_dir
            ),
            experiments_dir=(
                self.experiments_dir
                if self.experiments_dir.is_absolute()
                else base / self.experiments_dir
            ),
            logs_dir=self.logs_dir if self.logs_dir.is_absolute() else base / self.logs_dir,
        )


class HardwareConfig(BaseModel):
    """Configuración y límites responsables de hardware (Regla 10)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    device: Literal["cpu", "cuda"] = "cpu"
    dtype: Literal["float32"] = "float32"
    num_threads: int = Field(default=4, ge=1, le=32)
    max_ram_gb: float = Field(default=3.0, gt=0.5, le=64.0)


class BackupConfig(BaseModel):
    """Configuración del destino externo de respaldo de checkpoints (Regla 18)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: Literal["gdrive", "external_disk", "custom"] = "gdrive"
    folder_name: str = Field(default="CIRYN-1-Backups", min_length=1)


class ModelConfig(BaseModel):
    """Especificación arquitectónica validada para `CIRYNTransformer`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    vocab_size: int = Field(ge=256, le=65535)
    n_layers: int = Field(ge=1, le=128)
    d_model: int = Field(ge=64, le=8192)
    n_heads: int = Field(ge=1, le=128)
    n_kv_heads: int = Field(ge=1, le=128)
    d_ff: int = Field(ge=128, le=32768)
    max_seq_len: int = Field(ge=32, le=32768)
    rope_theta: float = Field(default=10000.0, gt=0.0)
    rms_norm_eps: float = Field(default=1.0e-6, gt=0.0, lt=1.0e-2)
    tie_word_embeddings: bool = True
    bias: bool = False
    dropout: float = Field(default=0.0, ge=0.0, lt=0.5)

    @property
    def head_dim(self) -> int:
        """Dimensión por cabeza de atención."""
        return self.d_model // self.n_heads

    @model_validator(mode="after")
    def validate_dimensions(self) -> ModelConfig:
        """Valida restricciones matemáticas de atención, GQA y RoPE."""
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) debe ser divisible entre n_heads ({self.n_heads})."
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) debe ser múltiplo entero de "
                f"n_kv_heads ({self.n_kv_heads})."
            )
        if self.head_dim % 2 != 0:
            raise ValueError(
                f"head_dim ({self.head_dim}) debe ser par para aplicar RoPE correctamente."
            )
        return self

    def expected_parameters(self) -> int:
        """Calcula el conteo exacto de parámetros entrenables (RoPE+RMSNorm+SwiGLU)."""
        emb = self.vocab_size * self.d_model
        kv_dim = self.n_kv_heads * self.head_dim
        attn_weights = 2 * self.d_model * self.d_model + 2 * self.d_model * kv_dim
        attn_bias = (2 * self.d_model + 2 * kv_dim) if self.bias else 0
        ffn_weights = 3 * self.d_model * self.d_ff
        ffn_bias = (2 * self.d_ff + self.d_model) if self.bias else 0
        norms_per_layer = 2 * self.d_model
        blocks = self.n_layers * (
            attn_weights + attn_bias + ffn_weights + ffn_bias + norms_per_layer
        )
        final_norm = self.d_model
        lm_head = 0 if self.tie_word_embeddings else emb
        return emb + blocks + final_norm + lm_head


class ProjectConfig(BaseModel):
    """Configuración integral resuelta e inmutable de CIRYN-1."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    project: ProjectMetadata = Field(default_factory=ProjectMetadata)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    backup: BackupConfig = Field(default_factory=BackupConfig)
    model: ModelConfig | None = None
