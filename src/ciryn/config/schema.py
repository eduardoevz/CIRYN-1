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


class TokenizerSourceConfig(BaseModel):
    """Especificación verificable de una fuente streaming para el tokenizador (Regla 11)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    hf_repo: str = Field(min_length=1)
    hf_config: str = Field(min_length=1)
    split: str = Field(default="train", min_length=1)
    text_field: str = Field(default="text", min_length=1)
    language: Literal["es", "en"]
    license: str = Field(min_length=1)
    train_target_mb: float = Field(gt=0.0, le=500.0)
    eval_target_mb: float = Field(gt=0.0, le=100.0)


class TokenizerConfig(BaseModel):
    """Especificación inmutable para entrenamiento y validación de `CIRYN-Tok-v1`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(default="CIRYN-Tok-v1", min_length=1)
    version: str = Field(default="1.0.0", min_length=1)
    algorithm: Literal["byte_level_bpe", "unigram"] = "byte_level_bpe"
    vocab_size: int = Field(default=16384, ge=512, le=65535)
    min_frequency: int = Field(default=2, ge=1, le=100)
    normalization: Literal["NFC"] = "NFC"
    pretokenizer_regex: str = Field(min_length=1)
    special_tokens: tuple[str, ...] = Field(min_length=8, max_length=64)
    artifact_dir: Path = Field(default=Path("artifacts/tokenizer/ciryn_tok_v1"))
    sample_dir: Path = Field(default=Path("data/tokenizer_sample"))
    min_doc_chars: int = Field(default=200, ge=10)
    max_doc_chars: int = Field(default=25000, ge=500)
    lang_confidence_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    max_fertility_ratio_es_en: float = Field(default=1.15, ge=1.0, le=2.0)
    run_unigram_comparison: bool = True
    sources: tuple[TokenizerSourceConfig, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_tokenizer_contract(self) -> TokenizerConfig:
        """Verifica unicidad de tokens especiales y presencia de fuentes ES y EN."""
        if len(set(self.special_tokens)) != len(self.special_tokens):
            raise ValueError("special_tokens no puede contener duplicados.")
        required = {"<|pad|>", "<|bos|>", "<|eos|>", "<|im_start|>", "<|im_end|>"}
        missing = required - set(self.special_tokens)
        if missing:
            raise ValueError(f"Faltan tokens especiales obligatorios: {sorted(missing)}")
        if self.max_doc_chars < self.min_doc_chars:
            raise ValueError("max_doc_chars debe ser >= min_doc_chars.")
        langs = {src.language for src in self.sources}
        if not {"es", "en"}.issubset(langs):
            raise ValueError("El tokenizador bilingüe requiere fuentes para 'es' y 'en'.")
        return self


class DataSourceConfig(BaseModel):
    """Especificación auditable de una fuente del pipeline de pretraining (Regla 11)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    hf_repo: str = Field(min_length=1)
    hf_config: str = Field(default="default", min_length=1)
    split: str = Field(default="train", min_length=1)
    text_field: str = Field(default="text", min_length=1)
    category: str = Field(min_length=1)
    language: Literal["es", "en"]
    license: str = Field(min_length=1)
    raw_target_mb: float = Field(gt=0.0, le=5000.0)
    clean_target_mb: float = Field(gt=0.0, le=5000.0)

    @model_validator(mode="after")
    def validate_targets(self) -> DataSourceConfig:
        if self.raw_target_mb < self.clean_target_mb:
            raise ValueError(
                f"raw_target_mb ({self.raw_target_mb}) debe ser >= "
                f"clean_target_mb ({self.clean_target_mb}) en {self.id}."
            )
        return self


class DataQualityConfig(BaseModel):
    """Umbrales deterministas de limpieza, calidad anti-OCR, idioma y PII."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_chars: int = Field(default=250, ge=20)
    max_chunk_chars: int = Field(default=25000, ge=500)
    max_chunks_per_doc: int = Field(default=8, ge=1, le=100)
    min_alpha_ratio: float = Field(default=0.65, gt=0.0, le=1.0)
    max_symbol_ratio: float = Field(default=0.15, ge=0.0, le=1.0)
    min_mean_word_len: float = Field(default=3.0, gt=1.0, le=10.0)
    max_mean_word_len: float = Field(default=14.0, ge=5.0, le=30.0)
    max_dup_line_ratio: float = Field(default=0.30, ge=0.0, le=1.0)
    lang_snippet_chars: int = Field(default=300, ge=50, le=1000)
    lang_confidence_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    max_pii_matches_per_doc: int = Field(default=5, ge=0, le=50)

    @model_validator(mode="after")
    def validate_bounds(self) -> DataQualityConfig:
        if self.max_chunk_chars < self.min_chars:
            raise ValueError("max_chunk_chars debe ser >= min_chars.")
        if self.max_mean_word_len <= self.min_mean_word_len:
            raise ValueError("max_mean_word_len debe ser > min_mean_word_len.")
        return self


class DataDedupConfig(BaseModel):
    """Parámetros de deduplicación aproximada MinHash LSH y descontaminación 13-gramas."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    minhash_num_perm: int = Field(default=64, ge=16, le=256)
    minhash_ngram_size: int = Field(default=5, ge=2, le=10)
    minhash_threshold: float = Field(default=0.80, gt=0.3, lt=1.0)
    minhash_max_shingles_per_doc: int = Field(default=500, ge=50, le=5000)
    decontam_ngram_size: int = Field(default=13, ge=5, le=25)
    decontam_index_stride: int = Field(default=6, ge=1, le=13)


class DataPipelineConfig(BaseModel):
    """Configuración integral e inmutable del pipeline de datos Fase 03."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str = Field(default="v1", min_length=1)
    tokenizer_dir: Path = Field(default=Path("artifacts/tokenizer/ciryn_tok_v1"))
    raw_dir: Path = Field(default=Path("data/raw/v1"))
    processed_dir: Path = Field(default=Path("data/processed/v1"))
    tokenized_dir: Path = Field(default=Path("data/tokenized/v1"))
    shuffle_buckets: int = Field(default=16, ge=2, le=64)
    val_tokens_per_lang: int = Field(default=5_000_000, ge=100)
    test_tokens_per_lang: int = Field(default=5_000_000, ge=100)
    quality: DataQualityConfig = Field(default_factory=DataQualityConfig)
    dedup: DataDedupConfig = Field(default_factory=DataDedupConfig)
    sources: tuple[DataSourceConfig, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_bilingual_sources(self) -> DataPipelineConfig:
        langs = {s.language for s in self.sources}
        if not {"es", "en"}.issubset(langs):
            raise ValueError("El pipeline de datos requiere fuentes para 'es' y 'en'.")
        ids = [s.id for s in self.sources]
        if len(set(ids)) != len(ids):
            raise ValueError("Los IDs de fuentes en data_pipeline.sources deben ser únicos.")
        return self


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
    tokenizer: TokenizerConfig | None = None
    data_pipeline: DataPipelineConfig | None = None
