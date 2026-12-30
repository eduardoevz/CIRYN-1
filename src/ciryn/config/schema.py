"""Esquemas Pydantic v2 para la configuración de CIRYN-1."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ProjectMetadata(BaseModel):
    """Metadatos generales del proyecto CIRYN-1."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(default="CIRYN-1", min_length=1)
    version: str = Field(default="1.0.0-beta", min_length=1)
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

    device: Literal["cpu", "cuda", "auto"] = "cpu"
    dtype: Literal["float32", "float16"] = "float32"
    use_grad_scaler: bool = False
    ddp_enabled: bool = False
    pin_memory: bool = False
    num_threads: int = Field(default=4, ge=1, le=32)
    max_ram_gb: float = Field(default=3.0, gt=0.5, le=64.0)

    @model_validator(mode="after")
    def validate_precision(self) -> HardwareConfig:
        """FP16 solo en GPU y siempre con GradScaler (ADR-012, acuerdo #4)."""
        if self.dtype == "float16" and self.device == "cpu":
            raise ValueError("dtype='float16' requiere device='cuda' o 'auto'; en CPU se usa FP32.")
        if self.use_grad_scaler != (self.dtype == "float16"):
            raise ValueError("use_grad_scaler debe ser true con 'float16' y false con 'float32'.")
        return self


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
    skip_rows: int = Field(default=0, ge=0)
    shard_num: int = Field(default=1, ge=1, le=1024)
    shard_index: int = Field(default=0, ge=0, le=1023)
    revision: str | None = None
    pii_policy: Literal["strict", "web", "curated"] = "strict"

    @field_validator("revision")
    @classmethod
    def validate_revision(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("revision no puede ser una cadena vacía ni solo espacios.")
        return value

    @model_validator(mode="after")
    def validate_targets(self) -> DataSourceConfig:
        if self.raw_target_mb < self.clean_target_mb:
            raise ValueError(
                f"raw_target_mb ({self.raw_target_mb}) debe ser >= "
                f"clean_target_mb ({self.clean_target_mb}) en {self.id}."
            )
        if self.shard_index >= self.shard_num:
            raise ValueError(
                f"shard_index ({self.shard_index}) debe ser < shard_num ({self.shard_num}) "
                f"en {self.id}."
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
    # Confirmación de los candidatos de LSH antes de descartar (acuerdo #8 C).
    verify_similarity: Literal["none", "minhash", "exact"] = "none"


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
    # Hito 2 (acuerdos #9 y #3). Los valores por defecto reproducen el pipeline `v1`.
    storage_format: Literal["jsonl_gz", "parquet"] = "jsonl_gz"
    raw_retention_days: int | None = Field(default=None, ge=1, le=3650)
    # Puertas previas a la descarga (Fase 18): fuentes con `revision` fija, archivos de
    # evaluación que hay que descontaminar (nombre -> SHA-256) y sello de la suite ciega.
    require_revision: bool = False
    required_eval_sha256: dict[str, str] = Field(default_factory=dict)
    blind_eval_seal: Path | None = None

    @model_validator(mode="after")
    def validate_v2_guards(self) -> DataPipelineConfig:
        if self.version == "v2" and not (
            self.require_revision and self.required_eval_sha256 and self.blind_eval_seal
        ):
            raise ValueError(
                "dataset_v2 exige `require_revision: true`, `required_eval_sha256` y "
                "`blind_eval_seal` en data_pipeline."
            )
        return self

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


class TrainConfig(BaseModel):
    """Configuración validada del motor de entrenamiento autoregresivo (Fase 05/06)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tokenized_dir: Path = Field(default=Path("data/tokenized/v1"))
    eval_tokenized_dir: Path | None = None
    init_from_release: Path | None = None
    tokenizer_dir: Path = Field(default=Path("artifacts/tokenizer/ciryn_tok_v1"))
    seq_len: int = Field(default=256, ge=16, le=32768)
    micro_batch_size: int = Field(default=4, ge=1, le=256)
    grad_accum_steps: int = Field(default=8, ge=1, le=1024)
    # Si se define, reemplaza a `grad_accum_steps` según el número de procesos.
    target_effective_batch_tokens: int | None = Field(default=None, ge=16)
    sampler_mode: Literal["random", "sequential_epoch"] = "random"
    max_steps: int = Field(default=611, ge=1, le=10_000_000)
    # Corrida de una sola pasada: el entrenador se niega a empezar si `max_steps` no
    # recorre exactamente una vez las ventanas de `train.bin` (dataset equivocado o receta vieja).
    require_single_pass: bool = False

    # Optimizador AdamW y scheduler Cosine Warmup
    lr_max: float = Field(default=6.0e-4, gt=0.0, le=1.0)
    lr_min: float = Field(default=6.0e-5, ge=0.0, le=1.0)
    warmup_steps: int = Field(default=40, ge=0, le=100_000)
    weight_decay: float = Field(default=0.1, ge=0.0, le=1.0)
    beta1: float = Field(default=0.9, gt=0.0, lt=1.0)
    beta2: float = Field(default=0.95, gt=0.0, lt=1.0)
    eps: float = Field(default=1.0e-8, gt=0.0, lt=1.0e-2)
    grad_clip: float = Field(default=1.0, ge=0.0, le=100.0)

    # Logging, evaluación periódica y checkpointing
    log_interval: int = Field(default=10, ge=1)
    eval_interval: int = Field(default=50, ge=1)
    eval_batches: int = Field(default=24, ge=1, le=500)
    checkpoint_interval: int = Field(default=150, ge=1)
    keep_last_k: int = Field(default=3, ge=1, le=50)
    milestone_steps: tuple[int, ...] = Field(default=())

    # Seguridad térmica y límites de sesión (Regla 10)
    max_session_steps: int | None = Field(default=None, ge=1)
    max_session_minutes: float | None = Field(default=90.0, gt=0.0)
    diagnostic_max_new_tokens: int = Field(default=48, ge=0, le=256)
    diagnostic_prompts: tuple[str, ...] = Field(
        default=(
            "La inteligencia artificial es una disciplina que",
            "Artificial intelligence is a field of computer science that",
        )
    )

    @property
    def tokens_per_step(self) -> int:
        """Tokens por paso de AdamW, sumando todos los procesos si hay lote efectivo objetivo."""
        if self.target_effective_batch_tokens is not None:
            return self.target_effective_batch_tokens
        return self.micro_batch_size * self.seq_len * self.grad_accum_steps

    @property
    def total_planned_tokens(self) -> int:
        """Volumen total de tokens planificados para el entrenamiento completo."""
        return self.tokens_per_step * self.max_steps

    def resolve_grad_accum_steps(self, world_size: int = 1) -> int:
        """Micro-pasos por actualización en cada proceso para alcanzar el lote efectivo."""
        if self.target_effective_batch_tokens is None:
            return self.grad_accum_steps
        micro_tokens = self.micro_batch_size * self.seq_len * world_size
        steps, remainder = divmod(self.target_effective_batch_tokens, micro_tokens)
        if remainder != 0 or steps < 1:
            raise ValueError(
                f"target_effective_batch_tokens ({self.target_effective_batch_tokens}) debe ser "
                f"múltiplo de micro_batch_size * seq_len * procesos ({micro_tokens})."
            )
        return steps

    @model_validator(mode="after")
    def validate_train_contract(self) -> TrainConfig:
        """Valida coherencia matemática de hiperparámetros de optimización."""
        if self.lr_min > self.lr_max:
            raise ValueError(
                f"lr_min ({self.lr_min}) no puede ser mayor que lr_max ({self.lr_max})."
            )
        if self.warmup_steps > self.max_steps:
            raise ValueError(
                f"warmup_steps ({self.warmup_steps}) no puede exceder "
                f"max_steps ({self.max_steps})."
            )
        if self.beta1 >= self.beta2:
            raise ValueError(
                f"beta1 ({self.beta1}) debe ser estrictamente menor que beta2 ({self.beta2})."
            )
        if self.require_single_pass and self.sampler_mode != "sequential_epoch":
            raise ValueError("require_single_pass necesita sampler_mode='sequential_epoch'.")
        return self


class EvalConfig(BaseModel):
    """Configuración reproducible de evaluación del modelo base (Fase 07)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tokenized_dir: Path = Field(default=Path("data/tokenized/v1"))
    tokenizer_dir: Path = Field(default=Path("artifacts/tokenizer/ciryn_tok_v1"))
    seq_len: int = Field(default=512, ge=16, le=32768)
    batch_size: int = Field(default=2, ge=1, le=256)
    eval_blocks_per_lang: int = Field(default=512, ge=1, le=100_000)

    # Decodificación de la suite cualitativa de 20 prompts
    max_new_tokens: int = Field(default=64, ge=8, le=512)
    sampling_temperature: float = Field(default=0.8, gt=0.0, le=2.0)
    sampling_top_k: int = Field(default=40, ge=0, le=16384)
    sampling_top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    sampling_repetition_penalty: float = Field(default=1.15, ge=1.0, le=3.0)
    prompts_es: tuple[str, ...] = Field(min_length=1)
    prompts_en: tuple[str, ...] = Field(min_length=1)

    # Benchmarks técnicos de inferencia CPU
    prefill_lengths: tuple[int, ...] = Field(default=(32, 128, 256), min_length=1)
    bench_gen_tokens: int = Field(default=64, ge=8, le=256)
    stability_runs: int = Field(default=100, ge=1, le=1000)
    stability_gen_tokens: int = Field(default=32, ge=4, le=256)


class SFTConfig(BaseModel):
    """Configuración validada del ajuste conversacional supervisado SFT (Fase 08)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    init_checkpoint_dir: Path = Field(
        default=Path("checkpoints/releases/CIRYN-1-small-v0.5.0-alpha")
    )
    tokenizer_dir: Path = Field(default=Path("artifacts/tokenizer/ciryn_tok_v1"))
    pretrain_tokenized_dir: Path = Field(default=Path("data/tokenized/v1"))
    sft_data_dir: Path = Field(default=Path("data/sft/v1"))
    curated_identity_path: Path = Field(default=Path("data_curated/ciryn_identity_es_en.jsonl"))
    chat_eval_config: Path = Field(default=Path("configs/eval/chat_eval_v1.yaml"))

    # Curaduría del corpus sft_v1
    max_examples_total: int = Field(default=16000, ge=200, le=200_000)
    target_es_ratio: float = Field(default=0.55, gt=0.1, lt=0.9)
    identity_repeat_factor: int = Field(default=3, ge=1, le=20)
    val_examples_per_lang: int = Field(default=300, ge=20, le=5000)
    test_examples_per_lang: int = Field(default=200, ge=20, le=5000)
    min_assistant_tokens: int = Field(default=4, ge=1, le=100)
    lang_confidence_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    system_prompt_es: str = Field(
        default=(
            "Eres CIRYN-1, un modelo de lenguaje experimental bilingüe desarrollado por CIRYN. "
            "Respondes de forma clara, breve y honesta en español o inglés."
        ),
        min_length=10,
    )
    system_prompt_en: str = Field(
        default=(
            "You are CIRYN-1, an experimental bilingual language model developed by CIRYN. "
            "You answer clearly, concisely, and honestly in English or Spanish."
        ),
        min_length=10,
    )

    # Entrenamiento SFT con máscara loss_mask=-100
    seq_len: int = Field(default=512, ge=32, le=32768)
    micro_batch_size: int = Field(default=2, ge=1, le=128)
    grad_accum_steps: int = Field(default=16, ge=1, le=512)
    epochs: int = Field(default=3, ge=1, le=20)
    lr_max: float = Field(default=8.0e-5, gt=0.0, le=1.0e-2)
    lr_min: float = Field(default=8.0e-6, ge=0.0, le=1.0e-2)
    warmup_ratio: float = Field(default=0.06, ge=0.0, le=0.5)
    weight_decay: float = Field(default=0.01, ge=0.0, le=1.0)
    beta1: float = Field(default=0.9, gt=0.0, lt=1.0)
    beta2: float = Field(default=0.95, gt=0.0, lt=1.0)
    eps: float = Field(default=1.0e-8, gt=0.0, lt=1.0e-2)
    grad_clip: float = Field(default=1.0, ge=0.0, le=100.0)
    pretrain_replay_ratio: float = Field(default=0.0, ge=0.0, le=0.5)
    # "token": cada token supervisado pesa igual; "example": cada ejemplo SFT pesa igual
    loss_reduction: Literal["token", "example"] = "token"
    # Multiplica el peso de los primeros `decision_tokens` tokens de cada respuesta
    decision_tokens: int = Field(default=0, ge=0, le=64)
    decision_token_weight: float = Field(default=1.0, gt=0.0, le=100.0)

    # Evaluación, control de olvido catastrófico y checkpoints
    log_interval: int = Field(default=20, ge=1)
    evals_per_epoch: int = Field(default=2, ge=1, le=10)
    # Evalúa y guarda cada tantos pasos, en lugar de `evals_per_epoch`
    eval_interval: int | None = Field(default=None, ge=1)
    pretrain_eval_blocks: int = Field(default=128, ge=4, le=1024)
    max_pretrain_loss_drift: float = Field(default=0.35, gt=0.0, le=5.0)
    keep_last_k: int = Field(default=3, ge=1, le=20)
    max_session_minutes: float | None = Field(default=180.0, gt=0.0)

    @model_validator(mode="after")
    def validate_sft_contract(self) -> SFTConfig:
        if self.lr_min > self.lr_max:
            raise ValueError(
                f"sft.lr_min ({self.lr_min}) no puede ser mayor que sft.lr_max ({self.lr_max})."
            )
        if self.beta1 >= self.beta2:
            raise ValueError(
                f"sft.beta1 ({self.beta1}) debe ser estrictamente menor que "
                f"sft.beta2 ({self.beta2})."
            )
        if self.decision_token_weight != 1.0 and self.decision_tokens == 0:
            raise ValueError("sft.decision_token_weight no tiene efecto con decision_tokens=0.")
        return self


class RAGIndexConfig(BaseModel):
    """Configuración reproducible del índice Mini-RAG local SQLite FTS5/BM25 (Fase 15)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    db_path: Path = Field(default=Path("data/rag/ciryn_kb_v1.sqlite"))
    tokenizer_dir: Path = Field(default=Path("artifacts/tokenizer/ciryn_tok_v1"))
    curated_reference_path: Path = Field(
        default=Path("data_curated/ciryn_world_reference_es_en.jsonl")
    )
    user_docs_dir: Path = Field(default=Path("data/rag/user_docs"))
    project_docs_paths: tuple[Path, ...] = (
        Path("README.md"),
        Path("Documentacion/10_Versiones_y_Cambios/MODEL_CARD_CIRYN_1.md"),
    )
    include_wikipedia: bool = True
    wikipedia_es_target_docs: int = Field(default=12500, ge=0, le=100_000)
    wikipedia_en_target_docs: int = Field(default=12500, ge=0, le=100_000)
    wikipedia_es_shards: int = Field(default=13, ge=1, le=64)
    wikipedia_en_shards: int = Field(default=14, ge=1, le=64)
    wikipedia_min_article_chars: int = Field(default=1800, ge=200, le=50_000)
    max_snippet_chars: int = Field(default=320, ge=80, le=1000)
    max_chunk_tokens: int = Field(default=85, ge=30, le=200)
    seed: int = Field(default=1542, ge=0)


class InferenceConfig(BaseModel):
    """Configuración del motor de inferencia local, CLI interactiva y API FastAPI (Fases 09–15)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    release_dir: Path = Path("checkpoints/releases/CIRYN-1-small-v1.1.0-beta")
    tokenizer_dir: Path = Path("artifacts/tokenizer/ciryn_tok_v1")
    verify_checksums: bool = True
    default_language: Literal["es", "en"] = "es"
    system_prompt_es: str = Field(
        default=(
            "Eres CIRYN-1, un modelo de lenguaje experimental bilingüe desarrollado por CIRYN. "
            "Respondes de forma clara, breve y honesta en español o inglés."
        ),
        min_length=10,
    )
    system_prompt_en: str = Field(
        default=(
            "You are CIRYN-1, an experimental bilingual language model developed by CIRYN. "
            "You answer clearly, concisely, and honestly in English or Spanish."
        ),
        min_length=10,
    )
    max_new_tokens: int = Field(default=128, ge=1, le=384)
    temperature: float = Field(default=0.45, ge=0.0, le=2.0)
    top_k: int = Field(default=20, ge=0, le=1000)
    top_p: float = Field(default=0.85, gt=0.0, le=1.0)
    min_p: float = Field(default=0.08, ge=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.15, ge=1.0, le=2.0)
    no_repeat_ngram_size: int = Field(default=4, ge=0, le=8)
    use_cache: bool = True
    use_prefix_cache: bool = True
    # Mini-RAG local SQLite FTS5/BM25 (Fase 15 — ADR-009, retrocompatible)
    rag_enabled_default: bool = True
    rag_db_path: Path = Path("data/rag/ciryn_kb_v1.sqlite")
    rag_top_k: int = Field(default=2, ge=1, le=5)
    rag_max_context_tokens: int = Field(default=140, ge=32, le=220)
    rag_min_score: float = Field(default=2.0, ge=0.0, le=100.0)
    rag_min_term_coverage: float = Field(default=0.5, ge=0.0, le=1.0)
    host: str = Field(default="127.0.0.1", min_length=1)
    port: int = Field(default=8000, ge=1024, le=65535)
    cors_origins: tuple[str, ...] = ("http://localhost:3000", "http://127.0.0.1:3000")
    max_concurrent_generations: int = Field(default=1, ge=1, le=2)
    max_messages_per_request: int = Field(default=32, ge=1, le=128)
    max_message_chars: int = Field(default=2000, ge=32, le=8000)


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
    training: TrainConfig | None = None
    evaluation: EvalConfig | None = None
    sft: SFTConfig | None = None
    inference: InferenceConfig | None = None
    rag_index: RAGIndexConfig | None = None

    @model_validator(mode="after")
    def validate_cross_sections(self) -> ProjectConfig:
        """Verifica compatibilidad entre secciones cargadas (ej. seq_len <= max_seq_len)."""
        if (
            self.model is not None
            and self.training is not None
            and self.training.seq_len > self.model.max_seq_len
        ):
            raise ValueError(
                f"training.seq_len ({self.training.seq_len}) no puede exceder "
                f"model.max_seq_len ({self.model.max_seq_len})."
            )
        if (
            self.model is not None
            and self.evaluation is not None
            and self.evaluation.seq_len > self.model.max_seq_len
        ):
            raise ValueError(
                f"evaluation.seq_len ({self.evaluation.seq_len}) no puede exceder "
                f"model.max_seq_len ({self.model.max_seq_len})."
            )
        if (
            self.model is not None
            and self.sft is not None
            and self.sft.seq_len > self.model.max_seq_len
        ):
            raise ValueError(
                f"sft.seq_len ({self.sft.seq_len}) no puede exceder "
                f"model.max_seq_len ({self.model.max_seq_len})."
            )
        if (
            self.model is not None
            and self.inference is not None
            and self.inference.max_new_tokens >= self.model.max_seq_len
        ):
            raise ValueError(
                f"inference.max_new_tokens ({self.inference.max_new_tokens}) debe ser "
                f"estrictamente menor que model.max_seq_len ({self.model.max_seq_len})."
            )
        return self
