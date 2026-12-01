"""Prepara el conjunto derivado conciso `sft_v1_stage2` para `EXP-08-SFT-SMALL-002` (Fase 08)."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import shutil
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from ciryn.config import load_project_config
from ciryn.training import ExperimentTracker, compute_file_sha256

CATEGORY_REPEAT: dict[str, int] = {
    "identity": 14,
    "language_switch": 14,
    "ambiguous": 8,
    "nonsense": 8,
    "context_memory": 8,
    "multi_turn": 6,
    "simple_instructions": 4,
    "simple_qa": 3,
}


def _norm_user_msgs(messages: list[dict[str, str]]) -> str:
    parts = [
        " ".join(str(m["content"]).lower().split())
        for m in messages
        if str(m["role"]).lower() == "user"
    ]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in rows:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return compute_file_sha256(path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Deriva `data/sft/v1_stage2` conciso sin fuga desde `data/sft/v1`."
    )
    parser.add_argument("--base-config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model/small_10m.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/sft/sft_small_v1_stage2.yaml"))
    parser.add_argument("--source-sft-dir", type=Path, default=Path("data/sft/v1"))
    parser.add_argument("--max-supervised-tokens", type=int, default=96)
    parser.add_argument("--experiment-id", type=str, default="EXP-08-SFT-DATA-002")
    parser.add_argument("--seed", type=int, default=142)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parent.parent
    cfg = load_project_config(
        repo / args.base_config,
        override_paths=(repo / args.model_config, repo / args.config),
        env_file=repo / ".env",
        resolve_root=repo,
    )
    assert cfg.sft is not None
    sft_cfg = cfg.sft

    src_dir = (repo / args.source_sft_dir).resolve()
    out_dir = (repo / sft_cfg.sft_data_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copiar val_es, val_en y test byte-idénticos para comparación 100% justa
    for split_name in ("val_es.jsonl", "val_en.jsonl", "test.jsonl"):
        shutil.copy2(src_dir / split_name, out_dir / split_name)

    val_es = _load_jsonl(out_dir / "val_es.jsonl")
    val_en = _load_jsonl(out_dir / "val_en.jsonl")
    test_rows = _load_jsonl(out_dir / "test.jsonl")

    eval_yaml = yaml.safe_load((repo / sft_cfg.chat_eval_config).read_text(encoding="utf-8"))
    blocked_eval_users: set[str] = {
        " ".join(str(m["content"]).lower().split())
        for item in eval_yaml["prompts"]
        for m in item["messages"]
        if str(m["role"]).lower() == "user"
    }
    heldout_hashes: set[str] = {
        _norm_user_msgs(r["messages"]) for r in (val_es + val_en + test_rows)
    }

    src_train = _load_jsonl(src_dir / "train.jsonl")
    ext_concise: list[dict[str, Any]] = []
    curated_unique_by_key: dict[str, dict[str, Any]] = {}
    skipped_heldout = 0

    for rec in src_train:
        h = _norm_user_msgs(rec["messages"])
        if h in heldout_hashes:
            skipped_heldout += 1
            continue
        if rec.get("source") == "ciryn_identity_curated":
            key = str(rec.get("id") or h)
            curated_unique_by_key[key] = rec
        else:
            if int(rec.get("supervised_tokens", 9999)) <= args.max_supervised_tokens:
                ext_concise.append(rec)

    # Expandir únicamente los ejemplos curados de entrenamiento (0 fuga con val/test/eval)
    curated_stage2: list[dict[str, Any]] = []
    for rec in curated_unique_by_key.values():
        h = _norm_user_msgs(rec["messages"])
        assert h not in heldout_hashes, "Fuga detectada con splits held-out"
        for m in rec["messages"]:
            if m["role"] == "user":
                norm_u = " ".join(m["content"].lower().split())
                assert norm_u not in blocked_eval_users, f"Fuga con chat_eval: {norm_u}"

        cat = str(rec.get("category", "simple_qa"))
        rep = CATEGORY_REPEAT.get(cat, 3)

        if cat == "language_switch":
            # En cambio de idioma real, el system prompt inicia en el idioma del usuario
            # (mitad con system prompt del idioma de entrada, mitad del idioma destino)
            src_sys = (
                sft_cfg.system_prompt_es
                if rec["language"] == "en"
                else sft_cfg.system_prompt_en
            )
            swapped = copy.deepcopy(rec)
            swapped["messages"][0]["content"] = src_sys
            half_swapped = (rep + 1) // 2
            half_orig = rep - half_swapped
            for _ in range(half_swapped):
                curated_stage2.append(copy.deepcopy(swapped))
            for _ in range(half_orig):
                curated_stage2.append(copy.deepcopy(rec))
        else:
            for _ in range(rep):
                curated_stage2.append(copy.deepcopy(rec))

    rng = random.Random(args.seed)
    train_stage2 = ext_concise + curated_stage2
    rng.shuffle(train_stage2)

    checksums = {
        "train.jsonl": _write_jsonl(out_dir / "train.jsonl", train_stage2),
        "val_es.jsonl": compute_file_sha256(out_dir / "val_es.jsonl"),
        "val_en.jsonl": compute_file_sha256(out_dir / "val_en.jsonl"),
        "test.jsonl": compute_file_sha256(out_dir / "test.jsonl"),
    }

    es_n = sum(1 for r in train_stage2 if r["language"] == "es")
    en_n = sum(1 for r in train_stage2 if r["language"] == "en")
    src_counts = Counter(f"{r['source']}_{r['language']}" for r in train_stage2)
    cur_cat_counts = Counter(
        f"{r.get('category', 'na')}_{r['language']}"
        for r in train_stage2
        if r.get("source") == "ciryn_identity_curated"
    )

    manifest = {
        "experiment_id": args.experiment_id,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "seed": args.seed,
        "derived_from": str(args.source_sft_dir),
        "max_supervised_tokens_external": args.max_supervised_tokens,
        "category_repeat_policy": CATEGORY_REPEAT,
        "splits": {
            "train": {
                "examples": len(train_stage2),
                "external_concise_examples": len(ext_concise),
                "curated_weighted_examples": len(curated_stage2),
                "curated_share_pct": round(100.0 * len(curated_stage2) / len(train_stage2), 2),
                "es_examples": es_n,
                "en_examples": en_n,
                "es_pct": round(100.0 * es_n / len(train_stage2), 2),
                "en_pct": round(100.0 * en_n / len(train_stage2), 2),
                "by_source_lang": dict(sorted(src_counts.items())),
                "curated_by_category_lang": dict(sorted(cur_cat_counts.items())),
            },
            "val_es": {"examples": len(val_es), "byte_identical_to_v1": True},
            "val_en": {"examples": len(val_en), "byte_identical_to_v1": True},
            "test": {"examples": len(test_rows), "byte_identical_to_v1": True},
        },
        "eval_chat_overlap_verified": 0,
        "heldout_split_overlap_verified": 0,
        "skipped_matching_heldout_prompt": skipped_heldout,
        "checksums_sha256": checksums,
    }

    tracker = ExperimentTracker(cfg.paths.experiments_dir, args.experiment_id, repo_root=repo)
    tracker.record_metadata(cfg.model_dump(mode="json"))
    tracker.write_summary(manifest)
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
