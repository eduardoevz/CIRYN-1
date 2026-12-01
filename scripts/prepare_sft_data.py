"""Curaduría auditable del corpus conversacional `sft_v1` (OASST2 + Aya + Dolly + CIRYN-1)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from datasets import load_dataset

from ciryn.config import load_project_config
from ciryn.data.cleaning import clean_text
from ciryn.data.language import detect_document_language
from ciryn.data.pii import filter_and_mask_pii
from ciryn.data.sft_dataset import encode_chat_example
from ciryn.tokenizer import CIRYNTokenizer
from ciryn.training import ExperimentTracker, compute_file_sha256
from ciryn.utils import configure_logging


def _norm_key(messages: list[dict[str, str]]) -> str:
    parts = [
        f"{m['role']}:{' '.join(m['content'].lower().split())}"
        for m in messages
        if m["role"] != "system"
    ]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def _sanitize_turns(
    raw_turns: list[tuple[str, str]],
    *,
    lang: str,
    sys_prompt: str,
    lang_threshold: float,
    eval_blocked_prompts: set[str],
) -> tuple[list[dict[str, str]] | None, str]:
    """Limpia NFC, filtra PII, verifica idioma y bloquea fuga hacia `CIRYN-Eval-Chat-v1`."""
    cleaned_msgs: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
    for user_raw, asst_raw in raw_turns:
        u_clean = clean_text(user_raw).strip()
        a_clean = clean_text(asst_raw).strip()
        if len(u_clean) < 2 or len(a_clean) < 8:
            return None, "too_short"
        if u_clean.lower() in eval_blocked_prompts:
            return None, "eval_overlap"

        u_text, _ = filter_and_mask_pii(u_clean, max_matches=5)
        a_text, _ = filter_and_mask_pii(a_clean, max_matches=5)
        if u_text is None or a_text is None:
            return None, "high_pii"

        if len(a_text) >= 40:
            det_lang, score = detect_document_language(a_text)
            if det_lang != lang or score < lang_threshold:
                return None, "lang_mismatch"

        cleaned_msgs.append({"role": "user", "content": u_text})
        cleaned_msgs.append({"role": "assistant", "content": a_text})

    return cleaned_msgs, "ok"


def _collect_oasst2(logger: Any) -> dict[str, list[list[tuple[str, str]]]]:
    """Reconstruye ramas conversacionales mejor puntuadas en ES y EN desde OASST2."""
    logger.info("Cargando OpenAssistant/oasst2 (Apache 2.0)...")
    ds = load_dataset("OpenAssistant/oasst2", "default", split="train")

    by_id: dict[str, dict[str, Any]] = {}
    children: dict[str, list[dict[str, Any]]] = defaultdict(list)
    roots: list[dict[str, Any]] = []

    for row in ds:
        lang = str(row.get("lang") or "").lower()
        if lang not in {"es", "en"}:
            continue
        if row.get("deleted") or row.get("review_result") is False:
            continue
        text = str(row.get("text") or "").strip()
        if not text:
            continue
        mid = str(row["message_id"])
        item = {
            "id": mid,
            "parent_id": row.get("parent_id"),
            "role": str(row.get("role") or "").lower(),
            "lang": lang,
            "text": text,
            "rank": float(row["rank"]) if row.get("rank") is not None else 99.0,
        }
        by_id[mid] = item
        if item["parent_id"] is None:
            if item["role"] == "prompter":
                roots.append(item)
        else:
            children[str(item["parent_id"])].append(item)

    for plist in children.values():
        plist.sort(key=lambda m: m["rank"])

    out: dict[str, list[list[tuple[str, str]]]] = {"es": [], "en": []}
    for root in roots:
        lang = root["lang"]
        # Seguir la rama principal mejor puntuada (hasta 3 turnos)
        turns: list[tuple[str, str]] = []
        cur_user: dict[str, Any] | None = root
        for _ in range(3):
            if cur_user is None:
                break
            asst_cands = [
                c for c in children.get(cur_user["id"], [])
                if c["role"] == "assistant" and c["lang"] == lang
            ]
            if not asst_cands:
                break
            best_asst = asst_cands[0]
            turns.append((cur_user["text"], best_asst["text"]))
            next_users = [
                c for c in children.get(best_asst["id"], [])
                if c["role"] == "prompter" and c["lang"] == lang
            ]
            cur_user = next_users[0] if next_users else None
        if turns:
            out[lang].append(turns)

    logger.info("OASST2 ramas reconstruidas: ES=%d | EN=%d", len(out["es"]), len(out["en"]))
    return out


def _collect_aya(logger: Any) -> dict[str, list[list[tuple[str, str]]]]:
    """Extrae instrucciones humanas ES (`spa`) y EN (`eng`) de CohereLabs/aya_dataset."""
    logger.info("Cargando CohereLabs/aya_dataset (Apache 2.0) en streaming...")
    ds = load_dataset("CohereLabs/aya_dataset", "default", split="train", streaming=True)
    out: dict[str, list[list[tuple[str, str]]]] = {"es": [], "en": []}
    code_map = {"spa": "es", "es": "es", "eng": "en", "en": "en"}

    for row in ds:
        code = str(row.get("language_code") or "").lower().strip()
        lang = code_map.get(code)
        if lang is None:
            continue
        inp = str(row.get("inputs") or "").strip()
        tgt = str(row.get("targets") or "").strip()
        if inp and tgt:
            out[lang].append([(inp, tgt)])

    logger.info("Aya Dataset extraído: ES=%d | EN=%d", len(out["es"]), len(out["en"]))
    return out


def _collect_dolly(logger: Any) -> list[list[tuple[str, str]]]:
    """Extrae instrucciones humanas EN de databricks/databricks-dolly-15k (CC BY-SA 3.0)."""
    logger.info("Cargando databricks/databricks-dolly-15k (CC BY-SA 3.0)...")
    ds = load_dataset("databricks/databricks-dolly-15k", "default", split="train")
    out: list[list[tuple[str, str]]] = []
    for row in ds:
        inst = str(row.get("instruction") or "").strip()
        ctx = str(row.get("context") or "").strip()
        resp = str(row.get("response") or "").strip()
        if not inst or not resp:
            continue
        user_text = f"{inst}\n\nContext:\n{ctx}" if ctx else inst
        out.append([(user_text, resp)])
    logger.info("Dolly-15k extraído: EN=%d", len(out))
    return out


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in rows:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return compute_file_sha256(path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Construcción auditable de `sft_v1` (Fase 08).")
    parser.add_argument("--base-config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model/small_10m.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/sft/sft_small_v1.yaml"))
    parser.add_argument("--experiment-id", type=str, default="EXP-08-SFT-DATA-001")
    parser.add_argument("--seed", type=int, default=42)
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

    logger = configure_logging(
        name="ciryn.prepare_sft",
        log_file=cfg.paths.logs_dir / f"{args.experiment_id}.jsonl",
    )
    tokenizer = CIRYNTokenizer.from_dir(
        (repo / sft_cfg.tokenizer_dir).resolve(), verify_checksum=True
    )

    # Cargar prompts reservados de CIRYN-Eval-Chat-v1 para blindaje anti-fuga
    eval_yaml = yaml.safe_load((repo / sft_cfg.chat_eval_config).read_text(encoding="utf-8"))
    eval_blocked: set[str] = {
        str(m["content"]).strip().lower()
        for item in eval_yaml["prompts"]
        for m in item["messages"]
        if str(m["role"]).lower() == "user"
    }

    rng = random.Random(args.seed)
    seen_hashes: set[str] = set()
    drop_stats: dict[str, int] = defaultdict(int)
    source_accepted: dict[str, int] = defaultdict(int)

    pools: dict[str, list[dict[str, Any]]] = {"es": [], "en": []}

    def _ingest_pool(
        source_name: str,
        license_name: str,
        lang: str,
        candidates: list[list[tuple[str, str]]],
    ) -> None:
        sys_prompt = sft_cfg.system_prompt_es if lang == "es" else sft_cfg.system_prompt_en
        for turns in candidates:
            msgs, reason = _sanitize_turns(
                turns,
                lang=lang,
                sys_prompt=sys_prompt,
                lang_threshold=sft_cfg.lang_confidence_threshold,
                eval_blocked_prompts=eval_blocked,
            )
            if msgs is None:
                drop_stats[f"{source_name}:{reason}"] += 1
                continue
            h = _norm_key(msgs)
            if h in seen_hashes:
                drop_stats[f"{source_name}:duplicate"] += 1
                continue
            enc = encode_chat_example(
                msgs,
                tokenizer,
                max_seq_len=sft_cfg.seq_len,
                language=lang,
                source=source_name,
                min_supervised_tokens=sft_cfg.min_assistant_tokens,
            )
            if enc is None:
                drop_stats[f"{source_name}:over_512_or_short"] += 1
                continue
            # Conservar solo los turnos que cupieron íntegros (sin truncamiento silencioso)
            kept_msgs = [msgs[0], *msgs[1 : 1 + 2 * enc.turns_kept]]
            seen_hashes.add(h)
            pools[lang].append(
                {
                    "source": source_name,
                    "license": license_name,
                    "language": lang,
                    "tokens": len(enc.input_ids),
                    "supervised_tokens": enc.num_supervised_tokens,
                    "turns": enc.turns_kept,
                    "messages": kept_msgs,
                }
            )
            source_accepted[f"{source_name}_{lang}"] += 1

    oasst2 = _collect_oasst2(logger)
    _ingest_pool("oasst2", "Apache-2.0", "es", oasst2["es"])
    _ingest_pool("oasst2", "Apache-2.0", "en", oasst2["en"])

    aya = _collect_aya(logger)
    _ingest_pool("aya_dataset", "Apache-2.0", "es", aya["es"])
    _ingest_pool("aya_dataset", "Apache-2.0", "en", aya["en"])

    dolly = _collect_dolly(logger)
    _ingest_pool("dolly_15k", "CC-BY-SA-3.0", "en", dolly)

    # Cargar micro-corpus propio curado CIRYN-1
    curated_path = (repo / sft_cfg.curated_identity_path).resolve()
    curated_es: list[dict[str, Any]] = []
    curated_en: list[dict[str, Any]] = []
    with curated_path.open("r", encoding="utf-8", newline="\n") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            lang = str(rec["language"]).lower()
            enc = encode_chat_example(
                rec["messages"],
                tokenizer,
                max_seq_len=sft_cfg.seq_len,
                language=lang,
                source="ciryn_identity_curated",
                min_supervised_tokens=2,
            )
            if enc is None:
                raise ValueError(f"Ejemplo curado CIRYN excede 512 tokens: {rec.get('id')}")
            rec["tokens"] = len(enc.input_ids)
            rec["supervised_tokens"] = enc.num_supervised_tokens
            rec["turns"] = enc.turns_kept
            if lang == "es":
                curated_es.append(rec)
            else:
                curated_en.append(rec)

    rng.shuffle(pools["es"])
    rng.shuffle(pools["en"])
    rng.shuffle(curated_es)
    rng.shuffle(curated_en)

    # Reservar 10% del corpus curado para val (16 ES + 16 EN) y 90% para train (con repeat)
    cur_val_es = curated_es[:16]
    cur_tr_es = curated_es[16:]
    cur_val_en = curated_en[:16]
    cur_tr_en = curated_en[16:]

    # Separar splits disjuntos val_es, val_en y test desde pools externos
    n_val_ext_es = max(10, sft_cfg.val_examples_per_lang - len(cur_val_es))
    n_val_ext_en = max(10, sft_cfg.val_examples_per_lang - len(cur_val_en))
    n_test_es = sft_cfg.test_examples_per_lang
    n_test_en = sft_cfg.test_examples_per_lang

    val_es = pools["es"][:n_val_ext_es] + cur_val_es
    test_es = pools["es"][n_val_ext_es : n_val_ext_es + n_test_es]
    rem_es = pools["es"][n_val_ext_es + n_test_es :]

    val_en = pools["en"][:n_val_ext_en] + cur_val_en
    test_en = pools["en"][n_val_ext_en : n_val_ext_en + n_test_en]
    rem_en = pools["en"][n_val_ext_en + n_test_en :]

    # Balancear entrenamiento externo al objetivo ~55% ES / 45% EN dentro de max_examples_total
    cur_train_repeated_es = cur_tr_es * sft_cfg.identity_repeat_factor
    cur_train_repeated_en = cur_tr_en * sft_cfg.identity_repeat_factor
    cur_total = len(cur_train_repeated_es) + len(cur_train_repeated_en)
    ext_budget = max(1000, sft_cfg.max_examples_total - cur_total)

    target_ext_es = int(round(ext_budget * sft_cfg.target_es_ratio))
    target_ext_en = ext_budget - target_ext_es

    actual_ext_es = min(len(rem_es), target_ext_es)
    # Ajustar EN si ES disponible fue menor al presupuesto para conservar 55/45 exacto
    ideal_en_for_es = int(
        round(actual_ext_es * (1.0 - sft_cfg.target_es_ratio) / sft_cfg.target_es_ratio)
    )
    actual_ext_en = min(len(rem_en), target_ext_en, ideal_en_for_es)

    train_rows = (
        rem_es[:actual_ext_es]
        + rem_en[:actual_ext_en]
        + cur_train_repeated_es
        + cur_train_repeated_en
    )
    rng.shuffle(train_rows)
    rng.shuffle(val_es)
    rng.shuffle(val_en)
    test_rows = test_es + test_en
    rng.shuffle(test_rows)

    out_dir = (repo / sft_cfg.sft_data_dir).resolve()
    checksums = {
        "train.jsonl": _write_jsonl(out_dir / "train.jsonl", train_rows),
        "val_es.jsonl": _write_jsonl(out_dir / "val_es.jsonl", val_es),
        "val_en.jsonl": _write_jsonl(out_dir / "val_en.jsonl", val_en),
        "test.jsonl": _write_jsonl(out_dir / "test.jsonl", test_rows),
    }

    train_es_n = sum(1 for r in train_rows if r["language"] == "es")
    train_en_n = sum(1 for r in train_rows if r["language"] == "en")
    train_tokens = sum(int(r["tokens"]) for r in train_rows)
    train_sup_tokens = sum(int(r["supervised_tokens"]) for r in train_rows)

    source_in_train: dict[str, int] = defaultdict(int)
    for r in train_rows:
        source_in_train[f"{r['source']}_{r['language']}"] += 1

    manifest = {
        "experiment_id": args.experiment_id,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "seed": args.seed,
        "tokenizer_dir": str(sft_cfg.tokenizer_dir),
        "max_seq_len": sft_cfg.seq_len,
        "identity_repeat_factor": sft_cfg.identity_repeat_factor,
        "licenses": {
            "oasst2": "Apache-2.0",
            "aya_dataset": "Apache-2.0",
            "dolly_15k": "CC-BY-SA-3.0 (attribution required)",
            "ciryn_identity_curated": "Proprietary-CIRYN",
        },
        "external_candidates_accepted_before_balance": dict(source_accepted),
        "drop_stats": dict(drop_stats),
        "splits": {
            "train": {
                "examples": len(train_rows),
                "es_examples": train_es_n,
                "en_examples": train_en_n,
                "es_pct": round(100.0 * train_es_n / max(len(train_rows), 1), 2),
                "en_pct": round(100.0 * train_en_n / max(len(train_rows), 1), 2),
                "total_tokens": train_tokens,
                "supervised_tokens": train_sup_tokens,
                "by_source_lang": dict(sorted(source_in_train.items())),
            },
            "val_es": {"examples": len(val_es)},
            "val_en": {"examples": len(val_en)},
            "test": {"examples": len(test_rows), "es": len(test_es), "en": len(test_en)},
        },
        "eval_chat_overlap_verified": 0,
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
