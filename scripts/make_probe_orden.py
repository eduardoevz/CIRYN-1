"""Genera los datos A/B de `EXP-20-SFT-PROBE-ORDEN` fuera del repositorio (Fase 20), sin red.

A: líneas originales de `sft_v3_1`. B: en los mensajes con contexto, la pregunta va también antes
del contexto. Mismos ejemplos y mismo orden en las dos variantes.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from ciryn.data.sft_dataset import encode_chat_example
from ciryn.inference.chat_manager import (
    RAG_CONTEXT_CLOSE_EN,
    RAG_CONTEXT_CLOSE_ES,
    RAG_CONTEXT_OPEN_EN,
    RAG_CONTEXT_OPEN_ES,
)
from ciryn.tokenizer import CIRYNTokenizer

SEED = 2004
SAMPLE_SIZE = 4000
SEQ_LEN = 1024
MAX_NEW_TOKENS = 128  # de la medición
REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "data/sft/v3_1"
OUT = Path("/tmp/ciryn_probe/dataset")
SHA256 = {
    "train": "11776a2e45ac02adc514e34a01b323a33d9dee2ff57f3f3dac40a3959ffc3a42",
    "val_es": "68616d2d8658a6cd810094c93b5a441d6dd622e712e1240ea9082a8ccdeadcc9",
    "val_en": "801547f5addc03cec0b39cfff2fab75dd4930f4a0d343c17e43b9de723760f4c",
}
MARKERS = (
    (RAG_CONTEXT_OPEN_ES, RAG_CONTEXT_CLOSE_ES, "Pregunta:"),
    (RAG_CONTEXT_OPEN_EN, RAG_CONTEXT_CLOSE_EN, "Question:"),
)


def reorder(content: str) -> str:
    """Antepone la línea de la pregunta a un turno con contexto; el resto queda igual."""
    for opening, closing, label in MARKERS:
        if opening not in content:
            continue
        assert content.startswith(opening) and content.count(closing) == 1, content[:200]
        question = content.split(closing)[1].strip()
        # La medición quita la pregunta antepuesta cortando en la primera línea en blanco
        assert question.startswith(label) and "\n\n" not in question, question
        return f"{question}\n\n{content}"
    return content


def variant_b(line: str) -> str:
    record = json.loads(line)
    changed = False
    for message in record["messages"]:
        if message["role"] == "user":
            new = reorder(message["content"])
            changed |= new != message["content"]
            message["content"] = new
    return json.dumps(record, ensure_ascii=False) if changed else line


def stratified_indices(records: list[dict[str, Any]], size: int, seed: int) -> list[int]:
    """Índices en orden original, repartidos por (categoría, idioma) por mayor resto."""
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        groups[record["category"], record["language"]].append(index)
    total = len(records)
    quota = {key: size * len(rows) // total for key, rows in groups.items()}
    by_remainder = sorted(groups, key=lambda k: (-(size * len(groups[k]) % total), k))
    for key in by_remainder[: size - sum(quota.values())]:
        quota[key] += 1
    rng = random.Random(seed)
    return sorted(i for key in sorted(groups) for i in rng.sample(groups[key], quota[key]))


def read_lines(name: str) -> list[str]:
    raw = (SOURCE / f"{name}.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA256[name], f"SHA-256 distinto: {name}.jsonl"
    return raw.decode("utf-8").rstrip("\n").split("\n")


def check_fits(line: str, tokenizer: CIRYNTokenizer, limit: int) -> None:
    messages = json.loads(line)["messages"]
    example = encode_chat_example(messages, tokenizer, max_seq_len=limit)
    pairs = sum(m["role"] == "assistant" for m in messages)
    assert example is not None and example.turns_kept == pairs, f"Se trunca: {line[:200]}"


def main() -> None:
    tokenizer = CIRYNTokenizer.from_dir(
        REPO / "artifacts/tokenizer/ciryn_tok_v1", verify_checksum=True
    )
    train = read_lines("train")
    records = [json.loads(line) for line in train]
    chosen = stratified_indices(records, SAMPLE_SIZE, SEED)
    assert len(set(chosen)) == SAMPLE_SIZE

    files = {"train_A": [train[i] for i in chosen]}
    for name in ("val_es", "val_en"):
        files[f"{name}_A"] = read_lines(name)
    for name in list(files):
        files[name[:-1] + "B"] = [variant_b(line) for line in files[name]]

    OUT.mkdir(parents=True, exist_ok=True)
    sums = []
    for name, lines in sorted(files.items()):
        # La validación además deja sitio para la respuesta generada
        limit = SEQ_LEN if name.startswith("train") else SEQ_LEN - MAX_NEW_TOKENS
        for line in lines:
            check_fits(line, tokenizer, limit)
        data = ("\n".join(lines) + "\n").encode("utf-8")
        (OUT / f"{name}.jsonl").write_bytes(data)
        sums.append(f"{hashlib.sha256(data).hexdigest()}  {name}.jsonl")
        changed = sum(a != b for a, b in zip(files[name[:-1] + "A"], lines, strict=True))
        print(f"{name}: {len(lines)} ejemplos, {changed} transformados")
    (OUT / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    (OUT / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "ciryn-probe-orden",
                "id": "owensang/ciryn-probe-orden",
                "licenses": [{"name": "other"}],
            }
        ),
        encoding="utf-8",
    )
    print("\n".join(sums))


if __name__ == "__main__":
    main()
