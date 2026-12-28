"""Exporta un checkpoint de entrenamiento a un release limpio y verifica que carga (Regla 17).

Exportar (solo pesos, sin `trainer_state.pt`) y verificar en CPU:

    uv run python scripts/export_release.py \\
        --checkpoint-dir <ruta>/checkpoints/EXP-19-PRETRAIN-50M-001/step_00015023 \\
        --experiment-dir <ruta>/experiments/EXP-19-PRETRAIN-50M-001 \\
        --release-name CIRYN-1-Base-50M-v0.2.0-pretrain \\
        --dataset-meta data/tokenized/v2/meta.json --dataset-version dataset_v2

Verificar un release ya exportado, por ejemplo en GPU (Kaggle):

    PYTHONPATH=src python scripts/export_release.py --verify-only \\
        --release-dir checkpoints/releases/CIRYN-1-Base-50M-v0.2.0-pretrain --device cuda
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ciryn.training.release import export_release, verify_release

REPO = Path(__file__).resolve().parent.parent


def _dataset_block(meta_path: Path | None, version: str | None) -> dict[str, Any] | None:
    if meta_path is None and version is None:
        return None
    block: dict[str, Any] = {"version": version}
    if meta_path is not None:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        train = meta["splits"]["train"]
        block["train_tokens_available"] = int(train["tokens"])
        block["train_sha256"] = str(train["sha256"])
    return block


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint-dir", type=Path, help="Carpeta step_XXXXXXXX de origen.")
    parser.add_argument(
        "--experiment-dir", type=Path, help="Carpeta del experimento (summary.json)."
    )
    parser.add_argument("--release-name", help="CIRYN-1-<variante>-vX.Y.Z-<etapa>.")
    parser.add_argument("--releases-root", type=Path, default=REPO / "checkpoints" / "releases")
    parser.add_argument(
        "--tokenizer-dir", type=Path, default=REPO / "artifacts" / "tokenizer" / "ciryn_tok_v1"
    )
    parser.add_argument("--dataset-meta", type=Path, help="meta.json del dataset tokenizado.")
    parser.add_argument("--dataset-version", help="Por ejemplo dataset_v2.")
    parser.add_argument("--verify-only", action="store_true", help="Solo verificar un release.")
    parser.add_argument("--release-dir", type=Path, help="Release a verificar (--verify-only).")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--report", type=Path, help="Guardar la verificación en este JSON.")
    args = parser.parse_args()

    if args.verify_only:
        if args.release_dir is None:
            parser.error("--verify-only necesita --release-dir")
        release_dir: Path = args.release_dir
    else:
        if args.checkpoint_dir is None or args.release_name is None:
            parser.error("Para exportar hacen falta --checkpoint-dir y --release-name")
        release_dir, manifest = export_release(
            args.checkpoint_dir,
            args.releases_root,
            args.release_name,
            tokenizer_dir=args.tokenizer_dir,
            experiment_dir=args.experiment_dir,
            dataset=_dataset_block(args.dataset_meta, args.dataset_version),
        )
        print(f"Release exportado en {release_dir}")
        print(json.dumps(manifest["artifacts"], indent=2))

    report = verify_release(
        release_dir, args.tokenizer_dir, device=args.device, num_threads=args.threads
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.report is not None:
        args.report.write_text(text + "\n", encoding="utf-8", newline="\n")
    return 0 if report["all_finite"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
