"""Descarga y verifica los artefactos preentrenados desde GitHub Releases (sin reentrenar).

Permite a cualquier integrante del equipo replicar CIRYN-1 v1.1.0-beta tras `git clone`:
    uv run python scripts/fetch_release_assets.py --tag v1.1.0-beta

También soporta archivos `.zip` descargados manualmente desde la web de GitHub Releases:
    uv run python scripts/fetch_release_assets.py --from-dir C:\\Users\\...\\Downloads
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from ciryn.utils.integrity import KBStatus, classify_kb_integrity

DEFAULT_REPO = "eduardoevz/CIRYN-1"
CANONICAL_KB_MANIFEST = "experiments/EXP-15-RAG-INDEX-001/kb_manifest_ciryn_kb_v1.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_db_sha256(manifest: Path) -> str | None:
    if not manifest.is_file():
        return None
    value = json.loads(manifest.read_text(encoding="utf-8")).get("db_sha256")
    return str(value) if value else None


def _parse_sha256sums(sums_path: Path) -> dict[str, str]:
    expected: dict[str, str] = {}
    for raw in sums_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        if len(parts) == 2:
            expected[parts[1].strip()] = parts[0].strip().lower()
    return expected


def _safe_extract_zip(zip_path: Path, dest_root: Path) -> list[Path]:
    dest_resolved = dest_root.resolve()
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            target = (dest_resolved / member.filename).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Ruta insegura detectada en {zip_path.name}: {member.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(target)
    return extracted


def _verify_release_dir(release_dir: Path) -> None:
    chk_path = release_dir / "checksums.json"
    if not chk_path.is_file():
        raise FileNotFoundError(f"Falta checksums.json en {release_dir}")
    checks: dict[str, str] = json.loads(chk_path.read_text(encoding="utf-8"))
    for fname, expected in checks.items():
        fp = release_dir / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Falta {fname} en {release_dir}")
        actual = _sha256_file(fp)
        if actual != expected:
            raise ValueError(
                f"Corrupción SHA-256 en {release_dir.name}/{fname}: "
                f"esperado {expected[:16]}..., obtenido {actual[:16]}..."
            )


def _download_with_gh(repo: str, tag: str, patterns: list[str], out_dir: Path) -> None:
    gh = shutil.which("gh") or shutil.which("gh.exe")
    if gh is None:
        raise RuntimeError(
            "No se encontró GitHub CLI (`gh`). Instálalo (winget install GitHub.cli) y "
            "ejecuta `gh auth login`, o descarga los .zip manualmente desde "
            f"https://github.com/{repo}/releases/tag/{tag} y pásalos con `--from-dir`."
        )
    cmd = [gh, "release", "download", tag, "--repo", repo, "--dir", str(out_dir)]
    for pat in patterns:
        cmd.extend(["--pattern", pat])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"Error descargando release {tag} vía gh: {err}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Descarga, verifica SHA-256 y extrae los pesos y Mini-RAG de CIRYN-1."
    )
    parser.add_argument("--tag", type=str, default="v1.1.0-beta")
    parser.add_argument("--repo", type=str, default=DEFAULT_REPO)
    parser.add_argument(
        "--from-dir",
        type=Path,
        default=None,
        help="Usa los archivos .zip y SHA256SUMS.txt ya descargados en una carpeta local.",
    )
    parser.add_argument(
        "--include-alpha",
        action="store_true",
        help="Descarga también el modelo base CIRYN-1-small-v0.5.0-alpha (para nuevos SFT).",
    )
    parser.add_argument(
        "--skip-kb",
        action="store_true",
        help="Omite la descarga de ciryn_kb_v1.sqlite.zip.",
    )
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parent.parent

    if args.tag == "v1.0.0-beta":
        required_zips = ["CIRYN-1-small-v1.0.0-beta.zip"]
        sums_name = "SHA256SUMS-v1.0.0-beta.txt"
    else:
        required_zips = ["CIRYN-1-small-v1.1.0-beta.zip"]
        if not args.skip_kb:
            required_zips.append("ciryn_kb_v1.sqlite.zip")
        if args.include_alpha:
            required_zips.append("CIRYN-1-small-v0.5.0-alpha.zip")
        sums_name = "SHA256SUMS.txt"

    with tempfile.TemporaryDirectory(prefix="ciryn_release_fetch_") as tmp:
        source_dir = args.from_dir.resolve() if args.from_dir is not None else Path(tmp)
        if args.from_dir is None:
            print(f"Descargando artefactos de {args.repo}@{args.tag} vía GitHub CLI...")
            _download_with_gh(args.repo, args.tag, [sums_name, *required_zips], source_dir)

        sums_path = source_dir / sums_name
        expected_sums = _parse_sha256sums(sums_path) if sums_path.is_file() else {}

        for zname in required_zips:
            zpath = source_dir / zname
            if not zpath.is_file():
                raise FileNotFoundError(f"No se encontró el paquete requerido: {zpath}")
            actual_zip_sha = _sha256_file(zpath)
            if zname in expected_sums and actual_zip_sha != expected_sums[zname]:
                raise ValueError(
                    f"Corrupción SHA-256 en {zname}: esperado {expected_sums[zname][:16]}..., "
                    f"obtenido {actual_zip_sha[:16]}..."
                )
            print(f"  [OK] {zname} verificado (SHA-256={actual_zip_sha[:16]}...)")
            extracted = _safe_extract_zip(zpath, repo_root)
            print(f"       Extraídos {len(extracted)} archivo(s) en {repo_root}")

        # Verificación final de integridad interna tras extracción
        if "CIRYN-1-small-v1.1.0-beta.zip" in required_zips:
            _verify_release_dir(repo_root / "checkpoints/releases/CIRYN-1-small-v1.1.0-beta")
            print("  [VERIFICADO] checkpoints/releases/CIRYN-1-small-v1.1.0-beta (SHA-256 OK)")
        if "CIRYN-1-small-v1.0.0-beta.zip" in required_zips:
            _verify_release_dir(repo_root / "checkpoints/releases/CIRYN-1-small-v1.0.0-beta")
            print("  [VERIFICADO] checkpoints/releases/CIRYN-1-small-v1.0.0-beta (SHA-256 OK)")
        if "CIRYN-1-small-v0.5.0-alpha.zip" in required_zips:
            _verify_release_dir(repo_root / "checkpoints/releases/CIRYN-1-small-v0.5.0-alpha")
            print("  [VERIFICADO] checkpoints/releases/CIRYN-1-small-v0.5.0-alpha (SHA-256 OK)")
        if "ciryn_kb_v1.sqlite.zip" in required_zips:
            kb_fp = repo_root / "data/rag/ciryn_kb_v1.sqlite"
            kb_man = repo_root / "data/rag/kb_manifest_ciryn_kb_v1.json"
            canon_man = repo_root / CANONICAL_KB_MANIFEST
            status = classify_kb_integrity(
                _sha256_file(kb_fp),
                canonical_sha256=_read_db_sha256(canon_man),
                local_manifest_sha256=_read_db_sha256(kb_man),
                transport_verified="ciryn_kb_v1.sqlite.zip" in expected_sums,
            )
            if status is KBStatus.CORRUPT:
                raise ValueError("Corrupción SHA-256 en data/rag/ciryn_kb_v1.sqlite")
            if status is KBStatus.MANIFEST_STALE:
                print(
                    "  [AVISO] Manifiesto de la KB desactualizado: el .zip verificó contra "
                    "SHA256SUMS, el archivo NO está corrupto."
                )
            elif status is KBStatus.UNVERIFIABLE:
                print("  [AVISO] Sin manifiesto de referencia: KB no verificable.")
            print(f"  [VERIFICADO] data/rag/ciryn_kb_v1.sqlite ({kb_fp.stat().st_size:,} B OK)")

    (repo_root / "data/rag/user_docs").mkdir(parents=True, exist_ok=True)
    print("\nCIRYN-1 listo para usar sin reentrenar. Ejecuta: .\\scripts\\start_ciryn.ps1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
