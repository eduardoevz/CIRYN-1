"""Ingesta, limpieza y troceado de fuentes locales/Wikipedia para el índice Mini-RAG (Fase 15)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from ciryn.rag.store import LocalRAGStore, RAGDocument
from ciryn.tokenizer.wrapper import CIRYNTokenizer

_EMPTY_PARENS_RE = re.compile(r"\(\s*[,;:\-/]*\s*\)")
_MULTI_SPACE_RE = re.compile(r"\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_MD_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+)$")

_SKIP_TITLE_PREFIXES: tuple[str, ...] = (
    "anexo:",
    "categoría:",
    "categoria:",
    "lista de ",
    "list of ",
    "category:",
    "portal:",
    "template:",
    "wikipedia:",
    "wikiproyecto:",
    "plantilla:",
)


def extract_clean_wikipedia_lead(
    title: str,
    text: str,
    *,
    max_chars: int = 320,
) -> str | None:
    """Extrae 2–3 frases enciclopédicas limpias de la cabecera de un artículo de Wikipedia."""
    t_low = title.strip().lower()
    if not t_low or t_low.startswith(_SKIP_TITLE_PREFIXES):
        return None
    if "(desambiguación)" in t_low or "(disambiguation)" in t_low:
        return None

    # Tomar únicamente el primer párrafo útil (antes de encabezados o saltos dobles)
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    if not paragraphs:
        return None
    lead = paragraphs[0]
    if len(lead) < 80 and len(paragraphs) > 1:
        lead = f"{lead} {paragraphs[1]}"

    lead = _EMPTY_PARENS_RE.sub("", lead)
    lead = _MULTI_SPACE_RE.sub(" ", lead).strip()
    lead = lead.replace(" ,", ",").replace(" .", ".")

    if len(lead) < 60:
        return None
    low_lead = lead.lower()
    if "puede referirse a:" in low_lead or "may refer to:" in low_lead:
        return None

    sentences = _SENTENCE_SPLIT_RE.split(lead)
    chosen: list[str] = []
    total_len = 0
    for sent in sentences:
        s = sent.strip()
        if not s:
            continue
        if chosen and total_len + len(s) + 1 > max_chars:
            break
        chosen.append(s)
        total_len += len(s) + 1
        if len(chosen) >= 3 or total_len >= max_chars - 40:
            break

    result = " ".join(chosen).strip()
    if len(result) > max_chars:
        result = result[:max_chars].rsplit(" ", 1)[0].strip()
        if result and not result.endswith("."):
            result = f"{result}."
    return result if len(result) >= 45 else None


def load_curated_reference_docs(
    jsonl_path: Path,
    tokenizer: CIRYNTokenizer,
) -> list[RAGDocument]:
    """Carga el almanaque factual curado ES/EN desde `data_curated/*.jsonl`."""
    if not jsonl_path.is_file():
        return []
    docs: list[RAGDocument] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, start=1):
            raw = line.strip()
            if not raw:
                continue
            item = json.loads(raw)
            lang: Literal["es", "en"] = "en" if item.get("language") == "en" else "es"
            title = str(item["title"]).strip()
            body = str(item["body"]).strip()
            doc_id = str(item.get("doc_id") or f"ref_{lang}_{idx:04d}")
            docs.append(
                RAGDocument(
                    doc_id=doc_id,
                    title=title,
                    body=body,
                    language=lang,
                    source_name=str(item.get("source_name") or "CIRYN Reference"),
                    source_uri=str(item.get("source_uri") or jsonl_path.as_posix()),
                    license=str(item.get("license") or "Public Domain / CIRYN-1"),
                    priority=float(item.get("priority", 1.35)),
                    token_count=len(tokenizer.encode(body)),
                )
            )
    return docs


def chunk_markdown_or_text_file(
    file_path: Path,
    tokenizer: CIRYNTokenizer,
    *,
    source_name: str,
    source_uri: str,
    license_name: str,
    language: Literal["es", "en"] = "es",
    priority: float = 1.4,
    max_chunk_tokens: int = 85,
) -> list[RAGDocument]:
    """Trocea un archivo `.md` o `.txt` en fichas concisas (`<= max_chunk_tokens`)."""
    text = file_path.read_text(encoding="utf-8", errors="replace")
    current_title = file_path.stem.replace("_", " ").replace("-", " ").strip() or file_path.name
    sections: list[tuple[str, list[str]]] = []
    cur_lines: list[str] = []

    for line in text.splitlines():
        m = _MD_HEADING_RE.match(line.strip())
        if m:
            if cur_lines:
                sections.append((current_title, cur_lines))
                cur_lines = []
            current_title = m.group(2).strip().strip("`*")
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith("```") or stripped.startswith("---"):
            continue
        # Limpiar formato markdown ligero para extracción clara por CIRYN-1
        clean_line = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", stripped)
        clean_line = clean_line.replace("**", "").replace("`", "")
        if clean_line.startswith("|") and set(clean_line.replace("|", "").strip()) <= {
            "-",
            ":",
            " ",
        }:
            continue
        cur_lines.append(clean_line)
    if cur_lines:
        sections.append((current_title, cur_lines))

    docs: list[RAGDocument] = []
    chunk_idx = 0
    for sec_title, lines in sections:
        para = _MULTI_SPACE_RE.sub(" ", " ".join(lines)).strip()
        if len(para) < 24:
            continue
        sentences = _SENTENCE_SPLIT_RE.split(para)
        buf: list[str] = []
        buf_toks = 0
        for sent in sentences:
            s = sent.strip()
            if not s:
                continue
            s_toks = len(tokenizer.encode(s))
            if buf and buf_toks + s_toks > max_chunk_tokens:
                chunk_text = " ".join(buf).strip()
                chunk_idx += 1
                docs.append(
                    RAGDocument(
                        doc_id=f"{file_path.stem}_{chunk_idx:03d}",
                        title=sec_title[:120],
                        body=chunk_text,
                        language=language,
                        source_name=source_name,
                        source_uri=source_uri,
                        license=license_name,
                        priority=priority,
                        token_count=len(tokenizer.encode(chunk_text)),
                    )
                )
                buf = [s]
                buf_toks = s_toks
            else:
                buf.append(s)
                buf_toks += s_toks
        if buf:
            chunk_text = " ".join(buf).strip()
            tok_ids = tokenizer.encode(chunk_text)
            if len(tok_ids) > max_chunk_tokens:
                chunk_text = tokenizer.decode(
                    tok_ids[:max_chunk_tokens], skip_special_tokens=True
                ).strip()
            if len(chunk_text) >= 24:
                chunk_idx += 1
                docs.append(
                    RAGDocument(
                        doc_id=f"{file_path.stem}_{chunk_idx:03d}",
                        title=sec_title[:120],
                        body=chunk_text,
                        language=language,
                        source_name=source_name,
                        source_uri=source_uri,
                        license=license_name,
                        priority=priority,
                        token_count=len(tokenizer.encode(chunk_text)),
                    )
                )
    return docs


def load_user_docs_directory(
    user_docs_dir: Path,
    tokenizer: CIRYNTokenizer,
    *,
    default_language: Literal["es", "en"] = "es",
    max_chunk_tokens: int = 85,
) -> list[RAGDocument]:
    """Indexa todos los `.md` y `.txt` locales de `data/rag/user_docs/`."""
    if not user_docs_dir.is_dir():
        return []
    docs: list[RAGDocument] = []
    files = sorted(
        p
        for p in user_docs_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".md", ".txt"} and p.name.lower() != "readme.txt"
    )
    for fp in files:
        rel = fp.relative_to(user_docs_dir).as_posix()
        docs.extend(
            chunk_markdown_or_text_file(
                fp,
                tokenizer,
                source_name="User Document",
                source_uri=f"user_docs/{rel}",
                license_name="Local User File",
                language=default_language,
                priority=1.6,
                max_chunk_tokens=max_chunk_tokens,
            )
        )
    return docs


def iter_wikipedia_parquet_docs(
    *,
    language: Literal["es", "en"],
    target_docs: int,
    num_shards: int,
    min_article_chars: int,
    max_snippet_chars: int,
    tokenizer: CIRYNTokenizer,
) -> Iterator[RAGDocument]:
    """Muestrea cabeceras limpias de `wikimedia/wikipedia` a lo largo de todos los shards (A-Z)."""
    if target_docs <= 0:
        return
    from datasets import load_dataset

    cfg_name = "20231101.es" if language == "es" else "20231101.en"
    per_shard = max(1, (target_docs + num_shards - 1) // num_shards)
    source_name = "Wikipedia (ES)" if language == "es" else "Wikipedia (EN)"
    yielded = 0
    seen_titles: set[str] = set()

    for shard_idx in range(num_shards):
        if yielded >= target_docs:
            break
        ds = load_dataset("wikimedia/wikipedia", cfg_name, split="train", streaming=True)
        sharded = ds.shard(num_shards=num_shards, index=shard_idx)
        shard_count = 0
        for row in sharded:
            if yielded >= target_docs or shard_count >= per_shard:
                break
            text = str(row.get("text") or "")
            if len(text) < min_article_chars:
                continue
            title = str(row.get("title") or "").strip()
            if not title or title.lower() in seen_titles:
                continue
            lead = extract_clean_wikipedia_lead(title, text, max_chars=max_snippet_chars)
            if lead is None:
                continue
            seen_titles.add(title.lower())
            wiki_id = str(row.get("id") or f"{shard_idx}_{shard_count}")
            url = str(row.get("url") or f"https://{language}.wikipedia.org/wiki/{title}")
            yield RAGDocument(
                doc_id=f"wiki_{language}_{wiki_id}",
                title=title,
                body=lead,
                language=language,
                source_name=source_name,
                source_uri=url,
                license="CC BY-SA 4.0 + GFDL",
                priority=1.0,
                token_count=len(tokenizer.encode(lead)),
            )
            yielded += 1
            shard_count += 1


def cli_main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint `ciryn-rag-index` para re-indexar documentos locales del usuario en segundos."""
    parser = argparse.ArgumentParser(
        description="Indexa archivos locales (.md/.txt) en la base SQLite FTS5 de CIRYN-1."
    )
    parser.add_argument("--db", type=Path, default=Path("data/rag/ciryn_kb_v1.sqlite"))
    parser.add_argument("--docs-dir", type=Path, default=Path("data/rag/user_docs"))
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=Path("artifacts/tokenizer/ciryn_tok_v1"),
    )
    parser.add_argument("--lang", choices=("es", "en"), default="es")
    parser.add_argument("--max-chunk-tokens", type=int, default=85)
    args = parser.parse_args(list(argv) if argv is not None else None)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    tokenizer = CIRYNTokenizer.from_dir(args.tokenizer_dir)
    args.docs_dir.mkdir(parents=True, exist_ok=True)
    user_docs = load_user_docs_directory(
        args.docs_dir,
        tokenizer,
        default_language=args.lang,
        max_chunk_tokens=args.max_chunk_tokens,
    )
    store = LocalRAGStore(args.db)
    count = store.replace_source_documents(
        "User Document",
        user_docs,
        metadata_updates={
            "user_docs_updated_utc": datetime.now(UTC).isoformat(),
            "user_docs_count": str(len(user_docs)),
        },
    )
    st = store.stats()
    print(
        f"Indexación completada: {count} fragmentos de usuario en {args.db} "
        f"(total en índice: {st.get('document_count', 0)} fichas, {st.get('db_size_mb', 0)} MB)."
    )
    return 0
