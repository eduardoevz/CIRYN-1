"""Interfaz CLI interactiva de chat local para CIRYN-1 (`ciryn-chat`, Fase 09)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Literal

from ciryn.config import load_project_config
from ciryn.inference.chat_manager import ChatTurn
from ciryn.inference.generator import CIRYNGenerator
from ciryn.inference.loader import load_inference_bundle
from ciryn.inference.sampling import GenerationParams


def _find_repo_root() -> Path:
    cwd = Path.cwd().resolve()
    if (cwd / "configs" / "base.yaml").exists():
        return cwd
    pkg_root = Path(__file__).resolve().parents[3]
    if (pkg_root / "configs" / "base.yaml").exists():
        return pkg_root
    return cwd


def _print_banner(generator: CIRYNGenerator, lang: str, params: GenerationParams) -> None:
    info = generator.info
    print("=" * 72)
    print(
        f"CIRYN-1 CLI Local | {info.release_version} "
        f"({info.model_name}, {info.parameters:,} params)"
    )
    print(
        f"SHA-256: {info.model_sha256[:16]}... | Carga: {info.load_seconds:.3f} s | "
        f"CPU {info.num_threads} hilos ({info.dtype})"
    )
    print(
        "Aviso: Modelo experimental local entrenado desde cero (10.62M params); "
        "puede cometer errores factuales."
    )
    print(
        f"Idioma: {lang.upper()} | T={params.temperature} top_k={params.top_k} "
        f"top_p={params.top_p} min_p={params.min_p} rep={params.repetition_penalty} "
        f"ngram={params.no_repeat_ngram_size} max_tok={params.max_new_tokens}"
    )
    print("Comandos: /help  /info  /lang es|en  /params  /set <k> <v>  /reset  /exit")
    print("=" * 72)


def _apply_set_command(params: GenerationParams, key: str, raw_val: str) -> GenerationParams:
    k = key.strip().lower()
    mapping = {
        "temperature": lambda v: GenerationParams(**{**params.to_dict(), "temperature": float(v)}),
        "top_k": lambda v: GenerationParams(**{**params.to_dict(), "top_k": int(v)}),
        "top_p": lambda v: GenerationParams(**{**params.to_dict(), "top_p": float(v)}),
        "min_p": lambda v: GenerationParams(**{**params.to_dict(), "min_p": float(v)}),
        "rep_penalty": lambda v: GenerationParams(
            **{**params.to_dict(), "repetition_penalty": float(v)}
        ),
        "repetition_penalty": lambda v: GenerationParams(
            **{**params.to_dict(), "repetition_penalty": float(v)}
        ),
        "no_repeat_ngram": lambda v: GenerationParams(
            **{**params.to_dict(), "no_repeat_ngram_size": int(v)}
        ),
        "no_repeat_ngram_size": lambda v: GenerationParams(
            **{**params.to_dict(), "no_repeat_ngram_size": int(v)}
        ),
        "max_new_tokens": lambda v: GenerationParams(
            **{**params.to_dict(), "max_new_tokens": int(v)}
        ),
        "seed": lambda v: GenerationParams(
            **{**params.to_dict(), "seed": None if v.lower() == "none" else int(v)}
        ),
    }
    if k not in mapping:
        raise ValueError(f"Parámetro desconocido '{key}'. Opciones: {', '.join(sorted(mapping))}")
    return mapping[k](raw_val)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chat interactivo local con CIRYN-1 (CPU).")
    parser.add_argument("--base-config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/infer/default.yaml"))
    parser.add_argument("--release", type=Path, default=None)
    parser.add_argument("--lang", choices=("es", "en"), default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--min-p", type=float, default=None)
    parser.add_argument("--rep-penalty", type=float, default=None)
    parser.add_argument("--no-repeat-ngram", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--no-stream", action="store_true")
    parser.add_argument(
        "--once",
        type=str,
        default=None,
        help="Ejecuta un único turno no interactivo y sale con código 0.",
    )
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    repo = _find_repo_root()
    cfg = load_project_config(
        repo / args.base_config,
        override_paths=(repo / args.config,),
        env_file=repo / ".env",
        resolve_root=repo,
    )
    assert cfg.inference is not None
    inf = cfg.inference

    release_dir = (
        args.release
        if args.release is not None and args.release.is_absolute()
        else (repo / (args.release or inf.release_dir))
    )
    tokenizer_dir = (
        inf.tokenizer_dir if inf.tokenizer_dir.is_absolute() else (repo / inf.tokenizer_dir)
    )
    threads = args.threads if args.threads is not None else cfg.hardware.num_threads

    model, tokenizer, info = load_inference_bundle(
        release_dir,
        tokenizer_dir,
        verify_checksums=inf.verify_checksums,
        num_threads=threads,
    )
    generator = CIRYNGenerator(
        model,
        tokenizer,
        info,
        system_prompt_es=inf.system_prompt_es,
        system_prompt_en=inf.system_prompt_en,
        use_prefix_cache=inf.use_prefix_cache,
    )

    lang: Literal["es", "en"] = args.lang if args.lang is not None else inf.default_language
    params = GenerationParams(
        max_new_tokens=(
            args.max_new_tokens if args.max_new_tokens is not None else inf.max_new_tokens
        ),
        temperature=args.temperature if args.temperature is not None else inf.temperature,
        top_k=args.top_k if args.top_k is not None else inf.top_k,
        top_p=args.top_p if args.top_p is not None else inf.top_p,
        min_p=args.min_p if args.min_p is not None else inf.min_p,
        repetition_penalty=(
            args.rep_penalty if args.rep_penalty is not None else inf.repetition_penalty
        ),
        no_repeat_ngram_size=(
            args.no_repeat_ngram
            if args.no_repeat_ngram is not None
            else inf.no_repeat_ngram_size
        ),
        seed=args.seed,
        use_cache=inf.use_cache,
    )

    if args.once is not None:
        res = generator.generate_chat(
            [ChatTurn(role="user", content=args.once)], params, language=lang
        )
        print(res.reply)
        print(
            f"[{info.release_version} | finish={res.finish_reason} | "
            f"prompt={res.prompt_tokens} tok | gen={res.generated_tokens} tok | "
            f"TTFT={res.ttft_ms:.1f} ms | {res.tokens_per_sec:.1f} tok/s]",
            file=sys.stderr,
        )
        return 0

    _print_banner(generator, lang, params)
    history: list[ChatTurn] = []

    while True:
        try:
            raw = input(f"\n[{lang.upper()}] Tú > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nHasta pronto.")
            return 0

        if not raw:
            continue
        if raw in {"/exit", "/quit"}:
            print("Sesión finalizada.")
            return 0
        if raw == "/help":
            print(
                "Comandos:\n"
                "  /info               Muestra metadatos y SHA-256 del modelo cargado\n"
                "  /lang es|en         Cambia el idioma del prompt de sistema\n"
                "  /params             Muestra los parámetros actuales de generación\n"
                "  /set <clave> <val>  Ajusta temperature, top_k, top_p, min_p, rep_penalty, "
                "no_repeat_ngram, max_new_tokens, seed\n"
                "  /reset              Limpia el historial de conversación\n"
                "  /exit               Cierra la sesión"
            )
            continue
        if raw == "/reset":
            history.clear()
            print("Historial limpiado.")
            continue
        if raw == "/info":
            for k, v in info.to_dict().items():
                print(f"  {k}: {v}")
            continue
        if raw == "/params":
            for k, v in params.to_dict().items():
                print(f"  {k}: {v}")
            continue
        if raw.startswith("/lang "):
            cand = raw.split(maxsplit=1)[1].strip().lower()
            if cand in {"es", "en"}:
                lang = "es" if cand == "es" else "en"
                print(f"Idioma del sistema cambiado a: {lang.upper()}")
            else:
                print("Uso: /lang es  o  /lang en")
            continue
        if raw.startswith("/set "):
            parts = raw.split(maxsplit=2)
            if len(parts) != 3:
                print("Uso: /set <parametro> <valor>")
                continue
            try:
                params = _apply_set_command(params, parts[1], parts[2])
                print(f"Actualizado {parts[1]} = {parts[2]}")
            except ValueError as exc:
                print(f"Error: {exc}")
            continue

        history.append(ChatTurn(role="user", content=raw))
        print("CIRYN-1 > ", end="", flush=True)
        if args.no_stream:
            res = generator.generate_chat(history, params, language=lang)
            print(res.reply)
            reply_text = res.reply
            stats_line = (
                f"[finish={res.finish_reason} | prompt={res.prompt_tokens} | "
                f"gen={res.generated_tokens} | TTFT={res.ttft_ms:.1f} ms | "
                f"{res.tokens_per_sec:.1f} tok/s]"
            )
        else:
            collected: list[str] = []
            final_chunk = None
            for ch in generator.stream_chat(history, params, language=lang):
                if ch.text_delta:
                    print(ch.text_delta, end="", flush=True)
                    collected.append(ch.text_delta)
                if ch.is_final:
                    final_chunk = ch
            print()
            reply_text = "".join(collected).strip()
            assert final_chunk is not None
            stats_line = (
                f"[finish={final_chunk.finish_reason} | prompt={final_chunk.prompt_tokens} | "
                f"gen={final_chunk.generated_tokens} | TTFT={final_chunk.ttft_ms:.1f} ms | "
                f"{final_chunk.tokens_per_sec:.1f} tok/s]"
            )
        print(f"  {stats_line}")
        if reply_text:
            history.append(ChatTurn(role="assistant", content=reply_text))
