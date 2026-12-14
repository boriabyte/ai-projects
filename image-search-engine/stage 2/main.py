"""Command-line entry point. Run: python 'stage 2/main.py' --help."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path


def positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected a positive integer.") from error
    if number <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description="CLIP + FAISS image search: offline indexing, text/image queries."
    )
    commands = result.add_subparsers(dest="command", required=True)
    build = commands.add_parser("index", help="Recursively index a local image collection.")
    build.add_argument("--images", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True, help="New index directory.")
    build.add_argument("--arch", default="ViT-B-32")
    build.add_argument("--pretrained", default="openai")
    build.add_argument("--batch-size", type=positive_int, default=32)
    build.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    search = commands.add_parser("search", help="Return ranked images as JSON.")
    search.add_argument("--index", type=Path, required=True)
    query = search.add_mutually_exclusive_group(required=True)
    query.add_argument("--text")
    query.add_argument("--image", type=Path)
    search.add_argument("--top-k", type=positive_int, default=10)
    search.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    search.add_argument(
        "--exclude-self", action="store_true", help="Exclude the query file in image search."
    )
    info = commands.add_parser("info", help="Validate and describe a saved index (no CLIP load).")
    info.add_argument("--index", type=Path, required=True)
    return result


def main(argv: list[str] | None = None) -> int:
    cli = parser()
    args = cli.parse_args(argv)
    if args.command == "search":
        if args.exclude_self and args.image is None:
            cli.error("--exclude-self requires --image.")
        if args.text is not None and not args.text.strip():
            cli.error("--text cannot be empty.")
        if args.image is not None and not args.image.expanduser().is_file():
            cli.error(f"Query image does not exist: {args.image}")
    try:
        from engine import ImageIndex, ModelConfig, discover_images

        if args.command == "index":
            if args.output.expanduser().exists():
                raise FileExistsError(f"Index directory already exists: {args.output}")
            discover_images(args.images)
            from encoder_process import EncoderProcess

            with EncoderProcess(ModelConfig(args.arch, args.pretrained), args.device) as encoder:
                print(f"Indexing on {encoder.device} ...", file=sys.stderr)
                index = ImageIndex.build(
                    args.images, encoder, args.batch_size,
                    progress=lambda done, total: print(
                        f"Encoded {done}/{total} images", file=sys.stderr
                    ),
                )
            index.save(args.output)
            print(json.dumps({
                "index": str(args.output.expanduser().resolve()),
                "count": index.index.ntotal,
                "dimension": index.index.d,
                "model": asdict(index.config),
            }, indent=2))
        else:
            index = ImageIndex.load(args.index)
            if args.command == "info":
                print(json.dumps({
                    "count": index.index.ntotal,
                    "dimension": index.index.d,
                    "model": asdict(index.config),
                    "metric": "cosine",
                }, indent=2))
                return 0
            from encoder_process import EncoderProcess

            with EncoderProcess(index.config, args.device) as encoder:
                if args.text is not None:
                    results = index.search_text(args.text, encoder, args.top_k)
                else:
                    results = index.search_image(
                        args.image, encoder, args.top_k, exclude_self=args.exclude_self
                    )
            print(json.dumps({
                "query": {"text": args.text} if args.text is not None else {
                    "image": str(args.image.expanduser().resolve())
                },
                "model": asdict(index.config),
                "results": [asdict(item) for item in results],
            }, indent=2, ensure_ascii=False))
    except ModuleNotFoundError as error:
        cli.exit(2, f"Missing dependency {error.name!r}. Install stage 2/requirements.txt.\n")
    except (OSError, ValueError, RuntimeError) as error:
        cli.exit(2, f"Error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
