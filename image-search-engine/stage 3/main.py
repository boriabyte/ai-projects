"""Text-guided segmentation and segment-level CLIP/FAISS search CLI."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected a positive integer.") from error
    if number <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def threshold_value(value: str) -> float:
    try:
        number = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected a threshold between 0 and 1.") from error
    if not 0 < number < 1:
        raise argparse.ArgumentTypeError("Expected a threshold strictly between 0 and 1.")
    return number


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(
        description="Text-guided CLIPSeg masks + segment-level CLIP/FAISS retrieval."
    )
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("segment", "build"):
        command = commands.add_parser(
            name, help="Export segmentation artifacts." if name == "segment"
            else "Segment images, then index the resulting crops.",
        )
        command.add_argument("--images", type=Path, required=True, help="Image or recursive folder.")
        command.add_argument("--output", type=Path, required=True, help="New output directory.")
        command.add_argument("--prompt", action="append", required=True, help="Repeat per prompt.")
        command.add_argument("--threshold", type=threshold_value, default=0.5)
        command.add_argument("--min-area", type=positive_int, default=100, help="Source-image pixels.")
        command.add_argument("--prompt-batch-size", type=positive_int, default=4)
        command.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
        if name == "build":
            command.add_argument("--arch", default="ViT-B-32")
            command.add_argument("--pretrained", default="openai")
            command.add_argument("--batch-size", type=positive_int, default=32)
    index = commands.add_parser("index", help="Index crops from an existing segmentation output.")
    index.add_argument("--segments", type=Path, required=True)
    index.add_argument("--output", type=Path, required=True, help="New index directory.")
    index.add_argument("--arch", default="ViT-B-32")
    index.add_argument("--pretrained", default="openai")
    index.add_argument("--batch-size", type=positive_int, default=32)
    index.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    search = commands.add_parser("search", help="Search segments and report source-image geometry.")
    search.add_argument("--index", type=Path, required=True)
    query = search.add_mutually_exclusive_group(required=True)
    query.add_argument("--text")
    query.add_argument("--image", type=Path)
    search.add_argument("--top-k", type=positive_int, default=10)
    search.add_argument("--exclude-self", action="store_true")
    search.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    return cli


def main(argv: list[str] | None = None) -> int:
    cli = parser()
    args = cli.parse_args(argv)
    if args.command == "search":
        if args.text is not None and not args.text.strip():
            cli.error("--text cannot be empty.")
        if args.exclude_self and args.image is None:
            cli.error("--exclude-self requires --image.")
    try:
        if args.command in {"segment", "build"}:
            from segmentation import discover_images, segment_collection, validate_options

            prompts = validate_options(
                args.prompt, args.threshold, args.min_area, args.prompt_batch_size
            )
            discover_images(args.images)
            if args.output.expanduser().exists():
                raise FileExistsError(f"Output already exists: {args.output}")
            from clipseg_model import ClipSegModel

            model = ClipSegModel(args.device)
            print(f"Segmenting with {model.model_id} on {model.device}", file=sys.stderr)
            result = segment_collection(
                args.images, args.output, prompts, model,
                args.threshold, args.min_area, args.prompt_batch_size,
            )
            model.release_device()
            del model
            if args.command == "build":
                from retrieval import index_segments

                print("Segmentation saved. Indexing crops ...", file=sys.stderr)
                result["retrieval"] = index_segments(
                    args.output, args.output / "index", args.device,
                    args.arch, args.pretrained, args.batch_size,
                )
        elif args.command == "index":
            from retrieval import index_segments

            result = index_segments(
                args.segments, args.output, args.device,
                args.arch, args.pretrained, args.batch_size,
            )
        else:
            from retrieval import search_segments

            result = search_segments(
                args.index, text=args.text, image=args.image,
                top_k=args.top_k, device=args.device, exclude_self=args.exclude_self,
            )
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except ModuleNotFoundError as error:
        cli.exit(2, f"Missing dependency {error.name!r}. Install stage 3/requirements.txt.\n")
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
        cli.exit(2, f"Error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
