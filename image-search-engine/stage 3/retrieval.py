"""Reuse stage 2's CLI and enrich crop hits with their source segmentation."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


STAGE2_CLI = Path(__file__).resolve().parents[1] / "stage 2" / "main.py"


def run_stage2(arguments: list[str]) -> dict:
    if not STAGE2_CLI.is_file():
        raise FileNotFoundError(f"Stage 2 CLI not found: {STAGE2_CLI}")
    # Isolation is intentional: PyTorch and FAISS wheels may bundle different OpenMPs.
    completed = subprocess.run(
        [sys.executable, str(STAGE2_CLI), *arguments],
        stdout=subprocess.PIPE, text=True, check=False,
    )
    if completed.returncode:
        raise RuntimeError(f"Stage 2 command failed with exit code {completed.returncode}.")
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise ValueError("Stage 2 returned invalid JSON.") from error
    if not isinstance(result, dict):
        raise ValueError("Stage 2 returned an invalid response.")
    return result


def artifact_path(root: Path, value: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("Artifact paths must be non-empty relative strings.")
    path = (root / value).resolve()
    if Path(value).is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError(f"Artifact path escapes the segmentation directory: {value}")
    if not path.is_file():
        raise FileNotFoundError(f"Segmentation artifact is missing: {path}")
    return path


def load_segments(directory: Path) -> tuple[dict, list[dict]]:
    root = directory.expanduser().resolve(strict=True)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict) or manifest.get("format_version") != 1
        or not isinstance(manifest.get("model"), str)
        or not isinstance(manifest.get("segments"), list)
    ):
        raise ValueError("Unsupported or invalid segmentation manifest.")
    records = []
    seen = set()
    for item in manifest["segments"]:
        if not isinstance(item, dict):
            raise ValueError("Invalid segment record.")
        for key in ("segment_id", "source", "prompt", "mask", "crop", "cutout"):
            if not isinstance(item.get(key), str) or not item[key]:
                raise ValueError(f"Invalid segment field: {key}")
        bbox = item.get("bbox_xyxy")
        probability = item.get("mean_probability")
        area = item.get("area_pixels")
        if (
            not isinstance(bbox, list) or len(bbox) != 4
            or not all(type(value) is int for value in bbox)
            or not 0 <= bbox[0] < bbox[2] or not 0 <= bbox[1] < bbox[3]
            or type(area) is not int or area <= 0
            or not isinstance(probability, (int, float)) or not 0 <= probability <= 1
            or not Path(item["source"]).is_absolute()
        ):
            raise ValueError(f"Invalid geometry or probability for {item['segment_id']}")
        if item["segment_id"] in seen:
            raise ValueError(f"Duplicate segment ID: {item['segment_id']}")
        seen.add(item["segment_id"])
        record = dict(item)
        for key in ("mask", "crop", "cutout"):
            record[key] = str(artifact_path(root, record[key]))
        records.append(record)
    return manifest, records


def index_segments(
    directory: Path, output: Path, device: str = "auto",
    arch: str = "ViT-B-32", pretrained: str = "openai", batch_size: int = 32,
) -> dict:
    output = output.expanduser().absolute()
    if output.exists():
        raise FileExistsError(f"Index output already exists: {output}")
    manifest, records = load_segments(directory)
    if not records:
        raise ValueError(
            "No segments to index. Segmentation artifacts are preserved; try more "
            "specific English prompts, a lower threshold or a smaller minimum area."
        )
    crops = directory.expanduser().resolve() / "crops"
    expected = {record["crop"] for record in records}
    actual = {str(path.resolve()) for path in crops.rglob("*") if path.is_file()}
    if len(expected) != len(records) or actual != expected:
        raise ValueError("Crop directory does not match the manifest; refusing a mismatched index.")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        built = run_stage2([
            "index", "--images", str(crops), "--output", str(temporary / "index"),
            "--arch", arch, "--pretrained", pretrained,
            "--batch-size", str(batch_size), "--device", device,
        ])
        metadata = json.loads(
            (temporary / "index" / "metadata.json").read_text(encoding="utf-8")
        )
        if set(metadata["images"]) != expected or built.get("count") != len(records):
            raise ValueError("Stage 2 index does not match segmentation records.")
        by_crop = {record["crop"]: record for record in records}
        mapping = {
            "format_version": 1,
            "segmentation_model": manifest["model"],
            "segmentation_manifest": str(directory.expanduser().resolve() / "manifest.json"),
            "segments": [by_crop[path] for path in metadata["images"]],
        }
        (temporary / "index" / "segments.json").write_text(
            json.dumps(mapping, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        if output.exists():
            raise FileExistsError(f"Index output already exists: {output}")
        os.rename(temporary / "index", output)
        return {**built, "index": str(output), "segmentation_model": manifest["model"]}
    finally:
        shutil.rmtree(temporary)


def search_segments(
    directory: Path, *, text: str | None = None, image: Path | None = None,
    top_k: int = 10, device: str = "auto", exclude_self: bool = False,
) -> dict:
    if (text is None) == (image is None):
        raise ValueError("Provide exactly one of text or image.")
    if exclude_self and image is None:
        raise ValueError("--exclude-self requires an image query.")
    root = directory.expanduser().resolve(strict=True)
    mapping = json.loads((root / "segments.json").read_text(encoding="utf-8"))
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    if (
        not isinstance(mapping, dict) or mapping.get("format_version") != 1
        or not isinstance(mapping.get("segments"), list)
        or len(mapping["segments"]) != metadata.get("count")
    ):
        raise ValueError("Invalid segment index mapping.")
    records = mapping["segments"]
    if any(
        not isinstance(record, dict) or record.get("crop") != path
        for record, path in zip(records, metadata["images"])
    ) or len(metadata["images"]) != len(records):
        raise ValueError("Segment index mapping does not match the indexed crops.")
    arguments = [
        "search", "--index", str(root), "--top-k", str(top_k), "--device", device,
    ]
    if text is not None:
        arguments.extend(["--text", text])
    else:
        arguments.extend(["--image", str(image)])
    if exclude_self:
        arguments.append("--exclude-self")
    result = run_stage2(arguments)
    hits = result.get("results")
    if not isinstance(hits, list):
        raise ValueError("Stage 2 search results are invalid.")
    enriched = []
    for hit in hits:
        image_id = hit.get("image_id") if isinstance(hit, dict) else None
        if type(image_id) is not int or not 0 <= image_id < len(records):
            raise ValueError("Stage 2 returned an invalid crop ID.")
        segment = records[image_id]
        if hit["path"] != segment["crop"]:
            raise ValueError("Search result path does not match segment mapping.")
        enriched.append({**hit, "segment": segment})
    return {**result, "segmentation_model": mapping["segmentation_model"], "results": enriched}
