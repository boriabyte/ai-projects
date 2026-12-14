"""Text-conditioned mask postprocessing and local artifact export."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps
from scipy import ndimage


MODEL_ID = "CIDAS/clipseg-rd64-refined"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
ProbabilityMaps = NDArray[np.float32]


class Segmenter(Protocol):
    model_id: str

    def predict(self, image: Image.Image, prompts: Sequence[str]) -> ProbabilityMaps: ...


@dataclass(frozen=True)
class Segment:
    segment_id: str
    source: str
    prompt: str
    bbox_xyxy: tuple[int, int, int, int]
    area_pixels: int
    mean_probability: float
    mask: str
    crop: str
    cutout: str


@dataclass(frozen=True)
class Component:
    mask: NDArray[np.bool_]
    bbox: tuple[int, int, int, int]
    area: int
    mean_probability: float


def discover_images(path: Path) -> list[Path]:
    path = path.expanduser().resolve(strict=True)
    if path.is_file():
        if path.suffix.lower() not in EXTENSIONS:
            raise ValueError(f"Unsupported image extension: {path}")
        return [path]
    if not path.is_dir():
        raise ValueError(f"Not an image or directory: {path}")
    images = sorted(
        (item for item in path.rglob("*")
         if item.is_file() and item.suffix.lower() in EXTENSIONS),
        key=lambda item: item.relative_to(path).as_posix(),
    )
    if not images:
        raise ValueError(f"No supported images found in {path}")
    return images


def read_image(path: Path) -> Image.Image:
    try:
        with Image.open(path) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot decode image {path}: {error}") from error


def validate_options(
    prompts: Sequence[str], threshold: float, min_area: int, prompt_batch_size: int
) -> list[str]:
    if not prompts or any(not prompt.strip() for prompt in prompts):
        raise ValueError("Provide at least one non-empty text prompt.")
    cleaned = list(dict.fromkeys(prompt.strip() for prompt in prompts))
    if not np.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("Threshold must be strictly between 0 and 1.")
    if min_area <= 0 or prompt_batch_size <= 0:
        raise ValueError("Minimum area and prompt batch size must be positive.")
    return cleaned


def components(
    probabilities: ProbabilityMaps, threshold: float, min_area: int
) -> list[Component]:
    if (
        probabilities.ndim != 2 or not all(probabilities.shape)
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any() or (probabilities > 1).any()
    ):
        raise ValueError("Expected a finite 2D probability map with values in [0, 1].")
    validate_options(["validation"], threshold, min_area, 1)
    # Eight-connectivity keeps diagonally adjoining foreground pixels together.
    labels, _ = ndimage.label(probabilities >= threshold, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())
    found = []
    for label_id, bounds in enumerate(ndimage.find_objects(labels), start=1):
        if bounds is None or sizes[label_id] < min_area:
            continue
        y, x = bounds
        mask = labels == label_id
        found.append(Component(
            mask=mask,
            bbox=(x.start, y.start, x.stop, y.stop),
            area=int(sizes[label_id]),
            mean_probability=float(probabilities[mask].mean()),
        ))
    return sorted(found, key=lambda item: (-item.area, item.bbox))


def save_mask(path: Path, mask: NDArray[np.bool_]) -> None:
    Image.fromarray(mask.astype(np.uint8) * 255).save(path)


def export_prompt(
    root: Path,
    image: Image.Image,
    source: Path,
    probabilities: ProbabilityMaps,
    prompt: str,
    prefix: str,
    threshold: float,
    min_area: int,
) -> tuple[dict[str, object], list[Segment]]:
    if probabilities.shape != (image.height, image.width):
        raise ValueError("Segmenter probabilities must match the oriented source image size.")
    found = components(probabilities, threshold, min_area)
    combined = np.zeros(probabilities.shape, dtype=bool)
    records = []
    rgb = np.asarray(image)
    for number, item in enumerate(found):
        segment_id = f"{prefix}_s{number:04d}"
        mask_path = f"masks/{segment_id}.png"
        crop_path = f"crops/{segment_id}.png"
        cutout_path = f"cutouts/{segment_id}.png"
        save_mask(root / mask_path, item.mask)
        x0, y0, x1, y1 = item.bbox
        cropped_mask = item.mask[y0:y1, x0:x1]
        cropped_rgb = rgb[y0:y1, x0:x1]
        masked = np.where(cropped_mask[..., None], cropped_rgb, 127).astype(np.uint8)
        Image.fromarray(masked).save(root / crop_path)
        rgba = np.dstack((cropped_rgb, cropped_mask.astype(np.uint8) * 255))
        Image.fromarray(rgba).save(root / cutout_path)
        combined |= item.mask
        records.append(Segment(
            segment_id=segment_id, source=str(source), prompt=prompt,
            bbox_xyxy=item.bbox, area_pixels=item.area,
            mean_probability=item.mean_probability,
            mask=mask_path, crop=crop_path, cutout=cutout_path,
        ))
    mask_path = f"masks/{prefix}.png"
    overlay_path = f"overlays/{prefix}.png"
    heatmap_path = f"heatmaps/{prefix}.png"
    save_mask(root / mask_path, combined)
    overlay = rgb.copy()
    overlay[combined] = (
        0.55 * rgb[combined] + 0.45 * np.array([255, 40, 40])
    ).astype(np.uint8)
    Image.fromarray(overlay).save(root / overlay_path)
    Image.fromarray(np.rint(probabilities * 255).astype(np.uint8)).save(root / heatmap_path)
    return {
        "prompt": prompt, "mask": mask_path, "overlay": overlay_path,
        "heatmap": heatmap_path, "segment_count": len(records),
    }, records


def segment_collection(
    images: Path,
    output: Path,
    prompts: Sequence[str],
    segmenter: Segmenter,
    threshold: float = 0.5,
    min_area: int = 100,
    prompt_batch_size: int = 4,
) -> dict[str, object]:
    prompts = validate_options(prompts, threshold, min_area, prompt_batch_size)
    sources = discover_images(images)
    output = output.expanduser().absolute()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}. Choose a new directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        for folder in ("masks", "crops", "cutouts", "overlays", "heatmaps"):
            (temporary / folder).mkdir()
        reports = []
        all_segments = []
        for image_number, source in enumerate(sources):
            image = read_image(source)
            prompt_reports = []
            for start in range(0, len(prompts), prompt_batch_size):
                batch = prompts[start:start + prompt_batch_size]
                maps = np.asarray(segmenter.predict(image, batch), dtype=np.float32)
                expected = (len(batch), image.height, image.width)
                if maps.shape != expected:
                    raise ValueError(
                        f"Segmenter returned shape {maps.shape}; expected {expected} for {source}"
                    )
                for offset, (prompt, probabilities) in enumerate(zip(batch, maps)):
                    prefix = f"i{image_number:06d}_p{start + offset:03d}"
                    report, segments = export_prompt(
                        temporary, image, source, probabilities, prompt, prefix,
                        threshold, min_area,
                    )
                    prompt_reports.append(report)
                    all_segments.extend(asdict(segment) for segment in segments)
                    if not segments:
                        print(
                            f"No retained segments: {source}, prompt={prompt!r}",
                            file=sys.stderr,
                        )
            reports.append({
                "source": str(source), "width": image.width, "height": image.height,
                "prompts": prompt_reports,
            })
            print(f"Segmented {image_number + 1}/{len(sources)}: {source.name}", file=sys.stderr)
        manifest = {
            "format_version": 1,
            "model": segmenter.model_id,
            "prompts": prompts,
            "threshold": threshold,
            "min_area_pixels": min_area,
            "connectivity": 8,
            "images": reports,
            "segments": all_segments,
        }
        (temporary / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}")
        os.rename(temporary, output)
        return {
            "output": str(output), "image_count": len(reports),
            "segment_count": len(all_segments), "manifest": str(output / "manifest.json"),
        }
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
