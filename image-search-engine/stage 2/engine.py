"""Persistent, exact cosine image retrieval, independent of the encoder backend."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

import faiss
import numpy as np
from contracts import Encoder, FloatMatrix, ModelConfig


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
FORMAT_VERSION = 1


@dataclass(frozen=True)
class SearchResult:
    rank: int
    image_id: int
    path: str
    score: float


def normalize(vectors: FloatMatrix) -> FloatMatrix:
    """Validate and normalize both indexed vectors and queries."""
    matrix = np.array(vectors, dtype=np.float32, order="C", copy=True)
    if matrix.ndim != 2 or not all(matrix.shape):
        raise ValueError("Embeddings must be a non-empty 2D matrix.")
    if not np.isfinite(matrix).all():
        raise ValueError("Embeddings contain NaN or infinity.")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Embeddings must have finite, non-zero L2 norms.")
    matrix /= norms
    return matrix


def discover_images(directory: Path) -> list[Path]:
    root = directory.expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Image collection is not a directory: {root}")
    paths = sorted(
        (path for path in root.rglob("*")
         if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda path: path.relative_to(root).as_posix(),
    )
    if not paths:
        raise ValueError(f"No supported images found in {root}")
    return paths


class ImageIndex:
    def __init__(
        self, index: faiss.IndexFlat, paths: Sequence[str], config: ModelConfig
    ) -> None:
        if index.ntotal == 0 or index.ntotal != len(paths):
            raise ValueError("FAISS vector count does not match image metadata.")
        if index.d <= 0:
            raise ValueError("Invalid embedding dimension.")
        if index.metric_type != faiss.METRIC_INNER_PRODUCT:
            raise ValueError("Expected an inner-product FAISS index for cosine search.")
        self.index = index
        self.paths = tuple(paths)
        self.config = config

    @classmethod
    def build(
        cls,
        directory: Path,
        encoder: Encoder,
        batch_size: int = 32,
        progress: Callable[[int, int], None] | None = None,
    ) -> ImageIndex:
        if batch_size <= 0:
            raise ValueError("Batch size must be positive.")
        paths = discover_images(directory)
        index = None
        for start in range(0, len(paths), batch_size):
            batch = paths[start:start + batch_size]
            embeddings = normalize(encoder.encode_images(batch))
            if embeddings.shape[0] != len(batch):
                raise ValueError("Encoder returned an incorrect number of image vectors.")
            if index is None:
                index = faiss.IndexFlatIP(embeddings.shape[1])
            if embeddings.shape[1] != index.d:
                raise ValueError("Encoder embedding dimension changed between batches.")
            index.add(embeddings)
            if progress is not None:
                progress(start + len(batch), len(paths))
        if index is None:
            raise ValueError("Cannot build an empty index.")
        return cls(index, [str(path) for path in paths], encoder.config)

    def save(self, directory: Path) -> None:
        """Publish the index and matching metadata together; never replace an index."""
        target = directory.expanduser().absolute()
        if target.exists():
            raise FileExistsError(f"Index directory already exists: {target}. Choose a new path.")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
        try:
            faiss.write_index(self.index, str(temporary / "index.faiss"))
            metadata = {
                "format_version": FORMAT_VERSION,
                "model": asdict(self.config),
                "dimension": self.index.d,
                "count": self.index.ntotal,
                "images": list(self.paths),
            }
            (temporary / "metadata.json").write_text(
                json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            # A directory rename prevents readers from seeing a half-written pair.
            if target.exists():
                raise FileExistsError(f"Index directory already exists: {target}")
            os.rename(temporary, target)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)

    @classmethod
    def load(cls, directory: Path) -> ImageIndex:
        root = directory.expanduser().resolve(strict=True)
        metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        if not isinstance(metadata, dict) or metadata.get("format_version") != FORMAT_VERSION:
            raise ValueError("Unsupported or invalid index metadata format.")
        model = metadata.get("model")
        if (
            not isinstance(model, dict)
            or not isinstance(model.get("arch"), str)
            or not model["arch"].strip()
            or not isinstance(model.get("pretrained"), str)
            or not model["pretrained"].strip()
        ):
            raise ValueError("Index metadata contains an invalid model configuration.")
        paths = metadata.get("images")
        if (
            not isinstance(paths, list)
            or not paths
            or not all(isinstance(path, str) and Path(path).is_absolute() for path in paths)
        ):
            raise ValueError("Index metadata must contain absolute image paths.")
        index = faiss.read_index(str(root / "index.faiss"))
        if not isinstance(index, faiss.IndexFlat):
            raise ValueError("Expected an exact FAISS flat index.")
        if metadata.get("dimension") != index.d or metadata.get("count") != index.ntotal:
            raise ValueError("Index metadata dimension/count does not match FAISS.")
        return cls(index, paths, ModelConfig(model["arch"], model["pretrained"]))

    def search(
        self, query: FloatMatrix, k: int = 10, exclude_path: Path | None = None
    ) -> list[SearchResult]:
        if k <= 0:
            raise ValueError("k must be positive.")
        vector = normalize(query)
        if vector.shape != (1, self.index.d):
            raise ValueError(f"Expected one query vector of dimension {self.index.d}.")
        excluded = None if exclude_path is None else exclude_path.expanduser().resolve()
        excluded_ids = {
            image_id for image_id, path in enumerate(self.paths)
            if excluded is not None and Path(path).resolve() == excluded
        }
        count = min(k + len(excluded_ids), self.index.ntotal)
        scores, ids = self.index.search(vector, count)
        results = []
        for score, image_id in zip(scores[0], ids[0]):
            image_id = int(image_id)
            if image_id < 0 or image_id in excluded_ids:
                continue
            results.append(SearchResult(
                rank=len(results) + 1,
                image_id=image_id,
                path=self.paths[image_id],
                score=float(score),
            ))
            if len(results) == k:
                break
        return results

    def search_text(self, text: str, encoder: Encoder, k: int = 10) -> list[SearchResult]:
        self._check_encoder(encoder)
        if not text.strip():
            raise ValueError("Text query cannot be empty.")
        return self.search(encoder.encode_texts([text]), k)

    def search_image(
        self, path: Path, encoder: Encoder, k: int = 10, exclude_self: bool = False
    ) -> list[SearchResult]:
        self._check_encoder(encoder)
        path = path.expanduser().resolve(strict=True)
        return self.search(
            encoder.encode_images([path]), k, exclude_path=path if exclude_self else None
        )

    def _check_encoder(self, encoder: Encoder) -> None:
        if encoder.config != self.config:
            raise ValueError("Query encoder must use the same model and weights as the index.")
