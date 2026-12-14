"""OpenCLIP adapter shared by offline indexing and both online query modes."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import open_clip
import torch
from PIL import Image, ImageOps

from contracts import FloatMatrix, ModelConfig


def select_device(requested: str) -> str:
    if requested not in {"auto", "cpu", "mps", "cuda"}:
        raise ValueError(f"Unsupported device: {requested}")
    cuda_available = torch.cuda.is_available()
    mps_available = torch.backends.mps.is_available()
    if requested == "auto":
        return "cuda" if cuda_available else "mps" if mps_available else "cpu"
    if requested == "cuda" and not cuda_available:
        raise ValueError("CUDA was requested but is not available.")
    if requested == "mps" and not mps_available:
        raise ValueError("Apple MPS was requested but is not available.")
    return requested


class ClipEncoder:
    def __init__(self, config: ModelConfig, device: str = "auto") -> None:
        self.config = config
        self.device = select_device(device)
        # OpenAI checkpoints require QuickGELU, just as in the benchmark loader.
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            config.arch,
            pretrained=config.pretrained,
            device=self.device,
            force_quick_gelu=config.pretrained == "openai",
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(config.arch)

    @torch.inference_mode()
    def encode_images(self, paths: Sequence[Path]) -> FloatMatrix:
        if not paths:
            raise ValueError("Image batch cannot be empty.")
        tensors = []
        for path in paths:
            try:
                with Image.open(path) as image:
                    image = ImageOps.exif_transpose(image).convert("RGB")
                    tensors.append(self.preprocess(image))
            except (OSError, ValueError) as error:
                raise ValueError(f"Cannot decode image {path}: {error}") from error
        batch = torch.stack(tensors).to(self.device)
        embeddings = self.model.encode_image(batch)
        return np.asarray(embeddings.float().cpu().numpy(), dtype=np.float32)

    @torch.inference_mode()
    def encode_texts(self, texts: Sequence[str]) -> FloatMatrix:
        if not texts or any(not text.strip() for text in texts):
            raise ValueError("Text batch must contain non-empty queries.")
        tokens = self.tokenizer(list(texts)).to(self.device)
        embeddings = self.model.encode_text(tokens)
        return np.asarray(embeddings.float().cpu().numpy(), dtype=np.float32)
