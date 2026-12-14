"""CLIPSeg text-to-mask adapter, without importing FAISS into this process."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image
from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

from segmentation import MODEL_ID, ProbabilityMaps


# Reuse the stage 2 device policy without importing its FAISS engine.
STAGE2 = Path(__file__).resolve().parents[1] / "stage 2"
if not (STAGE2 / "clip_encoder.py").is_file():
    raise FileNotFoundError(f"Stage 2 encoder not found in {STAGE2}")
sys.path.insert(0, str(STAGE2))
from clip_encoder import select_device


class ClipSegModel:
    model_id = MODEL_ID

    def __init__(self, device: str = "auto") -> None:
        self.device = select_device(device)
        self.processor = CLIPSegProcessor.from_pretrained(self.model_id)
        self.model = CLIPSegForImageSegmentation.from_pretrained(self.model_id)
        self.model.to(self.device)
        self.model.eval()

    def release_device(self) -> None:
        self.model.cpu()
        if self.device == "cuda":
            torch.cuda.empty_cache()
        elif self.device == "mps":
            torch.mps.empty_cache()
        self.device = "cpu"

    @torch.inference_mode()
    def predict(self, image: Image.Image, prompts: Sequence[str]) -> ProbabilityMaps:
        if not prompts or any(not prompt.strip() for prompt in prompts):
            raise ValueError("CLIPSeg needs at least one non-empty prompt.")
        inputs = self.processor(
            text=list(prompts), images=[image] * len(prompts),
            padding="max_length", return_tensors="pt",
        )
        inputs = inputs.to(self.device)
        outputs = self.model(**inputs)
        logits = outputs.logits
        if logits.ndim == 2:
            logits = logits.unsqueeze(0)
        if logits.ndim != 3 or logits.shape[0] != len(prompts):
            raise ValueError(f"Unexpected CLIPSeg logits shape: {tuple(logits.shape)}")
        # Resize logits, not a thresholded mask, so boundaries align to the source.
        resized = functional.interpolate(
            logits.unsqueeze(1).float(), size=(image.height, image.width),
            mode="bilinear", align_corners=False,
        )
        return np.asarray(
            resized.sigmoid()[:, 0].cpu().numpy(), dtype=np.float32
        )
