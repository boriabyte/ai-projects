"""Lightweight encoder contracts; deliberately independent of FAISS and PyTorch."""
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
from numpy.typing import NDArray


FloatMatrix = NDArray[np.float32]


@dataclass(frozen=True)
class ModelConfig:
    arch: str = "ViT-B-32"
    pretrained: str = "openai"


class Encoder(Protocol):
    config: ModelConfig

    def encode_images(self, paths: Sequence[Path]) -> FloatMatrix: ...

    def encode_texts(self, texts: Sequence[str]) -> FloatMatrix: ...
