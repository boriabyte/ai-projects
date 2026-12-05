"""CLIP model registry and loading (via open_clip)."""
from dataclasses import dataclass

import open_clip
import torch


@dataclass(frozen=True)
class ModelSpec:
    arch: str          # open_clip architecture name
    pretrained: str    # open_clip pretrained tag
    family: str        # grouping used in plots/tables

    @property
    def tag(self) -> str:
        return f"{self.arch}__{self.pretrained}"

    @property
    def label(self) -> str:
        src = {"openai": "OpenAI", "laion2b": "LAION-2B", "webli": "WebLI"}.get(
            self.pretrained.split("_")[0], self.pretrained.split("_")[0])
        return f"{self.arch} ({src})"


# Core set: OpenAI CLIP ViTs + LAION-2B OpenCLIP ViTs. All fit comfortably in 16 GB.
CORE = [
    ModelSpec("ViT-B-32", "openai", "OpenAI CLIP"),
    ModelSpec("ViT-B-16", "openai", "OpenAI CLIP"),
    ModelSpec("ViT-L-14", "openai", "OpenAI CLIP"),
    ModelSpec("ViT-L-14-336", "openai", "OpenAI CLIP"),
    ModelSpec("ViT-B-32", "laion2b_s34b_b79k", "OpenCLIP LAION-2B"),
    ModelSpec("ViT-B-16", "laion2b_s34b_b88k", "OpenCLIP LAION-2B"),
    ModelSpec("ViT-L-14", "laion2b_s32b_b82k", "OpenCLIP LAION-2B"),
    ModelSpec("ViT-H-14", "laion2b_s32b_b79k", "OpenCLIP LAION-2B"),
]

# Optional extras: largest OpenCLIP model and SigLIP (sigmoid-loss) baselines.
EXTRA = [
    ModelSpec("ViT-bigG-14", "laion2b_s39b_b160k", "OpenCLIP LAION-2B"),
    ModelSpec("ViT-B-16-SigLIP", "webli", "SigLIP"),
    ModelSpec("ViT-SO400M-14-SigLIP", "webli", "SigLIP"),
]

ALL = CORE + EXTRA


def select_models(names):
    """names: 'core', 'all', or a list of 'ARCH:PRETRAINED' strings."""
    if names in (["core"], None):
        return CORE
    if names == ["all"]:
        return ALL
    specs = []
    for n in names:
        arch, pre = n.split(":")
        known = {(m.arch, m.pretrained): m for m in ALL}
        specs.append(known.get((arch, pre), ModelSpec(arch, pre, "Custom")))
    return specs


def load_model(spec: ModelSpec, device: str):
    model, _, preprocess = open_clip.create_model_and_transforms(
        spec.arch, pretrained=spec.pretrained, device=device,
        # OpenAI weights were trained with QuickGELU; without this they lose ~1 pt R@1
        force_quick_gelu=spec.pretrained == "openai",
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(spec.arch)
    n_params = sum(p.numel() for p in model.parameters())
    return model, preprocess, tokenizer, n_params


def autocast(device: str):
    if device == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return torch.autocast("cpu", enabled=False)
