"""Benchmark CLIP-ViT variants for image search (text->image, image->image).

Usage (from the project directory):
    .venv\\Scripts\\python -m benchmark.run_benchmark                 # core models, all datasets
    .venv\\Scripts\\python -m benchmark.run_benchmark --models all
    .venv\\Scripts\\python -m benchmark.run_benchmark --models ViT-B-32:openai --datasets flickr30k
"""
import argparse
import gc
import json
import os
import time

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# keep model weights inside the project (must be set before importing HF libraries)
os.environ.setdefault("HF_HUB_CACHE", os.path.join(os.path.dirname(__file__), "..", "data", "hf_cache"))
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import datasets as ds
from .models import autocast, load_model, select_models
from .retrieval import image_to_image, image_to_text, text_to_image

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


@torch.no_grad()
def encode_images(model, preprocess, items, device, batch_size, workers):
    loader = DataLoader(ds.ImageDataset(items, preprocess), batch_size=batch_size,
                        num_workers=workers, pin_memory=device == "cuda",
                        persistent_workers=workers > 0)
    out = []
    for x in tqdm(loader, desc="  images", leave=False):
        with autocast(device):
            out.append(F.normalize(model.encode_image(x.to(device, non_blocking=True)).float(), dim=-1).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def encode_texts(model, tokenizer, texts, device, batch_size):
    out = []
    for i in tqdm(range(0, len(texts), batch_size), desc="  texts", leave=False):
        tok = tokenizer(texts[i:i + batch_size]).to(device)
        with autocast(device):
            out.append(F.normalize(model.encode_text(tok).float(), dim=-1).cpu())
    return torch.cat(out).numpy()


def cached(path: Path, fn):
    if path.exists():
        return np.load(path)
    arr = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
    return arr


def _sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def measure_efficiency(model, preprocess, tokenizer, device, img_batch=64, iters=10):
    """Encoder-only speed on synthetic input (excludes disk/JPEG decoding)."""
    size = preprocess.transforms[0].size
    size = size if isinstance(size, int) else size[0]
    imgs = torch.randn(img_batch, 3, size, size, device=device)
    tok_b = tokenizer(["a photo of a dog playing in the snow"] * 256).to(device)
    tok_1 = tok_b[:1]

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def timeit(fn, n):
        with autocast(device):
            for _ in range(3):
                fn()
            _sync(device)
            t0 = time.perf_counter()
            for _ in range(n):
                fn()
            _sync(device)
        return (time.perf_counter() - t0) / n

    t_img = timeit(lambda: model.encode_image(imgs), iters)
    t_txt = timeit(lambda: model.encode_text(tok_b), iters)
    t_q = timeit(lambda: model.encode_text(tok_1), 50)
    t_iq = timeit(lambda: model.encode_image(imgs[:1]), 50)
    return {
        "input_res": size,
        "img_per_s": img_batch / t_img,
        "txt_per_s": 256 / t_txt,
        "text_query_ms": t_q * 1000,
        "image_query_ms": t_iq * 1000,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else float("nan"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["core"],
                    help="'core', 'all', or ARCH:PRETRAINED entries")
    ap.add_argument("--datasets", nargs="+", default=["flickr30k", "coco", "pets"])
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true", help="recompute cached embeddings")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'})")

    data = {}
    for name in args.datasets:
        print(f"Loading dataset {name} ...")
        data[name] = ds.load(name)
        d = data[name]
        print(f"  {len(d.images)} images, {len(d.captions)} captions")

    out_csv = RESULTS / "results.csv"
    prev = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()

    for spec in select_models(args.models):
        print(f"\n=== {spec.label}  [{spec.tag}]")
        model, preprocess, tokenizer, n_params = load_model(spec, device)
        row = {"model": spec.label, "arch": spec.arch, "pretrained": spec.pretrained,
               "family": spec.family, "params_M": n_params / 1e6}
        row.update(measure_efficiency(model, preprocess, tokenizer, device))
        emb_dir = RESULTS / "embeddings" / spec.tag

        for name, d in data.items():
            ip = emb_dir / f"{name}_img.npy"
            if args.overwrite and ip.exists():
                ip.unlink()
            img = cached(ip, lambda: encode_images(model, preprocess, d.images, device,
                                                   args.batch_size, args.workers))
            row["embed_dim"] = img.shape[1]
            if d.captions:
                tp = emb_dir / f"{name}_txt.npy"
                if args.overwrite and tp.exists():
                    tp.unlink()
                txt = cached(tp, lambda: encode_texts(model, tokenizer, d.captions, device,
                                                      args.batch_size * 2))
                t2i = text_to_image(img, txt, d.caption_to_image)
                i2t = image_to_text(img, txt, d.caption_to_image)
                row.update({f"{name}_t2i_{k}": v for k, v in t2i.items()})
                row.update({f"{name}_i2t_{k}": v for k, v in i2t.items()})
            if d.labels is not None:
                row.update({f"{name}_i2i_{k}": v for k, v in image_to_image(img, d.labels).items()})

        print(json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()}, indent=1))

        # upsert by model tag and save after every model so partial runs are kept
        if not prev.empty:
            prev = prev[~((prev.arch == spec.arch) & (prev.pretrained == spec.pretrained))]
        prev = pd.concat([prev, pd.DataFrame([row])], ignore_index=True)
        RESULTS.mkdir(exist_ok=True)
        prev.to_csv(out_csv, index=False)

        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    print(f"\nSaved {out_csv}")


if __name__ == "__main__":
    main()
