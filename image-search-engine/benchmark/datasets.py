"""Standard retrieval benchmarks, downloaded from the Hugging Face Hub.

- flickr30k : Flickr30k 1K test split (Karpathy), 1,000 images x 5 captions
- coco      : MS-COCO 2014 5K test split (Karpathy), 5,000 images x ~5 captions
- pets      : Oxford-IIIT Pet test split, 3,669 images / 37 breeds (image->image)
"""
import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image
from torch.utils.data import Dataset

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

CAPTION_SETS = {
    "flickr30k": ("nlphuji/flickr_1k_test_image_text_retrieval",
                  "test_1k_flickr.csv", "images_flickr_1k_test.zip"),
    "coco": ("nlphuji/mscoco_2014_5k_test_image_text_retrieval",
             "test_5k_mscoco_2014.csv", "images_mscoco_2014_5k_test.zip"),
}


@dataclass
class RetrievalData:
    name: str
    images: list                      # file paths (str) or raw bytes
    captions: List[str] = field(default_factory=list)
    caption_to_image: List[int] = field(default_factory=list)  # caption idx -> image idx
    labels: Optional[List[int]] = None  # class label per image (image->image task)


def _download(repo, filename):
    return hf_hub_download(repo, filename, repo_type="dataset",
                           cache_dir=str(DATA_DIR / "hf_cache"))


def load_caption_set(name: str) -> RetrievalData:
    repo, csv_name, zip_name = CAPTION_SETS[name]
    img_dir = DATA_DIR / name / "images"
    df = pd.read_csv(_download(repo, csv_name))

    if not img_dir.exists() or not any(img_dir.iterdir()):
        img_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(_download(repo, zip_name)) as zf:
            for member in zf.infolist():
                if member.is_dir() or not member.filename.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                # flatten any folder structure inside the zip
                (img_dir / Path(member.filename).name).write_bytes(zf.read(member))

    images, captions, cap2img = [], [], []
    for i, row in enumerate(df.itertuples()):
        path = img_dir / row.filename
        if not path.exists():
            raise FileNotFoundError(path)
        images.append(str(path))
        for cap in json.loads(row.raw):
            captions.append(cap.strip())
            cap2img.append(i)
    return RetrievalData(name, images, captions, cap2img)


def load_pets() -> RetrievalData:
    df = pd.read_parquet(_download("timm/oxford-iiit-pet", "data/test-00000-of-00001.parquet"))
    img_col = next(c for c in df.columns if c.startswith("image"))
    label_col = "label" if "label" in df.columns else next(c for c in df.columns if "label" in c)
    images = [v["bytes"] if isinstance(v, dict) else v for v in df[img_col]]
    return RetrievalData("pets", images, labels=df[label_col].astype(int).tolist())


def load(name: str) -> RetrievalData:
    return load_pets() if name == "pets" else load_caption_set(name)


class ImageDataset(Dataset):
    def __init__(self, items, preprocess):
        self.items, self.preprocess = items, preprocess

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        src = self.items[i]
        img = Image.open(io.BytesIO(src) if isinstance(src, bytes) else src).convert("RGB")
        return self.preprocess(img)
