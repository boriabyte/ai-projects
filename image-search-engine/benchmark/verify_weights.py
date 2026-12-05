"""Verify cached model weights against the SHA-256 published on the Hugging Face Hub.

safetensors files load without any integrity check, so a silently corrupted
download produces garbage embeddings instead of an error.

    .venv\\Scripts\\python -m benchmark.verify_weights           # report only
    .venv\\Scripts\\python -m benchmark.verify_weights --delete  # also delete bad files
"""
import argparse
import hashlib
import shutil
from pathlib import Path

from huggingface_hub import HfApi

CACHE = Path(__file__).resolve().parent.parent / "data" / "hf_cache"
WEIGHT_EXT = (".safetensors", ".bin", ".pt", ".pth")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delete", action="store_true", help="delete the cache folder of any corrupted model")
    args = ap.parse_args()

    api, bad = HfApi(), []
    for model_dir in sorted(CACHE.glob("models--*")):
        repo = model_dir.name[len("models--"):].replace("--", "/", 1)
        for f in sorted(model_dir.glob("snapshots/*/*")):
            if f.suffix not in WEIGHT_EXT:
                continue
            info = api.get_paths_info(repo, [f.name])[0]
            if info.lfs is None:
                print(f"SKIP      {repo}/{f.name} (no LFS checksum)")
                continue
            ok = sha256(f) == info.lfs.sha256
            print(f"{'OK' if ok else 'CORRUPTED':9s} {repo}/{f.name}")
            if not ok:
                bad.append(model_dir)
    if bad and args.delete:
        for d in set(bad):
            shutil.rmtree(d)
            print(f"deleted {d} (also delete its results/embeddings/<model>/ cache)")
    print(f"\n{len(bad)} corrupted file(s)")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
