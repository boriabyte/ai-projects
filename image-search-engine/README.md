# Image Search Engine: CLIP-ViT benchmark

This benchmark compares CLIP-ViT variants on the two modes of the search engine:

| Mode | Task | Dataset | Metrics |
|---|---|---|---|
| Text search | text → image | Flickr30k 1K test, MS-COCO 5K test (Karpathy splits) | Recall@1/5/10, MRR@10 |
| (also reported) | image → text | same | Recall@1/5/10 |
| Image search | image → image (query by example) | Oxford-IIIT Pet test (3,669 imgs, 37 classes) | Precision@1/10, mAP@R |
| Efficiency | encoders + FAISS | synthetic batches | images/s, texts/s, per-query latency, peak VRAM, embedding dim |

Retrieval uses a FAISS `IndexFlatIP` over L2-normalised embeddings, so the scores are exact cosine similarity, the same setup the engine uses.
All models run zero-shot in fp16 on the GPU.

## Models

**Core set (`--models core`, the default):** OpenAI CLIP ViT-B/32, B/16, L/14, L/14@336, and OpenCLIP LAION-2B ViT-B/32, B/16, L/14, H/14.
**Extras (`--models all`):** OpenCLIP ViT-bigG/14, SigLIP ViT-B/16, and SigLIP SO400M/14.

## Setup

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\python -m pip install -r requirements.txt
```

## Run

```powershell
.venv\Scripts\python -m benchmark.run_benchmark            # core models, all datasets
.venv\Scripts\python -m benchmark.run_benchmark --models all
.venv\Scripts\python -m benchmark.run_benchmark --models ViT-B-32:openai --datasets flickr30k
.venv\Scripts\python -m benchmark.report                   # tables + figures
```

- Datasets download to `data/` on first use. Model weights go to the Hugging Face cache.
- Embeddings are cached in `results/embeddings/<model>/`, so re-running is cheap.
- `results/results.csv` is updated after each model. A partial run keeps what it finished, and re-running a model replaces its row.
- `benchmark.report` writes `results/results.md`, `results/results.tex` (ready to `\input` in LaTeX) and `results/figures/*.png|pdf`.
