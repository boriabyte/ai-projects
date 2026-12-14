# Stage 3: text-guided segmentation and segment retrieval

Local CLI, with its own virtual environment. Uses
[CLIPSeg](https://huggingface.co/CIDAS/clipseg-rd64-refined) to segment regions
described by text, then reuses [Stage 2](../stage%202/README.md) to encode and
index individual masked crops with CLIP + FAISS.

```text
Image(s) + text prompts
  -> CLIPSeg logits -> resize to oriented source resolution -> sigmoid
  -> threshold -> connected components -> remove small regions
  -> binary masks + heatmaps + overlays + masked crops + transparent cutouts
  -> CLIP image encoder -> L2 normalization -> FAISS + source metadata

Text / image query -> CLIP -> cosine top-k -> crop + source image + bbox + mask
```

## Setup (macOS/Linux)

Run from the project root. Python 3.10+ is required.

```bash
python3.10 -m venv "stage 3/.venv"
"stage 3/.venv/bin/python" -m pip install -r "stage 3/requirements.txt"
source "stage 3/.venv/bin/activate"
python "stage 3/main.py" --help
```

For Windows PowerShell, use `py -3.12 -m venv "stage 3/.venv"`,
then `& "stage 3/.venv/Scripts/Activate.ps1"`. For CUDA, install PyTorch and
torchvision wheels matching your CUDA environment before these requirements.
All dependencies, including Stage 2's dependencies, are installed into the
**Stage 3 environment**; Stage 2's environment is not used or changed.

In VS Code, select `stage 3/.venv/bin/python` with **Python: Select Interpreter**
when working on this stage; terminal activation alone does not select the
editor interpreter. If Pylance cannot resolve the shared `clip_encoder` helper,
add `./stage 2` to `python.analysis.extraPaths` for the project-root workspace.

`--device auto` selects CUDA, then Apple MPS, then CPU. Explicitly requesting an
unavailable accelerator fails rather than falling back silently.
Model weights are downloaded on first use to the Hugging Face cache
(`HF_HOME`/`HF_HUB_CACHE` can configure it). Later runs can use cached weights.
Images, text prompts, masks and embeddings are processed locally.

## 1. Segment and index in one command

```bash
python "stage 3/main.py" build \
  --images "/absolute/path/to/photos" \
  --output "stage 3/outputs/objects" \
  --prompt "a cat" --prompt "a dog" \
  --threshold 0.5 --min-area 100
```

`--images` accepts a single image or a directory (recursive).
JPG/JPEG, PNG, WebP, BMP and TIFF are supported, case-insensitively.
Images are EXIF-oriented and converted to RGB before inference.
Use **English prompts** for this checkpoint. Repeat `--prompt` to find multiple
concepts in every image; whitespace is stripped and identical prompts deduplicated.
No language translation is performed.

Parameters:

| Flag | Default | Meaning |
|---|---|---|
| `--threshold` | `0.5` | Foreground when sigmoid value >= threshold; strictly between 0 and 1 |
| `--min-area` | `100` | Minimum connected component area in original, oriented source pixels |
| `--prompt-batch-size` | `4` | Number of prompts evaluated together on one image |
| `--batch-size` | `32` | CLIP crop indexing batch size |
| `--arch` / `--pretrained` | `ViT-B-32` / `openai` | Retrieval model, not the segmentation model |
| `--device` | `auto` | Device for segmentation and crop encoding |

Outputs:

```text
objects/
  manifest.json       # model, prompts, thresholds, sources and segment records
  masks/              # full-resolution binary masks, per prompt and per segment
  heatmaps/           # unthresholded sigmoid maps, quantized to 8-bit grayscale
  overlays/           # source images with retained foreground tinted red
  crops/              # tight RGB crops, background outside the mask replaced by gray
  cutouts/            # tight RGBA crops, background outside the mask transparent
  index/
    index.faiss
    metadata.json     # Stage 2 format, including the retrieval model configuration
    segments.json     # mapping FAISS crop IDs to source segment metadata
```

Paths in `manifest.json` to generated artifacts are relative to its directory.
Source paths and indexed crop paths are absolute: keep source images and
segmentation outputs in place for later use.
Bounding boxes are `[x0, y0, x1, y1]` in the EXIF-oriented image, with exclusive
right/bottom bounds, matching Pillow cropping and NumPy slicing.

## 2. Search individual segments

```bash
python "stage 3/main.py" search \
  --index "stage 3/outputs/objects/index" \
  --text "a black cat" --top-k 5

python "stage 3/main.py" search \
  --index "stage 3/outputs/objects/index" \
  --image "/absolute/path/to/query.jpg" --top-k 5
```

The image query may be a whole image or a previously exported crop. The search
compares CLIP embeddings, not masks. To query just one object from a cluttered
image, segment that query image first and pass the desired crop to `--image`.
`--exclude-self` removes the same indexed crop path in image search, not every
segment from its source image.

Search emits JSON, retaining Stage 2's rank, cosine score and crop path, and
adding source metadata:

```json
{
  "query": {"text": "a black cat"},
  "model": {"arch": "ViT-B-32", "pretrained": "openai"},
  "segmentation_model": "CIDAS/clipseg-rd64-refined",
  "results": [{
    "rank": 1,
    "image_id": 0,
    "path": "/outputs/objects/crops/i000000_p000_s0000.png",
    "score": 0.31,
    "segment": {
      "segment_id": "i000000_p000_s0000",
      "source": "/photos/example.jpg",
      "prompt": "a cat",
      "bbox_xyxy": [10, 20, 110, 150],
      "area_pixels": 6500,
      "mean_probability": 0.72,
      "mask": "/outputs/objects/masks/i000000_p000_s0000.png",
      "crop": "/outputs/objects/crops/i000000_p000_s0000.png",
      "cutout": "/outputs/objects/cutouts/i000000_p000_s0000.png"
    }
  }]
}
```

Cosine scores and mask sigmoid values are **not calibrated probabilities of an
object being present**. `mean_probability` is the mean sigmoid value inside the
component, not a detector confidence.

## Separate segmentation and indexing

```bash
python "stage 3/main.py" segment \
  --images "/absolute/path/to/photo.jpg" \
  --output "stage 3/outputs/masks-only" --prompt "a bicycle"

python "stage 3/main.py" index \
  --segments "stage 3/outputs/masks-only" \
  --output "stage 3/outputs/bicycle-index"
```

Segmentation outputs and indexes are published from temporary directories only
after their files are complete. Existing destinations are never overwritten.
Corrupt images or invalid model output fail explicitly rather than being skipped.
No retained components is recorded in the manifest and reported on stderr;
`segment` may succeed with zero components, but `build`/`index` cannot index an
empty collection. Try another prompt, a lower threshold, or a smaller minimum area.

If `build` finishes segmentation but indexing fails, the masks and crops are
preserved. Use `index` to retry without rerunning CLIPSeg. Progress and errors go
to stderr; results go to stdout as JSON. Application errors exit with status 2.
Third-party model loading libraries can also emit their own messages.

Stage 2 is called as a subprocess using the **Stage 3 interpreter**, so its exact
index/search logic and normalization are reused. PyTorch and FAISS stay in
separate processes to avoid their macOS OpenMP runtime conflict.
Segmentation releases its accelerator weights and cache before crop indexing.
Only load trusted FAISS indexes. Keep the two stage directories together.

## Scope and limitations

- CLIPSeg is **text-conditioned semantic segmentation**, not a detector + SAM
  instance segmentation system. Boundaries can be coarse and false positives
  are possible, especially for absent objects or unusual descriptions.
- Each eight-connected foreground component becomes one crop. Touching objects
  may merge; an occluded object may split. This is not a guaranteed object count.
- Small components are removed; there is no automatic hole filling, overlap
  suppression, or deduplication between different prompts.
- Different prompts can generate overlapping crops of the same object. Search
  ranks segments individually, so a source image can appear multiple times.
- Only regions extracted for the **build-time prompts** are indexed. Searching
  for a new concept does not rerun segmentation over the original collection.
- No reranking, training, web interface, incremental update or background server.

## Tests

```bash
python -m unittest discover -s "stage 3/tests" -v

# Includes a real CLIPSeg -> CLIP/FAISS CLI integration test (downloads weights).
STAGE3_TEST_MODELS=1 python -m unittest discover -s "stage 3/tests" -v
```

In PowerShell, set `$env:STAGE3_TEST_MODELS = "1"` before the second command.
Deterministic tests cover exact masks, threshold/area boundaries, components,
geometry, EXIF orientation, transparent/neutral backgrounds, prompt batching,
atomic publishing, empty results and crop-to-source mapping.
The real-model test generates a red circle and a blue square locally, checks
text-conditioned spatial responses, builds a crop index, and verifies text/image
search and self-exclusion through actual CLI subprocesses. It is a smoke test,
not a segmentation quality benchmark on real photographs.
