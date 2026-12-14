# Stage 2: CLIP + FAISS image search (CLI)

Implements the diagram's two pipelines without modifying the benchmark:

- **Offline:** local image collection -> CLIP image encoder -> L2 normalization ->
  FAISS `IndexFlatIP` + JSON metadata.
- **Online:** text or image query -> matching CLIP encoder -> L2 normalization ->
  exact cosine top-k search -> ranked JSON results.

No reranking in this version. Scores are cosine similarities, not probabilities.
The same model architecture and pretrained weights are used for indexing and queries.
The model configuration is saved in the index and automatically restored on search.

## Setup

Python 3.10+ recommended. From the project root on macOS/Linux:

```bash
python3 -m venv "stage 2/.venv"
"stage 2/.venv/bin/python" -m pip install -r "stage 2/requirements.txt"
```

Windows PowerShell:

```powershell
py -3.12 -m venv "stage 2/.venv"
& "stage 2/.venv/Scripts/python.exe" -m pip install -r "stage 2/requirements.txt"
```

For CUDA, install the PyTorch/torchvision builds matching your CUDA environment
before installing these requirements. Device selection is CUDA -> Apple MPS -> CPU.
You can override this with `--device cpu`, `--device mps`, or `--device cuda`.
An explicitly requested but unavailable accelerator is an error.

CLIP runs in a dedicated local worker process, while FAISS stays in the CLI
process. This prevents conflicts between the OpenMP runtimes bundled with their
macOS wheels, without disabling runtime safety checks. The worker loads the
model once per command, processes all batches, and shuts down when the command
finishes. A worker error or crash is reported as a failed command.

Commands below use the macOS/Linux interpreter path; on Windows replace it with
`& "stage 2/.venv/Scripts/python.exe"`.

## 1. Index a collection

```bash
"stage 2/.venv/bin/python" "stage 2/main.py" index \
  --images "/absolute/path/to/photos" \
  --output "stage 2/indexes/photos" \
  --arch ViT-B-32 --pretrained openai --batch-size 32
```

The collection is scanned recursively for JPG/JPEG, PNG, WebP, BMP and TIFF
(case-insensitive). Images are EXIF-oriented and converted to RGB before CLIP
preprocessing. Invalid images stop indexing with the offending path in the error;
they are not silently skipped. Batching bounds encoder memory use; the exact
FAISS index itself is held in RAM.

The default model is OpenAI CLIP ViT-B/32, also present in the benchmark registry.
Other OpenCLIP architecture/pretrained pairs can be supplied explicitly.
The first run downloads public pretrained weights into the standard Hugging Face
cache (or `HF_HOME`/`HF_HUB_CACHE` if configured). Image data stays local.
Later runs can work offline once the weights are cached.

The output contains `index.faiss` and `metadata.json` (format version, model,
dimension, count, and absolute image paths). It is published only after both files
have been written. Existing output directories are never overwritten: rebuild to
a new directory when images change. Image paths are local to the indexing machine;
keep the source images at their original locations if you want to open results.
Only load indexes you trust; FAISS files are native binary data, not a safe
untrusted interchange format.

## 2. Search with text

```bash
"stage 2/.venv/bin/python" "stage 2/main.py" search \
  --index "stage 2/indexes/photos" \
  --text "a cat sitting on a sofa" --top-k 5
```

English queries are recommended for the default OpenAI CLIP checkpoint.

## 3. Search with an image

```bash
"stage 2/.venv/bin/python" "stage 2/main.py" search \
  --index "stage 2/indexes/photos" \
  --image "/absolute/path/to/query.jpg" --top-k 5 --exclude-self
```

The query can be outside the collection. By default an indexed query image may
return itself; `--exclude-self` removes the same resolved file path, not visually
identical copies stored at different paths. The flag is only valid with `--image`.
If fewer than k candidates remain, only the available results are returned.

Search writes JSON to stdout:

```json
{
  "query": {"text": "a cat sitting on a sofa"},
  "model": {"arch": "ViT-B-32", "pretrained": "openai"},
  "results": [
    {"rank": 1, "image_id": 0, "path": "/photos/cat.jpg", "score": 0.29}
  ]
}
```

`rank` starts at 1; `image_id` starts at 0. Scores are ordered descending; ties
follow FAISS's ordering. Progress and application errors use stderr; errors exit
with status 2. Third-party model download libraries may emit their own messages.

## Inspect and test

```bash
"stage 2/.venv/bin/python" "stage 2/main.py" info --index "stage 2/indexes/photos"
"stage 2/.venv/bin/python" -m unittest discover -s "stage 2/tests" -v
```

`info` validates the persisted index without loading CLIP or downloading weights.
Unit tests use deterministic fixture embeddings with **real FAISS**, so they run
without downloading a model. They cover cosine scores, text/image routing,
batching, persistence, invalid inputs, model mismatch and self-exclusion.
An actual CLIP run is still needed to evaluate semantic relevance on your images;
fixture tests do not measure model quality.

An opt-in end-to-end test runs all CLI commands using the real default CLIP model
and generated red/green/blue images. It checks text ranking, image matching,
self-exclusion and JSON output; weights are downloaded on first use:

```bash
STAGE2_TEST_CLIP=1 "stage 2/.venv/bin/python" -m unittest discover -s "stage 2/tests" -v
```

In PowerShell, set `$env:STAGE2_TEST_CLIP = "1"` before running the test command.
