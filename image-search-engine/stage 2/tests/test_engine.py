"""Real FAISS round trips with deterministic embeddings; no model download."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import faiss
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import ImageIndex, ModelConfig, discover_images, normalize
from main import main


class FixtureEncoder:
    config = ModelConfig()

    def encode_images(self, paths):
        vectors = {
            "cat.png": [5, 0, 0],
            "dog.JPG": [1, 4, 0],
            "tree.webp": [0, 0, 3],
        }
        return np.array([vectors[path.name] for path in paths], dtype=np.float32)

    def encode_texts(self, texts):
        return np.array([[7, 0, 0] for _ in texts], dtype=np.float32)


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.images = self.root / "images"
        self.images.mkdir()
        for name in ("cat.png", "dog.JPG", "tree.webp", "ignore.txt"):
            (self.images / name).touch()
        self.encoder = FixtureEncoder()
        self.index = ImageIndex.build(self.images, self.encoder, batch_size=2)

    def test_discovery_and_batched_normalization(self):
        nested = self.images / "nested"
        nested.mkdir()
        (nested / "other.PNG").touch()
        self.assertEqual(len(discover_images(self.images)), 4)
        self.assertEqual(self.index.index.ntotal, 3)
        vectors = self.index.index.reconstruct_n(0, 3)
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)

    def test_text_ranking_scores_and_top_k_clamping(self):
        results = self.index.search_text("a cat", self.encoder, k=50)
        self.assertEqual([Path(item.path).name for item in results],
                         ["cat.png", "dog.JPG", "tree.webp"])
        self.assertEqual([item.rank for item in results], [1, 2, 3])
        self.assertAlmostEqual(results[0].score, 1, places=6)
        self.assertAlmostEqual(results[1].score, 1 / np.sqrt(17), places=6)
        self.assertEqual(len(self.index.search_text("a cat", self.encoder, k=1)), 1)

    def test_image_query_and_self_exclusion(self):
        query = self.images / "dog.JPG"
        results = self.index.search_image(query, self.encoder)
        self.assertEqual(Path(results[0].path).name, "dog.JPG")
        results = self.index.search_image(query, self.encoder, exclude_self=True)
        self.assertEqual([Path(item.path).name for item in results], ["cat.png", "tree.webp"])
        single_index = faiss.IndexFlatIP(3)
        single_index.add(np.array([[1, 0, 0]], dtype=np.float32))
        single = ImageIndex(single_index, [str(query)], self.encoder.config)
        self.assertEqual(single.search_image(query, self.encoder, exclude_self=True), [])

    def test_persistence_round_trip_and_overwrite_refusal(self):
        output = self.root / "index"
        self.index.save(output)
        loaded = ImageIndex.load(output)
        self.assertEqual(loaded.paths, self.index.paths)
        self.assertEqual(loaded.config, self.encoder.config)
        self.assertEqual(loaded.search_text("cat", self.encoder),
                         self.index.search_text("cat", self.encoder))
        with self.assertRaises(FileExistsError):
            self.index.save(output)
        self.assertEqual(len(list(self.root.glob(".index-*"))), 0)

    def test_rejects_mismatched_metadata(self):
        output = self.root / "index"
        self.index.save(output)
        metadata_path = output / "metadata.json"
        metadata = json.loads(metadata_path.read_text())
        metadata["dimension"] = 100
        metadata_path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "dimension/count"):
            ImageIndex.load(output)

    def test_rejects_invalid_vectors_and_query_shapes(self):
        for vectors in ([[0, 0, 0]], [[float("nan"), 1, 2]],
                        [[float("inf"), 1, 2]], [], [1, 2, 3]):
            with self.subTest(vectors=vectors), self.assertRaises(ValueError):
                normalize(np.asarray(vectors, dtype=np.float32))
        for vector in (np.ones((2, 3)), np.ones((1, 2))):
            with self.assertRaises(ValueError):
                self.index.search(vector)
        with self.assertRaises(ValueError):
            self.index.search(np.ones((1, 3)), k=0)
        with self.assertRaises(ValueError):
            self.index.search_text("  ", self.encoder)
        with self.assertRaises(ValueError):
            ImageIndex.build(self.images, self.encoder, batch_size=0)

    def test_rejects_wrong_model_and_empty_collection(self):
        self.encoder.config = ModelConfig("ViT-L-14", "openai")
        with self.assertRaisesRegex(ValueError, "same model"):
            self.index.search_text("cat", self.encoder)
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaisesRegex(ValueError, "No supported images"):
            ImageIndex.build(empty, self.encoder)

    def test_save_failure_never_publishes_partial_index(self):
        output = self.root / "index"
        with patch("engine.faiss.write_index", side_effect=RuntimeError("disk failure")):
            with self.assertRaisesRegex(RuntimeError, "disk failure"):
                self.index.save(output)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob(".index-*")), [])

    def test_cli_info_json_without_loading_clip(self):
        output = self.root / "index"
        self.index.save(output)
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            self.assertEqual(main(["info", "--index", str(output)]), 0)
        info = json.loads(stream.getvalue())
        self.assertEqual(info["count"], 3)
        self.assertEqual(info["metric"], "cosine")

    def test_cli_invalid_inputs_exit_nonzero(self):
        for arguments in (
            ["search", "--index", "unused", "--text", "cat", "--top-k", "0"],
            ["search", "--index", "unused", "--text", "cat", "--exclude-self"],
            ["search", "--index", "unused", "--text", "  "],
            ["search", "--index", "unused", "--text", "cat", "--image", "cat.png"],
            ["info", "--index", str(self.root / "missing")],
        ):
            with self.subTest(arguments=arguments), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main(arguments)
                self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
