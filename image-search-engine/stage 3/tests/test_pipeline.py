"""Deterministic mask/export/mapping tests, with no pretrained downloads."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import main
from retrieval import artifact_path, index_segments, load_segments, search_segments
from segmentation import components, discover_images, read_image, segment_collection


class FixtureSegmenter:
    model_id = "fixture"

    def __init__(self):
        self.batches = []

    def predict(self, image, prompts):
        self.batches.append(list(prompts))
        probabilities = np.zeros((len(prompts), image.height, image.width), dtype=np.float32)
        probabilities[:, 1:4, 2:6] = 0.8
        probabilities[:, 7:9, 8:10] = 0.9
        probabilities[:, 0, 0] = 0.95
        return probabilities


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.images = self.root / "images"
        self.images.mkdir()
        self.source = self.images / "photo.PNG"
        Image.new("RGB", (12, 10), (200, 80, 20)).save(self.source)
        self.output = self.root / "segmentation"

    def segment(self, **kwargs):
        return segment_collection(
            self.images, self.output, kwargs.pop("prompts", ["object"]),
            kwargs.pop("segmenter", FixtureSegmenter()), min_area=kwargs.pop("min_area", 3),
            **kwargs,
        )

    def mapping(self):
        self.segment()
        return load_segments(self.output)

    def fake_stage2_index(self, arguments):
        output = Path(arguments[arguments.index("--output") + 1])
        crops = Path(arguments[arguments.index("--images") + 1])
        output.mkdir()
        # Reverse ordering makes the test verify ID/path joins, not incidental order.
        paths = sorted((str(path) for path in crops.glob("*.png")), reverse=True)
        (output / "metadata.json").write_text(json.dumps({
            "images": paths, "count": len(paths), "dimension": 3,
        }))
        (output / "index.faiss").write_bytes(b"fixture")
        return {"index": str(output), "count": len(paths), "dimension": 3}

    def build_index(self):
        self.segment()
        index = self.root / "index"
        with patch("retrieval.run_stage2", side_effect=self.fake_stage2_index):
            result = index_segments(self.output, index)
        self.assertEqual(result["count"], 2)
        return index

    def test_components_threshold_area_order_and_geometry(self):
        probabilities = FixtureSegmenter().predict(read_image(self.source), ["x"])[0]
        found = components(probabilities, threshold=0.8, min_area=3)
        self.assertEqual([component.area for component in found], [12, 4])
        self.assertEqual(found[0].bbox, (2, 1, 6, 4))
        self.assertAlmostEqual(found[0].mean_probability, 0.8, places=6)
        self.assertEqual(found[1].bbox, (8, 7, 10, 9))
        self.assertEqual(len(components(probabilities, 0.85, 3)), 1)

    def test_eight_connectivity(self):
        found = components(np.eye(3, dtype=np.float32), 0.5, 1)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].area, 3)

    def test_invalid_probability_maps_and_options(self):
        for value in (np.zeros((1, 2, 3)), np.zeros((0, 2)),
                      np.array([[float("nan")]]), np.array([[1.1]]), np.array([[-0.1]])):
            with self.subTest(value=value), self.assertRaises(ValueError):
                components(value, 0.5, 1)
        for kwargs in ({"threshold": 0}, {"threshold": 1}, {"threshold": float("nan")},
                       {"min_area": 0}, {"prompts": [" "]}, {"prompt_batch_size": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.segment(**kwargs)
            self.assertFalse(self.output.exists())

    def test_exports_full_resolution_masks_crops_and_cutouts(self):
        result = self.segment()
        self.assertEqual(result["image_count"], 1)
        self.assertEqual(result["segment_count"], 2)
        manifest, records = load_segments(self.output)
        first = records[0]
        self.assertEqual(first["source"], str(self.source.resolve()))
        self.assertEqual(first["bbox_xyxy"], [2, 1, 6, 4])
        self.assertEqual(first["area_pixels"], 12)
        with Image.open(first["mask"]) as mask:
            self.assertEqual(mask.size, (12, 10))
            self.assertEqual(set(np.unique(mask)), {0, 255})
            self.assertEqual(int((np.asarray(mask) > 0).sum()), 12)
        with Image.open(first["crop"]) as crop:
            self.assertEqual(crop.size, (4, 3))
            self.assertEqual(crop.mode, "RGB")
        with Image.open(first["cutout"]) as cutout:
            self.assertEqual(cutout.mode, "RGBA")
            self.assertEqual(cutout.size, (4, 3))
        report = manifest["images"][0]["prompts"][0]
        with Image.open(self.output / report["mask"]) as union:
            self.assertEqual(int((np.asarray(union) > 0).sum()), 16)
        with Image.open(self.output / report["overlay"]) as overlay:
            self.assertEqual(overlay.size, (12, 10))
            self.assertEqual(overlay.getpixel((0, 0)), (200, 80, 20))
            self.assertNotEqual(overlay.getpixel((2, 1)), (200, 80, 20))
        with Image.open(self.output / report["heatmap"]) as heatmap:
            self.assertEqual(heatmap.size, (12, 10))

    def test_nonrectangular_mask_neutralizes_background_and_preserves_alpha(self):
        class Diagonal:
            model_id = "diagonal"

            def predict(self, image, prompts):
                probabilities = np.zeros((len(prompts), image.height, image.width), dtype=np.float32)
                probabilities[:, 1, 1] = 1
                probabilities[:, 2, 2] = 1
                return probabilities

        self.segment(segmenter=Diagonal(), min_area=1)
        _, records = load_segments(self.output)
        with Image.open(records[0]["crop"]) as crop:
            self.assertEqual(crop.getpixel((1, 0)), (127, 127, 127))
        with Image.open(records[0]["cutout"]) as cutout:
            self.assertEqual(cutout.getpixel((1, 0))[3], 0)
            self.assertEqual(cutout.getpixel((0, 0))[3], 255)

    def test_prompt_batching_deduplication_and_unique_names(self):
        model = FixtureSegmenter()
        self.segment(prompts=[" cat ", "dog", "cat", "tree"], segmenter=model, prompt_batch_size=2)
        manifest, records = load_segments(self.output)
        self.assertEqual(manifest["prompts"], ["cat", "dog", "tree"])
        self.assertEqual(model.batches, [["cat", "dog"], ["tree"]])
        self.assertEqual(len(records), 6)
        self.assertEqual(len({record["crop"] for record in records}), 6)

    def test_empty_masks_are_reported_and_cannot_be_indexed(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            result = self.segment(min_area=100)
        self.assertEqual(result["segment_count"], 0)
        self.assertIn("No retained segments", stderr.getvalue())
        self.assertTrue((self.output / "manifest.json").is_file())
        with self.assertRaisesRegex(ValueError, "No segments to index"):
            index_segments(self.output, self.root / "index")

    def test_existing_output_is_untouched(self):
        self.output.mkdir()
        sentinel = self.output / "sentinel"
        sentinel.write_text("unchanged")
        with self.assertRaises(FileExistsError):
            self.segment()
        self.assertEqual(sentinel.read_text(), "unchanged")

    def test_corrupt_image_fails_without_publishing_partial_output(self):
        (self.images / "bad.jpg").write_bytes(b"not an image")
        with self.assertRaisesRegex(ValueError, "bad.jpg"):
            self.segment()
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.root.glob(".segmentation-*")), [])

    def test_bad_model_output_fails_without_partial_output(self):
        model = FixtureSegmenter()
        with patch.object(model, "predict", return_value=np.zeros((1, 1, 1))):
            with self.assertRaisesRegex(ValueError, "expected"):
                self.segment(segmenter=model)
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.root.glob(".segmentation-*")), [])

    def test_image_discovery_and_exif_orientation(self):
        nested = self.images / "nested"
        nested.mkdir()
        Image.new("RGB", (3, 5)).save(nested / "other.webp")
        (self.images / "ignore.txt").touch()
        self.assertEqual(len(discover_images(self.images)), 2)
        self.assertEqual(discover_images(self.source), [self.source.resolve()])
        exif = Image.Exif()
        exif[274] = 6
        oriented = self.root / "oriented.jpg"
        Image.new("RGB", (20, 10)).save(oriented, exif=exif)
        self.assertEqual(read_image(oriented).size, (10, 20))
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            discover_images(self.images / "ignore.txt")
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaisesRegex(ValueError, "No supported images"):
            discover_images(empty)

    def test_manifest_validation_and_artifact_safety(self):
        self.mapping()
        with self.assertRaises(ValueError):
            artifact_path(self.output, "../images/photo.PNG")
        with self.assertRaises(ValueError):
            artifact_path(self.output, str(self.source))
        manifest_path = self.output / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["segments"][0]["bbox_xyxy"] = [5, 1, 2, 4]
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "geometry"):
            load_segments(self.output)

    def test_index_mapping_follows_faiss_crop_order(self):
        index = self.build_index()
        mapping = json.loads((index / "segments.json").read_text())
        metadata = json.loads((index / "metadata.json").read_text())
        self.assertEqual([record["crop"] for record in mapping["segments"]], metadata["images"])
        with self.assertRaises(FileExistsError):
            index_segments(self.output, index)
        self.assertEqual(list(self.root.glob(".index-*")), [])

    def test_rejects_stray_crops_and_failed_index_publish(self):
        self.segment()
        Image.new("RGB", (2, 2)).save(self.output / "crops" / "stray.png")
        index = self.root / "index"
        with self.assertRaisesRegex(ValueError, "does not match"):
            index_segments(self.output, index)
        (self.output / "crops" / "stray.png").unlink()
        with patch("retrieval.run_stage2", side_effect=RuntimeError("encoder failed")):
            with self.assertRaisesRegex(RuntimeError, "encoder failed"):
                index_segments(self.output, index)
        self.assertFalse(index.exists())
        self.assertEqual(list(self.root.glob(".index-*")), [])
        self.assertTrue((self.output / "manifest.json").is_file())

    def test_search_preserves_score_rank_and_source_metadata(self):
        index = self.build_index()
        records = json.loads((index / "segments.json").read_text())["segments"]
        response = {
            "query": {"text": "object"}, "model": {"arch": "fixture"},
            "results": [{"rank": 1, "image_id": 1, "path": records[1]["crop"], "score": 0.75}],
        }
        with patch("retrieval.run_stage2", return_value=response) as runner:
            result = search_segments(index, text="object", top_k=5)
        self.assertEqual(result["results"][0]["score"], 0.75)
        self.assertEqual(result["results"][0]["segment"], records[1])
        self.assertEqual(result["results"][0]["segment"]["source"], str(self.source.resolve()))
        self.assertIn("--text", runner.call_args.args[0])

    def test_image_search_routing_and_invalid_mapping(self):
        index = self.build_index()
        with patch("retrieval.run_stage2", return_value={"results": []}) as runner:
            result = search_segments(index, image=self.source, exclude_self=True)
        self.assertEqual(result["results"], [])
        self.assertIn("--image", runner.call_args.args[0])
        self.assertIn("--exclude-self", runner.call_args.args[0])
        path = index / "segments.json"
        mapping = json.loads(path.read_text())
        mapping["segments"][0]["crop"] = "wrong"
        path.write_text(json.dumps(mapping))
        with self.assertRaisesRegex(ValueError, "does not match"):
            search_segments(index, text="object")

    def test_cli_invalid_inputs_exit_nonzero_without_loading_models(self):
        for arguments in (
            ["segment", "--images", str(self.images), "--output", str(self.output),
             "--prompt", "x", "--threshold", "nan"],
            ["segment", "--images", str(self.images), "--output", str(self.output),
             "--prompt", "x", "--min-area", "0"],
            ["segment", "--images", str(self.images), "--output", str(self.output),
             "--prompt", " "],
            ["search", "--index", "unused", "--text", " "],
            ["search", "--index", "unused", "--text", "cat", "--exclude-self"],
            ["search", "--index", "unused", "--text", "cat", "--image", "query.png"],
        ):
            with self.subTest(arguments=arguments), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main(arguments)
                self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
