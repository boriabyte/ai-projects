"""Opt-in real CLIPSeg -> artifacts -> CLIP/FAISS -> enriched search test."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


@unittest.skipUnless(
    os.environ.get("STAGE3_TEST_MODELS") == "1",
    "Set STAGE3_TEST_MODELS=1 to run real CLIPSeg and CLIP (downloads weights).",
)
class ModelIntegrationTests(unittest.TestCase):
    def test_text_masks_and_segment_retrieval_cli(self):
        entrypoint = Path(__file__).resolve().parents[1] / "main.py"

        def run(*arguments):
            completed = subprocess.run(
                [sys.executable, str(entrypoint), *arguments],
                capture_output=True, text=True, timeout=600,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            return json.loads(completed.stdout)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "shapes.png"
            image = Image.new("RGB", (480, 320), "white")
            draw = ImageDraw.Draw(image)
            draw.ellipse((35, 75, 205, 245), fill="red")
            draw.rectangle((285, 75, 445, 245), fill="blue")
            image.save(source)
            output = root / "segments"
            built = run(
                "build", "--images", str(source), "--output", str(output),
                "--prompt", "a red circle", "--prompt", "a blue square",
                "--threshold", "0.5", "--min-area", "100",
            )
            self.assertEqual(built["image_count"], 1)
            self.assertGreaterEqual(built["segment_count"], 2)
            self.assertEqual(built["retrieval"]["count"], built["segment_count"])
            manifest = json.loads((output / "manifest.json").read_text())
            prompt_reports = manifest["images"][0]["prompts"]
            for report in prompt_reports:
                self.assertGreaterEqual(report["segment_count"], 1)
                with Image.open(output / report["mask"]) as mask:
                    self.assertEqual(mask.size, image.size)
                    self.assertEqual(set(np.unique(mask)), {0, 255})
            red_report, blue_report = prompt_reports
            with Image.open(output / red_report["heatmap"]) as heatmap:
                probabilities = np.asarray(heatmap)
                self.assertGreater(
                    probabilities[100:220, 60:180].mean(),
                    probabilities[100:220, 300:420].mean(),
                )
            with Image.open(output / blue_report["heatmap"]) as heatmap:
                probabilities = np.asarray(heatmap)
                self.assertGreater(
                    probabilities[100:220, 300:420].mean(),
                    probabilities[100:220, 60:180].mean(),
                )
            index = output / "index"
            text = run(
                "search", "--index", str(index),
                "--text", "a blue square", "--top-k", "1",
            )
            hit = text["results"][0]
            self.assertEqual(hit["segment"]["prompt"], "a blue square")
            self.assertEqual(hit["segment"]["source"], str(source.resolve()))
            self.assertGreater(hit["segment"]["bbox_xyxy"][0], 240)
            crop = hit["segment"]["crop"]
            by_image = run(
                "search", "--index", str(index), "--image", crop, "--top-k", "1",
            )
            self.assertEqual(by_image["results"][0]["path"], crop)
            self.assertGreater(by_image["results"][0]["score"], 0.99)
            excluded = run(
                "search", "--index", str(index), "--image", crop,
                "--top-k", "100", "--exclude-self",
            )
            self.assertEqual(len(excluded["results"]), built["segment_count"] - 1)
            self.assertNotIn(crop, [item["path"] for item in excluded["results"]])
            separate = root / "single-prompt"
            segmented = run(
                "segment", "--images", str(source), "--output", str(separate),
                "--prompt", "a blue square",
            )
            self.assertGreaterEqual(segmented["segment_count"], 1)
            separately_indexed = run(
                "index", "--segments", str(separate), "--output", str(root / "index"),
            )
            self.assertEqual(separately_indexed["count"], segmented["segment_count"])


if __name__ == "__main__":
    unittest.main()
