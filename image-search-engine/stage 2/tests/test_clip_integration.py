"""Opt-in end-to-end CLI test; downloads default CLIP weights on first use."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image


@unittest.skipUnless(
    os.environ.get("STAGE2_TEST_CLIP") == "1",
    "Set STAGE2_TEST_CLIP=1 to test the real CLIP model.",
)
class ClipIntegrationTests(unittest.TestCase):
    def test_real_clip_cli_round_trip(self):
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
            images = root / "images"
            images.mkdir()
            for color in ("red", "green", "blue"):
                Image.new("RGB", (224, 224), color).save(images / f"{color}.png")
            output = root / "index"
            built = run(
                "index", "--images", str(images), "--output", str(output),
                "--batch-size", "2",
            )
            self.assertEqual(built["count"], 3)
            self.assertEqual(built["dimension"], 512)
            info = run("info", "--index", str(output))
            self.assertEqual(info["model"], {"arch": "ViT-B-32", "pretrained": "openai"})
            text = run(
                "search", "--index", str(output),
                "--text", "a solid red square", "--top-k", "10",
            )
            self.assertEqual(len(text["results"]), 3)
            self.assertEqual(Path(text["results"][0]["path"]).name, "red.png")
            scores = [item["score"] for item in text["results"]]
            self.assertEqual(scores, sorted(scores, reverse=True))
            image = run(
                "search", "--index", str(output), "--image", str(images / "blue.png"),
                "--top-k", "1",
            )
            self.assertEqual(Path(image["results"][0]["path"]).name, "blue.png")
            self.assertGreater(image["results"][0]["score"], 0.99)
            excluded = run(
                "search", "--index", str(output), "--image", str(images / "blue.png"),
                "--exclude-self", "--top-k", "10",
            )
            self.assertEqual(len(excluded["results"]), 2)
            self.assertNotIn(
                "blue.png", [Path(item["path"]).name for item in excluded["results"]]
            )


if __name__ == "__main__":
    unittest.main()
