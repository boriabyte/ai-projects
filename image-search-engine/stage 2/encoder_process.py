"""Keep PyTorch and FAISS native OpenMP runtimes in separate processes."""
from __future__ import annotations

import multiprocessing
import sys
import traceback
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Sequence

from contracts import FloatMatrix, ModelConfig


def _run(connection: Connection, config: ModelConfig, device: str) -> None:
    try:
        from clip_encoder import ClipEncoder

        encoder = ClipEncoder(config, device)
        connection.send(("ready", encoder.device))
        while True:
            try:
                command, items = connection.recv()
            except EOFError:
                return
            if command == "images":
                result = encoder.encode_images(items)
            elif command == "texts":
                result = encoder.encode_texts(items)
            else:
                raise ValueError(f"Unknown encoder command: {command}")
            connection.send(("result", result))
    except (ImportError, OSError, RuntimeError, ValueError, TypeError) as error:
        traceback.print_exc(file=sys.stderr)
        connection.send(("error", f"{type(error).__name__}: {error}"))
    finally:
        connection.close()


class EncoderProcess:
    """Load CLIP once per command and exchange only paths/text and embeddings."""

    def __init__(self, config: ModelConfig, device: str = "auto") -> None:
        self.config = config
        context = multiprocessing.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(target=_run, args=(child, config, device), daemon=True)
        self.process.start()
        child.close()
        ready = False
        try:
            self.device = self._receive("ready")
            ready = True
        finally:
            if not ready:
                self.close()

    def _receive(self, expected: str):
        if not self.connection.poll(600):
            raise TimeoutError("CLIP worker did not respond within 600 seconds.")
        try:
            kind, payload = self.connection.recv()
        except EOFError as error:
            self.process.join(timeout=5)
            raise RuntimeError(
                f"CLIP worker exited unexpectedly (exit code {self.process.exitcode})."
            ) from error
        if kind == "error":
            raise RuntimeError(f"CLIP worker failed: {payload}")
        if kind != expected:
            raise RuntimeError(f"Unexpected CLIP worker response: {kind}")
        return payload

    def encode_images(self, paths: Sequence[Path]) -> FloatMatrix:
        self.connection.send(("images", list(paths)))
        return self._receive("result")

    def encode_texts(self, texts: Sequence[str]) -> FloatMatrix:
        self.connection.send(("texts", list(texts)))
        return self._receive("result")

    def close(self) -> None:
        self.connection.close()
        self.process.join(timeout=5)
        if self.process.is_alive():
            print("CLIP worker did not stop; terminating it.", file=sys.stderr)
            self.process.terminate()
            self.process.join()

    def __enter__(self) -> EncoderProcess:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
