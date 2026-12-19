
"""Reliability tests for concurrent model lifecycle operations."""

import tempfile
import threading
import unittest
from pathlib import Path

from backend.app.inference import (
    BaseModelAdapter,
    ModelManager,
    ModelState,
    ModelStatus,
)


class BlockingAdapter(BaseModelAdapter):
    is_mock = False

    def __init__(self, checkpoint: Path, entered, release):
        self.checkpoint = checkpoint
        self.entered = entered
        self.release = release
        self.loaded = False

    def load(self):
        self.loaded = True

    def predict(self, coordinates):
        self.entered.set()
        if not self.release.wait(timeout=5):
            raise TimeoutError("Test prediction timed out")
        return [550.0 for _ in coordinates]

    def status(self):
        return ModelStatus(
            state=ModelState.READY,
            mode="real",
            checkpoint=self.checkpoint.name,
            device="cpu",
            version="test-v1",
        )


class ModelLifecycleReliabilityTests(unittest.TestCase):

    def test_prediction_and_reload_are_synchronized(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "model.pth"
            checkpoint.write_bytes(b"test")

            prediction_started = threading.Event()
            release_prediction = threading.Event()

            manager = ModelManager(
                model_path=checkpoint,
                allow_mock_fallback=False,
                loader_fn=lambda path, device: BlockingAdapter(
                    path, prediction_started, release_prediction
                ),
            )

            manager.load_model()

            prediction_results = []

            prediction_thread = threading.Thread(
                target=lambda: prediction_results.append(
                    manager.predict([[0.0, 0.0, 0.0, 1.0]])
                )
            )
            prediction_thread.start()

            self.assertTrue(prediction_started.wait(timeout=2))

            reload_finished = threading.Event()

            reload_thread = threading.Thread(
                target=lambda: (
                    manager.load_model(),
                    reload_finished.set(),
                )
            )
            reload_thread.start()

            try:
                self.assertFalse(
                    reload_finished.wait(timeout=0.2),
                    "Model reload should wait for active prediction.",
                )
            finally:
                release_prediction.set()

            prediction_thread.join(timeout=3)
            reload_thread.join(timeout=3)

            self.assertFalse(prediction_thread.is_alive())
            self.assertFalse(reload_thread.is_alive())
            self.assertTrue(reload_finished.is_set())
            self.assertEqual(len(prediction_results), 1)
            self.assertEqual(
                prediction_results[0].temperatures_k,
                [550.0],
            )


if __name__ == "__main__":
    unittest.main()
