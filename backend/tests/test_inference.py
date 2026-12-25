"""Unit tests for model loading lifecycle, states, and placeholder inference."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from backend.app.inference import (
    BaseModelAdapter,
    InferenceExecutionError,
    MockPINNAdapter,
    ModelManager,
    ModelState,
    ModelStatus,
    ModelUnavailableError,
)


class _FakeRealAdapter(BaseModelAdapter):
    is_mock = False

    def __init__(self, checkpoint: Path, device: str, outputs: list[float] | None = None, fail_load: bool = False, fail_predict: bool = False) -> None:
        self._checkpoint = checkpoint
        self._device = device
        self._outputs = outputs
        self._fail_load = fail_load
        self._fail_predict = fail_predict
        self.loaded = False

    def load(self) -> None:
        if self._fail_load:
            raise RuntimeError("corrupt checkpoint weights")
        self.loaded = True

    def predict(self, coordinates):
        if self._fail_predict:
            raise RuntimeError("CUDA out of memory")
        if self._outputs is not None:
            return list(self._outputs)
        return [550.0 for _ in coordinates]

    def status(self) -> ModelStatus:
        return ModelStatus(
            state=ModelState.READY if self.loaded else ModelState.NOT_LOADED,
            mode="real",
            checkpoint=self._checkpoint.name,
            device=self._device,
            version="pinn-test-v1",
        )


class MockAdapterTests(unittest.TestCase):
    def test_mock_adapter_preserves_shape_and_is_deterministic(self) -> None:
        adapter = MockPINNAdapter()
        coords = [
            [-0.067045, 0.0, 0.0, 0.0],
            [-0.03, 0.015, 0.01, 5.0],
            [0.001, 0.038, 0.02, 10.0],
        ]

        first = adapter.predict(coords)
        second = adapter.predict(coords)

        self.assertEqual(len(first), len(coords))
        self.assertEqual(first, second)
        self.assertTrue(adapter.is_mock)
        for temp in first:
            self.assertTrue(math.isfinite(temp))
            self.assertGreaterEqual(temp, 300.0)
            self.assertLessEqual(temp, 1300.0)

    def test_mock_adapter_rejects_empty_or_malformed_rows(self) -> None:
        adapter = MockPINNAdapter()
        with self.assertRaises(InferenceExecutionError):
            adapter.predict([])
        with self.assertRaises(InferenceExecutionError):
            adapter.predict([[0.0, 0.0, 0.0]])
        with self.assertRaises(InferenceExecutionError):
            adapter.predict([[0.0, 0.0, 0.0, float("nan")]])


class ModelManagerTests(unittest.TestCase):
    def test_initial_state_is_not_loaded_and_uses_mock_when_allowed(self) -> None:
        manager = ModelManager(allow_mock_fallback=True)
        self.assertEqual(manager.state, ModelState.NOT_LOADED)

        result = manager.predict([[-0.03, 0.015, 0.01, 2.5]])
        self.assertTrue(result.is_mock)
        self.assertEqual(result.model_status.mode, "mock")
        self.assertEqual(result.model_status.state, ModelState.NOT_LOADED)
        self.assertEqual(len(result.temperatures_k), 1)

    def test_missing_checkpoint_transitions_to_failed_without_crashing(self) -> None:
        manager = ModelManager(model_path="models/does_not_exist.pth", allow_mock_fallback=False)
        status = manager.load_model()

        self.assertEqual(status.state, ModelState.FAILED)
        self.assertEqual(status.mode, "unavailable")
        self.assertEqual(status.checkpoint, "does_not_exist.pth")
        self.assertIsNotNone(status.error_message)

        with self.assertRaises(ModelUnavailableError):
            manager.predict([[-0.03, 0.015, 0.01, 2.5]])

    def test_load_observes_loading_state_and_transitions_to_ready(self) -> None:
        observed_states: list[ModelState] = []

        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt = Path(tmp_dir) / "heat_pinn.pth"
            ckpt.write_bytes(b"placeholder")

            manager_holder: list[ModelManager] = []

            def loader(path: Path, device: str) -> BaseModelAdapter:
                observed_states.append(manager_holder[0].state)
                return _FakeRealAdapter(path, device)

            manager = ModelManager(model_path=ckpt, loader_fn=loader)
            manager_holder.append(manager)

            status = manager.load_model()
            self.assertEqual(observed_states, [ModelState.LOADING])
            self.assertEqual(status.state, ModelState.READY)
            self.assertEqual(status.mode, "real")
            self.assertEqual(status.version, "pinn-test-v1")

            result = manager.predict([[-0.03, 0.015, 0.01, 2.5]])
            self.assertFalse(result.is_mock)
            self.assertEqual(result.temperatures_k, [550.0])

    def test_failed_loader_marks_failed_and_falls_back_only_when_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt = Path(tmp_dir) / "broken.pth"
            ckpt.write_bytes(b"bad")

            manager = ModelManager(
                model_path=ckpt,
                allow_mock_fallback=True,
                loader_fn=lambda path, dev: _FakeRealAdapter(path, dev, fail_load=True),
            )
            status = manager.load_model()
            self.assertEqual(status.state, ModelState.FAILED)
            self.assertEqual(status.mode, "mock")

            mock_res = manager.predict([[-0.03, 0.015, 0.01, 2.5]])
            self.assertTrue(mock_res.is_mock)

            with self.assertRaises(ModelUnavailableError):
                manager.predict([[-0.03, 0.015, 0.01, 2.5]], allow_mock=False)

    def test_malformed_adapter_outputs_raise_execution_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt = Path(tmp_dir) / "heat_pinn.pth"
            ckpt.write_bytes(b"ok")

            malformed_outputs = ([None], [True], [10**10000], ["not-a-number"])
            for bad_output in malformed_outputs:
                with self.subTest(output_type=type(bad_output[0]).__name__):
                    manager = ModelManager(
                        model_path=ckpt,
                        loader_fn=lambda path, dev, out=bad_output: _FakeRealAdapter(
                            path, dev, outputs=out
                        ),
                    )
                    manager.load_model()
                    with self.assertRaises(InferenceExecutionError):
                        manager.predict([[0.0, 0.0, 0.0, 1.0]])

    def test_inference_error_cases_raise_execution_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt = Path(tmp_dir) / "heat_pinn.pth"
            ckpt.write_bytes(b"ok")

            # 1. Runtime exception inside predict
            mgr_crash = ModelManager(
                model_path=ckpt,
                loader_fn=lambda path, dev: _FakeRealAdapter(path, dev, fail_predict=True),
            )
            mgr_crash.load_model()
            with self.assertRaises(InferenceExecutionError):
                mgr_crash.predict([[0.0, 0.0, 0.0, 1.0]])

            # 2. Output count mismatch
            mgr_mismatch = ModelManager(
                model_path=ckpt,
                loader_fn=lambda path, dev: _FakeRealAdapter(path, dev, outputs=[500.0, 600.0]),
            )
            mgr_mismatch.load_model()
            with self.assertRaises(InferenceExecutionError):
                mgr_mismatch.predict([[0.0, 0.0, 0.0, 1.0]])

            # 3. Unphysical / non-finite output
            for bad_out in ([float("nan")], [150.0], [2500.0]):
                with self.subTest(bad_out=bad_out):
                    mgr_bad = ModelManager(
                        model_path=ckpt,
                        loader_fn=lambda path, dev, out=bad_out: _FakeRealAdapter(path, dev, outputs=out),
                    )
                    mgr_bad.load_model()
                    with self.assertRaises(InferenceExecutionError):
                        mgr_bad.predict([[0.0, 0.0, 0.0, 1.0]])


if __name__ == "__main__":
    unittest.main()
