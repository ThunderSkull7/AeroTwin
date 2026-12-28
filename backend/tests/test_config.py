"""Tests for backend environment and configuration loading."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from backend.app.core.config import DEFAULT_CORS_ORIGINS, Settings, load_settings


class ConfigLoadingTests(unittest.TestCase):
    def test_defaults_when_env_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing_env = Path(tmp_dir) / "missing.env"
            settings = load_settings(env_file=missing_env, environ={})

        self.assertEqual(settings, Settings(
            service_name="aerotwin-backend",
            environment="development",
            backend_host="localhost",
            backend_port=8000,
            log_level="INFO",
            cors_allow_origins=DEFAULT_CORS_ORIGINS,
            model_path=None,
            allow_mock_fallback=True,
            model_device="cpu",
        ))

    def test_loads_values_from_env_file_and_respects_process_env_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            env_path = Path(tmp_dir) / ".env"
            env_path.write_text(
                "\n".join([
                    "# sample comment",
                    "AEROTWIN_ENV=staging",
                    'BACKEND_HOST="0.0.0.0"',
                    "export BACKEND_PORT=9100",
                    "LOG_LEVEL=debug",
                    "CORS_ALLOW_ORIGINS=http://localhost:5173, http://localhost:4173",
                ]),
                encoding="utf-8",
            )
            settings = load_settings(
                env_file=env_path,
                environ={"BACKEND_PORT": "9200"},
            )

        self.assertEqual(settings.environment, "staging")
        self.assertEqual(settings.backend_host, "0.0.0.0")
        self.assertEqual(settings.backend_port, 9200)
        self.assertEqual(settings.log_level, "DEBUG")
        self.assertEqual(
            settings.cors_allow_origins,
            ("http://localhost:5173", "http://localhost:4173"),
        )

    def test_rejects_invalid_port(self) -> None:
        for invalid in ("abc", "0", "-5", "65536"):
            with self.subTest(port=invalid):
                with self.assertRaises(ValueError):
                    load_settings(
                        env_file=Path("nonexistent.env"),
                        environ={"BACKEND_PORT": invalid},
                    )

    def test_rejects_invalid_log_level(self) -> None:
        with self.assertRaises(ValueError):
            load_settings(
                env_file=Path("nonexistent.env"),
                environ={"LOG_LEVEL": "VERBOSE"},
            )

    def test_rejects_whitespace_host(self) -> None:
        with self.assertRaises(ValueError):
            load_settings(
                env_file=Path("nonexistent.env"),
                environ={"BACKEND_HOST": "   "},
            )

    def test_parses_model_serving_environment_variables(self) -> None:
        settings = load_settings(
            env_file=Path("nonexistent.env"),
            environ={
                "AEROTWIN_MODEL_PATH": "models/heat_pinn.pth",
                "AEROTWIN_ALLOW_MOCK_FALLBACK": "false",
                "AEROTWIN_DEVICE": "auto",
            },
        )
        self.assertEqual(settings.model_path, "models/heat_pinn.pth")
        self.assertFalse(settings.allow_mock_fallback)
        self.assertEqual(settings.model_device, "auto")

    def test_parses_inverse_adapter_settings(self) -> None:
        settings = load_settings(
            env_file=Path("nonexistent.env"),
            environ={
                "AEROTWIN_INVERSE_ENABLED": "true",
                "AEROTWIN_INVERSE_COLLOCATION_PATH": "data/collocation/custom.npz",
                "AEROTWIN_INVERSE_COLLOCATION_COUNT": "2048",
            },
        )
        self.assertTrue(settings.inverse_enabled)
        self.assertEqual(
            settings.inverse_collocation_path,
            "data/collocation/custom.npz",
        )
        self.assertEqual(settings.inverse_collocation_count, 2048)

    def test_rejects_invalid_inverse_collocation_count(self) -> None:
        for value in ("abc", "0", "4097"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    load_settings(
                        env_file=Path("nonexistent.env"),
                        environ={"AEROTWIN_INVERSE_COLLOCATION_COUNT": value},
                    )

    def test_parses_inverse_worker_timeout(self) -> None:
        settings = load_settings(
            env_file=Path("nonexistent.env"),
            environ={"AEROTWIN_INVERSE_WORKER_TIMEOUT_SECONDS": "45"},
        )
        self.assertEqual(settings.inverse_worker_timeout_seconds, 45)

    def test_rejects_invalid_inverse_worker_timeout(self) -> None:
        for value in ("abc", "0", "3601"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    load_settings(
                        env_file=Path("nonexistent.env"),
                        environ={"AEROTWIN_INVERSE_WORKER_TIMEOUT_SECONDS": value},
                    )

    def test_rejects_invalid_model_device_or_mock_flag(self) -> None:
        with self.assertRaises(ValueError):
            load_settings(
                env_file=Path("nonexistent.env"),
                environ={"AEROTWIN_DEVICE": "tpu"},
            )
        with self.assertRaises(ValueError):
            load_settings(
                env_file=Path("nonexistent.env"),
                environ={"AEROTWIN_ALLOW_MOCK_FALLBACK": "maybe"},
            )


if __name__ == "__main__":
    unittest.main()
