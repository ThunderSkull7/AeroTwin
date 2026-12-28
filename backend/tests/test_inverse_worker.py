"""Spawn-based inverse worker supervision tests."""

from __future__ import annotations

import time
import unittest

from backend.app.inference.inverse_worker import (
    InverseExecutionTimeout,
    InverseWorkerError,
    _run_supervised_process,
)


def _send_success(send_conn):
    try:
        send_conn.send({"ok": True, "result": {"value": 42}})
    finally:
        send_conn.close()


def _send_failure(send_conn):
    try:
        send_conn.send({
            "ok": False,
            "error_type": "ExpectedFailure",
            "message": "child failed",
        })
    finally:
        send_conn.close()


def _hang_forever(send_conn):
    try:
        time.sleep(30)
        send_conn.send({"ok": True, "result": {}})
    finally:
        send_conn.close()


class InverseWorkerProcessTests(unittest.TestCase):
    def test_returns_child_result(self):
        result = _run_supervised_process(_send_success, (), timeout_seconds=10)
        self.assertEqual(result, {"value": 42})

    def test_propagates_child_failure_as_worker_error(self):
        with self.assertRaisesRegex(InverseWorkerError, "ExpectedFailure: child failed"):
            _run_supervised_process(_send_failure, (), timeout_seconds=10)

    def test_terminates_child_after_deadline(self):
        started = time.monotonic()
        with self.assertRaises(InverseExecutionTimeout):
            _run_supervised_process(_hang_forever, (), timeout_seconds=1)
        self.assertLess(time.monotonic() - started, 10)


if __name__ == "__main__":
    unittest.main()
