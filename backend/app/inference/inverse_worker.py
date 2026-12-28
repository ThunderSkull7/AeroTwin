"""Supervised, spawn-based execution for the real inverse PINN adapter."""

from __future__ import annotations

import multiprocessing
import threading
from typing import Any, Sequence


class InverseExecutionTimeout(TimeoutError):
    """Raised when the supervised inverse worker exceeds its wall-clock limit."""


class InverseWorkerError(RuntimeError):
    """Raised when the isolated inverse worker cannot complete successfully."""


_worker_slot = threading.BoundedSemaphore(1)


def _inverse_worker(send_conn: Any, observations: list[dict[str, Any]],
                    config: dict[str, Any], collocation_path: str,
                    collocation_count: int, device: str) -> None:
    """Spawn target: reconstruct all runtime objects inside the child process."""
    try:
        from backend.app.inference.inverse_adapter import build_inverse_adapter

        adapter = build_inverse_adapter(
            enabled=True,
            collocation_path=collocation_path,
            collocation_count=collocation_count,
            device=device,
        )
        if adapter is None or not adapter.status().get("ready", False):
            raise RuntimeError("Inverse adapter could not be initialized in worker.")
        result = adapter.estimate(observations, config)
        send_conn.send({"ok": True, "result": result})
    except BaseException as exc:
        try:
            send_conn.send({
                "ok": False,
                "error_type": type(exc).__name__,
                "message": str(exc)[:1000],
            })
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        send_conn.close()


def _run_supervised_process(target: Any, target_args: tuple[Any, ...],
                            timeout_seconds: int) -> dict[str, Any]:
    """Execute a module-level spawn target and enforce its wall-clock deadline."""
    context = multiprocessing.get_context("spawn")
    receive_conn, send_conn = context.Pipe(duplex=False)
    process = context.Process(
        target=target,
        args=(send_conn, *target_args),
        name="aerotwin-inverse-worker",
        daemon=False,
    )
    started = False
    try:
        process.start()
        started = True
        send_conn.close()
        if not receive_conn.poll(timeout_seconds):
            process.terminate()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
            raise InverseExecutionTimeout(
                f"Inverse PINN execution exceeded {timeout_seconds} seconds and was terminated."
            )
        try:
            message = receive_conn.recv()
        except EOFError as exc:
            process.join(timeout=5)
            raise InverseWorkerError(
                f"Inverse worker exited without a result (exit code {process.exitcode})."
            ) from exc
        process.join(timeout=5)
        if started and process.is_alive():
            process.terminate()
            process.join(timeout=5)
        if not isinstance(message, dict) or not message.get("ok"):
            if not isinstance(message, dict):
                raise InverseWorkerError("Inverse worker returned an invalid response.")
            raise InverseWorkerError(
                f"{message.get('error_type', 'WorkerError')}: "
                f"{message.get('message', 'Inverse worker failed.')}"
            )
        result = message.get("result")
        if not isinstance(result, dict):
            raise InverseWorkerError("Inverse worker returned a non-object result.")
        return result
    finally:
        send_conn.close()
        receive_conn.close()
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)


def run_isolated_inverse_estimate(
    observations: Sequence[dict[str, Any]],
    config: dict[str, Any],
    *,
    collocation_path: str,
    collocation_count: int,
    device: str,
    timeout_seconds: int,
) -> dict[str, Any]:
    """Run one fit in a child process and enforce a hard wall-clock deadline."""
    if not _worker_slot.acquire(blocking=False):
        from backend.app.inference.inverse_adapter import InverseAdapterBusy
        raise InverseAdapterBusy("An inverse training operation is already running. Retry later.")
    try:
        return _run_supervised_process(
            _inverse_worker,
            (
                [dict(item) for item in observations],
                dict(config),
                str(collocation_path),
                int(collocation_count),
                device,
            ),
            timeout_seconds,
        )
    finally:
        _worker_slot.release()
