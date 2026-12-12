#!/usr/bin/env python3
"""
AeroTwin — Unit Tests for 3D Heat-Equation Residual & Sign Convention
Day 8 Deliverable: Verifies |r_PDE| < 1e-12 in both physical and normalized
coordinates on the Day 6 analytical benchmark, plus wrong-sign detection.
"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.scripts.generate_synthetic_benchmark import (  # noqa: E402
    DEFAULT_TIME_BOUNDS_S,
    evaluate_analytical_solution,
)


class TestPDEResidualVerification(unittest.TestCase):
    """Verify physical and normalized 3D transient heat PDE residual identities."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.npz_path = REPO_ROOT / "data" / "synthetic" / "benchmark_3d_heat.npz"
        if not cls.npz_path.exists():
            raise FileNotFoundError(
                f"Benchmark NPZ not found at {cls.npz_path}. "
                "Run data/scripts/generate_synthetic_benchmark.py first."
            )
        cls.data = np.load(cls.npz_path)

    def test_physical_residual_vanishes_on_benchmark(self) -> None:
        """Confirm |r_PDE| = |T_t - alpha * (T_xx + T_yy + T_zz)| < 1e-12 K/s."""
        alpha = float(self.data["alpha"][0])
        t_t = self.data["T_t"]
        t_xx = self.data["T_xx"]
        t_yy = self.data["T_yy"]
        t_zz = self.data["T_zz"]

        r_pde = t_t - alpha * (t_xx + t_yy + t_zz)
        max_abs_res = float(np.max(np.abs(r_pde)))
        self.assertLess(max_abs_res, 1e-12)
        self.assertTrue(np.allclose(r_pde, self.data["r_pde"], atol=1e-15))

    def test_normalized_chain_rule_residual_vanishes(self) -> None:
        """Verify normalized residual r_hat = s_t*T_t_hat - alpha*sum(s_u^2*T_uu_hat) == 0."""
        alpha = float(self.data["alpha"][0])
        delta_t_scale = float(self.data["delta_T"][0])
        b_min = self.data["bbox_min"]
        b_max = self.data["bbox_max"]
        t_min, t_max = DEFAULT_TIME_BOUNDS_S

        sx = 2.0 / float(b_max[0] - b_min[0])
        sy = 2.0 / float(b_max[1] - b_min[1])
        sz = 2.0 / float(b_max[2] - b_min[2])
        st = 2.0 / float(t_max - t_min)

        # Convert physical analytical derivatives into normalized-coordinate derivatives
        t_t_hat = self.data["T_t"] / (delta_t_scale * st)
        t_xx_hat = self.data["T_xx"] / (delta_t_scale * sx**2)
        t_yy_hat = self.data["T_yy"] / (delta_t_scale * sy**2)
        t_zz_hat = self.data["T_zz"] / (delta_t_scale * sz**2)

        r_pde_norm = st * t_t_hat - alpha * (
            sx**2 * t_xx_hat + sy**2 * t_yy_hat + sz**2 * t_zz_hat
        )
        max_abs_norm = float(np.max(np.abs(r_pde_norm)))
        self.assertLess(max_abs_norm, 1e-12)

        # Verify exact equivalence: r_PDE == delta_T * r_PDE_norm
        r_reconstructed = delta_t_scale * r_pde_norm
        self.assertLess(float(np.max(np.abs(r_reconstructed - self.data["r_pde"]))), 1e-12)

    def test_wrong_sign_residual_is_strictly_nonzero(self) -> None:
        """Confirm backward-in-time sign (T_t + alpha * laplacian(T)) fails verification."""
        alpha = float(self.data["alpha"][0])
        t_t = self.data["T_t"]
        laplacian_t = self.data["T_xx"] + self.data["T_yy"] + self.data["T_zz"]

        r_wrong_sign = t_t + alpha * laplacian_t
        max_abs_wrong = float(np.max(np.abs(r_wrong_sign)))
        self.assertGreater(max_abs_wrong, 10.0)

    def test_normalized_finite_difference_chain_rule(self) -> None:
        """Check finite differences wrt normalized X_hat reproduce physical derivatives."""
        b_min = self.data["bbox_min"]
        b_max = self.data["bbox_max"]
        bounds = {
            "x": (float(b_min[0]), float(b_max[0])),
            "y": (float(b_min[1]), float(b_max[1])),
            "z": (float(b_min[2]), float(b_max[2])),
        }
        t_bounds = DEFAULT_TIME_BOUNDS_S
        alpha = float(self.data["alpha"][0])
        t0 = float(self.data["T_0"][0])
        amp = float(self.data["amplitude"][0])
        t_ref = float(self.data["T_ref"][0])
        delta_t_scale = float(self.data["delta_T"][0])

        x_hat = self.data["X_hat"][:25]

        def eval_t_hat(xh: np.ndarray) -> np.ndarray:
            x = 0.5 * (bounds["x"][1] - bounds["x"][0]) * xh[:, 0] + 0.5 * (bounds["x"][1] + bounds["x"][0])
            y = 0.5 * (bounds["y"][1] - bounds["y"][0]) * xh[:, 1] + 0.5 * (bounds["y"][1] + bounds["y"][0])
            z = 0.5 * (bounds["z"][1] - bounds["z"][0]) * xh[:, 2] + 0.5 * (bounds["z"][1] + bounds["z"][0])
            t = 0.5 * (t_bounds[1] - t_bounds[0]) * xh[:, 3] + 0.5 * (t_bounds[1] + t_bounds[0])
            sol = evaluate_analytical_solution(
                x, y, z, t, bounds=bounds, t_bounds=t_bounds, alpha=alpha, t0=t0, amplitude=amp
            )
            return (sol["T_exact"] - t_ref) / delta_t_scale

        eps = 1e-4
        base = eval_t_hat(x_hat)

        def second_diff(col: int) -> np.ndarray:
            p = x_hat.copy()
            m = x_hat.copy()
            p[:, col] += eps
            m[:, col] -= eps
            return (eval_t_hat(p) - 2.0 * base + eval_t_hat(m)) / (eps**2)

        p_t = x_hat.copy()
        m_t = x_hat.copy()
        p_t[:, 3] += eps
        m_t[:, 3] -= eps
        t_t_hat_fd = (eval_t_hat(p_t) - eval_t_hat(m_t)) / (2.0 * eps)

        sx = 2.0 / (bounds["x"][1] - bounds["x"][0])
        sy = 2.0 / (bounds["y"][1] - bounds["y"][0])
        sz = 2.0 / (bounds["z"][1] - bounds["z"][0])
        st = 2.0 / (t_bounds[1] - t_bounds[0])

        r_fd_norm = st * t_t_hat_fd - alpha * (
            sx**2 * second_diff(0) + sy**2 * second_diff(1) + sz**2 * second_diff(2)
        )
        self.assertLess(float(np.max(np.abs(r_fd_norm))), 1e-6)


if __name__ == "__main__":
    unittest.main()
