# Inverse PINN Integration Readiness — Backend Update

Date: 28 Dec 2026
Owner: Sai Ram
Integration branch: `sairam`

## Work completed

- Added `NpzInteriorCollocationSampler` using the committed
  `data/collocation/sample_collocation.npz` bundle.
- The sampler selects physical `X_int` points generated from the inspected
  turbine blade STL. It validates array shape, finite values, space/time
  bounds, schema version, valid triangle count, mesh asset path and approved
  STL SHA-256 before use.
- Default PDE collocation subset is 1,024 points, configurable from 1 to 4,096.
- Added opt-in adapter construction controlled by
  `AEROTWIN_INVERSE_ENABLED`; the default remains false.
- Added device availability validation for CUDA requests.
- Wired adapter construction into application startup. If the trainer module
  or validated bundle is unavailable, startup logs a warning and leaves the
  inverse adapter unavailable; the API fails closed with HTTP 503.
- Serialized trainer invocations with a lock because the current trainer calls
  `torch.manual_seed`, which mutates process-global RNG state.
- Added tests for collocation selection, deterministic sampling, invalid
  bundles, mesh bounds/provenance, adapter factory and inverse configuration.
- Updated backend setup and adapter execution documentation.

## Trainer source discovery

The `pinn/inverse.py` file is now present on `main` (blob `8b0c810b0a2f2a68a0e403987eca3883cf916318`) and was previously observed on `shahab`; it is not present on `sairam`. The trainer imports `pinn.model` and `pinn.training.losses`, both of which are present on `sairam`. Static signature and result-shape inspection indicates that the trainer is compatible with the current adapter call boundary.

The backend has not copied, cherry-picked, or modified the training implementation. The runtime factory attempts to import `pinn.inverse.train_inverse_pinn` only when explicitly enabled. Since the module is absent on `sairam`, the factory currently returns no adapter. Do not enable production inverse execution yet.

## Scientific and runtime limitations

- The trainer's current implementation uses sensor MSE in K² and physical
  PDE residual MSE in (K/s)² with default unit weights. This scale mismatch
  must be reviewed against the documented dimensionless residual formulation.
- The trainer currently optimizes a newly initialized field network unless a
  model is explicitly injected. No pretrained checkpoint initialization is
  wired.
- The current adapter supplies sensor and interior PDE points only. It does
  not supply BC or IC observations, so those losses remain absent.
- The current HTTP API waits for the training call to finish, although the
  ASGI event loop is protected by a worker thread. There is no durable queue,
  cancellation, or timeout policy.
- A 1,024-point PDE subset is a conservative initial runtime default, not a
  claim of scientific convergence. Recovery must be measured against the
  clean and noisy reference sensor datasets.

## Verification

Tests have been added but were not run in this environment. GitHub Actions
has not yet returned a completed run for the latest commits. No conductivity
recovery or end-to-end inverse API success is claimed.

## Next steps

1. Confirm the authoritative owner and merge/commit for `pinn/inverse.py`.
2. Obtain scientific approval for residual scaling and sensor/PDE-only training,
   or extend the agreed trainer contract for BC/IC.
3. Wire the approved trainer on `sairam` without editing its source.
4. Run adapter tests and full backend suite in CI.
5. Run the four canonical sensor datasets and compare recovered k to
   11.4 W/(m·K), reporting separate metrics and relative error.
6. Add bounded background execution if training duration requires it.


## 2026-12-28 cross-branch update

A static comparison of `main` and `sairam` confirms that the trainer now exists on `main`, alongside the Week 3 surrogate validation reports and a richer collocation NPZ schema. The complete `main` merge is intentionally not performed because the 16-commit gap includes substantial frontend changes. A selective backend integration can be prepared after model-owner confirmation; the trainer source itself must remain unmodified.

The Week 3 cross-setup recovery matrix is explicitly based on a pure-NumPy sinusoidal surrogate, not this PyTorch trainer. It cannot be used as evidence that the PyTorch trainer recovers conductivity accurately. The PyTorch trainer's unit-weight sum of sensor MSE (K²) and physical PDE residual MSE ((K/s)²) remains dimensionally unresolved. The backend currently passes no BC/IC tensors even though the trainer supports them and the main-branch NPZ schema defines BC/IC coordinate arrays. No target temperatures or boundary physics are assumed by the backend.

See `docs/reviews/week4/backend-main-integration-audit-2026-12-28.md` for the full selective integration audit.


## Trainer source integrated on `sairam`

Commit `e81e148628fae3ea3e346a04fd5b04121871f464` adds `pinn/inverse.py` byte-for-byte from `main` (source blob `8b0c810b0a2f2a68a0e403987eca3883cf916318`). No training logic was edited. The trainer imports `pinn.model.AeroTwinModel` and coordinate constants/normalization from `pinn.training.losses`, which are present on `sairam`. Static inspection confirms the adapter's `initial_k_w_mk`, `epochs`, and `coords_are_normalized=False` arguments are accepted, and its expected recovered-parameter/metric/history/elapsed fields are returned.

This is source-level integration only. No import, training step, checkpoint load, API call, or automated test was executed. The feature remains disabled by default. The unresolved dimensional loss-weight issue and absence of BC/IC targets remain scientific blockers; no API activation or accuracy claim is made.
