# AeroTwin Backend Integration Audit — main vs sairam

Date: 2026-12-28
Owner: Sai Ram
Review ref: `sairam`
Base reviewed: `main` at `fee532e1c2bb669d99822c0db69ea52dc92d9666`
Integration head before this audit: `29d455708187904527bef560bfff7f4f46deaff4`
Merge base: `11112d3181f07e53b66e195b32eea128c4157568`

## Executive result

The branch comparison reports `sairam` as 108 commits ahead and 16 behind `main`. The 16-commit gap is not a harmless documentation-only delta: it includes frontend dashboard/rendering work, model-owner PINN work, inverse-training code, and scientific validation artifacts.

Do not merge the complete `main` branch into `sairam` as a single blind operation. That would bring unrelated frontend changes into the backend-owned branch and cross the established ownership boundary. This audit therefore makes no merge, rebase, cherry-pick, or change to `main`.

## Changes on main that matter to backend integration

### 1. Inverse trainer is now present on main

- File: `pinn/inverse.py`
- Main blob: `8b0c810b0a2f2a68a0e403987eca3883cf916318`
- The file exports `train_inverse_pinn`, `InverseAeroTwinPINN`, and `predict_multi_timestep`.
- It imports `AeroTwinModel` from `pinn.model` and coordinate constants/normalization from `pinn.training.losses`; both dependencies exist on `sairam`.
- Its callable signature matches the current backend adapter's positional tensors and keyword arguments: `initial_k_w_mk`, `epochs`, and `coords_are_normalized`.
- Its return structure matches the adapter's expected `recovered_parameters`, `metrics`, `history`, and `elapsed_ms` fields.
- The backend adapter's current result validation also checks the fixed-property diffusivity relationship.

The source was subsequently integrated unchanged into `sairam` in commit `e81e148628fae3ea3e346a04fd5b04121871f464`. This removes the missing-module integration blocker. It does **not** mean the trainer is scientifically approved for API use or runtime-verified.

### 2. Scientific loss scaling remains a release blocker

The current PyTorch trainer computes:
- sensor MSE in K²,
- physical PDE residual MSE in (K/s)²,
- total loss using default `w_sensor=1.0` and `w_pde=1.0`.

Those quantities have different physical units. Adding them with unit weights is not dimensionally justified without an explicit normalization/weighting convention. The Week 3 mathematics review on `main` reports a normalized data:PDE target near 10:1, but that result is from a separate pure-NumPy surrogate study and is not automatically transferable to this PyTorch trainer.

Do not silently change trainer weights or claim the surrogate audit validates this PyTorch implementation. Obtain the scientific owner's approved dimensionless loss formulation and record its scales/weights before enabling API execution.

### 3. Boundary and initial-condition data are not wired

The trainer accepts optional `bc_coords`, `bc_temps_k`, `ic_coords`, and `ic_temps_k`. The backend adapter currently passes only sensor observations and interior PDE collocation points.

The main-branch NPZ schema describes `X_bc`, `bc_mask`, `bc_normals`, `X_ic`, and related arrays. However, the backend sampler currently loads only `X_int`. The schema's coordinates and labels do not, by themselves, define approved physical temperature targets for every BC/IC point. Do not fabricate those targets or infer boundary conditions from geometry alone.

A scientific decision is required on whether BC/IC terms are mandatory, what physical conditions/temperature targets apply, and how those targets are generated and versioned. If they are intentionally omitted, that omission and its impact must be explicitly approved.

### 4. Model initialization is an explicit decision

The trainer creates a fresh `AeroTwinModel` unless a model is injected. The backend adapter currently does not inject a pretrained model. This is consistent with the trainer's joint-optimization design but needs a documented scientific decision; do not load the forward checkpoint into the inverse network without checking architecture, normalization, output scaling, and training intent.

### 5. Existing validation artifacts have limited scope

The cross-setup validation matrix on `main` explicitly describes a pure-NumPy physics-informed sinusoidal surrogate. Its conductivity recovery figures are useful for sensor-placement and identifiability guidance, but they are not measured results from `pinn/inverse.py` or the backend endpoint.

The backend must not report those values as API/PyTorch model performance.

## Selective integration recommendation

1. Keep the full branch merge blocked; it includes frontend files and unrelated changes.
2. Ask the model owner to confirm the exact `pinn/inverse.py` blob/commit as the authoritative implementation and its ownership.
3. After ownership confirmation, integrate only the trainer file and any strictly required dependencies into the backend integration branch; do not modify trainer source in that integration change.
4. Keep `AEROTWIN_INVERSE_ENABLED=false` until scientific approval covers loss normalization/weights, BC/IC treatment, and model initialization.
5. Add adapter-level tests for the actual trainer signature and result schema when test execution is authorized. Do not claim the existing API stub tests validate the real trainer.
6. Add a bounded execution policy before exposing the endpoint beyond a trusted local demo: wall-clock deadline, concurrency cap/queue, cancellation behaviour, authentication/authorization, rate limiting, and persistence retention.
7. Reconcile the backend branch with the frontend owner's changes through a reviewed integration plan; do not pull their entire UI diff into this backend branch by default.

## Branch changes not imported

The remaining `main` changes include:
- React/Three.js dashboard, chart, playback, and viewer changes;
- frontend build configuration and frontend tests;
- inverse PINN trainer and supporting model/physics implementation;
- analytical/surrogate cross-setup validation and frozen benchmark artifacts;
- README and demo documentation.

No frontend source, frozen benchmark data, or `main` ref was modified. The trainer source was copied byte-for-byte from `main` to `sairam`; its contents were not edited.

## Verification boundary

This is a static source/contract review only. No tests, trainer execution, checkpoint load, API request, browser session, GPU/CPU benchmark, or clean-machine startup was run. The inverse API remains disabled by default.


## Follow-up integration performed

The trainer source `pinn/inverse.py` was copied byte-for-byte from the reviewed `main` blob into `sairam` in commit `e81e148628fae3ea3e346a04fd5b04121871f464`. The stale adapter-factory test that expected the trainer module to be absent was updated to expect a ready adapter when PyTorch and the committed validated collocation bundle are available. Neither the test nor the trainer was executed in this review. The inverse feature remains disabled by default pending scientific approval and runtime verification.


## Reverse comparison: all 16 commits on `main` not in `sairam`

A reverse GitHub compare (`sairam...main`) was inspected after the selective trainer integration. The 16 main-only commits group as follows:

| Area | Main-only changes | Backend action |
|---|---|---|
| Frontend | Dashboard, 3D viewer, analytics, playback, Vite and frontend README changes | Intentionally not integrated; frontend ownership remains with Shahab. |
| Inverse trainer | `pinn/inverse.py` and its trainer tests | Trainer source integrated byte-for-byte; tests were not copied into backend test discovery because they are model-owned and no model-test environment is available here. |
| Evaluation/benchmark | Frozen validation NPZ/JSON, inverse cross-setup audit, physical-bounds and validation-set scripts | Reviewed as model/evaluation-owned assets; not copied into backend runtime or represented as backend verification. |
| Governance/docs | Week 3 math review, team tracker, benchmark plan, Week 4 review notes and demo notes | Relevant scientific formulation was used to implement dimensionless loss scaling; unrelated UI/demo material was not bulk-copied. |
| Merge commits | PR #59–#63 merge commits | No merge commits cherry-picked; no history rewrite or merge from `main`. |

The reverse compare contained no additional backend application files requiring a direct selective port. The remaining 16-commit divergence is therefore primarily frontend, evaluation/benchmark, governance/documentation, and merge history—not an overlooked backend endpoint implementation. The frozen validation assets and model evaluation scripts remain important for a future model-owner-led verification pass, but their results must not be described as runtime verification of the backend adapter.
