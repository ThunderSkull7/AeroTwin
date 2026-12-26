# Inverse PINN source compatibility audit

Date: 2026-12-26
Backend integration owner: Sai Ram
Backend branch: `sairam`
Reviewed source ref: `shahab`

## Executive finding

An inverse thermal-conductivity trainer is accessible in the repository at
`pinn/inverse.py` on the `shahab` branch. It is not present in the
`shafi` branch at the same path. Do not describe it as merged into
`sairam` or as an agreed Shafi-owned production interface.

The source exposes:

- `InverseAeroTwinPINN`
- `ConductivityParameter`
- `compute_inverse_pde_residual_k_per_s`
- `train_inverse_pinn`
- `predict_multi_timestep`

The inverse module imports `pinn.model.AeroTwinModel` and
`pinn.training.losses.normalize_coordinates` plus physical domain/scaling
constants. Its test module imports NumPy and PyTorch and reads
`data/sensors/sensors_clean.npz`.

## Confirmed callable contract

`train_inverse_pinn` accepts:

- `sensor_coords`: tensor, N x 4
- `sensor_temps_k`: tensor, N or N x 1, physical Kelvin
- `collocation_coords`: tensor, M x 4
- optional paired `bc_coords` / `bc_temps_k`
- optional paired `ic_coords` / `ic_temps_k`
- `initial_k_w_mk`, `k_min`, `k_max`, `epochs`
- optional optimizer rates, loss weights, logging interval, normalization
  flag, injected model, and seed

Important behaviour:

- `coords_are_normalized=True` is the default. REST coordinates are
  physical, so an adapter must either normalize them itself and leave this
  flag true, or pass physical coordinates with the flag false.
- The trainer returns a dictionary containing recovered parameters,
  metrics, history, elapsed time, and a live PyTorch model object.
- The model object must never be serialized into an API response or SQLite
  JSON. The adapter must select and validate only scalar result fields.
- `ConductivityParameter` requires strict interior initialization:
  `k_min < initial_k < k_max`. Endpoints 5 and 40 raise ValueError.
- If no model is injected, the trainer creates a fresh `AeroTwinModel`.
  It does not load the existing forward checkpoint.
- BC and IC losses are omitted if their paired tensors are not supplied.

## Integration blockers — do not silently guess

### 1. Collocation domain

The trainer requires collocation points, but the REST contract only supplies
sensor observations. Uniform sampling over the rectangular coordinate
bounds is not proven to sample the physical blade volume. A geometry-aware
sampler or an approved collocation dataset is needed.

### 2. Loss dimensionality and weighting

The trainer computes sensor MSE in K^2 and PDE residual MSE from a physical
residual in (K/s)^2, then adds them directly with default weights of 1.
The mathematics document also describes a dimensionless residual
formulation. The scale/weighting must be reconciled and validated with the
scientific owner before accepting conductivity estimates.

### 3. Field-model initialization

The default trainer jointly optimizes a newly initialized field network and
conductivity. The existing forward checkpoint is not automatically loaded.
The team must decide whether this is intended, whether a checkpoint may be
injected, and whether the checkpoint architecture/state dict is compatible.

### 4. Boundary and initial conditions

BC/IC tensors are optional in the trainer, but their absence silently
removes those losses. The backend request contract currently carries neither
BC nor IC observations. Confirm whether the selected experiment intentionally
uses sensor + PDE losses only or provide an approved source for BC/IC data.

### 5. Execution policy and limits

The API currently accepts a positive epoch count without a maximum, while
training runs synchronously in the Python call. Define an epoch ceiling,
observation/collocation limits, timeout/cancellation behaviour, device
policy, and synchronous versus background execution before exposing it.

### 6. Source ownership and branch

The reviewed file is on `shahab`, not `shafi` or `sairam`. Confirm
the authoritative owner and merge/commit intended for backend consumption.
Do not copy the entire PR into the backend branch because it also contains
frontend work.

## Backend change made during this audit

The existing API validator previously accepted `initial_k=5.0` and
`initial_k=40.0`, while the actual trainer rejects both endpoints. The
validator now enforces strict interior bounds and the validation test
assertions have been updated accordingly.

This is a contract-alignment fix only. It does not connect or execute the
inverse trainer.

## Recommended next integration sequence

1. Get scientific/owner decisions on collocation sampling, loss scaling,
   field initialization, and BC/IC treatment.
2. Confirm the authoritative inverse source branch/commit and dependencies.
3. Define a typed adapter input/result boundary that excludes live model
   objects and rejects non-finite outputs.
4. Add adapter unit tests using deterministic, small tensor fixtures.
5. Connect the adapter to the existing job lifecycle with bounded execution.
6. Evaluate all four canonical sensor variants against k=11.4 W/(m.K),
   recording relative error and separate physics/data metrics.
7. Only then report the endpoint as operational.

## Verification status

This is a source-level compatibility audit. The backend validation test
suite has not been executed in this environment. No inverse training,
conductivity recovery, GPU execution, or end-to-end API integration is
claimed.
