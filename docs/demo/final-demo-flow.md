# AeroTwin Final Demo Checklist (Text Only)

Manual rehearsal checklist for stepping through the live application after starting the backend and frontend (see [backend-startup.md](../setup/backend-startup.md)). No slides or video scripts are included here.

---

## Pre-Flight

1. **Start backend with real checkpoint** (`AEROTWIN_MODEL_PATH=pinn/models/aerotwin_physical_benchmark.pth`, `AEROTWIN_ALLOW_MOCK_FALLBACK=false`).
   - *Expected:* `GET http://127.0.0.1:8000/health` returns `"status": "ok"`, `"version": "0.1.0"`, `"state": "ready"`, `"mode": "real"`, `"version": "physical-benchmark-v2"`.
2. **Start frontend** (`cd frontend; npm run demo` or `npm run dev`) and open `http://localhost:5173`.
   - *Expected:* Dashboard renders in the Sandstone & Copper theme with online green backend indicator and no console errors.

---

## Walkthrough Steps

3. **Verify initial 3D blade heatmap load**
   - *Action:* Wait for `ThreeViewport` to finish fetching `t = 0 s`.
   - *Expected:* `turbine_blade.stl` displays smoothly shaded Turbo vertex colors from **`1` batched request** covering `2,360` unique vertices (mapped back to `14,160` unindexed corners), with the active checkpoint and model version shown cleanly.
4. **Test Temperature Legend range toggle**
   - *Action:* Toggle between **Auto-scale** and **Fixed (300–1300 K)**.
   - *Expected:* Mesh colors and legend min/max labels update immediately in sync without re-fetching from the backend.
5. **Exercise `0–10 s` time slider & cache**
   - *Action:* Scrub to `t = 5 s`, press **Play**, let it advance, then return to `t = 0 s`.
   - *Expected:* Selected and displayed timestamps stay honest while loading; previously visited timestamps show `(cached)` status with **0 extra network requests**.
6. **Click-to-pick surface probe & Point Inference**
   - *Action:* Orbit the blade, click directly on the airfoil surface, confirm `(X, Y, Z)` populates inside the Run Prediction form, and click **Run Prediction**.
   - *Expected:* The depth-tested 3D probe marker aligns with the clicked surface point; the **Temperature Profile** Plotly chart renders the `0–10 s` cooling curve in kelvin (`K`) vs. time (`s`), and the point result matches the selected timestamp.
7. **Verify SQLite Run History save & reload**
   - *Action:* Click **Refresh** if needed, then click **View** on the newly saved run inside the compact **Run History** table.
   - *Expected:* The saved run reloads from `backend/data/aerotwin.db` with matching coordinate, timestamp, and temperature values.
8. **Inspect PINN vs. Analytical Reference chart**
   - *Action:* Scroll to **PINN vs. Analytical Reference** and switch benchmark location.
   - *Expected:* Plotly plot shows both PINN and reference curves plus Δ error tooltip, clearly badged **`Analytical Reference · Not CFD`**.
9. **Check optional inverse `k` API (terminal / curl)**
   - *Action:* Send a small valid payload to `POST http://127.0.0.1:8000/api/v1/inverse/estimate` (using sample observations inside `[-0.0670455, 0.001] × [-0.0009973, 0.038] × [0, 0.02] m`, `t ∈ [0, 10] s`, `epochs: 3`).
   - *Expected:* HTTP `200` JSON with `benchmark_label: "analytical_heat_benchmark_not_cfd"`, bounded `k_hat_w_mk ∈ (5, 40)`, and separated `sensor_mse_k2`, `pde_residual_mse_k2_s2`, and `total_loss` fields.

---

## Key Accuracy & Integrity Reminders

- State clearly that comparisons are **Analytical / Numerical Reference (not CFD)**.
- Note that all committed benchmarks were executed on **CPU only** (`cuda_available: False`); CUDA VRAM telemetry remains pending a GPU host.
- Mention the active 100-epoch baseline's known boundary undershoot (`11,310` evaluations below `800 K`, `0` violations outside `[300, 1300] K`).
