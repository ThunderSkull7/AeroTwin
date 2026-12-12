# AeroTwin — Work Distribution & Infotact SOP Governance Record

**Project:** "AeroTwin": Physics-Informed Neural Networks (PINNs) for 3D Turbine Blade Thermal Digital Twin  
**Program:** Infotact Solutions · Internship Program SOP V1.1 · Month 1 Submission  
**Execution Window:** 05 Dec 2026 – 04 Jan 2027 (28 Execution Days)  
**Mid Review:** 20 Dec – 27 Dec 2026 (Weeks 1–2) · **Final Review:** 05 Jan – 10 Jan 2027 (Weeks 3–4)  
**Governance Owner:** Samarth (`samarth` branch) · **Last Updated:** 11 Dec 2026 (Week 1, Day 7)

---

## 1. Core Scope & Scientific Integrity Policy

- **Core Physics Scope:** 3D transient heat conduction over $t \in [0, 10]\text{ s}$ on the 3D turbine blade domain (`data/meshes/turbine_blade.stl`), forward temperature prediction and inverse thermal conductivity ($k$) recovery. Coupled Navier–Stokes or thermal-stress extensions require explicit mentor confirmation before expanding scope.
- **Scientific Integrity Standard (Shafi & Samarth):** Report `sensor_mse`, `pde_residual_mse`, `bc_error`, `ic_error`, and `reference_error` separately. Label all reference comparisons honestly as analytical or numerical-reference benchmarks unless a validated CFD solver is executed.

---

## 2. Team Roles & Branch Ownership

| Team Member | GitHub Branch | Primary Track | Core Responsibilities |
|---|---|---|---|
| **Sai Ram** | `sairam` | Backend & System Integration | FastAPI backend architecture & API endpoints; model loading & inference serving; lightweight SQLite simulation run logging; prediction I/O & React integration; validation, error handling, and latency optimization |
| **Shafi** | `shafi` | PINN Architecture & Training | PyTorch PINN implementation; 1st/2nd-order automatic differentiation; PDE residual & physics losses (data, PDE, BC, IC); inverse $k$ training; GPU optimization & regression checks |
| **Shahab** | `shahab` | Frontend, 3D UI & Presentation | React dashboard architecture; Three.js / Plotly 3D turbine blade visualization; temperature heatmaps, color legends, analytic charts, and 0–10 s time slider; supporting Shafi on PINN debugging; slides, live demo & review videos |
| **Samarth** | `samarth` | Mathematics, Data & Governance | Governing 3D heat PDE derivation & SI unit checks; IC/BC definitions; CAD/mesh inspection & NumPy collocation generation; synthetic benchmarks & physics audits; GitHub workflow, documentation & governance records |

---

## 3. Work-Area Ownership & Collaboration Matrix

| Work Area | Primary Owner | Supporting Members | Key Verified Output |
|---|---|---|---|
| **PINN Network & Training** | Shafi | Shahab, Samarth | Trained forward & inverse PyTorch models |
| **PDE Mathematics & Verification** | Samarth | Shafi, Shahab | Equation docs, BC/IC specs & physics audits |
| **PINN Architecture Decisions** | Shafi | Shahab, Samarth | Network config, normalization & loss weights |
| **CAD / Mesh Preprocessing** | Samarth | Shahab | Validated blade mesh & collocation grids |
| **React 3D Dashboard** | Shahab | Sai Ram | Interactive 3D heatmap & 0–10 s playback UI |
| **Backend, API & Run Logging** | Sai Ram | Shafi | Validated REST endpoints & SQLite run logs |
| **Frontend–Backend Integration** | Sai Ram | Shahab | End-to-end live prediction pipeline |
| **GitHub Management** | Samarth | All members | Branch hygiene, PR checks & commit tracker |
| **Technical Documentation** | Samarth | All members | README, Work Distribution & final report |
| **Presentation & Demo Videos** | Shahab | All members | Mid/Final review slides, live demo & videos |

> **Ownership & Collaboration Policy:** Supporting a teammate never means taking over their responsibility. The primary owner must author, test, and commit their own final changes on their individual GitHub branch. If a member completes their daily task early, they pick up a meaningful supporting task (tests, validation, profiling, or documentation) rather than pausing.

---

## 4. Four-Week Execution Roadmap & Milestone Status

| Phase | Calendar Dates | Primary Focus | Weekly Exit Milestone | Status (11 Dec 2026) |
|---|---|---|---|---|
| **Week 1 (Days 1–7)** | 05 Dec – 11 Dec 2026 | Mathematical Foundation & 3D Scaffolding | Working PyTorch MLP, documented heat PDE, IC/BC specs, API contract, verified STL mesh & React/Three.js blade viewer | **Completed (Day 7 Review)** |
| **Week 2 (Days 8–14)** | 12 Dec – 18 Dec 2026 | PINN Physics, Losses & Collocation | Trained heat-equation PINN with independent physics audit, NumPy collocation points, and 3D temperature heatmap | Upcoming (starts 12 Dec) |
| **Week 3 (Days 15–21)** | 19 Dec – 25 Dec 2026 | Inverse Discovery & Integration | Trainable thermal conductivity $k$ recovery from mock sensors, time-series API, and connected 0–10 s 3D playback dashboard | Planned |
| **Week 4 (Days 22–28)** | 26 Dec – 04 Jan 2027 | GPU Optimization, Benchmarking & Delivery | GPU-benchmarked PINN vs. numerical reference, verified end-to-end startup, final report, slides, and demo rehearsal | Planned |

---

## 5. Infotact SOP Compliance & Review Checklist

| Compliance Requirement | Infotact Solutions SOP Standard | Assigned Owner | Week 1 Check |
|---|---|---|---|
| **Daily Commit Rule** | 4 meaningful commits/day team-wide (1/member/day; 112 minimum over 28 days) | All members | Tracked in [`week1_math_review.md`](../reviews/week1_math_review.md) |
| **Mid-Project Review (35 Marks)** | 20–27 Dec 2026: Project eval (20), Mid Viva (5), Attendance (5), Social Media Video (5). Requires commits on **≥ 10 distinct days in the prior 14 days** per member branch | All members (Video: Shahab; Viva sync: Samarth) | Zero-gap cadence enforced starting Week 2 |
| **Final Project Review (35 Marks)** | 05–10 Jan 2027: Final implementation (20), Final Viva (5), Attendance (5), Social Media Video (5). Requires commits on **all 20 consecutive days** before Final Review | All members (Final slides & video: Shahab) | On track if daily commits hold 16 Dec – 04 Jan |
| **PR & Branch Hygiene** | Dedicated member branches (`sairam`, `shafi`, `shahab`, `samarth`); no direct pushes to `main`; PR review before merge | Samarth (Governance) & Team Lead | Verified on 11 Dec 2026 |
| **Scientific Integrity** | Separate reporting of Sensor MSE, PDE Residual MSE, BC Error, IC Error & Reference Error | Shafi & Samarth | Documented in `notation_and_parameters.md` & `week1_math_review.md` |

---

## 6. Version History

| Date | Author | Branch | Change |
|---|---|---|---|
| 2026-12-11 | Samarth | `samarth` | Finalized Month 1 Work Distribution & Infotact SOP Governance tracker — Week 1 Day 7 deliverable |
