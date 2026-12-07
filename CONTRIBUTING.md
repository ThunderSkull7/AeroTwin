# Contributing to AeroTwin

## Branch Ownership

Each team member works on their dedicated branch created from `main`:

- `sairam` — **Sai Ram**: backend, API, run logging, and frontend integration.
- `shafi` — **Shafi**: PINN architecture, training, physics losses, and model evaluation.
- `shahab` — **Shahab**: React dashboard, Three.js viewer, Plotly charts, visualizations, and presentation materials. Shahab supports Shafi through planning and debugging; Shafi owns and commits PINN implementation.
- `samarth` — **Samarth**: mathematics, data, mesh preparation, physics audits, and technical documentation.

## Commit & Pull Request Workflow

1. **Commit to your own branch**: Each member commits their own work to their own branch (`sairam`, `shafi`, `shahab`, or `samarth`).
2. **Meaningful commits**: Every commit should represent real, reviewed progress (code, tests, documentation, or data schemas). Do not generate empty or artificial commits.
3. **Daily target**: The team target is **one meaningful commit per member per day** (4 team commits per day, 112 commits across 28 execution days).
4. **Pull request review**: Do not push directly to `main`. Open a pull request from your branch to `main` and have it reviewed before merging.
5. **No secrets or raw data**: Never commit `.env` files, credentials, confidential documents, or unapproved datasets/mesh assets.
