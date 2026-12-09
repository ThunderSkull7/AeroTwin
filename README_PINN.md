# AeroTwin GÇö Physics-Informed Neural Network Prototype

A beginner-friendly, runnable PINN project for learning a 2D steady incompressible-flow problem.

## Important scope note

This repository is a **PINN prototype and software pipeline**, not a validated aircraft-wing CFD solver. It uses a manufactured analytical flow field on a square domain to test the complete workflow: data generation, preprocessing, a PyTorch PINN, NavierGÇôStokes residuals, evaluation, plots, and a Streamlit dashboard.

The manufactured solution includes forcing terms so the exact velocity and pressure fields satisfy the steady incompressible NavierGÇôStokes equations. This makes it possible to check whether the PINN learns a known solution. It does **not** represent measured airfoil data or prove accurate flow around a NACA 0012 wing.

To turn this into an airfoil AeroTwin, the team must later replace the manufactured dataset and forcing/boundary conditions with a documented CFD/reference dataset and a domain containing the airfoil geometry.

## Project structure

```text
AeroTwin/
Gö£GöÇGöÇ dataset/
Göé   Gö£GöÇGöÇ raw/
Göé   GööGöÇGöÇ processed/
Gö£GöÇGöÇ notebooks/
Gö£GöÇGöÇ src/
Göé   Gö£GöÇGöÇ __init__.py
Göé   Gö£GöÇGöÇ data_preprocessing.py
Göé   Gö£GöÇGöÇ pinn_model.py
Göé   Gö£GöÇGöÇ physics_loss.py
Göé   GööGöÇGöÇ evaluation.py
Gö£GöÇGöÇ models/
Gö£GöÇGöÇ outputs/
Göé   Gö£GöÇGöÇ graphs/
Göé   GööGöÇGöÇ predictions/
Gö£GöÇGöÇ app.py
Gö£GöÇGöÇ train.py
Gö£GöÇGöÇ generate_data.py
Gö£GöÇGöÇ requirements.txt
GööGöÇGöÇ README.md
```

## 1. Windows setup

Open PowerShell in the `AeroTwin` folder:

```powershell
py -3.11 -m venv aerotwin_env
.\aerotwin_env\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this once in the same terminal and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## 2. Generate the sample dataset

```powershell
python generate_data.py
```

This creates `dataset/raw/manufactured_flow.csv`. Its columns are `x, y, u, v, p, fx, fy`. The file is generated locally and is not an external aircraft dataset.

## 3. Train the PINN

```powershell
python train.py
```

For a quick first test:

```powershell
python train.py --epochs 300 --n-data 2000 --n-collocation 500
```

The default run is longer and may take several minutes on a CPU. Training saves:
- `models/trained_model.pth`
- `outputs/graphs/training_loss.png`
- `outputs/graphs/prediction_comparison.png`
- `outputs/predictions/test_predictions.csv`
- `outputs/metrics.json`

## 4. Launch the dashboard

After training:

```powershell
streamlit run app.py
```

The dashboard loads the trained checkpoint and displays predicted velocity and pressure fields. If the checkpoint does not exist, run `python train.py` first.

## Model and physics

The network input is `(x, y)` and the output is `(u, v, p)`.

For steady 2D incompressible flow:

- Continuity: `u_x + v_y = 0`
- x-momentum: `u*u_x + v*u_y + p_x/rho - nu*(u_xx + u_yy) = fx`
- y-momentum: `u*v_x + v*v_y + p_y/rho - nu*(v_xx + v_yy) = fy`

The manufactured exact solution is:

- `psi = sin(pi*x) sin(pi*y)`
- `u = pi sin(pi*x) cos(pi*y)`
- `v = -pi cos(pi*x) sin(pi*y)`
- `p = sin(pi*x) sin(pi*y)`

The source terms `fx` and `fy` are calculated so this field satisfies the equations. Density `rho` and kinematic viscosity `nu` are configurable in the training script.

The total loss combines supervised data loss and physics residual loss:

`total_loss = data_loss + lambda_physics * physics_loss`

## Team role suggestion

1. Data and EDA: inspect the generated CSV, distributions, ranges, and data quality.
2. PINN model: understand and maintain `src/pinn_model.py`.
3. Physics and evaluation: review `src/physics_loss.py`, equations, metrics, and limitations.
4. Dashboard and documentation: maintain `app.py`, README, screenshots, report, and presentation.

All members should review the complete workflow and record who implemented and tested each component.

## Academic integrity and validation

Do not describe the manufactured data as real aircraft measurements. In the final report, clearly label this as a baseline PINN experiment. Before claiming an airfoil simulation, document the geometry, Reynolds number, boundary conditions, mesh/reference solver, dataset source, and comparison metrics. Ask the internship mentor to approve the intended airfoil case.
