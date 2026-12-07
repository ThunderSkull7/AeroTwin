import torch

def derivative(output, inputs):
    return torch.autograd.grad(
        output, inputs,
        grad_outputs=torch.ones_like(output),
        create_graph=True,
        retain_graph=True
    )[0]

def physics_residuals(model, coordinates, rho=1.0, nu=0.01):
    """
    Calculate steady incompressible Navier–Stokes residuals.
    Coordinates must have requires_grad=True.
    The manufactured source terms match the exact solution in data_preprocessing.py.
    """
    coords = coordinates
    pred = model(coords)
    u = pred[:, 0:1]
    v = pred[:, 1:2]
    p = pred[:, 2:3]

    grad_u = derivative(u, coords)
    grad_v = derivative(v, coords)
    grad_p = derivative(p, coords)

    ux, uy = grad_u[:, 0:1], grad_u[:, 1:2]
    vx, vy = grad_v[:, 0:1], grad_v[:, 1:2]
    px, py = grad_p[:, 0:1], grad_p[:, 1:2]

    uxx = derivative(ux, coords)[:, 0:1]
    uyy = derivative(uy, coords)[:, 1:2]
    vxx = derivative(vx, coords)[:, 0:1]
    vyy = derivative(vy, coords)[:, 1:2]

    x = coords[:, 0:1]
    y = coords[:, 1:2]
    pi = torch.pi
    sx, cx = torch.sin(pi*x), torch.cos(pi*x)
    sy, cy = torch.sin(pi*y), torch.cos(pi*y)

    # Analytical manufactured forcing terms.
    u_exact = pi * sx * cy
    v_exact = -pi * cx * sy
    ux_exact = pi**2 * cx * cy
    uy_exact = -pi**2 * sx * sy
    vx_exact = pi**2 * sx * sy
    vy_exact = -pi**2 * cx * cy
    px_exact = pi * cx * sy
    py_exact = pi * sx * cy
    lap_u_exact = -2.0 * pi**2 * u_exact
    lap_v_exact = -2.0 * pi**2 * v_exact

    fx = (u_exact*ux_exact + v_exact*uy_exact
          + px_exact/rho - nu*lap_u_exact)
    fy = (u_exact*vx_exact + v_exact*vy_exact
          + py_exact/rho - nu*lap_v_exact)

    continuity = ux + vy
    momentum_x = u*ux + v*uy + px/rho - nu*(uxx + uyy) - fx
    momentum_y = u*vx + v*vy + py/rho - nu*(vxx + vyy) - fy
    return continuity, momentum_x, momentum_y

def physics_loss(model, coordinates, rho=1.0, nu=0.01):
    residuals = physics_residuals(model, coordinates, rho=rho, nu=nu)
    return sum(torch.mean(r**2) for r in residuals)
