
import torch


def get_derivative(output, inputs):
    """
    Calculate derivatives using PyTorch automatic differentiation.
    """

    return torch.autograd.grad(
        outputs=output,
        inputs=inputs,
        grad_outputs=torch.ones_like(output),
        create_graph=True,
        retain_graph=True
    )[0]


def calculate_navier_stokes(
    model,
    coordinates,
    reynolds_number=100.0
):
    """
    Calculate continuity and steady 2D incompressible
    Navier-Stokes residuals.

    Input:
        coordinates: tensor containing x and y

    Output:
        continuity, momentum_x, momentum_y
    """

    if reynolds_number <= 0:
        raise ValueError("Reynolds number must be positive.")

    # Create a separate tensor for automatic differentiation
    coordinates = (
        coordinates.detach()
        .clone()
        .requires_grad_(True)
    )

    # Neural network predictions
    predictions = model(coordinates)

    u = predictions[:, 0:1]
    v = predictions[:, 1:2]
    p = predictions[:, 2:3]

    # First-order derivatives
    grad_u = get_derivative(u, coordinates)
    grad_v = get_derivative(v, coordinates)
    grad_p = get_derivative(p, coordinates)

    ux = grad_u[:, 0:1]
    uy = grad_u[:, 1:2]

    vx = grad_v[:, 0:1]
    vy = grad_v[:, 1:2]

    px = grad_p[:, 0:1]
    py = grad_p[:, 1:2]

    # Second-order derivatives
    grad_ux = get_derivative(ux, coordinates)
    grad_uy = get_derivative(uy, coordinates)

    grad_vx = get_derivative(vx, coordinates)
    grad_vy = get_derivative(vy, coordinates)

    uxx = grad_ux[:, 0:1]
    uyy = grad_uy[:, 1:2]

    vxx = grad_vx[:, 0:1]
    vyy = grad_vy[:, 1:2]

    # Continuity equation:
    # du/dx + dv/dy = 0
    continuity = ux + vy

    # X-direction momentum equation
    momentum_x = (
        u * ux
        + v * uy
        + px
        - (1.0 / reynolds_number) * (uxx + uyy)
    )

    # Y-direction momentum equation
    momentum_y = (
        u * vx
        + v * vy
        + py
        - (1.0 / reynolds_number) * (vxx + vyy)
    )

    return continuity, momentum_x, momentum_y


def calculate_boundary_loss(model, boundary_data):
    """
    Calculate boundary-condition loss.

    NaN values represent unspecified variables.
    """

    losses = []

    for boundary_name, boundary_tensor in boundary_data.items():

        coordinates = boundary_tensor[:, 0:2]
        actual_values = boundary_tensor[:, 2:5]

        # Predict velocity and pressure
        predictions = model(coordinates)

        # Identify valid target values
        valid_mask = torch.isfinite(actual_values)

        if valid_mask.any():

            loss = torch.mean(
                (
                    predictions[valid_mask]
                    - actual_values[valid_mask]
                ) ** 2
            )

            losses.append(loss)

    if not losses:
        raise ValueError("No valid boundary targets found.")

    # Equal weighting for each boundary group
    return torch.stack(losses).mean()


def calculate_total_loss(
    model,
    collocation_points,
    boundary_data,
    reynolds_number=100.0,
    boundary_weight=10.0
):
    """
    Calculate total PINN loss.

    Total loss = Physics loss + Boundary weight * Boundary loss
    """

    # Calculate physics residuals
    continuity, momentum_x, momentum_y = (
        calculate_navier_stokes(
            model,
            collocation_points,
            reynolds_number
        )
    )

    # Individual physics losses
    continuity_loss = torch.mean(continuity ** 2)

    momentum_x_loss = torch.mean(momentum_x ** 2)

    momentum_y_loss = torch.mean(momentum_y ** 2)

    # Combined physics loss
    physics_loss = (
        continuity_loss
        + momentum_x_loss
        + momentum_y_loss
    )

    # Boundary-condition loss
    boundary_loss = calculate_boundary_loss(
        model,
        boundary_data
    )

    # Total loss
    total_loss = (
        physics_loss
        + boundary_weight * boundary_loss
    )

    return {
        "total_loss": total_loss,
        "physics_loss": physics_loss,
        "continuity_loss": continuity_loss,
        "momentum_x_loss": momentum_x_loss,
        "momentum_y_loss": momentum_y_loss,
        "boundary_loss": boundary_loss
    }
