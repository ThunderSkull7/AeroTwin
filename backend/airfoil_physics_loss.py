
import torch


def get_derivative(output, inputs):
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
    if reynolds_number <= 0:
        raise ValueError("Reynolds number must be positive.")

    coordinates = (
        coordinates.detach()
        .clone()
        .requires_grad_(True)
    )

    predictions = model(coordinates)

    u = predictions[:, 0:1]
    v = predictions[:, 1:2]
    p = predictions[:, 2:3]

    grad_u = get_derivative(u, coordinates)
    grad_v = get_derivative(v, coordinates)
    grad_p = get_derivative(p, coordinates)

    ux = grad_u[:, 0:1]
    uy = grad_u[:, 1:2]
    vx = grad_v[:, 0:1]
    vy = grad_v[:, 1:2]

    px = grad_p[:, 0:1]
    py = grad_p[:, 1:2]

    grad_ux = get_derivative(ux, coordinates)
    grad_uy = get_derivative(uy, coordinates)
    grad_vx = get_derivative(vx, coordinates)
    grad_vy = get_derivative(vy, coordinates)

    uxx = grad_ux[:, 0:1]
    uyy = grad_uy[:, 1:2]
    vxx = grad_vx[:, 0:1]
    vyy = grad_vy[:, 1:2]

    continuity = ux + vy

    momentum_x = (
        u * ux + v * uy + px
        - (1.0 / reynolds_number) * (uxx + uyy)
    )

    momentum_y = (
        u * vx + v * vy + py
        - (1.0 / reynolds_number) * (vxx + vyy)
    )

    return continuity, momentum_x, momentum_y


def calculate_boundary_loss(
    model,
    boundary_data,
    boundary_weights=None
):
    if boundary_weights is None:
        boundary_weights = {}

    weighted_losses = []
    total_weight = 0.0
    group_losses = {}

    for boundary_name, boundary_tensor in boundary_data.items():

        coordinates = boundary_tensor[:, 0:2]
        actual_values = boundary_tensor[:, 2:5]

        predictions = model(coordinates)

        valid_mask = torch.isfinite(actual_values)

        if not valid_mask.any():
            continue

        group_loss = torch.mean(
            (predictions[valid_mask] - actual_values[valid_mask]) ** 2
        )

        weight = float(boundary_weights.get(boundary_name, 1.0))

        if weight <= 0:
            raise ValueError(
                f"Boundary weight for {boundary_name} must be positive."
            )

        weighted_losses.append(weight * group_loss)
        total_weight += weight
        group_losses[boundary_name] = group_loss

    if not weighted_losses:
        raise ValueError("No valid boundary targets found.")

    boundary_loss = torch.stack(weighted_losses).sum() / total_weight

    return boundary_loss, group_losses


def calculate_total_loss(
    model,
    collocation_points,
    boundary_data,
    reynolds_number=100.0,
    boundary_weight=10.0,
    boundary_weights=None
):
    continuity, momentum_x, momentum_y = calculate_navier_stokes(
        model,
        collocation_points,
        reynolds_number
    )

    continuity_loss = torch.mean(continuity ** 2)
    momentum_x_loss = torch.mean(momentum_x ** 2)
    momentum_y_loss = torch.mean(momentum_y ** 2)

    physics_loss = (
        continuity_loss
        + momentum_x_loss
        + momentum_y_loss
    )

    boundary_loss, group_losses = calculate_boundary_loss(
        model,
        boundary_data,
        boundary_weights
    )

    total_loss = physics_loss + boundary_weight * boundary_loss

    return {
        "total_loss": total_loss,
        "physics_loss": physics_loss,
        "continuity_loss": continuity_loss,
        "momentum_x_loss": momentum_x_loss,
        "momentum_y_loss": momentum_y_loss,
        "boundary_loss": boundary_loss,
        "boundary_group_losses": group_losses
    }
