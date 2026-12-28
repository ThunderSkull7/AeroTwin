"""3D transient heat-conduction physics config and DeepXDE PDE residual."""

from physics.heat_equation import DomainBounds, PhysicsConfig, make_deepxde_pde

__all__ = ["DomainBounds", "PhysicsConfig", "make_deepxde_pde"]
