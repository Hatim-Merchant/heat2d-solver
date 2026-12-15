"""2D Heat Equation finite-difference solver package."""

from heat2d.config import (
    BoundaryConditions,
    DomainConfig,
    InitialCondition,
    PhysicsConfig,
    SimulationConfig,
    TimeConfig,
    load_config,
)
from heat2d.solver import SimulationResult, solve_heat_2d

__all__ = [
    "BoundaryConditions",
    "DomainConfig",
    "InitialCondition",
    "PhysicsConfig",
    "SimulationConfig",
    "SimulationResult",
    "TimeConfig",
    "load_config",
    "solve_heat_2d",
]
