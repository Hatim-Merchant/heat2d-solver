"""Explicit 2D finite-difference solver for the heat equation."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from heat2d.config import BoundaryConditions, InitialCondition, SimulationConfig


@dataclass
class SimulationResult:
    """Outputs and diagnostics produced by a 2D heat equation simulation."""

    temperature: np.ndarray
    x: np.ndarray
    y: np.ndarray
    dx: float
    dy: float
    dt: float
    dt_max: float
    stability_ratio: float
    num_steps: int
    t_final: float
    runtime_seconds: float
    time_series: list[dict[str, float | int]]


def _apply_boundary_conditions(field: np.ndarray, bcs: BoundaryConditions) -> None:
    """Apply fixed Dirichlet boundary temperatures in-place.

    Array convention is ``field[j, i]`` with ``j`` along ``y`` (0=bottom, -1=top)
    and ``i`` along ``x`` (0=left, -1=right). Corner nodes are set to the average of
    the two adjacent edges so diagnostics remain symmetric; corner nodes are never
    read by the 5-point interior Laplacian stencil.
    """
    field[0, :] = bcs.bottom
    field[-1, :] = bcs.top
    field[:, 0] = bcs.left
    field[:, -1] = bcs.right
    field[0, 0] = 0.5 * bcs.bottom + 0.5 * bcs.left
    field[0, -1] = 0.5 * bcs.bottom + 0.5 * bcs.right
    field[-1, 0] = 0.5 * bcs.top + 0.5 * bcs.left
    field[-1, -1] = 0.5 * bcs.top + 0.5 * bcs.right


def _build_initial_field(
    x: np.ndarray,
    y: np.ndarray,
    lx: float,
    ly: float,
    ic: InitialCondition,
    bcs: BoundaryConditions,
) -> np.ndarray:
    """Construct the initial temperature array of shape ``(len(y), len(x))``."""
    ny = len(y)
    nx = len(x)
    if ic.type == "uniform":
        field = np.full((ny, nx), float(ic.params["temperature"]), dtype=np.float64)
    elif ic.type == "gaussian_hotspot":
        grid_x, grid_y = np.meshgrid(x, y)
        cx, cy = ic.params.get("center", (lx / 2.0, ly / 2.0))
        sigma = float(ic.params["sigma"])
        base = float(ic.params.get("base_temperature", 0.0))
        amp = float(ic.params["amplitude"])
        with np.errstate(over="ignore"):
            dx_norm = (grid_x - float(cx)) / sigma
            dy_norm = (grid_y - float(cy)) / sigma
            exponent = -0.5 * (dx_norm * dx_norm + dy_norm * dy_norm)
        field = base + amp * np.exp(exponent)
    elif ic.type == "sine_mode":
        grid_x, grid_y = np.meshgrid(x, y)
        amp = float(ic.params["amplitude"])
        field = amp * np.sin(np.pi * grid_x / lx) * np.sin(np.pi * grid_y / ly)
    else:
        raise ValueError(f"Unsupported initial condition type: {ic.type!r}")

    _apply_boundary_conditions(field, bcs)
    return field


def safe_mean(field: np.ndarray) -> float:
    """Compute the arithmetic mean without intermediate sum overflow."""
    with np.errstate(over="ignore"):
        mean = float(np.mean(field))
    if math.isfinite(mean):
        return mean
    return float(np.sum(field / field.size))


def _sample_stats(step: int, current_time: float, field: np.ndarray) -> dict[str, float | int]:
    return {
        "step": step,
        "time": float(current_time),
        "min_temp": float(np.min(field)),
        "max_temp": float(np.max(field)),
        "mean_temp": safe_mean(field),
    }


def solve_heat_2d(config: SimulationConfig) -> SimulationResult:
    """Solve the 2D heat equation with an explicit FTCS finite-difference scheme.

    Governing PDE: ``du/dt = alpha * (d^2 u / dx^2 + d^2 u / dy^2)``.
    """
    start_perf = time.perf_counter()

    lx = float(config.domain.lx)
    ly = float(config.domain.ly)
    nx = config.domain.nx
    ny = config.domain.ny
    alpha = float(config.physics.alpha)

    dx = lx / (nx - 1)
    dy = ly / (ny - 1)
    dx2 = dx * dx
    dy2 = dy * dy
    if not (math.isfinite(dx) and math.isfinite(dy) and dx > 0.0 and dy > 0.0):
        raise ValueError(
            f"Grid spacing (dx={dx}, dy={dy}) is not representable as a positive finite float."
        )
    if not (math.isfinite(dx2) and math.isfinite(dy2) and dx2 > 0.0 and dy2 > 0.0):
        raise ValueError(
            f"Squared grid spacing (dx^2={dx2}, dy^2={dy2}) is not representable as a positive finite float."
        )

    inv_dx2 = 1.0 / dx2
    inv_dy2 = 1.0 / dy2
    denom = 2.0 * alpha * (inv_dx2 + inv_dy2)
    if not (
        math.isfinite(inv_dx2)
        and math.isfinite(inv_dy2)
        and math.isfinite(denom)
        and denom > 0.0
    ):
        raise ValueError(
            "Grid spacing or thermal diffusivity produces a non-representable stability denominator."
        )

    dt_max = 1.0 / denom
    if not (math.isfinite(dt_max) and dt_max > 0.0):
        raise ValueError(
            f"Maximum stable time step dt_max={dt_max} is not representable as a positive finite float."
        )
    if config.time.dt is None:
        dt = float(config.time.cfl_factor) * dt_max
        if not (math.isfinite(dt) and dt > 0.0):
            raise ValueError(
                f"Computed time step dt={dt} is not representable as a positive finite float."
            )
    else:
        dt = float(config.time.dt)
        if dt > dt_max:
            raise ValueError(
                f"Requested time step dt={dt:.6e} exceeds explicit stability limit "
                f"dt_max={dt_max:.6e}."
            )

    x = np.linspace(0.0, lx, nx, dtype=np.float64)
    y = np.linspace(0.0, ly, ny, dtype=np.float64)

    u = _build_initial_field(x, y, lx, ly, config.initial_condition, config.boundary_conditions)
    u_next = u.copy()

    t = 0.0
    step = 0
    t_end = float(config.time.t_end)
    time_series: list[dict[str, float | int]] = [_sample_stats(step, t, u)]

    if t_end > 0.0:
        while t < t_end:
            remaining = t_end - t
            if remaining <= dt * (1.0 + 1e-12):
                step_dt = remaining
                t_next = t_end
            else:
                step_dt = dt
                t_next = t + step_dt
                if t_next <= t:
                    raise ValueError(
                        "Time step dt is below floating-point resolution for t_end."
                    )

            lap_x = (u[1:-1, 2:] - 2.0 * u[1:-1, 1:-1] + u[1:-1, :-2]) * inv_dx2
            lap_y = (u[2:, 1:-1] - 2.0 * u[1:-1, 1:-1] + u[:-2, 1:-1]) * inv_dy2
            u_next[1:-1, 1:-1] = u[1:-1, 1:-1] + alpha * step_dt * (lap_x + lap_y)

            u, u_next = u_next, u
            step += 1
            t = t_next

            if step % config.time.save_every == 0 or t >= t_end:
                time_series.append(_sample_stats(step, t, u))

    runtime_seconds = time.perf_counter() - start_perf

    return SimulationResult(
        temperature=u,
        x=x,
        y=y,
        dx=dx,
        dy=dy,
        dt=dt,
        dt_max=dt_max,
        stability_ratio=dt / dt_max,
        num_steps=step,
        t_final=t,
        runtime_seconds=runtime_seconds,
        time_series=time_series,
    )
