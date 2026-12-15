"""Configuration dataclasses and JSON loader/validator for heat2d."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

VALID_INITIAL_CONDITIONS = frozenset({"uniform", "gaussian_hotspot", "sine_mode"})


@dataclass(frozen=True)
class DomainConfig:
    """Spatial domain dimensions and grid resolution."""

    lx: float
    ly: float
    nx: int
    ny: int


@dataclass(frozen=True)
class PhysicsConfig:
    """Physical material properties."""

    alpha: float


@dataclass(frozen=True)
class TimeConfig:
    """Time integration and sampling settings."""

    t_end: float
    dt: float | None = None
    cfl_factor: float = 0.8
    save_every: int = 10


@dataclass(frozen=True)
class BoundaryConditions:
    """Fixed Dirichlet temperatures on the four domain edges."""

    top: float
    bottom: float
    left: float
    right: float


@dataclass(frozen=True)
class InitialCondition:
    """Initial temperature field specification."""

    type: str
    params: dict[str, Any]


@dataclass(frozen=True)
class SimulationConfig:
    """Complete validated configuration for a 2D heat equation simulation."""

    domain: DomainConfig
    physics: PhysicsConfig
    time: TimeConfig
    boundary_conditions: BoundaryConditions
    initial_condition: InitialCondition


def _require_mapping(obj: Any, name: str) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise ValueError(f"'{name}' must be a JSON object.")
    return obj


def _require_key(mapping: dict[str, Any], key: str, section: str) -> Any:
    if key not in mapping:
        raise ValueError(f"Missing required key '{key}' in '{section}'.")
    return mapping[key]


def _require_int(value: Any, name: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"'{name}' must be an integer, got {type(value).__name__}.")
    if minimum is not None and value < minimum:
        raise ValueError(f"'{name}' must be >= {minimum}, got {value}.")
    return value


def _require_float(
    value: Any,
    name: str,
    *,
    min_exclusive: float | None = None,
    min_inclusive: float | None = None,
    max_inclusive: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"'{name}' must be a number, got {type(value).__name__}.")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"'{name}' must be finite, got {value}.")
    if min_exclusive is not None and num <= min_exclusive:
        raise ValueError(f"'{name}' must be > {min_exclusive}, got {num}.")
    if min_inclusive is not None and num < min_inclusive:
        raise ValueError(f"'{name}' must be >= {min_inclusive}, got {num}.")
    if max_inclusive is not None and num > max_inclusive:
        raise ValueError(f"'{name}' must be <= {max_inclusive}, got {num}.")
    return num


def _parse_initial_condition(raw_ic: dict[str, Any], domain: DomainConfig) -> InitialCondition:
    ic_type = _require_key(raw_ic, "type", "initial_condition")
    if not isinstance(ic_type, str) or ic_type not in VALID_INITIAL_CONDITIONS:
        allowed = ", ".join(sorted(VALID_INITIAL_CONDITIONS))
        raise ValueError(
            f"'initial_condition.type' must be one of {{{allowed}}}, got {ic_type!r}."
        )

    if ic_type == "uniform":
        temp = _require_float(
            _require_key(raw_ic, "temperature", "initial_condition"),
            "initial_condition.temperature",
        )
        return InitialCondition(type=ic_type, params={"temperature": temp})

    if ic_type == "gaussian_hotspot":
        base_temp = _require_float(
            raw_ic.get("base_temperature", 0.0),
            "initial_condition.base_temperature",
        )
        amplitude = _require_float(
            _require_key(raw_ic, "amplitude", "initial_condition"),
            "initial_condition.amplitude",
        )
        sigma = _require_float(
            _require_key(raw_ic, "sigma", "initial_condition"),
            "initial_condition.sigma",
            min_exclusive=0.0,
        )
        default_center = [domain.lx / 2.0, domain.ly / 2.0]
        raw_center = raw_ic.get("center", default_center)
        if not isinstance(raw_center, (list, tuple)) or len(raw_center) != 2:
            raise ValueError("'initial_condition.center' must be a 2-element list [cx, cy].")
        cx = _require_float(raw_center[0], "initial_condition.center[0]")
        cy = _require_float(raw_center[1], "initial_condition.center[1]")
        return InitialCondition(
            type=ic_type,
            params={
                "base_temperature": base_temp,
                "amplitude": amplitude,
                "sigma": sigma,
                "center": (cx, cy),
            },
        )

    # sine_mode
    amplitude = _require_float(
        _require_key(raw_ic, "amplitude", "initial_condition"),
        "initial_condition.amplitude",
    )
    return InitialCondition(type=ic_type, params={"amplitude": amplitude})


def load_config(path: str | Path) -> SimulationConfig:
    """Load and validate a simulation configuration from a JSON file."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    root = _require_mapping(raw, "root")

    raw_domain = _require_mapping(_require_key(root, "domain", "root"), "domain")
    domain = DomainConfig(
        lx=_require_float(_require_key(raw_domain, "lx", "domain"), "domain.lx", min_exclusive=0.0),
        ly=_require_float(_require_key(raw_domain, "ly", "domain"), "domain.ly", min_exclusive=0.0),
        nx=_require_int(_require_key(raw_domain, "nx", "domain"), "domain.nx", minimum=3),
        ny=_require_int(_require_key(raw_domain, "ny", "domain"), "domain.ny", minimum=3),
    )

    raw_physics = _require_mapping(_require_key(root, "physics", "root"), "physics")
    physics = PhysicsConfig(
        alpha=_require_float(
            _require_key(raw_physics, "alpha", "physics"),
            "physics.alpha",
            min_exclusive=0.0,
        )
    )

    raw_time = _require_mapping(_require_key(root, "time", "root"), "time")
    raw_dt = raw_time.get("dt")
    dt = _require_float(raw_dt, "time.dt", min_exclusive=0.0) if raw_dt is not None else None
    time_cfg = TimeConfig(
        t_end=_require_float(_require_key(raw_time, "t_end", "time"), "time.t_end", min_inclusive=0.0),
        dt=dt,
        cfl_factor=_require_float(
            raw_time.get("cfl_factor", 0.8),
            "time.cfl_factor",
            min_exclusive=0.0,
            max_inclusive=1.0,
        ),
        save_every=_require_int(raw_time.get("save_every", 10), "time.save_every", minimum=1),
    )

    raw_bcs = _require_mapping(
        _require_key(root, "boundary_conditions", "root"), "boundary_conditions"
    )
    bcs = BoundaryConditions(
        top=_require_float(_require_key(raw_bcs, "top", "boundary_conditions"), "boundary_conditions.top"),
        bottom=_require_float(
            _require_key(raw_bcs, "bottom", "boundary_conditions"), "boundary_conditions.bottom"
        ),
        left=_require_float(
            _require_key(raw_bcs, "left", "boundary_conditions"), "boundary_conditions.left"
        ),
        right=_require_float(
            _require_key(raw_bcs, "right", "boundary_conditions"), "boundary_conditions.right"
        ),
    )

    raw_ic = _require_mapping(_require_key(root, "initial_condition", "root"), "initial_condition")
    ic = _parse_initial_condition(raw_ic, domain)

    return SimulationConfig(
        domain=domain,
        physics=physics,
        time=time_cfg,
        boundary_conditions=bcs,
        initial_condition=ic,
    )
