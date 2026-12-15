"""Unit and integration tests for heat2d-solver."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from heat2d.cli import main
from heat2d.config import (
    BoundaryConditions,
    DomainConfig,
    InitialCondition,
    PhysicsConfig,
    SimulationConfig,
    TimeConfig,
    load_config,
)
from heat2d.solver import solve_heat_2d


def _write_json(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _base_payload() -> dict:
    return {
        "domain": {"lx": 1.0, "ly": 1.0, "nx": 21, "ny": 21},
        "physics": {"alpha": 0.01},
        "time": {"t_end": 0.1, "cfl_factor": 0.8, "save_every": 5},
        "boundary_conditions": {"top": 0.0, "bottom": 0.0, "left": 0.0, "right": 0.0},
        "initial_condition": {"type": "uniform", "temperature": 25.0},
    }


def test_uniform_steady_state_preserved() -> None:
    cfg = SimulationConfig(
        domain=DomainConfig(lx=1.0, ly=1.5, nx=15, ny=20),
        physics=PhysicsConfig(alpha=0.05),
        time=TimeConfig(t_end=0.25, cfl_factor=0.8, save_every=5),
        boundary_conditions=BoundaryConditions(top=42.0, bottom=42.0, left=42.0, right=42.0),
        initial_condition=InitialCondition(type="uniform", params={"temperature": 42.0}),
    )
    result = solve_heat_2d(cfg)
    assert result.temperature.shape == (20, 15)
    assert np.allclose(result.temperature, 42.0, atol=1e-12)


def test_sine_mode_analytical_solution_nonsquare_grid() -> None:
    lx, ly = 2.0, 1.0
    nx, ny = 41, 21
    alpha = 0.05
    t_end = 0.2
    amplitude = 1.0

    cfg = SimulationConfig(
        domain=DomainConfig(lx=lx, ly=ly, nx=nx, ny=ny),
        physics=PhysicsConfig(alpha=alpha),
        time=TimeConfig(t_end=t_end, cfl_factor=0.8, save_every=5),
        boundary_conditions=BoundaryConditions(top=0.0, bottom=0.0, left=0.0, right=0.0),
        initial_condition=InitialCondition(type="sine_mode", params={"amplitude": amplitude}),
    )
    result = solve_heat_2d(cfg)

    grid_x, grid_y = np.meshgrid(result.x, result.y)
    decay = np.exp(-alpha * (np.pi**2) * (1.0 / (lx**2) + 1.0 / (ly**2)) * t_end)
    exact = amplitude * np.sin(np.pi * grid_x / lx) * np.sin(np.pi * grid_y / ly) * decay

    max_err = float(np.max(np.abs(result.temperature - exact)))
    assert result.t_final == pytest.approx(t_end)
    assert max_err < 1e-2


def test_discrete_maximum_principle_gaussian_mixed_bcs() -> None:
    cfg = SimulationConfig(
        domain=DomainConfig(lx=1.0, ly=1.0, nx=31, ny=31),
        physics=PhysicsConfig(alpha=0.02),
        time=TimeConfig(t_end=0.15, cfl_factor=0.9, save_every=5),
        boundary_conditions=BoundaryConditions(top=20.0, bottom=20.0, left=100.0, right=20.0),
        initial_condition=InitialCondition(
            type="gaussian_hotspot",
            params={
                "base_temperature": 20.0,
                "amplitude": 80.0,
                "sigma": 0.12,
                "center": (0.5, 0.5),
            },
        ),
    )
    result = solve_heat_2d(cfg)
    assert float(np.min(result.temperature)) >= 20.0 - 1e-12
    assert float(np.max(result.temperature)) <= 100.0 + 1e-12


def test_zero_end_time_returns_initial_state() -> None:
    cfg = SimulationConfig(
        domain=DomainConfig(lx=1.0, ly=1.0, nx=11, ny=11),
        physics=PhysicsConfig(alpha=0.01),
        time=TimeConfig(t_end=0.0, cfl_factor=0.8, save_every=5),
        boundary_conditions=BoundaryConditions(top=10.0, bottom=10.0, left=10.0, right=10.0),
        initial_condition=InitialCondition(type="uniform", params={"temperature": 50.0}),
    )
    result = solve_heat_2d(cfg)
    assert result.num_steps == 0
    assert result.t_final == 0.0
    assert len(result.time_series) == 1
    assert result.temperature[5, 5] == pytest.approx(50.0)
    assert result.temperature[0, 5] == pytest.approx(10.0)


def test_explicit_unstable_dt_raises() -> None:
    cfg = SimulationConfig(
        domain=DomainConfig(lx=1.0, ly=1.0, nx=21, ny=21),
        physics=PhysicsConfig(alpha=0.1),
        time=TimeConfig(t_end=0.1, dt=0.5, save_every=1),
        boundary_conditions=BoundaryConditions(top=0.0, bottom=0.0, left=0.0, right=0.0),
        initial_condition=InitialCondition(type="uniform", params={"temperature": 1.0}),
    )
    with pytest.raises(ValueError, match="exceeds explicit stability limit"):
        solve_heat_2d(cfg)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda p: p["domain"].update({"nx": 2}),
        lambda p: p["domain"].update({"nx": True}),
        lambda p: p["physics"].update({"alpha": 0.0}),
        lambda p: p["time"].update({"cfl_factor": 1.2}),
        lambda p: p["initial_condition"].update({"type": "unknown_ic"}),
        lambda p: p.pop("boundary_conditions"),
        lambda p: p["boundary_conditions"].update({"top": float("nan")}),
    ],
)
def test_config_validation_rejects_invalid_inputs(tmp_path: Path, mutator) -> None:
    payload = _base_payload()
    mutator(payload)
    cfg_path = _write_json(tmp_path / "bad_config.json", payload)
    with pytest.raises(ValueError):
        load_config(cfg_path)


def test_cli_end_to_end_writes_all_outputs(tmp_path: Path) -> None:
    cfg_path = _write_json(tmp_path / "config.json", _base_payload())
    out_dir = tmp_path / "out"

    exit_code = main(["--input", str(cfg_path), "--output", str(out_dir)])
    assert exit_code == 0

    for filename in (
        "final_temperature.csv",
        "time_series.csv",
        "summary.json",
        "final_temperature.png",
    ):
        target = out_dir / filename
        assert target.is_file(), f"Missing expected output {filename}"
        assert target.stat().st_size > 0

    loaded_csv = np.loadtxt(out_dir / "final_temperature.csv", delimiter=",")
    assert loaded_csv.shape == (21, 21)

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["diagnostics"]["t_final"] == pytest.approx(0.1)
    assert summary["diagnostics"]["stability_ratio"] <= 1.0


def test_cli_no_plot_skips_png(tmp_path: Path) -> None:
    cfg_path = _write_json(tmp_path / "config.json", _base_payload())
    out_dir = tmp_path / "out_no_plot"

    exit_code = main(["--input", str(cfg_path), "--output", str(out_dir), "--no-plot"])
    assert exit_code == 0
    assert (out_dir / "final_temperature.csv").is_file()
    assert not (out_dir / "final_temperature.png").exists()
