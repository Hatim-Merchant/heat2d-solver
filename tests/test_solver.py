"""Unit and integration tests for heat2d-solver."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import heat2d
from heat2d.cli import main
from heat2d.io_utils import write_outputs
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

REPO_ROOT = Path(__file__).resolve().parent.parent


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


def test_public_package_exports() -> None:
    for symbol in (
        "BoundaryConditions",
        "DomainConfig",
        "InitialCondition",
        "PhysicsConfig",
        "SimulationConfig",
        "SimulationResult",
        "TimeConfig",
        "load_config",
        "solve_heat_2d",
    ):
        assert hasattr(heat2d, symbol)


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


def test_corner_boundary_averaging_is_symmetric() -> None:
    cfg = SimulationConfig(
        domain=DomainConfig(lx=1.0, ly=1.0, nx=5, ny=5),
        physics=PhysicsConfig(alpha=0.01),
        time=TimeConfig(t_end=0.0, cfl_factor=0.8, save_every=1),
        boundary_conditions=BoundaryConditions(top=10.0, bottom=30.0, left=50.0, right=90.0),
        initial_condition=InitialCondition(type="uniform", params={"temperature": 0.0}),
    )
    result = solve_heat_2d(cfg)
    assert result.temperature[0, 0] == pytest.approx(40.0)
    assert result.temperature[0, -1] == pytest.approx(60.0)
    assert result.temperature[-1, 0] == pytest.approx(30.0)
    assert result.temperature[-1, -1] == pytest.approx(50.0)


def test_sine_mode_analytical_solution_and_convergence() -> None:
    lx, ly = 2.0, 1.0
    alpha = 0.05
    t_end = 0.2
    amplitude = 1.0

    errors: list[float] = []
    for nx, ny in ((21, 11), (41, 21)):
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
        assert result.t_final == pytest.approx(t_end)
        errors.append(float(np.max(np.abs(result.temperature - exact))))

    assert errors[1] < 1e-2
    assert errors[1] < errors[0] / 3.0


def test_discrete_maximum_principle_gaussian_mixed_bcs() -> None:
    cfg = SimulationConfig(
        domain=DomainConfig(lx=1.0, ly=1.0, nx=31, ny=31),
        physics=PhysicsConfig(alpha=0.02),
        time=TimeConfig(t_end=0.15, cfl_factor=1.0, save_every=5),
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
    assert result.stability_ratio == pytest.approx(1.0)
    assert float(np.min(result.temperature)) >= 20.0 - 1e-12
    assert float(np.max(result.temperature)) <= 100.0 + 1e-12


def test_zero_and_tiny_end_time() -> None:
    cfg_zero = SimulationConfig(
        domain=DomainConfig(lx=1.0, ly=1.0, nx=11, ny=11),
        physics=PhysicsConfig(alpha=0.01),
        time=TimeConfig(t_end=0.0, cfl_factor=0.8, save_every=5),
        boundary_conditions=BoundaryConditions(top=10.0, bottom=10.0, left=10.0, right=10.0),
        initial_condition=InitialCondition(type="uniform", params={"temperature": 50.0}),
    )
    res_zero = solve_heat_2d(cfg_zero)
    assert res_zero.num_steps == 0
    assert res_zero.t_final == 0.0
    assert len(res_zero.time_series) == 1
    assert res_zero.temperature[5, 5] == pytest.approx(50.0)
    assert res_zero.temperature[0, 5] == pytest.approx(10.0)

    cfg_tiny = SimulationConfig(
        domain=DomainConfig(lx=1.0, ly=1.0, nx=11, ny=11),
        physics=PhysicsConfig(alpha=0.01),
        time=TimeConfig(t_end=1e-13, cfl_factor=0.8, save_every=5),
        boundary_conditions=BoundaryConditions(top=10.0, bottom=10.0, left=10.0, right=10.0),
        initial_condition=InitialCondition(type="uniform", params={"temperature": 50.0}),
    )
    res_tiny = solve_heat_2d(cfg_tiny)
    assert res_tiny.num_steps == 1
    assert res_tiny.t_final == pytest.approx(1e-13)
    assert len(res_tiny.time_series) == 2


def test_explicit_valid_dt_and_non_divisible_t_end() -> None:
    cfg = SimulationConfig(
        domain=DomainConfig(lx=1.0, ly=1.0, nx=11, ny=11),
        physics=PhysicsConfig(alpha=0.01),
        time=TimeConfig(t_end=0.1, dt=0.04, save_every=3),
        boundary_conditions=BoundaryConditions(top=0.0, bottom=0.0, left=0.0, right=0.0),
        initial_condition=InitialCondition(type="uniform", params={"temperature": 10.0}),
    )
    result = solve_heat_2d(cfg)
    assert result.num_steps == 3
    assert result.t_final == pytest.approx(0.1)
    steps = [entry["step"] for entry in result.time_series]
    # step 3 matches both save_every=3 and final step; must not be duplicated
    assert steps == [0, 3]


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
    "factory",
    [
        lambda: DomainConfig(lx=1.0, ly=1.0, nx=2, ny=5),
        lambda: DomainConfig(lx=0.0, ly=1.0, nx=5, ny=5),
        lambda: PhysicsConfig(alpha=-0.1),
        lambda: TimeConfig(t_end=0.1, dt=-0.01),
        lambda: TimeConfig(t_end=0.1, cfl_factor=0.0),
        lambda: TimeConfig(t_end=0.1, cfl_factor=1.1),
        lambda: TimeConfig(t_end=0.1, save_every=0),
        lambda: TimeConfig(t_end=-0.1),
        lambda: BoundaryConditions(top=float("inf"), bottom=0.0, left=0.0, right=0.0),
        lambda: InitialCondition(type="gaussian_hotspot", params={"amplitude": 1.0, "sigma": 0.0}),
        lambda: InitialCondition(type="unknown", params={}),
    ],
)
def test_direct_dataclass_validation_rejects_invalid_inputs(factory) -> None:
    with pytest.raises(ValueError):
        factory()


@pytest.mark.parametrize(
    "mutator",
    [
        lambda p: p["domain"].update({"nx": 2}),
        lambda p: p["domain"].update({"nx": True}),
        lambda p: p["physics"].update({"alpha": 0.0}),
        lambda p: p["time"].update({"cfl_factor": 1.2}),
        lambda p: p["time"].update({"dt": -0.01}),
        lambda p: p["time"].update({"save_every": 0}),
        lambda p: p["time"].update({"t_stop": 1.0}),
        lambda p: p["initial_condition"].update({"type": "unknown_ic"}),
        lambda p: p["initial_condition"].update({"centre": [0.5, 0.5]}),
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


def test_gaussian_defaults_loaded_properly(tmp_path: Path) -> None:
    payload = {
        "domain": {"lx": 4.0, "ly": 2.0, "nx": 11, "ny": 11},
        "physics": {"alpha": 0.01},
        "time": {"t_end": 0.0},
        "boundary_conditions": {"top": 0.0, "bottom": 0.0, "left": 0.0, "right": 0.0},
        "initial_condition": {
            "type": "gaussian_hotspot",
            "amplitude": 10.0,
            "sigma": 0.5,
        },
    }
    cfg = load_config(_write_json(tmp_path / "gaussian.json", payload))
    assert cfg.initial_condition.params["base_temperature"] == 0.0
    assert cfg.initial_condition.params["center"] == (2.0, 1.0)


@pytest.mark.parametrize("example_name", ["config.json", "sine_analytical.json"])
def test_bundled_examples_run_cleanly(example_name: str) -> None:
    example_path = REPO_ROOT / "examples" / example_name
    assert example_path.is_file(), f"Expected bundled example at {example_path}"
    cfg = load_config(example_path)
    result = solve_heat_2d(cfg)
    assert result.num_steps > 0
    assert result.t_final == pytest.approx(cfg.time.t_end)
    assert np.all(np.isfinite(result.temperature))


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

    with (out_dir / "time_series.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows[0]["step"] == "0"
    assert float(rows[-1]["time"]) == pytest.approx(0.1)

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


def test_cli_error_handling_returns_nonzero(tmp_path: Path, capsys) -> None:
    out_dir = tmp_path / "out"

    assert main(["--input", str(tmp_path / "missing.json"), "--output", str(out_dir)]) == 1
    assert "not found" in capsys.readouterr().err.lower()

    assert main(["--input", str(tmp_path), "--output", str(out_dir)]) == 1
    assert "not a file" in capsys.readouterr().err.lower()

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    assert main(["--input", str(bad_json), "--output", str(out_dir)]) == 1
    assert "invalid json" in capsys.readouterr().err.lower()

    blocking_file = tmp_path / "not_a_dir"
    blocking_file.write_text("occupied", encoding="utf-8")
    valid_cfg = _write_json(tmp_path / "valid.json", _base_payload())
    assert main(["--input", str(valid_cfg), "--output", str(blocking_file)]) == 1
    assert "i/o failure" in capsys.readouterr().err.lower()


def test_module_entrypoint_version() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "heat2d", "--version"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "heat2d" in proc.stdout


@pytest.mark.parametrize("bad_temp", [True, "25", None])
def test_uniform_temperature_rejects_invalid_types(tmp_path: Path, bad_temp) -> None:
    payload = _base_payload()
    payload["initial_condition"] = {"type": "uniform", "temperature": bad_temp}
    cfg_path = _write_json(tmp_path / "bad_uniform.json", payload)
    with pytest.raises(ValueError, match="initial_condition.temperature"):
        load_config(cfg_path)


def test_oversized_json_integer_raises_value_error(tmp_path: Path, capsys) -> None:
    huge = "1" + "0" * 400
    for section, key in (("domain", "lx"), ("initial_condition", "temperature")):
        raw = json.dumps(_base_payload())
        target = '"lx": 1.0' if key == "lx" else '"temperature": 25.0'
        replacement = f'"{key}": {huge}'
        cfg_path = tmp_path / f"overflow_{key}.json"
        cfg_path.write_text(raw.replace(target, replacement), encoding="utf-8")
        with pytest.raises(ValueError, match="too large to represent"):
            load_config(cfg_path)
        assert main(["--input", str(cfg_path), "--output", str(tmp_path / "out")]) == 1
        assert "too large to represent" in capsys.readouterr().err.lower()


def test_gaussian_tiny_sigma_preserves_finite_peak() -> None:
    cfg = SimulationConfig(
        domain=DomainConfig(lx=1.0, ly=1.0, nx=5, ny=5),
        physics=PhysicsConfig(alpha=0.01),
        time=TimeConfig(t_end=0.0, cfl_factor=0.8, save_every=1),
        boundary_conditions=BoundaryConditions(top=20.0, bottom=20.0, left=20.0, right=20.0),
        initial_condition=InitialCondition(
            type="gaussian_hotspot",
            params={
                "base_temperature": 20.0,
                "amplitude": 80.0,
                "sigma": 1e-200,
                "center": (0.5, 0.5),
            },
        ),
    )
    result = solve_heat_2d(cfg)
    assert np.all(np.isfinite(result.temperature))
    assert result.temperature[2, 2] == pytest.approx(100.0)
    assert result.temperature[1, 1] == pytest.approx(20.0)


@pytest.mark.parametrize(
    ("lx", "alpha"),
    [
        (1e-200, 0.01),
        (1e200, 0.01),
        (1e-100, 1e308),
    ],
)
def test_unrepresentable_spacing_or_stability_raises_value_error(lx: float, alpha: float) -> None:
    cfg = SimulationConfig(
        domain=DomainConfig(lx=lx, ly=1.0, nx=5, ny=5),
        physics=PhysicsConfig(alpha=alpha),
        time=TimeConfig(t_end=0.1, cfl_factor=0.8, save_every=1),
        boundary_conditions=BoundaryConditions(top=0.0, bottom=0.0, left=0.0, right=0.0),
        initial_condition=InitialCondition(type="uniform", params={"temperature": 1.0}),
    )
    with pytest.raises(ValueError):
        solve_heat_2d(cfg)


def test_large_finite_temperatures_avoid_corner_and_mean_overflow(tmp_path: Path) -> None:
    big = 1e308
    cfg = SimulationConfig(
        domain=DomainConfig(lx=1.0, ly=1.0, nx=5, ny=5),
        physics=PhysicsConfig(alpha=0.01),
        time=TimeConfig(t_end=0.0, cfl_factor=0.8, save_every=1),
        boundary_conditions=BoundaryConditions(top=big, bottom=big, left=big, right=big),
        initial_condition=InitialCondition(type="uniform", params={"temperature": big}),
    )
    result = solve_heat_2d(cfg)
    assert np.isfinite(result.temperature[0, 0])
    assert result.temperature[0, 0] == pytest.approx(big)
    assert np.isfinite(result.time_series[0]["mean_temp"])
    assert result.time_series[0]["mean_temp"] == pytest.approx(big)

    out_dir = tmp_path / "big_out"
    written = write_outputs(result, cfg, out_dir, write_plot=False)
    summary = json.loads(written["summary_json"].read_text(encoding="utf-8"))
    assert summary["diagnostics"]["mean_temp"] == pytest.approx(big)


def test_write_outputs_rejects_nan_and_preserves_existing_files(tmp_path: Path) -> None:
    cfg = load_config(_write_json(tmp_path / "config.json", _base_payload()))
    out_dir = tmp_path / "out"
    sentinel = out_dir / "summary.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    sentinel.write_text('{"previous": true}\n', encoding="utf-8")

    result = solve_heat_2d(cfg)
    result.temperature[1, 1] = float("nan")
    with pytest.raises(ValueError):
        write_outputs(result, cfg, out_dir, write_plot=False)

    assert sentinel.read_text(encoding="utf-8") == '{"previous": true}\n'


def test_cli_no_plot_removes_stale_png(tmp_path: Path) -> None:
    cfg_path = _write_json(tmp_path / "config.json", _base_payload())
    out_dir = tmp_path / "out_rerun"

    assert main(["--input", str(cfg_path), "--output", str(out_dir)]) == 0
    assert (out_dir / "final_temperature.png").is_file()

    assert main(["--input", str(cfg_path), "--output", str(out_dir), "--no-plot"]) == 0
    assert (out_dir / "final_temperature.csv").is_file()
    assert not (out_dir / "final_temperature.png").exists()
