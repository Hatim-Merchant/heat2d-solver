"""Output writers for CSV data, JSON summary, and matplotlib heatmap."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from heat2d.config import SimulationConfig
from heat2d.solver import SimulationResult, safe_mean


def write_outputs(
    result: SimulationResult,
    config: SimulationConfig,
    output_dir: str | Path,
    write_plot: bool = True,
) -> dict[str, Path]:
    """Write simulation outputs (CSVs, JSON summary, and optional PNG heatmap)."""
    summary_payload = {
        "config": asdict(config),
        "diagnostics": {
            "nx": config.domain.nx,
            "ny": config.domain.ny,
            "dx": result.dx,
            "dy": result.dy,
            "dt": result.dt,
            "dt_max": result.dt_max,
            "stability_ratio": result.stability_ratio,
            "num_steps": result.num_steps,
            "t_final": result.t_final,
            "min_temp": float(np.min(result.temperature)),
            "max_temp": float(np.max(result.temperature)),
            "mean_temp": safe_mean(result.temperature),
            "runtime_seconds": result.runtime_seconds,
        },
    }
    summary_text = json.dumps(summary_payload, indent=2, allow_nan=False) + "\n"

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    staged_files: list[tuple[str, str]] = []
    with tempfile.TemporaryDirectory(dir=out_path, prefix=".heat2d-tmp-") as tmp_dir:
        stage_dir = Path(tmp_dir)

        final_csv = stage_dir / "final_temperature.csv"
        np.savetxt(final_csv, result.temperature, delimiter=",", fmt="%.12g")
        staged_files.append(("final_temperature_csv", "final_temperature.csv"))

        series_csv = stage_dir / "time_series.csv"
        with series_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=["step", "time", "min_temp", "max_temp", "mean_temp"],
            )
            writer.writeheader()
            writer.writerows(result.time_series)
        staged_files.append(("time_series_csv", "time_series.csv"))

        summary_json = stage_dir / "summary.json"
        summary_json.write_text(summary_text, encoding="utf-8")
        staged_files.append(("summary_json", "summary.json"))

        if write_plot:
            plot_png = stage_dir / "final_temperature.png"
            fig = Figure(figsize=(6.5, 5.2), dpi=150)
            FigureCanvasAgg(fig)
            ax = fig.add_subplot(111)
            im = ax.imshow(
                result.temperature,
                origin="lower",
                extent=[0.0, config.domain.lx, 0.0, config.domain.ly],
                aspect="equal",
                cmap="inferno",
            )
            cbar = fig.colorbar(im, ax=ax)
            cbar.set_label("Temperature")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_title(f"2D Heat Equation at t = {result.t_final:.4g}")
            fig.tight_layout()
            fig.savefig(plot_png)
            staged_files.append(("final_temperature_png", "final_temperature.png"))

        written: dict[str, Path] = {}
        for key, filename in staged_files:
            dest = out_path / filename
            os.replace(stage_dir / filename, dest)
            written[key] = dest

    if not write_plot:
        (out_path / "final_temperature.png").unlink(missing_ok=True)

    return written
