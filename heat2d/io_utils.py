"""Output writers for CSV data, JSON summary, and matplotlib heatmap."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from heat2d.config import SimulationConfig  # noqa: E402
from heat2d.solver import SimulationResult  # noqa: E402


def write_outputs(
    result: SimulationResult,
    config: SimulationConfig,
    output_dir: str | Path,
    write_plot: bool = True,
) -> dict[str, Path]:
    """Write simulation outputs (CSVs, JSON summary, and optional PNG heatmap)."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}

    final_csv = out_path / "final_temperature.csv"
    np.savetxt(final_csv, result.temperature, delimiter=",", fmt="%.6f")
    written["final_temperature_csv"] = final_csv

    series_csv = out_path / "time_series.csv"
    with series_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["step", "time", "min_temp", "max_temp", "mean_temp"],
        )
        writer.writeheader()
        writer.writerows(result.time_series)
    written["time_series_csv"] = series_csv

    summary_json = out_path / "summary.json"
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
            "mean_temp": float(np.mean(result.temperature)),
            "runtime_seconds": result.runtime_seconds,
        },
    }
    with summary_json.open("w", encoding="utf-8") as fh:
        json.dump(summary_payload, fh, indent=2)
        fh.write("\n")
    written["summary_json"] = summary_json

    if write_plot:
        plot_png = out_path / "final_temperature.png"
        fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=150)
        try:
            im = ax.imshow(
                result.temperature,
                origin="lower",
                extent=[0.0, config.domain.lx, 0.0, config.domain.ly],
                aspect="auto",
                cmap="inferno",
            )
            cbar = fig.colorbar(im, ax=ax)
            cbar.set_label("Temperature")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_title(f"2D Heat Equation at t = {result.t_final:.4g}")
            fig.tight_layout()
            fig.savefig(plot_png)
        finally:
            plt.close(fig)
        written["final_temperature_png"] = plot_png

    return written
