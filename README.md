# heat2d-solver

A containerized Python solver for the 2D transient heat equation using an explicit Forward-Time Central-Space (FTCS) finite-difference scheme with fixed Dirichlet boundary conditions.

## Mathematical Formulation

The solver integrates the 2D heat equation on a rectangular domain $[0, L_x] \times [0, L_y]$:

$$\frac{\partial u}{\partial t} = \alpha \left( \frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2} \right)$$

where $u(x, y, t)$ is temperature and $\alpha > 0$ is thermal diffusivity.

- **Grid layout**: $n_x \times n_y$ nodes stored with shape `(ny, nx)`, where row `j` corresponds to $y \in [0, L_y]$ (`j = 0` is bottom, `j = ny - 1` is top) and column `i` corresponds to $x \in [0, L_x]$ (`i = 0` is left, `i = nx - 1` is right).
- **Spatial steps**: $\Delta x = L_x / (n_x - 1)$, $\Delta y = L_y / (n_y - 1)$.
- **Explicit stability (CFL) limit**:

$$\Delta t_{\max} = \frac{1}{2\alpha \left(\frac{1}{\Delta x^2} + \frac{1}{\Delta y^2}\right)}$$

If `time.dt` is omitted (`null`), the solver selects $\Delta t = \text{cfl\_factor} \cdot \Delta t_{\max}$ (default `cfl_factor = 0.8`). If an explicit `time.dt > dt_max` is provided, the solver raises a `ValueError` rather than producing an unstable simulation.

## Project Layout

```text
heat2d-solver/
├── Dockerfile
├── LICENSE
├── README.md
├── pyproject.toml
├── requirements.txt
├── examples/
│   ├── config.json
│   └── sine_analytical.json
├── heat2d/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── config.py
│   ├── io_utils.py
│   └── solver.py
└── tests/
    └── test_solver.py
```

## Running with Docker

Build the image:

```bash
docker build -t heat2d-solver .
```

Run the bundled example (`examples/config.json`) and save outputs to `./output`:

```bash
mkdir -p output
docker run --rm -v "$(pwd)/output:/data/output" heat2d-solver
```

Run with a custom input configuration file:

```bash
docker run --rm \
  -v "$(pwd)/examples/sine_analytical.json:/data/input.json:ro" \
  -v "$(pwd)/output:/data/output" \
  heat2d-solver --input /data/input.json --output /data/output
```

Skip plot generation with `--no-plot`:

```bash
docker run --rm -v "$(pwd)/output:/data/output" heat2d-solver \
  --input /app/examples/config.json --output /data/output --no-plot
```

## Input JSON Schema

```json
{
  "domain": { "lx": 1.0, "ly": 1.0, "nx": 51, "ny": 51 },
  "physics": { "alpha": 0.01 },
  "time": { "t_end": 0.5, "cfl_factor": 0.8, "save_every": 10 },
  "boundary_conditions": { "top": 20.0, "bottom": 20.0, "left": 100.0, "right": 20.0 },
  "initial_condition": {
    "type": "gaussian_hotspot",
    "base_temperature": 20.0,
    "amplitude": 80.0,
    "center": [0.5, 0.5],
    "sigma": 0.1
  }
}
```

Supported `initial_condition.type` values:
- `"uniform"`: requires `"temperature"`.
- `"gaussian_hotspot"`: requires `"amplitude"` and `"sigma"` (`> 0`); optional `"base_temperature"` (default `0.0`) and `"center"` (default `[lx / 2, ly / 2]`).
- `"sine_mode"`: requires `"amplitude"`; initializes $A \sin(\pi x / L_x) \sin(\pi y / L_y)$.

## Output Files

Each run writes the following files to `--output`:
- `final_temperature.csv`: 2D temperature field (`ny` rows by `nx` columns).
- `time_series.csv`: columns `step,time,min_temp,max_temp,mean_temp` sampled every `save_every` steps plus initial and final steps.
- `summary.json`: validated configuration and solver diagnostics (`dx`, `dy`, `dt`, `dt_max`, `stability_ratio`, `num_steps`, `t_final`, min/max/mean temperature, `runtime_seconds`).
- `final_temperature.png`: heatmap visualization (omitted if `--no-plot` is passed).

## Running Tests

Inside Docker:

```bash
docker run --rm --user root -v "$(pwd)/tests:/app/tests:ro" --entrypoint sh heat2d-solver \
  -c "pip install --no-cache-dir -q pytest && pytest -v"
```

Locally (with Python >= 3.10):

```bash
pip install -e ".[dev]"
pytest -v
```
