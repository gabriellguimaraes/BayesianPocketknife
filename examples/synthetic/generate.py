"""Generate the synthetic closure example.

A closed-form, deterministic toy "simulator" f(theta) with two parameters and
nine observables stands in for an expensive model:

* ``curve_00`` ... ``curve_07``: theta_1 * exp(-theta_2 * x) + 0.2 * theta_2 * x
  on x = 0, 0.25, ..., 1.75 (strongly correlated, so PCA compresses them well
  but not perfectly);
* ``scalar_a``: 100 * (theta_1**2 + 0.3 * theta_2), on a different scale.

Training data: a seeded Latin hypercube of 50 design points over the prior box.
Closure pseudodata: f evaluated at a separate truth point (never part of the
design), plus seeded Gaussian measurement noise.  Two measurement variants are
written: independent standard errors, and a full covariance that adds a fully
correlated 2 % normalization uncertainty.

Usage::

    python examples/synthetic/generate.py            # rewrite files next to this script
    python examples/synthetic/generate.py --out DIR  # write elsewhere (needed with --n-design)
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
from scipy.stats import qmc

PARAMETERS = [
    # name, label, minimum, maximum
    ("theta_1", "Parameter 1", 0.0, 1.0),
    ("theta_2", "Parameter 2", 0.0, 2.0),
]
X_GRID = 0.25 * np.arange(8)
CURVE_IDS = [f"curve_{i:02d}" for i in range(len(X_GRID))]
OBSERVABLE_IDS = [*CURVE_IDS, "scalar_a"]
TRUTH = {"theta_1": 0.35, "theta_2": 1.2}
N_DESIGN = 50
DESIGN_SEED = 20261210
NOISE_SEED = 31415
RELATIVE_ERROR = 0.03
ABSOLUTE_ERROR = 0.01
NORMALIZATION_ERROR = 0.02


def simulator(theta: np.ndarray) -> np.ndarray:
    """Toy model: parameters ``(n, 2)`` -> outputs ``(n, 9)`` in OBSERVABLE_IDS order."""
    theta = np.atleast_2d(np.asarray(theta, dtype=float))
    t1, t2 = theta[:, :1], theta[:, 1:2]
    curve = t1 * np.exp(-t2 * X_GRID) + 0.2 * t2 * X_GRID
    scalar = 100.0 * (theta[:, 0] ** 2 + 0.3 * theta[:, 1])
    return np.column_stack([curve, scalar])


def design_points(n: int = N_DESIGN, seed: int = DESIGN_SEED) -> np.ndarray:
    lower = np.array([p[2] for p in PARAMETERS])
    upper = np.array([p[3] for p in PARAMETERS])
    unit = qmc.LatinHypercube(d=len(PARAMETERS), rng=np.random.default_rng(seed)).random(n)
    return qmc.scale(unit, lower, upper)


def measurement_model(truth_output: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Standard errors and full covariance of the synthetic measurement."""
    standard_errors = RELATIVE_ERROR * np.abs(truth_output) + ABSOLUTE_ERROR
    normalization = NORMALIZATION_ERROR * truth_output
    covariance = np.diag(standard_errors**2) + np.outer(normalization, normalization)
    return standard_errors, covariance


def _fmt(value: float) -> str:
    return format(float(value), ".10g")


def write_example(out: Path, n_design: int = N_DESIGN) -> None:
    here = Path(__file__).resolve().parent
    if n_design != N_DESIGN and out.resolve() == here:
        raise SystemExit("--n-design writes a different example: give --out DIR")
    out.mkdir(parents=True, exist_ok=True)

    lines = ["schema_version: 1", "parameters:"]
    for name, label, lo, hi in PARAMETERS:
        lines += [
            f"  - name: {name}",
            f"    label: {label}",
            "    unit: dimensionless",
            "    prior:",
            "      distribution: uniform",
            f"      minimum: {_fmt(lo)}",
            f"      maximum: {_fmt(hi)}",
        ]
    (out / "parameters.yaml").write_text("\n".join(lines) + "\n")

    obs = ["observable_id,label,unit,group,x"]
    obs += [f"{o},Curve at x={_fmt(x)},dimensionless,curve,{_fmt(x)}" for o, x in zip(CURVE_IDS, X_GRID)]
    obs += ["scalar_a,Scalar A,arbitrary,scalar,"]
    (out / "observables.csv").write_text("\n".join(obs) + "\n")

    design = design_points(n_design)
    ids = [f"d{i:03d}" for i in range(n_design)]
    rows = ["design_id," + ",".join(p[0] for p in PARAMETERS)]
    rows += [f"{d}," + ",".join(_fmt(v) for v in point) for d, point in zip(ids, design)]
    (out / "design.csv").write_text("\n".join(rows) + "\n")

    outputs = simulator(design)
    rows = ["design_id,observable_id,value"]
    rows += [f"{d},{o},{_fmt(v)}" for d, y in zip(ids, outputs) for o, v in zip(OBSERVABLE_IDS, y)]
    (out / "simulations.csv").write_text("\n".join(rows) + "\n")

    truth = np.array([TRUTH[p[0]] for p in PARAMETERS])
    (out / "truth.yaml").write_text(
        "schema_version: 1\nparameters:\n" + "".join(f"  {k}: {_fmt(v)}\n" for k, v in TRUTH.items())
    )

    truth_output = simulator(truth)[0]
    standard_errors, covariance = measurement_model(truth_output)
    rng = np.random.default_rng(NOISE_SEED)
    diagonal = truth_output + standard_errors * rng.standard_normal(len(truth_output))
    rows = ["observable_id,value,standard_error"]
    rows += [f"{o},{_fmt(v)},{_fmt(s)}" for o, v, s in zip(OBSERVABLE_IDS, diagonal, standard_errors)]
    (out / "measurements.csv").write_text("\n".join(rows) + "\n")

    full = truth_output + np.linalg.cholesky(covariance) @ rng.standard_normal(len(truth_output))
    rows = ["observable_id,value"] + [f"{o},{_fmt(v)}" for o, v in zip(OBSERVABLE_IDS, full)]
    (out / "measurements_full.csv").write_text("\n".join(rows) + "\n")
    rows = ["observable_id_i,observable_id_j,covariance"]
    rows += [
        f"{a},{b},{_fmt(covariance[i, j])}"
        for i, a in enumerate(OBSERVABLE_IDS)
        for j, b in enumerate(OBSERVABLE_IDS)
    ]
    (out / "measurement_covariance.csv").write_text("\n".join(rows) + "\n")

    for config in ("config.yaml", "config_full_covariance.yaml"):
        if not (out / config).exists():  # an edited configuration there is kept
            shutil.copyfile(here / config, out / config)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--n-design", type=int, default=N_DESIGN, help="design points (needs --out)")
    args = parser.parse_args()
    write_example(args.out, args.n_design)
    print(f"wrote synthetic example to {args.out}")


if __name__ == "__main__":
    main()
