"""Generate the synthetic multifidelity example.

The target model is the toy simulator of ``examples/synthetic`` (two parameters, nine observables),
run at only 12 design points, as an expensive model would be.  A cheaper *source* model, run at 60
points of its own, approximates it with a bias that varies with the parameters:

* target: ``curve_l = theta_1 exp(-theta_2 x_l) + 0.2 theta_2 x_l``, ``scalar_a = 100 (theta_1^2 + 0.3 theta_2)``;
* source: ``curve_l = theta_1 exp(-0.8 theta_2 x_l) + 0.17 theta_2 x_l + 0.03``,
  ``scalar_a = 90 (theta_1^2 + 0.35 theta_2) + 4``.

``design.csv``/``simulations.csv`` hold the target runs, at which the analysis is made;
``source_design.csv``/``source_simulations.csv`` the source runs.  With ``--nested`` the source design
contains the 12 target points (and 48 of its own).  Closure pseudodata: the target model at a separate
truth point, with seeded Gaussian measurement noise.  All runs are deterministic.

Usage::

    python examples/synthetic_multifidelity/generate.py            # rewrite files next to this script
    python examples/synthetic_multifidelity/generate.py --out DIR  # write elsewhere
    python examples/synthetic_multifidelity/generate.py --out DIR --nested
"""

from __future__ import annotations

import argparse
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
N_TARGET = 12
N_SOURCE = 60
TARGET_SEED = 20261221
SOURCE_SEED = 20261222
NOISE_SEED = 31415
RELATIVE_ERROR = 0.03
ABSOLUTE_ERROR = 0.01


def target_model(theta: np.ndarray) -> np.ndarray:
    """The expensive model (the analysis's): parameters ``(n, 2)`` -> outputs ``(n, 9)``."""
    theta = np.atleast_2d(np.asarray(theta, dtype=float))
    t1, t2 = theta[:, :1], theta[:, 1:2]
    curve = t1 * np.exp(-t2 * X_GRID) + 0.2 * t2 * X_GRID
    return np.column_stack([curve, 100.0 * (theta[:, 0] ** 2 + 0.3 * theta[:, 1])])


def source_model(theta: np.ndarray) -> np.ndarray:
    """The cheap, biased approximation: parameters ``(n, 2)`` -> outputs ``(n, 9)``."""
    theta = np.atleast_2d(np.asarray(theta, dtype=float))
    t1, t2 = theta[:, :1], theta[:, 1:2]
    curve = t1 * np.exp(-0.8 * t2 * X_GRID) + 0.17 * t2 * X_GRID + 0.03
    return np.column_stack([curve, 90.0 * (theta[:, 0] ** 2 + 0.35 * theta[:, 1]) + 4.0])


def latin_hypercube(n: int, seed: int) -> np.ndarray:
    lower = np.array([p[2] for p in PARAMETERS])
    upper = np.array([p[3] for p in PARAMETERS])
    unit = qmc.LatinHypercube(d=len(PARAMETERS), rng=np.random.default_rng(seed)).random(n)
    return qmc.scale(unit, lower, upper)


def designs(n_target: int = N_TARGET, n_source: int = N_SOURCE, nested: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Target and source designs; nested: the source design contains the target points."""
    target = latin_hypercube(n_target, TARGET_SEED)
    if not nested:
        return target, latin_hypercube(n_source, SOURCE_SEED)
    if n_source <= n_target:
        raise ValueError("a nested source design needs more points than the target design")
    return target, np.vstack([target, latin_hypercube(n_source - n_target, SOURCE_SEED)])


def _fmt(value: float) -> str:
    return f"{value:.10g}"


def _write_runs(out: Path, prefix: str, ids: list[str], design: np.ndarray, outputs: np.ndarray, stem: str) -> None:
    rows = ["design_id," + ",".join(p[0] for p in PARAMETERS)]
    rows += [f"{d}," + ",".join(_fmt(v) for v in point) for d, point in zip(ids, design)]
    (out / f"{prefix}design.csv").write_text("\n".join(rows) + "\n")
    rows = ["design_id,observable_id,value"]
    rows += [f"{d},{o},{_fmt(v)}" for d, y in zip(ids, outputs) for o, v in zip(OBSERVABLE_IDS, y)]
    (out / f"{prefix}{stem}.csv").write_text("\n".join(rows) + "\n")


def write_example(out: Path, n_target: int = N_TARGET, n_source: int = N_SOURCE, nested: bool = False) -> None:
    out.mkdir(parents=True, exist_ok=True)
    lines = ["schema_version: 1", "parameters:"]
    for name, label, lo, hi in PARAMETERS:
        lines += [f"  - name: {name}", f"    label: {label}", "    unit: dimensionless", "    prior:",
                  "      distribution: uniform", f"      minimum: {_fmt(lo)}", f"      maximum: {_fmt(hi)}"]
    (out / "parameters.yaml").write_text("\n".join(lines) + "\n")
    obs = ["observable_id,label,unit,group,x"]
    obs += [f"{o},Curve at x={_fmt(x)},dimensionless,curve,{_fmt(x)}" for o, x in zip(CURVE_IDS, X_GRID)]
    obs += ["scalar_a,Scalar A,arbitrary,scalar,"]
    (out / "observables.csv").write_text("\n".join(obs) + "\n")

    target, source = designs(n_target, n_source, nested)
    _write_runs(out, "", [f"t{i:03d}" for i in range(len(target))], target, target_model(target), "simulations")
    _write_runs(out, "source_", [f"s{i:03d}" for i in range(len(source))], source, source_model(source),
                "simulations")

    (out / "truth.yaml").write_text(
        "schema_version: 1\nparameters:\n" + "".join(f"  {k}: {_fmt(v)}\n" for k, v in TRUTH.items()))
    truth_output = target_model(np.array([TRUTH[p[0]] for p in PARAMETERS]))[0]
    standard_errors = RELATIVE_ERROR * np.abs(truth_output) + ABSOLUTE_ERROR
    measured = truth_output + standard_errors * np.random.default_rng(NOISE_SEED).standard_normal(len(truth_output))
    rows = ["observable_id,value,standard_error"]
    rows += [f"{o},{_fmt(v)},{_fmt(s)}" for o, v, s in zip(OBSERVABLE_IDS, measured, standard_errors)]
    (out / "measurements.csv").write_text("\n".join(rows) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--n-target", type=int, default=N_TARGET)
    parser.add_argument("--n-source", type=int, default=N_SOURCE)
    parser.add_argument("--nested", action="store_true", help="the source design contains the target points")
    args = parser.parse_args()
    write_example(args.out, args.n_target, args.n_source, args.nested)
    print(f"wrote synthetic multifidelity example to {args.out}")


if __name__ == "__main__":
    main()
