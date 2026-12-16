"""Generate the synthetic common-random-numbers (CRN) example.

The toy simulator of ``examples/synthetic`` (two parameters, nine observables), but its
training outputs are noisy, as from a finite number of simulated events, and every design
point is simulated with the *same* random numbers. Their noise is therefore correlated
between design points, not only between observables:

    simulated_l(theta) = f_l(theta) + sigma_l(theta) u_l(theta) . xi,    xi ~ N(0, I_r)

``xi`` is drawn once and shared by all design points. ``u_l(theta)`` is a unit vector that
changes smoothly with theta, so the noise of two design points is strongly correlated when
they are close and less so when they are far apart; ``sigma_l(theta)`` is the standard error.
The noise covariance of values (i, l) and (j, q) is F_il . F_jq with F_il = sigma_l u_l at
design point i: ``simulation_correlation.h5`` holds this factor.

Closure pseudodata: f evaluated at a separate truth point (never part of the design), with
seeded Gaussian measurement noise; the measured data carry no simulation noise.

Usage::

    python examples/synthetic_crn/generate.py            # rewrite files next to this script
    python examples/synthetic_crn/generate.py --out DIR  # write elsewhere
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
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
N_DESIGN = 40
DESIGN_SEED = 20261216
DIRECTION_SEED = 161
SIMULATION_SEED = 2718
NOISE_SEED = 31416
RANK = 6
RELATIVE_ERROR = 0.03
ABSOLUTE_ERROR = 0.01
#: Simulation standard error as a fraction of the measurement standard error at the same point.
SIMULATION_ERROR_FRACTION = 0.6


def simulator(theta: np.ndarray) -> np.ndarray:
    """Noise-free toy model: parameters ``(n, 2)`` -> outputs ``(n, 9)`` in OBSERVABLE_IDS order."""
    theta = np.atleast_2d(np.asarray(theta, dtype=float))
    t1, t2 = theta[:, :1], theta[:, 1:2]
    curve = t1 * np.exp(-t2 * X_GRID) + 0.2 * t2 * X_GRID
    scalar = 100.0 * (theta[:, 0] ** 2 + 0.3 * theta[:, 1])
    return np.column_stack([curve, scalar])


def measurement_sd(output: np.ndarray) -> np.ndarray:
    return RELATIVE_ERROR * np.abs(output) + ABSOLUTE_ERROR


def _directions(seed: int = DIRECTION_SEED) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fixed vectors (m, r) defining u_l(theta) = normalize(A_l + theta_1 B_l + theta_2 C_l / 2)."""
    rng = np.random.default_rng(seed)
    m = len(OBSERVABLE_IDS)
    common = rng.standard_normal(RANK)  # shared by all observables: correlated between observables
    A = common + 0.8 * rng.standard_normal((m, RANK))
    B = 0.8 * rng.standard_normal((m, RANK))
    C = 0.8 * rng.standard_normal((m, RANK))
    return A, B, C


def noise_factor(theta: np.ndarray) -> np.ndarray:
    """Noise factor F (n, m, r) at parameter points ``(n, 2)``: noise = F . xi with xi ~ N(0, I_r)."""
    theta = np.atleast_2d(np.asarray(theta, dtype=float))
    A, B, C = _directions()
    u = A[None] + theta[:, :1, None] * B[None] + 0.5 * theta[:, 1:2, None] * C[None]
    u /= np.linalg.norm(u, axis=2, keepdims=True)
    sigma = SIMULATION_ERROR_FRACTION * measurement_sd(simulator(theta))
    return sigma[:, :, None] * u


def design_points(n: int = N_DESIGN, seed: int = DESIGN_SEED) -> np.ndarray:
    lower = np.array([p[2] for p in PARAMETERS])
    upper = np.array([p[3] for p in PARAMETERS])
    unit = qmc.LatinHypercube(d=len(PARAMETERS), rng=np.random.default_rng(seed)).random(n)
    return qmc.scale(unit, lower, upper)


def simulate(design: np.ndarray, seed: int = SIMULATION_SEED) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Noisy outputs, standard errors and noise factor at ``design``, with common random numbers."""
    factor = noise_factor(design)
    xi = np.random.default_rng(seed).standard_normal(RANK)  # shared by every design point
    return simulator(design) + factor @ xi, np.linalg.norm(factor, axis=2), factor


def _fmt(value: float) -> str:
    return format(float(value), ".10g")


def write_example(out: Path, n_design: int = N_DESIGN) -> None:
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

    outputs, errors, factor = simulate(design)
    rows = ["design_id,observable_id,value,standard_error"]
    rows += [
        f"{d},{o},{_fmt(v)},{_fmt(s)}"
        for d, y, e in zip(ids, outputs, errors)
        for o, v, s in zip(OBSERVABLE_IDS, y, e)
    ]
    (out / "simulations.csv").write_text("\n".join(rows) + "\n")
    with h5py.File(out / "simulation_correlation.h5", "w", track_order=True) as handle:
        handle.create_dataset("design_id", data=np.array(ids, dtype=object), dtype=h5py.string_dtype(),
                              track_times=False)
        handle.create_dataset("observable_id", data=np.array(OBSERVABLE_IDS, dtype=object),
                              dtype=h5py.string_dtype(), track_times=False)
        handle.create_dataset("factor", data=factor, track_times=False)

    (out / "truth.yaml").write_text(
        "schema_version: 1\nparameters:\n" + "".join(f"  {k}: {_fmt(v)}\n" for k, v in TRUTH.items())
    )
    truth_output = simulator(np.array([TRUTH[p[0]] for p in PARAMETERS]))[0]
    standard_errors = measurement_sd(truth_output)
    rng = np.random.default_rng(NOISE_SEED)
    measured = truth_output + standard_errors * rng.standard_normal(len(truth_output))
    rows = ["observable_id,value,standard_error"]
    rows += [f"{o},{_fmt(v)},{_fmt(s)}" for o, v, s in zip(OBSERVABLE_IDS, measured, standard_errors)]
    (out / "measurements.csv").write_text("\n".join(rows) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--n-design", type=int, default=N_DESIGN)
    args = parser.parse_args()
    write_example(args.out, args.n_design)
    print(f"wrote synthetic CRN example to {args.out}")


if __name__ == "__main__":
    main()
