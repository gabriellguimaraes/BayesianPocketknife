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

With ``--replicates R`` the example is written as R banks instead, for
``inputs.simulation_replicates``: bank b has the noise

    sqrt(R) [sqrt(rho) sigma_l u_l . xi_b + sqrt(1 - rho) sigma_l eta_bil],

with xi_b shared by every design point of bank b (common random numbers), and eta a private
part, independent between design points and correlated 0.5 between the observables of one
point, carrying 1 - rho = 5% of the variance. The value is the mean over banks, whose noise has
the size of the default example's; ``simulations.csv`` has no standard errors, and
``simulation_replicates.h5`` holds the banks (kind ``banks``).

Usage::

    python examples/synthetic_crn/generate.py            # rewrite files next to this script
    python examples/synthetic_crn/generate.py --out DIR  # write elsewhere
    python examples/synthetic_crn/generate.py --out DIR --replicates 120   # banks
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import h5py
import numpy as np
import yaml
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
REPLICATE_SEED = 5772
REPLICATE_SHARED_FRACTION = 0.95  # rho: the part of the bank noise shared between design points
PRIVATE_CORRELATION = 0.5  # between the observables of one design point, for the private part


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


def _private_cholesky() -> np.ndarray:
    m = len(OBSERVABLE_IDS)
    return np.linalg.cholesky(np.full((m, m), PRIVATE_CORRELATION) + (1 - PRIVATE_CORRELATION) * np.eye(m))


def simulate_replicates(design: np.ndarray, n_replicates: int, seed: int = REPLICATE_SEED) -> np.ndarray:
    """R banks at ``design``, (n, m, R): common random numbers within each bank plus a private part."""
    rho, factor = REPLICATE_SHARED_FRACTION, noise_factor(design)
    sigma = np.linalg.norm(factor, axis=2)
    n, m, r = factor.shape
    rng = np.random.default_rng(seed)
    xi = rng.standard_normal((n_replicates, r))
    eta = rng.standard_normal((n_replicates, n, m)) @ _private_cholesky().T
    noise = np.sqrt(rho) * np.einsum("ilr,br->bil", factor, xi) + np.sqrt(1 - rho) * sigma * eta
    return np.moveaxis(simulator(design) + np.sqrt(n_replicates) * noise, 0, 2)


def replicate_mean_noise_factor(design: np.ndarray) -> np.ndarray:
    """Exact noise factor of the mean over banks, (n, m, r + n m): shared part, then the private part
    (one block of columns per design point)."""
    rho, factor = REPLICATE_SHARED_FRACTION, noise_factor(design)
    sigma = np.linalg.norm(factor, axis=2)
    n, m, _ = factor.shape
    private = np.zeros((n, m, n * m))
    for i in range(n):
        private[i, :, i * m:(i + 1) * m] = np.sqrt(1 - rho) * sigma[i][:, None] * _private_cholesky()
    return np.concatenate([np.sqrt(rho) * factor, private], axis=2)


def _fmt(value: float) -> str:
    return format(float(value), ".10g")


def write_example(out: Path, n_design: int = N_DESIGN, replicates: int | None = None) -> None:
    here = Path(__file__).resolve().parent
    if out.resolve() == here:
        for option, given in (("--n-design", n_design != N_DESIGN), ("--replicates", replicates is not None)):
            if given:
                raise SystemExit(f"{option} writes a different example: give --out DIR")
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

    if replicates is None:
        outputs, errors, factor = simulate(design)
        rows = ["design_id,observable_id,value,standard_error"]
        rows += [
            f"{d},{o},{_fmt(v)},{_fmt(s)}"
            for d, y, e in zip(ids, outputs, errors)
            for o, v, s in zip(OBSERVABLE_IDS, y, e)
        ]
        cube, name, cube_name = factor, "simulation_correlation.h5", "factor"
        if not (out / "config.yaml").exists():  # an edited configuration there is kept
            shutil.copyfile(here / "config.yaml", out / "config.yaml")
    else:
        banks = simulate_replicates(design, replicates)
        rows = ["design_id,observable_id,value"]
        rows += [f"{d},{o},{float(v)!r}" for d, y in zip(ids, banks.mean(axis=2)) for o, v in zip(OBSERVABLE_IDS, y)]
        cube, name, cube_name = banks, "simulation_replicates.h5", "replicates"
        config = yaml.safe_load((here / "config.yaml").read_text())
        config["run"]["name"] = "synthetic_crn_replicates"
        # Whatever noise treatment the configuration next to this script was edited to.
        config["inputs"].pop("simulation_correlation", None)
        config["inputs"]["simulation_replicates"] = name
        config["emulator"]["settings"]["training_noise"] = "design_correlated_standard_errors"
        (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (out / "simulations.csv").write_text("\n".join(rows) + "\n")
    with h5py.File(out / name, "w", track_order=True) as handle:
        handle.create_dataset("design_id", data=np.array(ids, dtype=object), dtype=h5py.string_dtype(),
                              track_times=False)
        handle.create_dataset("observable_id", data=np.array(OBSERVABLE_IDS, dtype=object),
                              dtype=h5py.string_dtype(), track_times=False)
        handle.create_dataset(cube_name, data=cube, track_times=False)
        if replicates is not None:
            handle.attrs["kind"] = "banks"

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
    parser.add_argument("--n-design", type=int, default=N_DESIGN, help="design points (needs --out)")
    parser.add_argument("--replicates", type=int, default=None,
                        help="write R banks for inputs.simulation_replicates (needs --out)")
    args = parser.parse_args()
    write_example(args.out, args.n_design, args.replicates)
    print(f"wrote synthetic CRN example to {args.out}")


if __name__ == "__main__":
    main()
