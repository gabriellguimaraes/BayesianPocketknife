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

With ``--replicates R`` (and ``--out``) every run is instead the mean of R banks of a finite-statistics
model with common random numbers: within bank b one realization xi_b drives the noise at every run of
that fidelity (a smooth factor, ``noise_factor``), plus a private part.  The banks go to
``simulation_replicates.h5`` and ``source_simulation_replicates.h5`` (training_noise
``design_correlated_standard_errors``).  With ``--shared`` the two fidelities share their random numbers
(bank b's xi_b is the same at both, with correlated but different noise directions).

Usage::

    python examples/synthetic_multifidelity/generate.py            # rewrite files next to this script
    python examples/synthetic_multifidelity/generate.py --out DIR  # write elsewhere
    python examples/synthetic_multifidelity/generate.py --out DIR --nested
    python examples/synthetic_multifidelity/generate.py --out DIR --replicates 20 [--shared]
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
N_TARGET = 12
N_SOURCE = 60
TARGET_SEED = 20261221
SOURCE_SEED = 20261222
NOISE_SEED = 31415
RELATIVE_ERROR = 0.03
ABSOLUTE_ERROR = 0.01
# Banks (--replicates): noise of the mean over banks as a fraction of the measurement standard error at the
# same point, per fidelity; rank of the common-random-number factor; the shared part's share of the variance
# and the private part's correlation between observables.
TARGET_NOISE_FRACTION = 0.6
SOURCE_NOISE_FRACTION = 0.6
RANK = 6
SHARED_FRACTION = 0.95
PRIVATE_CORRELATION = 0.5
DIRECTION_SEED = 161
BANK_SEED = 2718


def directions(fidelity: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The noise factor's directions (m, RANK) at one fidelity; the source's are the target's, perturbed."""
    m = len(OBSERVABLE_IDS)
    rng = np.random.default_rng(DIRECTION_SEED)
    common = rng.standard_normal(RANK)  # shared by all observables: correlated between observables
    target = (common + 0.8 * rng.standard_normal((m, RANK)), 0.8 * rng.standard_normal((m, RANK)),
              0.8 * rng.standard_normal((m, RANK)))
    if fidelity == "target":
        return target
    rng = np.random.default_rng(DIRECTION_SEED + 1)
    return tuple(d + 0.5 * rng.standard_normal(d.shape) for d in target)


def noise_factor(theta: np.ndarray, fidelity: str) -> np.ndarray:
    """Common-random-number factor F (n, m, RANK) of the mean over banks at one fidelity: its noise is F xi."""
    theta = np.atleast_2d(np.asarray(theta, dtype=float))
    A, B, C = directions(fidelity)
    u = A[None] + theta[:, :1, None] * B[None] + 0.5 * theta[:, 1:2, None] * C[None]
    u /= np.linalg.norm(u, axis=2, keepdims=True)
    model, fraction = ((target_model, TARGET_NOISE_FRACTION) if fidelity == "target"
                       else (source_model, SOURCE_NOISE_FRACTION))
    sigma = fraction * (RELATIVE_ERROR * np.abs(model(theta)) + ABSOLUTE_ERROR)
    return sigma[:, :, None] * u


def simulate_banks(design: np.ndarray, fidelity: str, n_banks: int, xi: np.ndarray, seed: int) -> np.ndarray:
    """R banks at ``design``, (n, m, R): bank b's common random numbers xi[b] (R, RANK) plus a private part."""
    factor = noise_factor(design, fidelity)
    sigma = np.linalg.norm(factor, axis=2)
    n, m, _ = factor.shape
    L = np.linalg.cholesky(np.full((m, m), PRIVATE_CORRELATION) + (1 - PRIVATE_CORRELATION) * np.eye(m))
    eta = np.random.default_rng(seed).standard_normal((n_banks, n, m)) @ L.T
    noise = np.sqrt(SHARED_FRACTION) * np.einsum("ilr,br->bil", factor, xi) + np.sqrt(1 - SHARED_FRACTION) * sigma * eta
    model = target_model if fidelity == "target" else source_model
    return np.moveaxis(model(design) + np.sqrt(n_banks) * noise, 0, 2)


def bank_random_numbers(n_banks: int, shared: bool) -> tuple[np.ndarray, np.ndarray]:
    """The banks' common random numbers (target, source), each (R, RANK); the same with ``shared``."""
    rng = np.random.default_rng(BANK_SEED)
    target = rng.standard_normal((n_banks, RANK))
    return target, (target if shared else rng.standard_normal((n_banks, RANK)))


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


def _write_runs(out: Path, prefix: str, ids: list[str], design: np.ndarray, outputs: np.ndarray, stem: str,
                exact: bool = False) -> None:
    rows = ["design_id," + ",".join(p[0] for p in PARAMETERS)]
    rows += [f"{d}," + ",".join(_fmt(v) for v in point) for d, point in zip(ids, design)]
    (out / f"{prefix}design.csv").write_text("\n".join(rows) + "\n")
    rows = ["design_id,observable_id,value"]
    text = (lambda v: repr(float(v))) if exact else _fmt  # exact: the mean of the banks, as BPK recomputes it
    rows += [f"{d},{o},{text(v)}" for d, y in zip(ids, outputs) for o, v in zip(OBSERVABLE_IDS, y)]
    (out / f"{prefix}{stem}.csv").write_text("\n".join(rows) + "\n")


def _write_banks(path: Path, ids: list[str], banks: np.ndarray) -> None:
    with h5py.File(path, "w", track_order=True) as handle:
        handle.create_dataset("design_id", data=np.array(ids, dtype=object), dtype=h5py.string_dtype(), track_times=False)
        handle.create_dataset("observable_id", data=np.array(OBSERVABLE_IDS, dtype=object), dtype=h5py.string_dtype(),
                              track_times=False)
        handle.create_dataset("replicates", data=banks, track_times=False)
        handle.attrs["kind"] = "banks"


def write_example(out: Path, n_target: int = N_TARGET, n_source: int = N_SOURCE, nested: bool = False,
                  replicates: int | None = None, shared: bool = False) -> None:
    here = Path(__file__).resolve().parent
    if out.resolve() == here:
        for option, given in (("--n-target", n_target != N_TARGET), ("--n-source", n_source != N_SOURCE),
                              ("--nested", nested), ("--replicates", replicates is not None)):
            if given:
                raise SystemExit(f"{option} writes a different example: give --out DIR")
    if shared and replicates is None:
        raise SystemExit("--shared applies to --replicates")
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
    target_ids, source_ids = [f"t{i:03d}" for i in range(len(target))], [f"s{i:03d}" for i in range(len(source))]
    if replicates is None:
        _write_runs(out, "", target_ids, target, target_model(target), "simulations")
        _write_runs(out, "source_", source_ids, source, source_model(source), "simulations")
        if not (out / "config.yaml").exists():  # an edited configuration there is kept
            shutil.copyfile(here / "config.yaml", out / "config.yaml")
    else:
        xi_target, xi_source = bank_random_numbers(replicates, shared)
        target_banks = simulate_banks(target, "target", replicates, xi_target, BANK_SEED + 1)
        source_banks = simulate_banks(source, "source", replicates, xi_source, BANK_SEED + 2)
        _write_runs(out, "", target_ids, target, target_banks.mean(axis=2), "simulations", exact=True)
        _write_runs(out, "source_", source_ids, source, source_banks.mean(axis=2), "simulations", exact=True)
        _write_banks(out / "simulation_replicates.h5", target_ids, target_banks)
        _write_banks(out / "source_simulation_replicates.h5", source_ids, source_banks)
        config = yaml.safe_load((here / "config.yaml").read_text())
        config["run"]["name"] = "synthetic_multifidelity_crn" + ("_shared" if shared else "")
        config["inputs"]["simulation_replicates"] = "simulation_replicates.h5"
        config["inputs"]["source_simulation_replicates"] = "source_simulation_replicates.h5"
        config["emulator"]["settings"]["training_noise"] = "design_correlated_standard_errors"
        (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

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
    parser.add_argument("--n-target", type=int, default=N_TARGET, help="target runs (needs --out)")
    parser.add_argument("--n-source", type=int, default=N_SOURCE, help="source runs (needs --out)")
    parser.add_argument("--nested", action="store_true", help="the source design contains the target points (needs --out)")
    parser.add_argument("--replicates", type=int, default=None,
                        help="write R banks per fidelity with common random numbers (needs --out)")
    parser.add_argument("--shared", action="store_true", help="the two fidelities' banks share random numbers")
    args = parser.parse_args()
    write_example(args.out, args.n_target, args.n_source, args.nested, args.replicates, args.shared)
    print(f"wrote synthetic multifidelity example to {args.out}")


if __name__ == "__main__":
    main()
