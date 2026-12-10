"""Generate the TRENTo Pb-Pb example (finite-statistics training data).

TRENTo 2.0 (with split proton/neutron Woods-Saxon densities) is run at a seeded,
space-filling design over seven parameters: the Pb proton and neutron radii and
diffusenesses (R_p, a_p, R_n, a_n) and the TRENTo parameters p, w and k.  The
inelastic nucleon-nucleon cross section (7.0 fm^2) and normalization (1) are fixed.

Observables, in multiplicity-defined centrality classes 0-10, ..., 60-70 % of each
run's own events: the mean entropy <S> and the eccentricities eps_n{2} =
sqrt(<eps_n^2>) for n = 2..5 (35 observables).  Their statistical uncertainty is
estimated by a bootstrap over events that recomputes the centrality edges in
every resample (edge fluctuations dominate the <S> uncertainty and correlate
neighbouring classes).  Written per design point: the value and its bootstrap
standard error.  The bootstrap correlation matrices of all design points are
averaged into one shared correlation matrix (simulation_correlation.csv); how
much the individual matrices differ from it is recorded in generation.json.

Closure pseudodata: a separate, larger TRENTo run at a truth point that is not a
design point, plus seeded Gaussian "measurement" noise with a relative standard
deviation of 3 % per observable.  The measurement covariance is that 3 % (diagonal)
plus the truth run's own bootstrap covariance.

Usage::

    python examples/trento_pbpb/generate.py                 # rewrite files next to this script
    python examples/trento_pbpb/generate.py --out DIR --jobs 8 --trento /path/to/trento
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import qmc

# name, label, unit, prior minimum, prior maximum, TRENTo option
PARAMETERS = [
    ("R_p", "Pb proton radius R_p", "fm", 6.4, 6.9, "--pb-proton-radius"),
    ("a_p", "Pb proton diffuseness a_p", "fm", 0.40, 0.55, "--pb-proton-diffuseness"),
    ("R_n", "Pb neutron radius R_n", "fm", 6.4, 7.2, "--pb-neutron-radius"),
    ("a_n", "Pb neutron diffuseness a_n", "fm", 0.45, 0.70, "--pb-neutron-diffuseness"),
    ("p", "Reduced thickness p", "dimensionless", -1.0, 1.0, "--reduced-thickness"),
    ("w", "Nucleon width w", "fm", 0.4, 1.0, "--nucleon-width"),
    ("k", "Fluctuation shape k", "dimensionless", 0.5, 2.0, "--fluctuation"),
]
FIXED_OPTIONS = {
    "--cross-section": "7.0",
    "--normalization": "1.0",
    "--nucleon-min-dist": "0",
    "--constit-number": "1",
    "--b-min": "0",
    "--grid-max": "10.0",
    "--grid-step": "0.2",
}
TRUTH = {"R_p": 6.68, "a_p": 0.447, "R_n": 6.69, "a_n": 0.56, "p": 0.0, "w": 0.6, "k": 1.2}

CENTRALITY_BINS = [(0, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 60), (60, 70)]
# group, TRENTo output column, label template, unit
QUANTITIES = [
    ("mean_S", 3, "⟨S⟩", "TRENTo entropy units"),
    ("eps2", 4, "ε2{2}", "dimensionless"),
    ("eps3", 5, "ε3{2}", "dimensionless"),
    ("eps4", 6, "ε4{2}", "dimensionless"),
    ("eps5", 7, "ε5{2}", "dimensionless"),
]
OBSERVABLE_IDS = [f"{g}_{lo:02d}_{hi:02d}" for g, *_ in QUANTITIES for lo, hi in CENTRALITY_BINS]

N_DESIGN = 200
EVENTS_PER_POINT = 10_000
TRUTH_EVENTS = 200_000
CHUNK_EVENTS = 10_000
BOOTSTRAP_SAMPLES = 400
DESIGN_SEED = 7177
EVENT_SEED = 914
NOISE_SEED = 2718
MEASUREMENT_RELATIVE_ERROR = 0.03
EXPECTED_VERSION = "trento 2.0"


# --------------------------------------------------------------------------- TRENTo


def _seed(*key: int) -> int:
    """A TRENTo seed (positive 31-bit int) from the named stream ``key``."""
    return int(np.random.SeedSequence(EVENT_SEED, spawn_key=key).generate_state(1)[0] % (2**31 - 1)) + 1


def trento_command(trento: str, theta: dict[str, float], n_events: int, seed: int) -> list[str]:
    command = [trento, "Pb", "Pb", str(n_events), "--random-seed", str(seed)]
    for key, value in FIXED_OPTIONS.items():
        command += [key, value]
    for name, *_, option in PARAMETERS:
        command += [option, format(theta[name], ".10g")]
    return command


def run_trento(trento: str, theta: dict[str, float], n_events: int, seed: int) -> np.ndarray:
    """Event table (n_events, 8): event, b, npart, mult, e2, e3, e4, e5.

    TRENTo caches the partonic cross section fitted to sigma_NN in
    $XDG_DATA_HOME/trento/cross_section.cache, rounded to 7 significant digits.  A run
    that reads the rounded value generates different events from one that computes it,
    so a shared cache breaks seed reproducibility (and parallel runs append to one file).
    Every run therefore gets its own empty data directory and computes the value afresh.
    """
    command = trento_command(trento, theta, n_events, seed)
    with tempfile.TemporaryDirectory(prefix="trento-xdg-") as data_home:
        env = {**os.environ, "XDG_DATA_HOME": data_home}
        result = subprocess.run(command, capture_output=True, text=True, check=False, env=env)
    if result.returncode != 0:
        raise RuntimeError(f"TRENTo failed ({result.returncode}): {' '.join(command)}\n{result.stderr}")
    events = np.loadtxt(io.StringIO(result.stdout), ndmin=2)
    if events.shape != (n_events, 8):
        raise RuntimeError(f"TRENTo returned shape {events.shape}, expected {(n_events, 8)}: {' '.join(command)}")
    return events


# --------------------------------------------------------------------------- observables


def observables(events: np.ndarray) -> np.ndarray:
    """The 35 observables (OBSERVABLE_IDS order) from an event table."""
    mult = events[:, 3]
    n = len(mult)
    order = np.argsort(-mult, kind="stable")  # most central (highest entropy) first
    values = []
    for _, column, *_ in QUANTITIES:
        x = events[:, column]
        for lo, hi in CENTRALITY_BINS:
            selected = x[order[lo * n // 100 : hi * n // 100]]
            values.append(selected.mean() if column == 3 else np.sqrt(np.mean(selected**2)))
    return np.array(values)


def bootstrap(events: np.ndarray, seed: int, n_samples: int = BOOTSTRAP_SAMPLES) -> np.ndarray:
    """Bootstrap replicates (n_samples, 35); centrality edges are recomputed in every replicate."""
    rng = np.random.default_rng(seed)
    n = len(events)
    return np.array([observables(events[rng.integers(0, n, n)]) for _ in range(n_samples)])


def summarize(events: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    replicates = bootstrap(events, seed)
    return {"value": observables(events), "cov": np.cov(replicates, rowvar=False)}


def simulate_design_point(task):
    trento, index, theta = task
    start = time.perf_counter()
    events = run_trento(trento, theta, EVENTS_PER_POINT, _seed(0, index))
    summary = summarize(events, _seed(2, index))
    summary["seconds"] = time.perf_counter() - start
    return summary


def simulate_truth_chunk(task):
    trento, chunk = task
    return run_trento(trento, TRUTH, CHUNK_EVENTS, _seed(1, chunk))


# --------------------------------------------------------------------------- design


def design_points(n: int = N_DESIGN, seed: int = DESIGN_SEED) -> np.ndarray:
    sampler = qmc.LatinHypercube(d=len(PARAMETERS), optimization="random-cd", rng=np.random.default_rng(seed))
    lower = [p[3] for p in PARAMETERS]
    upper = [p[4] for p in PARAMETERS]
    return qmc.scale(sampler.random(n), lower, upper)


def _correlation(cov: np.ndarray) -> np.ndarray:
    sd = np.sqrt(np.diag(cov))
    return cov / np.outer(sd, sd)


def _fmt(value: float) -> str:
    return format(float(value), ".10g")


# --------------------------------------------------------------------------- writing


def check_trento(trento: str) -> dict[str, str]:
    version = subprocess.run([trento, "--version"], capture_output=True, text=True, check=True).stdout.strip()
    if version != EXPECTED_VERSION:
        raise SystemExit(f"{trento}: expected '{EXPECTED_VERSION}', found '{version}'")
    help_text = subprocess.run([trento, "--help"], capture_output=True, text=True, check=True).stdout
    if "--pb-proton-radius" not in help_text:
        raise SystemExit(f"{trento} does not support split proton/neutron Woods-Saxon densities")
    digest = hashlib.sha256(Path(trento).read_bytes()).hexdigest()
    # Only the executable name is recorded: the full path is machine-specific.
    return {"executable": Path(trento).name, "version": version, "sha256": digest}


def write_example(out: Path, trento: str, jobs: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    binary = check_trento(trento)
    names = [p[0] for p in PARAMETERS]
    design = design_points()
    ids = [f"d{i:03d}" for i in range(N_DESIGN)]
    thetas = [dict(zip(names, point)) for point in design]

    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        points = list(pool.map(simulate_design_point, [(trento, i, t) for i, t in enumerate(thetas)]))
        n_chunks = TRUTH_EVENTS // CHUNK_EVENTS
        chunks = list(pool.map(simulate_truth_chunk, [(trento, c) for c in range(n_chunks)]))
    truth = summarize(np.vstack(chunks), _seed(3))
    wall = time.perf_counter() - start

    # Shared correlation: mean of the per-point bootstrap correlation matrices (a convex
    # combination of correlation matrices, so itself a valid correlation matrix).
    correlations = np.array([_correlation(p["cov"]) for p in points])
    shared = correlations.mean(axis=0)
    deviation = np.abs(correlations - shared).max(axis=(1, 2))
    truth_corr = _correlation(truth["cov"])

    lines = ["schema_version: 1", "parameters:"]
    for name, label, unit, lo, hi, _ in PARAMETERS:
        lines += [
            f"  - name: {name}",
            f"    label: {label}",
            f"    unit: {unit}",
            "    prior:",
            "      distribution: uniform",
            f"      minimum: {_fmt(lo)}",
            f"      maximum: {_fmt(hi)}",
        ]
    (out / "parameters.yaml").write_text("\n".join(lines) + "\n")

    rows = ["observable_id,label,unit,group,centrality_min,centrality_max"]
    for group, _, label, unit in QUANTITIES:
        rows += [f"{group}_{lo:02d}_{hi:02d},{label} {lo}-{hi}%,{unit},{group},{lo},{hi}" for lo, hi in CENTRALITY_BINS]
    (out / "observables.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    rows = ["design_id," + ",".join(names)]
    rows += [f"{d}," + ",".join(_fmt(v) for v in point) for d, point in zip(ids, design)]
    (out / "design.csv").write_text("\n".join(rows) + "\n")

    rows = ["design_id,observable_id,value,standard_error"]
    for d, point in zip(ids, points):
        se = np.sqrt(np.diag(point["cov"]))
        rows += [f"{d},{o},{_fmt(v)},{_fmt(s)}" for o, v, s in zip(OBSERVABLE_IDS, point["value"], se)]
    (out / "simulations.csv").write_text("\n".join(rows) + "\n")

    rows = ["observable_id_i,observable_id_j,correlation"]
    rows += [f"{a},{b},{_fmt(shared[i, j])}" for i, a in enumerate(OBSERVABLE_IDS) for j, b in enumerate(OBSERVABLE_IDS)]
    (out / "simulation_correlation.csv").write_text("\n".join(rows) + "\n")

    (out / "truth.yaml").write_text(
        "schema_version: 1\nparameters:\n" + "".join(f"  {k}: {_fmt(v)}\n" for k, v in TRUTH.items())
    )

    # Pseudodata: the truth run (its statistical noise is already realized in its values) plus an
    # independent 3 % measurement error; the covariance contains both.
    relative = MEASUREMENT_RELATIVE_ERROR * np.abs(truth["value"])
    covariance = truth["cov"] + np.diag(relative**2)
    covariance = 0.5 * (covariance + covariance.T)
    measured = truth["value"] + relative * np.random.default_rng(NOISE_SEED).standard_normal(len(relative))
    rows = ["observable_id,value"] + [f"{o},{_fmt(v)}" for o, v in zip(OBSERVABLE_IDS, measured)]
    (out / "measurements.csv").write_text("\n".join(rows) + "\n")
    rows = ["observable_id_i,observable_id_j,covariance"]
    rows += [
        f"{a},{b},{_fmt(covariance[i, j])}" for i, a in enumerate(OBSERVABLE_IDS) for j, b in enumerate(OBSERVABLE_IDS)
    ]
    (out / "measurement_covariance.csv").write_text("\n".join(rows) + "\n")

    se_rel = np.array([np.sqrt(np.diag(p["cov"])) / np.abs(p["value"]) for p in points])
    off = ~np.eye(len(OBSERVABLE_IDS), dtype=bool)
    meta = {
        "description": "TRENTo Pb-Pb example; see generate.py and README.md",
        "trento": binary,
        "projectiles": ["Pb", "Pb"],
        "fixed_options": FIXED_OPTIONS,
        "parameter_options": {p[0]: p[5] for p in PARAMETERS},
        "design": {"points": N_DESIGN, "method": "Latin hypercube, random-cd optimization", "seed": DESIGN_SEED},
        "events_per_design_point": EVENTS_PER_POINT,
        "truth_events": TRUTH_EVENTS,
        "truth_chunks": f"{TRUTH_EVENTS // CHUNK_EVENTS} x {CHUNK_EVENTS} events",
        "seeds": {
            "event_seed": EVENT_SEED,
            "streams": "TRENTo --random-seed from SeedSequence(event_seed, spawn_key): (0, i) design point i, "
            "(1, c) truth chunk c; bootstrap rng (2, i) design point i, (3,) truth",
            "measurement_noise_seed": NOISE_SEED,
        },
        "cross_section_cache": "isolated per TRENTo run (fresh XDG_DATA_HOME): the partonic cross section is "
        "always computed, never read back rounded from a shared cache, so runs are seed-reproducible",
        "centrality": "classes of each run's own events ordered by entropy (mult); class [lo, hi) % = events "
        "with rank in [lo*N//100, hi*N//100)",
        "statistical_uncertainty": {
            "method": f"bootstrap over events, {BOOTSTRAP_SAMPLES} replicates, centrality edges recomputed per replicate",
            "relative_standard_error_range": [float(se_rel.min()), float(se_rel.max())],
            "relative_standard_error_median_by_observable": dict(
                zip(OBSERVABLE_IDS, np.round(np.median(se_rel, axis=0), 5).tolist())
            ),
            "shared_correlation": "mean of the per-design-point bootstrap correlation matrices",
            "shared_correlation_max_abs_offdiagonal": float(np.abs(shared[off]).max()),
            "per_point_max_abs_deviation_from_shared": {
                "median": float(np.median(deviation)),
                "max": float(deviation.max()),
                "note": "includes bootstrap sampling noise of each correlation estimate (~1/sqrt(replicates) = "
                f"{1 / np.sqrt(BOOTSTRAP_SAMPLES):.3f} per entry)",
            },
            "truth_run_max_abs_deviation_from_shared": float(np.abs(truth_corr - shared).max()),
        },
        "measurement": {
            "relative_error": MEASUREMENT_RELATIVE_ERROR,
            "covariance": "diag((0.03 * truth-run value)^2) + truth-run bootstrap covariance",
        },
        "wall_seconds": round(wall, 1),
        "cpu_seconds_design_points": round(sum(p["seconds"] for p in points), 1),
        "jobs": jobs,
        "generated_with": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": __import__("scipy").__version__,
        },
    }
    (out / "generation.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--trento", default=os.environ.get("TRENTO") or shutil.which("trento"))
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args()
    if not args.trento:
        sys.exit("TRENTo executable not found: pass --trento or set TRENTO")
    write_example(args.out, args.trento, args.jobs)
    print(f"wrote TRENTo example to {args.out}")


if __name__ == "__main__":
    main()
