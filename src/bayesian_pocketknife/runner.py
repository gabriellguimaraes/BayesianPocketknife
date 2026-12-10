"""Run orchestration: input checks, run directory, provenance, stages and outputs.

Each run gets a new directory ``<output_root>/<run.name>/<UTC timestamp>``; a
completed run is never overwritten.  Inputs are copied into the run, and
``config/resolved.yaml`` points at those copies, so ``bpk run
<run>/config/resolved.yaml`` repeats the analysis from the archived inputs.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import shutil
import subprocess
import sys
import time
import traceback
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from ._yaml import dump_yaml
from .config import Config, load_config
from .data import Dataset, load_dataset
from .emulator import PCAGPEmulator, output_scale_for
from .errors import ConfigError, PocketknifeWarning, SamplerCheckError
from .inference import EmceeResult, OptimizedStart, minimum_walkers, run_emcee, truth_credible_level
from .likelihood import Problem
from .priors import Prior
from .predictive import PosteriorPredictive, posterior_predictive
from .validation import (
    ValidationResult,
    check_cross_validation_feasible,
    check_holdout_feasible,
    cross_validate,
    design_coverage,
    holdout_size,
    posterior_coverage,
    validate_holdout,
)

logger = logging.getLogger("bayesian_pocketknife")

#: Named, fixed child streams of ``SeedSequence(run.seed)``; indices must never change.
SEED_STREAMS = {
    "emulator_validation": 0,
    "emulator_final": 1,
    "walkers": 2,
    "emcee": 3,
    "predictive": 4,
    "coverage": 5,
    "closure": 6,
    "cross_validation": 7,
    "sensitivity": 8,
}
PACKAGES = ["numpy", "scipy", "pandas", "scikit-learn", "emcee", "h5py", "PyYAML", "pydantic",
            "matplotlib", "corner", "joblib", "SALib"]
_IGNORED_WARNINGS = (DeprecationWarning, PendingDeprecationWarning)


def derive_seeds(run_seed: int) -> dict[str, int]:
    """Integer seeds for each named purpose, derived from ``run.seed``."""
    return {
        name: int(np.random.SeedSequence(run_seed, spawn_key=(index,)).generate_state(1)[0])
        for name, index in SEED_STREAMS.items()
    }


def preflight(config: Config, dataset: Dataset, cross_validation: bool = True) -> dict[str, Any]:
    """Cross-check configuration and data before any fitting.

    ``cross_validation=False`` skips the cross-validation feasibility check (for commands that do
    not cross-validate, such as ``bpk sensitivity --run``).
    """
    settings = config.emulator.settings
    check_holdout_feasible(dataset.n_design, dataset.n_observable, config.validation.fraction,
                           settings.pca_components)
    cv_folds = config.validation.cross_validation_folds if cross_validation else None
    cv_infeasible = False
    try:
        check_cross_validation_feasible(dataset.n_design, dataset.n_observable, cv_folds, settings.pca_components)
    except ConfigError as error:
        if "cross_validation_folds" in config.validation.model_fields_set:
            raise
        warnings.warn(f"cross-validation check skipped (default {cv_folds} folds are infeasible here): {error}",
                      PocketknifeWarning, stacklevel=2)
        cv_folds, cv_infeasible = None, True
    nwalkers = config.inference.settings.nwalkers
    move_types = [m.type for m in config.inference.settings.moves]
    needed = minimum_walkers(dataset.n_parameter, move_types)
    if nwalkers < needed:
        rule = ("2 x (n_parameter + 1) with DE moves" if "de" in move_types
                else "2 x n_parameter for emcee's stretch move")
        raise ConfigError(f"inference.settings.nwalkers = {nwalkers} must be at least {rule} = {needed}")
    n_test = holdout_size(dataset.n_design, config.validation.fraction)
    summary = {
        "n_parameter": dataset.n_parameter,
        "scale_parameters": {
            p.name: [term.describe() for term in p.scales] for p in dataset.parameters if p.is_scale
        },
        "n_observable": dataset.n_observable,
        "n_design": dataset.n_design,
        "n_train": dataset.n_design - n_test,
        "n_test": n_test,
        "cross_validation_folds": cv_folds,
        "cross_validation_skipped_as_infeasible": cv_infeasible,
        "pca_components": settings.pca_components,
        "training_noise": settings.training_noise,
        "output_scaling": settings.output_scaling,
        "measurement_covariance": dataset.measurement_cov_mode,
        "truth_given": dataset.truth is not None,
        "walker_initialization": config.inference.settings.initialization,
        "moves": _describe_moves([(m.type, m.weight) for m in config.inference.settings.moves]),
        "on_diagnostic_flags": config.inference.settings.on_diagnostic_flags,
    }
    if dataset.simulation_se is not None:
        # Typical simulation standard error relative to the measurement standard deviation, per observable.
        ratio = np.median(dataset.simulation_se, axis=0) / dataset.measurement_sd
        worst = int(np.argmax(ratio))
        summary["simulation_se_over_measurement_sd"] = {
            "median_over_observables": float(np.median(ratio)),
            "max": float(ratio[worst]),
            "max_observable": dataset.observable_ids[worst],
            "note": "per observable: median over design points of the simulation standard error, divided "
            "by the measurement standard deviation",
        }
    return summary


# --------------------------------------------------------------------------- warnings


def _relevant(caught) -> list[warnings.WarningMessage]:
    return [w for w in caught if not issubclass(w.category, _IGNORED_WARNINGS)]


@dataclass
class CheckResult:
    config: Config
    dataset: Dataset
    summary: dict[str, Any]
    coverage: dict[str, Any]
    warnings: list[str]


def _describe_moves(moves: list[tuple[str, float]]) -> str:
    total = sum(w for _, w in moves)
    return " + ".join(f"{t} ({w / total:.2g})" for t, w in moves) if len(moves) > 1 else moves[0][0]


def check_inputs(config_path: str | Path, output_root: str | Path | None = None) -> CheckResult:
    """Validate configuration and inputs without writing anything."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        config = load_config(config_path, output_root)
        dataset = load_dataset(config)
        summary = preflight(config, dataset)
        coverage = design_coverage(dataset, np.random.default_rng(derive_seeds(config.run.seed)["coverage"]))
    messages = list(dict.fromkeys(str(w.message) for w in _relevant(caught)))
    return CheckResult(config, dataset, summary, coverage, messages)


# --------------------------------------------------------------------------- run record


@dataclass(eq=False)
class RunRecord:
    """Everything produced by one run; returned by :func:`run_analysis`."""

    run_dir: Path
    config: Config
    dataset: Dataset
    seeds: dict[str, int]
    preflight: dict[str, Any]
    started: str
    status: str = "running"
    finished: str | None = None
    timings: dict[str, float] = field(default_factory=dict)
    warnings: list[dict[str, str]] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)
    coverage: dict[str, Any] | None = None
    validation: ValidationResult | None = None
    emulator: PCAGPEmulator | None = None
    problem: Problem | None = None
    inference: EmceeResult | None = None
    posterior_coverage: dict[str, Any] | None = None
    closure: dict[str, Any] | None = None
    predictive: PosteriorPredictive | None = None
    sensitivity: Any = None  # sensitivity.SensitivityResult
    figures: list[str] = field(default_factory=list)
    failed_stage: str | None = None
    error: str | None = None

    def add_warnings(self, stage: str, caught) -> None:
        seen = {(w["stage"], w["message"]) for w in self.warnings}
        for item in _relevant(caught):
            message = str(item.message)
            if (stage, message) in seen:
                continue
            seen.add((stage, message))
            self.warnings.append({"stage": stage, "category": item.category.__name__, "message": message})
            logger.warning("[%s] %s", stage, message)

    def write_status(self) -> None:
        status = {
            "status": self.status,
            "started": self.started,
            "finished": self.finished,
            "failed_stage": self.failed_stage,
            "error": self.error,
            "timings_seconds": self.timings,
            "n_warnings": len(self.warnings),
        }
        _write_json(self.run_dir / "status.json", status)


@contextmanager
def _stage(record: RunRecord, name: str):
    logger.info("stage: %s", name)
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            yield
        except BaseException:
            record.failed_stage = name
            raise
        finally:
            record.timings[name] = round(time.perf_counter() - start, 3)
            record.add_warnings(name, caught)


# --------------------------------------------------------------------------- provenance


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, default=str) + "\n")


def code_revision() -> dict[str, Any]:
    source = Path(__file__).resolve().parent

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-C", str(source), *args], capture_output=True, text=True, timeout=10)

    try:
        top = git("rev-parse", "--show-toplevel")
        if top.returncode != 0:
            return {"available": False, "reason": "package source is not inside a git repository"}
        head = git("rev-parse", "HEAD")
        if head.returncode != 0:
            return {"available": False, "reason": "git repository has no commits", "repository": top.stdout.strip()}
        dirty = git("status", "--porcelain", "--untracked-files=no")
        return {
            "available": True,
            "commit": head.stdout.strip(),
            "uncommitted_changes": bool(dirty.stdout.strip()),
            "repository": top.stdout.strip(),
        }
    except (OSError, subprocess.SubprocessError) as error:
        return {"available": False, "reason": f"git unavailable: {error}"}


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"bayesian-pocketknife": __version__}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def create_run_directory(base: Path) -> Path:
    """Create a new, empty run directory under ``base`` (never reuses one)."""
    base.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    candidate, counter = base / stamp, 1
    while True:
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            counter += 1
            candidate = base / f"{stamp}-{counter}"


def _archive_inputs(record: RunRecord) -> None:
    config, run_dir = record.config, record.run_dir
    (run_dir / "config").mkdir()
    (run_dir / "inputs").mkdir()
    resolved = config.resolved()
    inputs: dict[str, Any] = {}
    for role, path in config.input_paths().items():
        stored = f"{role}{path.suffix}"
        shutil.copy2(path, run_dir / "inputs" / stored)
        resolved["inputs"][role] = f"../inputs/{stored}"
        inputs[role] = {
            "original_path": str(path),
            "stored_as": f"inputs/{stored}",
            "sha256": _sha256(path),
            "bytes": path.stat().st_size,
        }
    resolved["run"]["output_root"] = str(config.output_root)
    if record.preflight and record.preflight.get("cross_validation_skipped_as_infeasible"):
        # The default check was skipped as infeasible: archive null, so that rerunning resolved.yaml
        # (where every value counts as set) skips it again instead of failing.  A caller that merely
        # does not cross-validate (bpk sensitivity) keeps the configured value.
        resolved["validation"]["cross_validation_folds"] = None
    if config.path is not None:
        shutil.copy2(config.path, run_dir / "config" / "original.yaml")
        config_info = {"original_path": str(config.path), "sha256": _sha256(config.path)}
    else:
        dump_yaml(config.model_dump(mode="json", exclude_unset=True), run_dir / "config" / "original.yaml")
        config_info = {"original_path": None, "note": "configuration given as a Python object"}
    dump_yaml(resolved, run_dir / "config" / "resolved.yaml")
    record.provenance = {
        "bayesian_pocketknife_version": __version__,
        "started": record.started,
        "command": sys.argv,
        "configuration": config_info,
        "inputs": inputs,
        "seeds": {
            "run_seed": config.run.seed,
            "validation_split_seed": config.validation.seed,
            "derived": record.seeds,
            "derivation": "numpy.random.SeedSequence(run_seed, spawn_key=(index,)).generate_state(1)[0]",
            "stream_indices": SEED_STREAMS,
        },
        "packages": package_versions(),
        "python": sys.version,
        "platform": platform.platform(),
        "code_revision": code_revision(),
    }
    _write_json(run_dir / "provenance.json", record.provenance)
    (run_dir / "data").mkdir()
    _write_json(run_dir / "data" / "ordering.json", record.dataset.ordering())
    _write_json(run_dir / "data" / "measurement_covariance_info.json", record.dataset.covariance_info)
    if record.dataset.simulation_corr_info is not None:
        _write_json(run_dir / "data" / "simulation_correlation_info.json", record.dataset.simulation_corr_info)
    record.dataset.observables.to_csv(run_dir / "data" / "observables.csv", index=False)


# --------------------------------------------------------------------------- the run


def run_analysis(
    config: str | Path | Config,
    output_root: str | Path | None = None,
    progress: bool = False,
) -> RunRecord:
    """Run the full analysis described by a configuration file (or validated ``Config``)."""
    started = _now()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if not isinstance(config, Config):
            config = load_config(config, output_root)
        elif output_root is not None:
            raise ValueError("output_root override requires a configuration path")
        dataset = load_dataset(config)
        summary = preflight(config, dataset)

    run_dir = create_run_directory(config.output_root / config.run.name)
    handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    if logger.level == logging.NOTSET or logger.level > logging.INFO:
        logger.setLevel(logging.INFO)
    record = RunRecord(run_dir=run_dir, config=config, dataset=dataset, seeds=derive_seeds(config.run.seed),
                       preflight=summary, started=started)
    record.add_warnings("inputs", caught)
    record.write_status()
    logger.info("run directory: %s", run_dir)
    try:
        _execute(record, progress)
        record.status = "completed"
    except BaseException as error:
        record.status = "failed"
        record.error = f"{type(error).__name__}: {error}"
        logger.error("run failed in stage %s:\n%s", record.failed_stage, traceback.format_exc())
        raise
    finally:
        record.finished = record.finished or _now()
        record.write_status()
        if record.status == "failed":
            try:
                from .report import write_summary

                write_summary(record)
            except Exception:  # noqa: BLE001 - best effort on an already failed run
                logger.error("could not write the failure summary:\n%s", traceback.format_exc())
        logger.removeHandler(handler)
        handler.close()
    logger.info("run completed: %s", run_dir)
    return record


def _trace_for_diagnosis(record: RunRecord) -> None:
    """Trace plot of a chain that failed its checks (best effort: the run is failing anyway)."""
    try:
        from .report import plot_trace

        directory = record.run_dir / "figures"
        directory.mkdir(exist_ok=True)
        record.figures.append(plot_trace(record, directory / "trace.png"))
    except Exception:  # noqa: BLE001
        logger.error("could not draw the trace plot of the failed chain:\n%s", traceback.format_exc())


def _execute(record: RunRecord, progress: bool) -> None:
    config, dataset, run_dir, seeds = record.config, record.dataset, record.run_dir, record.seeds
    settings = config.emulator.settings

    with _stage(record, "archive"):
        _archive_inputs(record)

    with _stage(record, "coverage"):
        record.coverage = design_coverage(dataset, np.random.default_rng(seeds["coverage"]))
        _write_json(run_dir / "coverage.json", record.coverage)

    with _stage(record, "validation"):
        record.validation = validate_holdout(
            dataset.training_data(),
            settings,
            config.validation.fraction,
            split_seed=config.validation.seed,
            fit_seed=seeds["emulator_validation"],
            measurement_cov=dataset.measurement_cov,
        )
        if record.preflight["cross_validation_folds"] is not None:
            metrics, table = cross_validate(
                dataset.training_data(),
                settings,
                record.preflight["cross_validation_folds"],
                split_seed=config.validation.seed,
                fit_seed=seeds["cross_validation"],
                measurement_cov=dataset.measurement_cov,
                emulator_uncertainty=config.likelihood.emulator_uncertainty,
            )
            record.validation.metrics["cross_validation"] = metrics
            record.validation.cross_validation = table
            if "warning" in metrics:
                record.validation.metrics["warnings"].append(metrics["warning"])
        record.validation.emulator.save(run_dir / "emulator_validation")
        record.validation.save(run_dir / "validation")

    with _stage(record, "emulator"):
        if config.validation.refit_on_all_data:
            record.emulator = PCAGPEmulator(settings, seed=seeds["emulator_final"]).fit(
                dataset.training_data(), output_scale_for(settings, dataset.measurement_cov)
            )
        else:
            record.emulator = record.validation.emulator
        record.emulator.save(run_dir / "emulator")

    with _stage(record, "inference"):
        emcee_settings = config.inference.settings
        record.problem = Problem(
            Prior.from_parameters(dataset.parameters),
            record.emulator,
            dataset.measurement,
            dataset.measurement_cov,
            emulator_uncertainty=config.likelihood.emulator_uncertainty,
            observable_ids=dataset.observable_ids,
            scale_powers=dataset.scale_powers,
        )
        if not config.likelihood.emulator_uncertainty:
            warnings.warn(
                "likelihood.emulator_uncertainty is false: emulator (GP and PCA truncation) uncertainty is "
                "ignored and the emulator mean is treated as exact",
                PocketknifeWarning,
                stacklevel=1,
            )
        (run_dir / "inference").mkdir()
        record.inference = run_emcee(
            record.problem,
            nwalkers=emcee_settings.nwalkers,
            nsteps=emcee_settings.nsteps,
            discard=emcee_settings.discard,
            thin=emcee_settings.thin,
            init_seed=seeds["walkers"],
            sampler_seed=seeds["emcee"],
            backend_path=run_dir / "inference" / "chain.h5",
            progress=progress,
            initialization=emcee_settings.initialization,
            optimization=(OptimizedStart(**emcee_settings.optimization.model_dump())
                          if emcee_settings.optimization is not None else None),
            moves=[(m.type, m.weight) for m in emcee_settings.moves],
        )
        record.inference.save(run_dir / "inference")
        record.inference.summary_table(dataset.truth).to_csv(run_dir / "inference" / "posterior_summary.csv",
                                                             index=False)
        flags = record.inference.diagnostics["flags"]
        if flags and emcee_settings.on_diagnostic_flags == "fail":
            _trace_for_diagnosis(record)
            raise SamplerCheckError(
                f"the sampler diagnostics raised {len(flags)} flag(s) and inference.settings.on_diagnostic_flags is "
                f"'fail': " + "; ".join(flags) + f". The chain, diagnostics and a trace plot are in {run_dir}"
            )
        for flag in flags:
            warnings.warn(f"sampler diagnostic: {flag}", PocketknifeWarning, stacklevel=1)
        record.posterior_coverage = posterior_coverage(
            record.inference.flat_samples(), dataset, record.emulator.training_bounds
        )
        _write_json(run_dir / "inference" / "extrapolation.json", record.posterior_coverage)
        if dataset.truth is not None:
            record.closure = truth_credible_level(record.problem, record.inference, dataset.truth_vector())
            _write_json(run_dir / "inference" / "closure.json", record.closure)

    with _stage(record, "predictive"):
        record.predictive = posterior_predictive(
            record.problem,
            record.inference.flat_samples(),
            config.predictions.posterior_draws,
            np.random.default_rng(seeds["predictive"]),
            dataset.observable_ids,
        )
        record.predictive.save(run_dir / "predictions")

    if config.sensitivity.enabled:
        with _stage(record, "sensitivity"):
            from .sensitivity import analyse
            from .sensitivity import make_figures as sensitivity_figures

            try:
                record.sensitivity = analyse(config, dataset, record.emulator, seeds["sensitivity"],
                                             record.inference.flat_samples())
                record.sensitivity.save(run_dir / "sensitivity")
                sensitivity_figures(record.sensitivity, run_dir / "figures")
            except Exception as error:  # best effort: a failure here must not void a valid posterior
                logger.exception("sensitivity analysis failed")
                record.sensitivity = None
                warnings.warn(
                    f"sensitivity analysis failed ({type(error).__name__}: {error}); the posterior and the other "
                    f"outputs are unaffected. Retry with `bpk sensitivity --run {run_dir}`",
                    PocketknifeWarning, stacklevel=1)

    with _stage(record, "report"):
        from .report import make_figures, write_summary

        record.figures = make_figures(record)
    # The summary is written after the report stage so it includes that stage's timing and warnings.
    record.status = "completed"
    record.finished = _now()
    write_summary(record)
