"""Run orchestration: input checks, run directory, provenance, stages and outputs.

Each run gets a new directory ``<output_root>/<run.name>/<UTC timestamp>``; a
completed run is never overwritten.  Inputs are copied into the run, and
``config/resolved.yaml`` points at those copies, so ``bpk run
<run>/config/resolved.yaml`` repeats the analysis from the archived inputs.

A run stopped by Ctrl-C or SIGTERM is marked ``interrupted``; :func:`resume_run` finishes it in
place from its saved emulators and chain, with the same result as an uninterrupted run, or
extends a run's chain into a new run directory.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import shutil
import stat
import subprocess
import sys
import time
import traceback
import warnings
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__, _signals
from ._yaml import dump_yaml, load_yaml
from .config import Config, PCAGPSettings, load_config
from .data import Dataset, load_dataset, warn_posterior_scale_far_from_one
from .backends import BACKEND_PACKAGES, check_backend
from .emulator import PCAGPEmulator, output_scale_for
from .multifidelity import load_emulator, make_emulator
from .errors import ConfigError, PocketknifeError, PocketknifeWarning, RunInterrupted, SamplerCheckError
from .inference import (
    OptimizedStart,
    SamplerResult,
    check_continuation,
    minimum_walkers,
    read_chain_file,
    run_emcee,
    truth_credible_level,
)
from .jsonio import write_json
from .likelihood import Problem
from .priors import Prior
from .predictive import PosteriorPredictive, posterior_predictive
from .validation import (
    ValidationResult,
    applied_emulator_inflation,
    check_cross_validation_feasible,
    check_holdout_feasible,
    check_training_subsets,
    few_runs_for_inflation,
    few_runs_text,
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
#: Version of the run-directory layout; resume_run accepts only runs written in this layout.
RUN_FORMAT = 2
#: Advisory lock file held by the process working in a run directory.
LOCK_FILE = ".bpk.lock"
#: Stages before inference (their outputs are reused when a run is resumed or extended).
_PREPARATION_STAGES = ("inputs", "archive", "coverage", "validation", "emulator")
#: Stages after inference: a run that stopped in one of them still has a valid posterior.
_POST_INFERENCE_STAGES = ("predictive", "sensitivity", "report")
PACKAGES = ["numpy", "scipy", "pandas", "scikit-learn", "emcee", "h5py", "PyYAML", "pydantic",
            "matplotlib", "corner", "joblib", "SALib"]
#: Also recorded when the run uses them.
EMUKIT_PACKAGES = ["emukit", "GPy"]
_IGNORED_WARNINGS = (DeprecationWarning, PendingDeprecationWarning)


def derive_seeds(run_seed: int) -> dict[str, int]:
    """Integer seeds for each named purpose, derived from ``run.seed``."""
    return {
        name: int(np.random.SeedSequence(run_seed, spawn_key=(index,)).generate_state(1)[0])
        for name, index in SEED_STREAMS.items()
    }


def _check_folds(config: Config, dataset: Dataset, fitted: bool = True) -> None:
    """Reject a cross-validation (validation.cross_validation_folds) that the design cannot support; ``fitted``: also
    one with a fold that leaves runs no emulator can be fitted to."""
    folds = config.validation.cross_validation_folds
    check_cross_validation_feasible(dataset.n_design, dataset.n_observable, folds,
                                    config.emulator.settings.min_components,
                                    required=config.likelihood.emulator_inflation == "cross_validated")
    if fitted and folds is not None:
        check_training_subsets(dataset.training_data(), config.validation.fraction, folds, config.validation.seed)


def preflight(config: Config, dataset: Dataset, cross_validation: bool = True,
              fitted: tuple[str, ...] = ("holdout", "folds")) -> dict[str, Any]:
    """Cross-check configuration and data before any fitting.

    ``cross_validation=False`` skips the cross-validation feasibility check (for commands that do
    not cross-validate, such as ``bpk sensitivity --run``).  ``fitted``: the training subsets of the
    validation that the command fits emulators to; each must vary every parameter and observable.
    """
    settings = config.emulator.settings
    mf = settings.multifidelity
    if mf is not None and mf.implementation == "emukit":
        from .multifidelity import _require_emukit

        _require_emukit()
    check_backend(settings, dataset.training_data())
    if "holdout" in fitted:
        check_holdout_feasible(dataset.n_design, dataset.n_observable, config.validation.fraction,
                               settings.min_components)
        check_training_subsets(dataset.training_data(), config.validation.fraction, None, config.validation.seed)
    cv_folds = config.validation.cross_validation_folds if cross_validation else None
    cv_infeasible = False
    try:
        if cross_validation:
            _check_folds(config, dataset, "folds" in fitted)
    except ConfigError as error:
        if "cross_validation_folds" in config.validation.model_fields_set:
            raise
        if config.likelihood.emulator_inflation == "cross_validated":
            raise ConfigError(f"likelihood.emulator_inflation is 'cross_validated', but {error}") from None
        warnings.warn(f"cross-validation check skipped (default {cv_folds} folds are infeasible here): {error}",
                      PocketknifeWarning, stacklevel=2)
        cv_folds, cv_infeasible = None, True
    n_emulated = len(dataset.emulated_names)
    if (cross_validation and config.likelihood.emulator_inflation == "cross_validated"
            and few_runs_for_inflation(dataset.n_design, n_emulated)):
        warnings.warn(
            f"likelihood.emulator_inflation is 'cross_validated': with {few_runs_text(dataset.n_design, n_emulated)}, so "
            "posteriors may be wider than needed. Compare with the result without it; closure at validation points "
            "(closure.truths: validation_points) measures the factor needed", PocketknifeWarning, stacklevel=2)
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
        "backend": settings.backend + (f" ({settings.method})" if settings.backend == "surmise" else ""),
        "hyperparameters": settings.hyperparameters,
        "training_noise": settings.training_noise,
        "output_scaling": settings.output_scaling,
        "measurement_covariance": dataset.measurement_cov_mode,
        "truth_given": dataset.truth is not None,
        "walker_initialization": config.inference.settings.initialization,
        "moves": _describe_moves([(m.type, m.weight) for m in config.inference.settings.moves]),
        "on_diagnostic_flags": config.inference.settings.on_diagnostic_flags,
    }
    if settings.training_noise == "design_correlated_standard_errors":
        # Run sets whose factor file has no column shared by two runs: treated as independent runs.
        independent = [name for name, corr in (("design", dataset.simulation_corr),
                                               ("source", dataset.source_simulation_corr)) if corr is not None]
        if independent:
            summary["runs_that_share_no_noise"] = independent
    if settings.multifidelity is not None:
        from .multifidelity import nested_fraction

        nested, _ = nested_fraction(dataset.design, dataset.source_design)
        summary["multifidelity"] = {
            "model": settings.multifidelity.model,
            "implementation": settings.multifidelity.implementation,
            "n_source": dataset.n_source,
            "nested_target_points": nested,
            "source_counterparts": config.validation.source_counterparts,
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
    inference: SamplerResult | None = None
    posterior_coverage: dict[str, Any] | None = None
    closure: dict[str, Any] | None = None
    predictive: PosteriorPredictive | None = None
    sensitivity: Any = None  # sensitivity.SensitivityResult
    figures: list[str] = field(default_factory=list)
    failed_stage: str | None = None
    last_stage: str | None = None
    error: str | None = None
    error_type: str | None = None
    #: The command of a study (`bpk closure`, `bpk sensitivity`, `bpk compare-emulators`), which cannot be resumed.
    study: str | None = None
    #: One entry per `bpk resume` of this run directory.
    resumed: list[dict[str, Any]] = field(default_factory=list)
    #: Set when this run extends the chain of another run (`bpk resume --nsteps/--discard`).
    extended_from: dict[str, Any] | None = None
    #: The run resumed was written by a version whose chi2/m ignored the inflation factor (_mark_uninflated).
    uninflated_metrics: bool = False

    @property
    def stopped_where(self) -> str:
        """Where a stopped run was: in a stage, or between two."""
        if self.failed_stage:
            return f"in stage {self.failed_stage}"
        return f"after stage {self.last_stage}" if self.last_stage else "before its first stage"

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
            "study": self.study,
            "started": self.started,
            "finished": self.finished,
            "failed_stage": self.failed_stage,
            "error": self.error,
            "error_type": self.error_type,
            "timings_seconds": self.timings,
            "n_warnings": len(self.warnings),
            "warnings": self.warnings,
            "resumed": self.resumed,
            "extended_from": self.extended_from,
        }
        _write_json(self.run_dir / "status.json", status)


@contextmanager
def _stage(record: RunRecord, name: str):
    logger.info("stage: %s", name)
    start = time.perf_counter()
    record.last_stage = name
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            yield
            _signals.check()
        except BaseException:
            record.failed_stage = name
            raise
        finally:
            # Accumulated: a resumed run adds the time of each attempt.
            record.timings[name] = round(record.timings.get(name, 0.0) + time.perf_counter() - start, 3)
            record.add_warnings(name, caught)
            # After every stage, so that a run killed later (SIGKILL, node failure) keeps its warnings and timings.
            record.write_status()


# --------------------------------------------------------------------------- lock


def _lock_owner(handle) -> str:
    handle.seek(0)
    return handle.read().strip() or "owner unknown"


@contextmanager
def _run_lock(run_dir: Path, warn_if_unsupported: bool = False) -> Iterator[None]:
    """Hold an advisory lock on ``run_dir`` while this process works in it.

    `bpk resume` uses it to tell a killed run (status still "running", lock free) from a live one.
    Where file locks are unsupported (some network file systems) the run goes ahead unlocked.
    """
    try:
        handle = open(run_dir / LOCK_FILE, "a+", encoding="utf-8")
    except OSError as error:
        raise ConfigError(f"cannot write in {run_dir} ({error})") from error
    try:
        try:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ConfigError(f"{run_dir} is in use by another process ({_lock_owner(handle)})") from None
        except (ImportError, OSError) as error:
            message = (f"could not lock {run_dir} ({error}); make sure no other process works in this run "
                       "directory")
            if warn_if_unsupported:
                warnings.warn(message, PocketknifeWarning, stacklevel=3)
            else:
                logger.info(message)
        else:
            handle.seek(0)
            handle.truncate()
            handle.write(f"pid {os.getpid()} on {platform.node()} since {_now()}\n")
            handle.flush()
        yield
    finally:
        handle.close()  # releases the lock


@contextmanager
def _read_lock(run_dir: Path) -> Iterator[None]:
    """Shared lock on a run that is only read (the source of an extension); writes nothing.

    Refuses a run that a live process works in; a missing or unusable lock file gives a warning.
    """
    try:
        handle = open(run_dir / LOCK_FILE, encoding="utf-8")
    except OSError as error:
        warnings.warn(f"could not lock {run_dir} ({error}); make sure no other process works in this run directory",
                      PocketknifeWarning, stacklevel=3)
        yield
        return
    with handle:
        try:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ConfigError(f"{run_dir} is in use by another process ({_lock_owner(handle)})") from None
        except (ImportError, OSError) as error:
            warnings.warn(f"could not lock {run_dir} ({error}); make sure no other process works in this run "
                          "directory", PocketknifeWarning, stacklevel=3)
        yield


def run_in_use(run_dir: str | Path) -> str | None:
    """The process holding ``run_dir``'s lock (a description), or None if no live process holds it."""
    path = Path(run_dir) / LOCK_FILE
    if not path.is_file():
        return None
    try:
        import fcntl

        with open(path, encoding="utf-8") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return _lock_owner(handle)
            return None
    except (ImportError, OSError):
        return None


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
    write_json(path, data, default=str)


def code_revision() -> dict[str, Any]:
    source = Path(__file__).resolve().parent

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-C", str(source), *args], capture_output=True, text=True, timeout=10)

    try:
        top = git("rev-parse", "--show-toplevel")
        # Also in another project's repository, if installed in an environment inside it.
        if top.returncode != 0 or git("ls-files", "--error-unmatch", "--", Path(__file__).name).returncode != 0:
            return {"available": False, "reason": "package source is not in a git clone"}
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


def package_versions(config: Config | None = None, others: Sequence[PCAGPSettings] = ()) -> dict[str, str | None]:
    """Installed versions of the packages a run depends on (with the optional libraries that ``config`` uses, and
    ``others``: the settings of further emulators it fits)."""
    versions: dict[str, str | None] = {"bayesian-pocketknife": __version__}
    used = list(PACKAGES)
    for settings in [*([] if config is None else [config.emulator.settings]), *others]:
        used += BACKEND_PACKAGES[settings.backend]
        if settings.multifidelity is not None and settings.multifidelity.implementation == "emukit":
            used += EMUKIT_PACKAGES
    for name in dict.fromkeys(used):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def create_run_directory(base: Path) -> Path:
    """Create a new, empty run directory under ``base`` (never reuses one)."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    candidate, counter = base / stamp, 1
    try:
        base.mkdir(parents=True, exist_ok=True)
        while True:
            try:
                candidate.mkdir()
                return candidate
            except FileExistsError:
                counter += 1
                candidate = base / f"{stamp}-{counter}"
    except OSError as error:
        raise ConfigError(f"cannot create a run directory in {base} ({error}); choose another place with "
                          "--output-root (or run.output_root)") from error


def _archive_inputs(record: RunRecord, others: Sequence[PCAGPSettings] = ()) -> None:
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
    if "cross_validation_folds" not in config.validation.model_fields_set:
        # Every value counts as set in resolved.yaml.  Default folds that this design cannot support are skipped, not
        # refused: archived as null, `bpk run` on the archive skips them too, whichever command wrote it.
        try:
            _check_folds(config, record.dataset)
        except ConfigError:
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
        "run_format": RUN_FORMAT,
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
        "packages": package_versions(config, others),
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
    if record.dataset.source_simulation_corr_info is not None:
        _write_json(run_dir / "data" / "source_simulation_correlation_info.json",
                    record.dataset.source_simulation_corr_info)
    if record.dataset.validation_points is not None:
        _write_json(run_dir / "data" / "validation_replicates_info.json", record.dataset.validation_points.info)
    record.dataset.observables.to_csv(run_dir / "data" / "observables.csv", index=False)


# --------------------------------------------------------------------------- the run


@contextmanager
def _logging_to(run_dir: Path) -> Iterator[None]:
    """Append the package log to ``run_dir/run.log`` while active."""
    handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    level = logger.level
    if level == logging.NOTSET or level > logging.INFO:
        logger.setLevel(logging.INFO)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
        handler.close()


@contextmanager
def _finalized(record: RunRecord, what: str, hint: Callable[[], str]) -> Iterator[None]:
    """Around the work of a run or study: Ctrl-C and SIGTERM raise RunInterrupted, whose message ends with ``hint()``,
    and status.json gets its final state."""
    try:
        with _signals.raised():
            yield
        record.status = "completed"
    except BaseException as error:
        interrupted = isinstance(error, KeyboardInterrupt)
        record.status = "interrupted" if interrupted else "failed"
        record.error_type = type(error).__name__
        record.error = f"{type(error).__name__}: {error}" if str(error) else type(error).__name__
        if interrupted:
            message = f"{what} interrupted {record.stopped_where} ({record.error}); {hint()}"
            logger.error("%s", message)
            raise RunInterrupted(message) from error
        logger.error("%s failed %s:\n%s", what, record.stopped_where, traceback.format_exc())
        raise
    finally:
        with _signals.deferred():  # a second signal must not keep the state from being written
            record.finished = record.finished or _now()
            record.write_status()


@contextmanager
def _study(record: RunRecord, what: str, command: str, input_warnings) -> Iterator[None]:
    """Around the work of a closure study, sensitivity analysis or comparison of emulators (``what``, by ``command``),
    none of which can be resumed: its log file, the warnings about its inputs and its state in status.json."""
    record.study = command
    with _logging_to(record.run_dir):
        record.add_warnings("inputs", input_warnings)
        record.write_status()
        with _finalized(record, what, lambda: "it cannot be resumed: start it again"):
            yield


def _drive(record: RunRecord, work: Callable[[], None]) -> RunRecord:
    """Run ``work`` on ``record`` and finalize status.json (and summary.md for a stopped run).

    The caller holds the run's lock and log handler.
    """
    try:
        with _finalized(record, "run", lambda: continue_hint(record.run_dir)):
            work()
    finally:
        if record.status != "completed":
            try:
                from .report import write_summary

                with _signals.deferred():  # nor the summary
                    write_summary(record)
            except Exception:  # noqa: BLE001 - best effort on an already stopped run
                logger.error("could not write the summary of the stopped run:\n%s", traceback.format_exc())
    logger.info("run completed: %s", record.run_dir)
    return record


def run_analysis(
    config: str | Path | Config,
    output_root: str | Path | None = None,
    progress: bool = False,
) -> RunRecord:
    """Run the full analysis described by a configuration file (or validated ``Config``).

    Ctrl-C or SIGTERM stops the run (during sampling, at the end of the current step), marks it
    ``interrupted`` and raises :class:`~bayesian_pocketknife.errors.RunInterrupted`;
    :func:`resume_run` continues it.
    """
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
    with _run_lock(run_dir), _logging_to(run_dir):
        record = RunRecord(run_dir=run_dir, config=config, dataset=dataset, seeds=derive_seeds(config.run.seed),
                           preflight=summary, started=started)
        record.add_warnings("inputs", caught)
        record.write_status()
        logger.info("run directory: %s", run_dir)

        def work() -> None:
            _prepare(record)
            _analyse(record, progress, resume=False)

        return _drive(record, work)


def _trace_for_diagnosis(record: RunRecord) -> None:
    """Trace plot of a chain that failed its checks (best effort: the run is failing anyway)."""
    try:
        from .report import plot_trace

        directory = record.run_dir / "figures"
        directory.mkdir(exist_ok=True)
        record.figures.append(plot_trace(record, directory / "trace.png"))
    except Exception:  # noqa: BLE001
        logger.error("could not draw the trace plot of the failed chain:\n%s", traceback.format_exc())


def _prepare(record: RunRecord) -> None:
    """Stages before inference: archive, design coverage, emulator validation, final emulator."""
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
                scale_powers=dataset.scale_powers,
                inflation=config.likelihood.emulator_inflation,
            )
            record.validation.metrics["cross_validation"] = metrics
            record.validation.cross_validation = table
            for part in (metrics, metrics["emulator_inflation"], metrics.get("multifidelity", {})):
                if "warning" in part:
                    record.validation.metrics["warnings"].append(part["warning"])
            if "caveat" in metrics:
                record.validation.metrics["warnings"].append(metrics["caveat"])
        record.validation.emulator.save(run_dir / "emulator_validation")
        record.validation.save(run_dir / "validation")

    with _stage(record, "emulator"):
        if config.validation.refit_on_all_data:
            record.emulator = make_emulator(settings, seed=seeds["emulator_final"]).fit(
                dataset.training_data(), output_scale_for(settings, dataset.measurement_cov)
            )
        else:
            record.emulator = record.validation.emulator
        record.emulator.save(run_dir / "emulator")


def emulator_inflation(record: RunRecord) -> float:
    """The factor the run's likelihood multiplies the emulator covariance by."""
    return applied_emulator_inflation(record.config.likelihood.emulator_inflation,
                                      record.validation.metrics.get("cross_validation"))


def _build_problem(record: RunRecord) -> Problem:
    config, dataset = record.config, record.dataset
    return Problem(
        Prior.from_parameters(dataset.parameters),
        record.emulator,
        dataset.measurement,
        dataset.measurement_cov,
        emulator_uncertainty=config.likelihood.emulator_uncertainty,
        observable_ids=dataset.observable_ids,
        scale_powers=dataset.scale_powers,
        emulator_inflation=emulator_inflation(record),
    )


def _sampler_arguments(record: RunRecord) -> dict[str, Any]:
    """Keyword arguments of run_emcee for this run (also those of check_continuation)."""
    settings = record.config.inference.settings
    return {
        "nwalkers": settings.nwalkers,
        "nsteps": settings.nsteps,
        "discard": settings.discard,
        "thin": settings.thin,
        "init_seed": record.seeds["walkers"],
        "sampler_seed": record.seeds["emcee"],
        "backend_path": record.run_dir / "inference" / "chain.h5",
        "initialization": settings.initialization,
        "optimization": (OptimizedStart(**settings.optimization.model_dump())
                         if settings.optimization is not None else None),
        "moves": [(m.type, m.weight) for m in settings.moves],
    }


def _analyse(record: RunRecord, progress: bool, resume: bool) -> None:
    """Inference and the stages after it; ``resume`` continues an existing chain file."""
    config, dataset, run_dir, seeds = record.config, record.dataset, record.run_dir, record.seeds

    with _stage(record, "inference"):
        if resume:
            # extrapolation.json is written last and marks a finished inference stage (bpk sensitivity --run
            # relies on it); the outputs of an earlier attempt are about to be rewritten.
            (run_dir / "inference" / "extrapolation.json").unlink(missing_ok=True)
        emcee_settings = config.inference.settings
        record.problem = _build_problem(record)
        if not config.likelihood.emulator_uncertainty:
            warnings.warn(
                "likelihood.emulator_uncertainty is false: emulator (GP and PCA truncation) uncertainty is "
                "ignored and the emulator mean is treated as exact",
                PocketknifeWarning,
                stacklevel=1,
            )
        (run_dir / "inference").mkdir(exist_ok=resume)
        record.inference = run_emcee(record.problem, **_sampler_arguments(record), progress=progress, resume=resume,
                                     interruptible=True)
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
        warn_posterior_scale_far_from_one(dataset.parameters, record.inference.flat_samples())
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
                                             record.inference.flat_samples(),
                                             emulator_inflation=record.problem.emulator_inflation)
                record.sensitivity.save(run_dir / "sensitivity")
                sensitivity_figures(record.sensitivity, run_dir / "figures")
            except Exception as error:  # best effort: a failure here must not void a valid posterior
                logger.exception("sensitivity analysis failed")
                record.sensitivity = None
                retry = f". Retry with `bpk sensitivity --run {run_dir}`"  # in vain, if the inputs do not allow it
                warnings.warn(
                    f"sensitivity analysis failed ({type(error).__name__}: {error}); the posterior and the other "
                    "outputs are unaffected" + ("" if isinstance(error, ConfigError) else retry),
                    PocketknifeWarning, stacklevel=1)

    with _stage(record, "report"):
        from .report import make_figures, write_summary

        record.figures = make_figures(record)
    # The summary is written after the report stage so it includes that stage's timing and warnings.
    record.status = "completed"
    record.finished = _now()
    try:
        write_summary(record)
    except BaseException:
        record.failed_stage = "report"
        raise


# --------------------------------------------------------------------------- resuming and extending


def _require_run_directory(run_dir: Path) -> None:
    if not (run_dir / "status.json").is_file() or not (run_dir / "config" / "resolved.yaml").is_file():
        raise ConfigError(f"{run_dir} is not a run directory (no status.json and config/resolved.yaml)")
    refuse_study(run_dir)


def refuse_study(run_dir: Path) -> None:
    """Refuse the directory of a closure study, sensitivity analysis or comparison where one of `bpk run` is needed."""
    path = run_dir / "status.json"
    command = json.loads(path.read_text()).get("study") if path.is_file() else None
    if command:
        raise ConfigError(f"{run_dir} was written by `{command}`, not by `bpk run`: it holds no run to resume or to "
                          f"read. `{command}` can only be started again")


#: What resuming reads besides the configuration, the inputs and the two emulators.
_NEEDED_TO_RESUME = ("coverage.json", "validation/predictions.npz", "validation/metrics.json",
                     "validation/metrics_by_observable.csv", "validation/metrics_by_point.csv",
                     "emulator_validation/metadata.json")


def _read_run(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """status.json and provenance.json of a run that can be resumed (current layout, emulator saved)."""
    status = json.loads((run_dir / "status.json").read_text())
    provenance_path = run_dir / "provenance.json"
    provenance = json.loads(provenance_path.read_text()) if provenance_path.is_file() else {}
    rerun = f"rerun it with `bpk run {run_dir / 'config' / 'resolved.yaml'}`"
    if not (run_dir / "emulator" / "metadata.json").is_file():
        raise ConfigError(f"{run_dir} stopped before its emulator was saved (status {status.get('status')!r}, stage "
                          f"{status.get('failed_stage')!r}); there is nothing to resume: {rerun}")
    if provenance.get("run_format") != RUN_FORMAT:
        version = provenance.get("bayesian_pocketknife_version", "an earlier version")
        raise ConfigError(f"{run_dir} was written by bayesian-pocketknife {version}, which does not record what "
                          f"resuming needs; {rerun}")
    for name in _NEEDED_TO_RESUME:
        if not (run_dir / name).is_file():
            raise ConfigError(f"{run_dir / name} is missing, and resuming needs it; {rerun}")
    return status, provenance


def continue_hint(run_dir: Path) -> str:
    """How to go on after an interruption: `bpk resume` if the run got far enough for it, else run it again."""
    try:
        _read_run(run_dir)
    except (ConfigError, OSError, ValueError):
        resolved = run_dir / "config" / "resolved.yaml"
        return ("it stopped before its emulator was saved, so there is nothing to resume: start it again"
                + (f" with `bpk run {resolved}`" if resolved.is_file() else ""))
    return f"resume it with `bpk resume {run_dir}`"


def _check_archived_inputs(run_dir: Path, provenance: dict[str, Any]) -> None:
    for info in provenance.get("inputs", {}).values():
        path = run_dir / info["stored_as"]
        if not path.is_file() or _sha256(path) != info["sha256"]:
            raise ConfigError(f"the archived input {path} is missing or differs from the file the run started with "
                              "(sha256 in provenance.json)")


def _restore(run_dir: Path, provenance: dict[str, Any], started: str) -> RunRecord:
    """Rebuild a run's record from its directory, up to and including the emulator stage, and check
    that its chain file (if any) can be continued.

    Warnings are left to the caller's ``warnings.catch_warnings``.
    """
    config = load_config(run_dir / "config" / "resolved.yaml")
    dataset = load_dataset(config)
    summary = preflight(config, dataset)
    validation = ValidationResult.load(run_dir / "validation", load_emulator(run_dir / "emulator_validation"))
    emulator = load_emulator(run_dir / "emulator")
    coverage = json.loads((run_dir / "coverage.json").read_text())
    previous = provenance.get("packages", {})
    changed = {name: [previous[name], version] for name, version in package_versions(config).items()
               if name in previous and previous[name] != version}  # an older run may not list a package
    if changed:
        warnings.warn(
            "package versions differ from those the run started with ("
            + ", ".join(f"{name} {old} -> {new}" for name, (old, new) in changed.items())
            + "); the continued chain is checked against the log posterior stored in the chain file",
            PocketknifeWarning, stacklevel=2)
    record = RunRecord(run_dir=run_dir, config=config, dataset=dataset, seeds=derive_seeds(config.run.seed),
                       preflight=summary, started=started, provenance=provenance, coverage=coverage,
                       validation=validation, emulator=emulator)
    record.uninflated_metrics = _mark_uninflated(validation.metrics)
    arguments = _sampler_arguments(record)
    if arguments["backend_path"].is_file():  # refuse now, before the run directory is touched
        check_continuation(_build_problem(record), **arguments)
    return record


#: Start of the chi2/m warning, which versions 0.6.0 to 0.9.0 (before 6bb0731) raised whatever factor was applied.
_UNINFLATED_WARNING = "cross-validated emulator errors are larger than the likelihood assumes: "


def _mark_uninflated(metrics: dict[str, Any]) -> bool:
    """Cross-validation metrics saved by a version that computed chi2/m without the inflation factor the
    likelihood applies: file those values as such, without their warning.  Returns whether it was so."""
    cv = metrics.get("cross_validation") or {}
    applied = (cv.get("emulator_inflation") or {}).get("applied", 1.0)
    if applied == 1.0 or "without_inflation" in cv:
        return False
    cv["without_inflation"] = {key: cv.get(key) for key in ("likelihood_chi2_per_observable", "excess_z")}
    cv.update(likelihood_chi2_per_observable=None, excess_z=None)
    warning = cv.pop("warning", None)
    metrics["warnings"] = [w for w in metrics.get("warnings", []) if w != warning]
    return True


def _carried_warnings(record: RunRecord, stored: list[dict[str, str]]) -> list[dict[str, str]]:
    """The stored warnings that still hold for a resumed or extended run (see :func:`_mark_uninflated`)."""
    if not record.uninflated_metrics:
        return stored
    return [w for w in stored if not w["message"].startswith(_UNINFLATED_WARNING)]


def _add_new_warnings(record: RunRecord, stage: str, caught) -> None:
    """Record warnings under ``stage``, except those already recorded in an earlier attempt."""
    known = {w["message"] for w in record.warnings}
    places = [(str((record.run_dir / info["stored_as"]).resolve()), info["original_path"])
              for info in record.provenance.get("inputs", {}).values()]

    def as_first_given(message: str) -> str:  # with the path of the file that was archived
        for stored, original in places:
            message = message.replace(stored, original)
        return message

    record.add_warnings(stage, [w for w in caught if as_first_given(str(w.message)) not in known])


def _resume_note(command: list[str], config: Config) -> dict[str, Any]:
    return {"at": _now(), "command": command, "packages": package_versions(config), "python": sys.version,
            "code_revision": code_revision()}


def resume_run(
    run_dir: str | Path,
    nsteps: int | None = None,
    discard: int | None = None,
    progress: bool = False,
    output_root: str | Path | None = None,
) -> RunRecord:
    """Finish an interrupted or failed run in place, or extend a run's chain into a new run directory.

    Without ``nsteps`` and ``discard``, the run (status ``interrupted``, ``failed`` in the inference
    stage or later, or ``running`` but killed) is finished in its own directory from its archived
    configuration, inputs, emulators and chain; the outputs equal those of an uninterrupted run.

    With ``nsteps`` and/or ``discard``, a new run directory receives a copy of the run with these
    values (in its ``config/resolved.yaml``) and of its chain, which is continued to ``nsteps``; the
    result equals a fresh run with these values.  The source run, completed or not, is only read.
    The new run goes next to ``run_dir``, or to ``<output_root>/<run.name>/`` if given.

    The chain continues only if the log posterior at its last saved walker positions is unchanged
    (see :func:`~bayesian_pocketknife.inference.run_emcee`).  The emulators are loaded with joblib
    (pickle): resume only runs you trust.
    """
    source = Path(run_dir).expanduser().resolve()
    _require_run_directory(source)
    if nsteps is not None or discard is not None:
        return _extend(source, nsteps, discard, progress, output_root)
    if output_root is not None:
        raise ConfigError("output_root only applies when a run is extended (with nsteps or discard); an "
                          "interrupted run is finished in its own directory")
    with ExitStack() as stack:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            stack.enter_context(_run_lock(source, warn_if_unsupported=True))
            status, provenance = _read_run(source)
            state, stage = status.get("status"), status.get("failed_stage")
            longer = f"to sample longer, `bpk resume {source} --nsteps N` writes a new run"
            if state == "completed":
                raise ConfigError(f"{source} has completed, and a completed run is never changed; {longer}")
            if status.get("error_type") == SamplerCheckError.__name__:
                raise ConfigError(f"{source} failed its sampler checks on a complete chain, and resuming would "
                                  f"repeat that; {longer}")
            _check_archived_inputs(source, provenance)
            record = _restore(source, provenance, started=status["started"])
        stack.enter_context(_logging_to(source))
        record.timings = dict(status.get("timings_seconds") or {})
        # The stages after the inference run again and raise their own.
        record.warnings = [w for w in _carried_warnings(record, list(status.get("warnings") or []))
                           if w["stage"] not in _POST_INFERENCE_STAGES]
        record.resumed = list(status.get("resumed") or [])
        record.extended_from = status.get("extended_from")
        note = _resume_note(sys.argv, record.config)
        record.resumed.append({"at": note["at"], "command": note["command"], "previous_status": state,
                               "previous_failed_stage": stage, "previous_error": status.get("error")})
        _add_new_warnings(record, "resume", caught)
        provenance.setdefault("resumed", []).append(note)
        _write_json(source / "provenance.json", provenance)
        record.write_status()
        logger.info("resuming %s (status %s, stage %s)", source, state, stage)
        return _drive(record, lambda: _analyse(record, progress, resume=True))


#: Copied from the source run when a chain is extended into a new run directory.
_EXTENSION_COPIES = ("config", "inputs", "data", "coverage.json", "validation", "emulator_validation", "emulator",
                     "provenance.json")


def _extend(source: Path, nsteps: int | None, discard: int | None, progress: bool,
            output_root: str | Path | None) -> RunRecord:
    """`bpk resume --nsteps/--discard`: a new run with the source's emulators and chain, sampled further."""
    with ExitStack() as stack:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with _read_lock(source):
                status, provenance = _read_run(source)
                _check_archived_inputs(source, provenance)
                resolved = load_yaml(source / "config" / "resolved.yaml")
                sampling = resolved["inference"]["settings"]
                old = {"nsteps": sampling["nsteps"], "discard": sampling["discard"]}
                new = {"nsteps": old["nsteps"] if nsteps is None else int(nsteps),
                       "discard": old["discard"] if discard is None else int(discard)}
                if new["nsteps"] < 1:
                    raise ConfigError(f"nsteps must be positive, not {new['nsteps']}")
                if new == old:
                    raise ConfigError(f"nsteps {old['nsteps']} and discard {old['discard']} are those of {source} "
                                      "already; to finish an interrupted run, resume it without --nsteps/--discard")
                chain = source / "inference" / "chain.h5"
                steps = read_chain_file(chain)["steps"] if chain.is_file() else 0
                if new["nsteps"] < steps:
                    raise ConfigError(f"{chain} already holds {steps} steps; nsteps must be at least that")
                if not 0 <= new["discard"] < new["nsteps"]:
                    raise ConfigError(f"discard ({new['discard']}) must satisfy 0 <= discard < nsteps "
                                      f"({new['nsteps']})")
                sampling.update(new)
                if (left := new["nsteps"] - new["discard"]) < sampling["thin"]:
                    raise ConfigError(f"nsteps {new['nsteps']} and discard {new['discard']} leave {left} steps, fewer than "
                                      f"the thin ({sampling['thin']}) of {source}")
                closure = resolved.get("closure", {}).get("inference", {})  # what a closure study changes in them
                mocks = {**sampling, **closure}
                if mocks["nsteps"] - mocks["discard"] < mocks["thin"]:
                    closure.update({**old, **closure})  # its chains keep the lengths they had
                for name in ("emulator_validation", "emulator"):  # refuse now, naming this run and not its copy
                    try:
                        load_emulator(source / name)
                    except PocketknifeError as error:
                        raise ConfigError(f"{error}. To sample longer, set nsteps and discard in a copy of "
                                          f"{source / 'config' / 'resolved.yaml'} and run it with `bpk run`") from None
                base = (source.parent if output_root is None
                        else Path(output_root).expanduser().resolve() / resolved["run"]["name"])
                resolved["run"]["output_root"] = str(base.parent)
                run_dir = create_run_directory(base)
                stack.enter_context(_run_lock(run_dir))
                try:
                    for name in _EXTENSION_COPIES:
                        origin = source / name
                        if origin.is_dir():
                            shutil.copytree(origin, run_dir / name)
                        elif origin.is_file():
                            shutil.copy2(origin, run_dir / name)
                    if chain.is_file():
                        (run_dir / "inference").mkdir()
                        shutil.copy2(chain, run_dir / "inference" / "chain.h5")
                    for path in run_dir.rglob("*"):  # copies of a read-only run keep its permissions
                        path.chmod(path.stat().st_mode | stat.S_IWUSR)
                    dump_yaml(resolved, run_dir / "config" / "resolved.yaml")
                    record = _restore(run_dir, provenance, started=_now())
                except BaseException as error:
                    with _signals.deferred():
                        stack.close()
                        shutil.rmtree(run_dir, ignore_errors=True)  # the incomplete directory created above
                    if isinstance(error, PocketknifeError):  # about a file of the run given, not of its deleted copy
                        raise type(error)(str(error).replace(str(run_dir), str(source))) from None
                    raise
        stack.enter_context(_logging_to(run_dir))
        record.timings = {k: v for k, v in (status.get("timings_seconds") or {}).items() if k in _PREPARATION_STAGES}
        record.warnings = _carried_warnings(
            record, [w for w in status.get("warnings") or [] if w["stage"] in _PREPARATION_STAGES])
        note = _resume_note(sys.argv, record.config)
        record.extended_from = {"run": str(source), "at": note["at"], "command": note["command"],
                                "source_status": status.get("status"), "chain_steps_copied": steps,
                                "nsteps": [old["nsteps"], new["nsteps"]], "discard": [old["discard"], new["discard"]]}
        _add_new_warnings(record, "resume", caught)
        provenance.pop("resumed", None)  # the source's own resumptions (its chain file keeps their record)
        provenance["extended_from"] = {**record.extended_from, **note}
        _write_json(run_dir / "provenance.json", provenance)
        record.write_status()
        logger.info("run directory: %s (extends %s: nsteps %d -> %d, discard %d -> %d, %d chain steps copied)",
                    run_dir, source, old["nsteps"], new["nsteps"], old["discard"], new["discard"], steps)
        return _drive(record, lambda: _analyse(record, progress, resume=True))
