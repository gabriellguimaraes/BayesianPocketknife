"""``bpk compare-emulators``: several emulators on one dataset, judged at the same points.

With validation points (``inputs.validation_*``) every emulator is fitted on the whole design and compared with
their simulated values.  Otherwise every emulator is cross-validated on the same folds, those of ``bpk run``
(or folds of its own, if the configuration turns cross-validation off).
Per emulator:

* error: rms of prediction - simulated value, over points and observables, each observable in units of its
  spread over the design, with the simulations' own noise variance subtracted.  Not given if nothing is left: the
  emulator is then better than these simulations can tell;
* noise: rms of the noise that was subtracted, in the same units;
* stated error: rms of the emulator's standard deviations, in the same units;
* factor needed: on the emulator covariance, for its errors along the directions the parameters move the
  prediction in to be as large as stated (the factor of ``likelihood.emulator_inflation``), before
  any inflation: above 1, overconfident;
* time to fit the whole design, and to predict as many points as half the walkers (one emcee call).

An emulator that fails, or does not support the data, is listed with the reason and the others continue.
"""

from __future__ import annotations

import logging
import time
import traceback
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import block_diag

from ._figures import drawn, save, subplots
from .backends import check_backend
from .config import ComparedEmulator, Config, PCAGPSettings, load_config
from .data import Dataset, load_dataset
from .emulator import output_scale_for
from .errors import PocketknifeError, PocketknifeWarning
from .multifidelity import make_emulator, nested_fraction

logger = logging.getLogger("bayesian_pocketknife")

#: Folds when the configuration turns cross-validation off (validation.cross_validation_folds: null).
DEFAULT_FOLDS = 5
#: A prediction is timed this many times; the median is reported.
TIMING_REPEATS = 9
CONFIGURED = "configured"


@dataclass
class EmulatorComparison:
    """The comparison's table (one row per emulator) and how it was made."""

    table: pd.DataFrame
    entries: list[dict[str, Any]]
    info: dict[str, Any] = field(default_factory=dict)


def standard_emulators(config: Config, components: int | None = None) -> list[ComparedEmulator]:
    """The emulators compared unless ``comparison.emulators`` lists others: scikit-learn's best fit and both
    averaged forms, GPy, and surmise's two methods, all on the design's runs alone; and with source runs, the first
    three with them too (linear model, builtin).  The averaged ones take the configured draws and steps, if any.
    ``components``: their number of components, for a configuration that leaves it to surmise."""
    settings = config.emulator.settings
    chain = {} if settings.averaging is None else settings.averaging.model_dump(include={"draws", "steps"})
    noisy = settings.training_noise != "deterministic"
    count = {} if components is None else {"pca_components": components}
    fits = [
        ("scikit-learn, best fit", {"hyperparameters": "optimized"}),
        ("averaged, SAAS prior", {"hyperparameters": "averaged", "averaging": {"prior": "saas", **chain}}),
        ("averaged, weak prior", {"hyperparameters": "averaged", "averaging": {"prior": "weak", **chain}}),
    ]
    entries, alone = [], ""
    if settings.multifidelity is not None:
        linked = {"multifidelity": {"model": "linear", "implementation": "builtin"}}
        entries += [(f"{name}, with the source runs", "sklearn", {**fit, **count, **linked}) for name, fit in fits]
        count, alone = {**count, "multifidelity": None}, ", target runs alone"
    entries += [(name + alone, "sklearn", {**fit, **count}) for name, fit in fits]
    entries.append(("GPy, best fit" + alone, "gpy", count))
    if noisy:
        k = settings.pca_components
        entries.append(("surmise PCSK" + alone, "surmise", {"method": "PCSK", "pca_components": k}))
    entries.append(("surmise PCGP" + (", standard errors ignored" if noisy else "") + alone, "surmise",
                    {"method": "PCGP", "pca_components": "auto", **({"ignore_training_noise": True} if noisy else {})}))
    return [ComparedEmulator(name=name, backend=backend, settings=changes) for name, backend, changes in entries]


def _entries(config: Config, components: int | None = None) -> list[tuple[str, PCAGPSettings | None, str | None]]:
    """(name, settings, why there are none) of each emulator, the configured one first."""
    own = config.emulator.settings
    out: list[tuple[str, PCAGPSettings | None, str | None]] = []
    if config.comparison.emulators is None:
        out.append((CONFIGURED, own, None))
    for entry in config.comparison.emulators or standard_emulators(config, components):
        try:
            settings = config.compared_settings(entry)
        except ValueError as error:
            out.append((entry.name, None, str(error)))
            continue
        # The standard list leaves out what the configuration already is.
        if config.comparison.emulators is None and _same(settings, own):
            out[0] = (f"{entry.name} ({CONFIGURED})", own, None)
            continue
        out.append((entry.name, settings, None))
    return out


def _same(a: PCAGPSettings, b: PCAGPSettings) -> bool:
    def content(settings):
        values = settings.model_dump()
        if settings.hyperparameters == "averaged":
            values["averaging"] = values["averaging"] or type(settings).model_fields["averaging"].annotation.__args__[
                0]().model_dump()
        return values

    return a.backend == b.backend and content(a) == content(b)


def _measures(terms, spread: np.ndarray, measurement_cov: np.ndarray, noise_included: bool) -> dict[str, Any]:
    from .validation import inflation_estimate

    residual2 = np.array([t.residual**2 for t in terms])
    stated2 = np.array([np.diag(t.emulator_cov) for t in terms])
    noise2 = np.array([np.zeros_like(t.residual) if t.other_cov is None else np.diag(t.other_cov) for t in terms])
    if noise_included:
        noise2 = np.zeros_like(noise2)
    error2, noise = float(np.mean((residual2 - noise2) / spread**2)), float(np.sqrt(np.mean(noise2 / spread**2)))
    estimate = inflation_estimate(terms, np.zeros(len(terms)), measurement_cov, 1, spread=False)
    if estimate.get("no_estimate") and estimate["excess_z"] is not None:
        warnings.warn(f"no factor needed is given: {estimate['no_estimate']}", PocketknifeWarning, stacklevel=2)
    return {
        "error": None if noise > 0 and error2 <= 0 else float(np.sqrt(max(error2, 0.0))),
        "noise": noise,
        "stated_error": float(np.sqrt(np.mean(stated2 / spread**2))),
        "factor_needed": estimate["factor"],
    }


def _compare_one(settings: PCAGPSettings, config: Config, dataset: Dataset, seeds: dict[str, int], folds: int,
                 n_timed: int) -> dict[str, Any]:
    from .validation import (
        _cross_validation_pass,
        _with_noise_as_treated,
        check_cross_validation_feasible,
        check_training_subsets,
        joint_factor,
        validation_point_terms,
    )

    training = dataset.training_data()
    if settings.multifidelity is None and training.source is not None:
        training = training.without_source()
    check_backend(settings, training)
    C = np.asarray(dataset.measurement_cov)
    spread = np.asarray(training.outputs).std(axis=0, ddof=1)
    spread = np.where(spread > 0, spread, 1.0)
    points = dataset.validation_points
    if points is None:
        check_cross_validation_feasible(dataset.n_design, dataset.n_observable, folds, settings.min_components,
                                        required=True)
        check_training_subsets(training, config.validation.fraction, folds, config.validation.seed)
    start = time.perf_counter()
    emulator = make_emulator(settings, seed=seeds["emulator_final"]).fit(
        training, output_scale_for(settings, dataset.measurement_cov))
    row: dict[str, Any] = {"components": len(emulator.metadata()["gaussian_processes"]), "fit_seconds": time.perf_counter() - start}
    if points is not None:
        joint, single = validation_point_terms(emulator, points, dataset.scale_powers,
                                               jointly=emulator.gives_covariance_between_points)
        row.update(_measures(single, spread, C, noise_included=False))
        if joint is not None:
            factor, interval, _ = joint_factor(joint, block_diag(*([C] * points.n_point)))
            row.update(factor_joint=factor, factor_joint_low=interval["lower"], factor_joint_high=interval["upper"])
    else:
        treated = _with_noise_as_treated(training, settings)
        terms = _cross_validation_pass(treated, settings, folds, config.validation.seed, seeds["cross_validation"], C,
                                       True, dataset.scale_powers)[1]
        row.update(_measures(terms, spread, C, noise_included=treated.output_noise_factor is not None))
    rng = np.random.default_rng(0)
    lower, upper = training.design.min(axis=0), training.design.max(axis=0)
    X = lower + (upper - lower) * rng.random((n_timed, len(lower)))
    times = []
    for _ in range(TIMING_REPEATS):
        start = time.perf_counter()
        emulator.predict(X)
        times.append(time.perf_counter() - start)
    row["predict_milliseconds"] = float(np.median(times) * 1e3)
    return row


COLUMNS = ["emulator", "error", "noise", "stated_error", "factor_needed", "factor_joint", "factor_joint_low",
           "factor_joint_high", "components", "fit_seconds", "predict_milliseconds", "failed"]


def compare(config: Config, dataset: Dataset, seeds: dict[str, int]) -> EmulatorComparison:
    """Fit and judge every emulator of ``comparison.emulators`` (or the standard list)."""
    from .validation import _with_noise_as_treated

    folds = config.validation.cross_validation_folds or min(DEFAULT_FOLDS, dataset.n_design)
    points = dataset.validation_points
    n_timed = max(1, config.inference.settings.nwalkers // 2)
    rows, entries = [], []
    todo = _entries(config)
    kept = config.validation.source_counterparts == "keep"
    with_source_run = None  # points on whose source runs some of the emulators are trained
    if (points is not None or kept) and dataset.source_design is not None and any(
            s is not None and s.multifidelity is not None for _, s, _ in todo):
        with_source_run = nested_fraction((dataset if points is None else points).design, dataset.source_design)[0]
        if with_source_run and not kept:
            warnings.warn(
                f"comparison: {with_source_run} of {points.n_point} validation points also have a source run at the same "
                "parameters, and the emulators with the source runs are trained on it. They know more there than "
                "elsewhere, so these points can favour them over the emulators on the target runs alone. Use validation "
                "points without source runs", PocketknifeWarning, stacklevel=2)
    # surmise may choose the number of components: the standard list's other libraries then take the number it kept.
    left_to_surmise = config.comparison.emulators is None and config.emulator.settings.pca_components == "auto"
    for position in range(len(todo)):
        name, settings, reason = todo[position]
        logger.info("comparing: %s", name)
        entry = {"emulator": name, "backend": None if settings is None else settings.backend,
                 "settings": None if settings is None else settings.model_dump(mode="json"), "warnings": []}
        row: dict[str, Any] = {"emulator": name}
        if settings is not None:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    row.update(_compare_one(settings, config, dataset, seeds, folds, n_timed))
                except Exception as error:  # noqa: BLE001 - any library's failure: listed, the others continue
                    reason = str(error) if isinstance(error, PocketknifeError) else f"{type(error).__name__}: {error}"
                    logger.debug("%s failed:\n%s", name, traceback.format_exc())
            entry["warnings"] = list(dict.fromkeys(
                str(w.message) for w in caught if issubclass(w.category, PocketknifeWarning)))
        row["failed"] = reason
        if position == 0 and left_to_surmise:
            if reason:
                todo[1:] = [(n, s, why and "it takes the number of components the configured emulator keeps, which was "
                             "not fitted; list the emulators in comparison.emulators, with their pca_components")
                            for n, s, why in todo[1:]]
            else:
                n_fitted = dataset.n_design if points is not None else dataset.n_design - -(-dataset.n_design // folds)
                todo = _entries(config, min(row["components"], n_fitted - 1, dataset.n_observable))
        if reason:
            logger.warning("%s: not compared: %s", name, reason)
        rows.append(row)
        entries.append(entry)
    table = pd.DataFrame(rows).reindex(columns=COLUMNS)
    table = table.astype({name: float for name in COLUMNS if name not in ("emulator", "components", "failed")})
    if table["failed"].notna().all():
        raise PocketknifeError("no emulator could be compared: " + "; ".join(
            f"{r['emulator']}: {r['failed']}" for r in rows))
    shared = _with_noise_as_treated(dataset.training_data(), config.emulator.settings).output_noise_factor is not None
    return EmulatorComparison(table=table, entries=entries, info={
        "judged_by": "validation_points" if points is not None else "cross_validation",
        "n_points": points.n_point if points is not None else dataset.n_design,
        "points_with_source_run": with_source_run,
        "folds": None if points is not None else folds,
        "folds_of_its_own": points is None and config.validation.cross_validation_folds is None,
        "n_design": dataset.n_design,
        "n_observable": dataset.n_observable,
        "points_per_timed_prediction": n_timed,
        "error_includes_simulation_noise": bool(shared and points is None),
    })


# --------------------------------------------------------------------------- outputs


def plot_comparison(result: EmulatorComparison, path: Path) -> str:
    """Per emulator, its error against the error it states, and the factor its covariance needs."""
    from .validation import short_inflation_text

    table = result.table[result.table["failed"].isna()].reset_index(drop=True)
    y = np.arange(len(table))
    fig, (left, right) = subplots(1, 2, figsize=(9.5, 1.4 + 0.42 * len(table)), sharey=True, layout="constrained")
    left.hlines(y, table["error"], table["stated_error"], color="0.8", lw=2, zorder=1)
    left.plot(table["error"], y, "o", color="#257de0", ms=8, mec="white", label="error")
    left.plot(table["stated_error"], y, "D", color="#f47230", ms=7, mec="white", label="stated error")
    left.set_xlim(0, 1.1 * float(np.nanmax(table[["error", "stated_error"]].to_numpy())))
    left.set_xlabel("rms over points and observables,\nin units of the spread over the design")
    for i in np.flatnonzero(table["error"].isna()):
        left.annotate("error below the simulations' noise", (0, i), xytext=(3, 7), textcoords="offset points",
                      fontsize=7, color="0.35")
    left.legend(fontsize=8, frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1))
    left.set_yticks(y, table["emulator"])
    left.set_ylim(len(table) - 0.5, -0.5)
    factor = table["factor_needed"].astype(float).to_numpy()
    right.axvline(1.0, color="0.5", lw=1, zorder=1)
    right.plot(factor, y, "o", color="#257de0", ms=8, mec="white")
    for i, value in enumerate(factor):
        if np.isfinite(value):
            right.annotate(short_inflation_text(value, ".2g"), (value, i), xytext=(0, 7), textcoords="offset points",
                           fontsize=8, color="0.25", ha="center")
    right.set_xscale("log")
    known = factor[np.isfinite(factor)]
    if len(known):
        right.set_xlim(min(0.5, 0.7 * known.min()), max(2.0, 1.4 * known.max()))
    ticks = [t for t in (0.01, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100) if right.get_xlim()[0] <= t <= right.get_xlim()[1]]
    right.set_xticks(ticks, [f"{t:g}" for t in ticks])
    right.set_xticks([], minor=True)
    right.set_xlabel("factor needed on the emulator covariance\n(right of 1: overconfident)")
    for ax in (left, right):
        ax.grid(axis="x", color="0.92", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    return save(fig, path)


def error_text(row) -> str:
    """A table row's error; empty there if nothing is left of it after subtracting the simulations' noise."""
    return f"below the noise ({row['noise']:.2g})" if pd.isna(row["error"]) else f"{row['error']:.3g}"


def summary_lines(result: EmulatorComparison) -> list[str]:
    from .report import markdown_table
    from .validation import inflation_text, interval_text

    info = result.info
    if info["judged_by"] == "validation_points":
        how = (f"Every emulator was fitted on the {info['n_design']} design points and compared with the simulated "
               f"values at the {info['n_points']} validation points.")
    else:
        how = (f"Every emulator was cross-validated on the {info['n_design']} design points, with the same "
               f"{info['folds']} folds"
               + (" (this comparison's own: validation.cross_validation_folds is null)" if info["folds_of_its_own"] else "")
               + ". The fits in the folds have fewer runs than the final emulator.")
    if info["points_with_source_run"]:
        how += (f" {info['points_with_source_run']} of the {info['n_points']} points also have a source run at the same "
                "parameters, on which the emulators with the source runs are trained: their errors tend to be smaller "
                "there than at new parameter points.")
    ok = result.table[result.table["failed"].isna()]
    rows = []
    for _, r in ok.iterrows():
        row = {"emulator": r["emulator"],
               "error": error_text(r),
               "stated error": f"{r['stated_error']:.3g}",
               "factor needed": inflation_text(r["factor_needed"], ".2f")}
        if info["judged_by"] == "validation_points":
            row["factor needed, jointly (95 % interval)"] = (
                "no covariance between points" if pd.isna(r["factor_joint_low"]) else
                f"{inflation_text(r['factor_joint'], '.2f')} "
                f"({interval_text(r['factor_joint_low'], r['factor_joint_high'])})")
        rows.append({**row, "components": int(r["components"]), "fit (s)": f"{r['fit_seconds']:.2g}",
                     "prediction (ms)": f"{r['predict_milliseconds']:.2g}"})
    lines = [how, "", markdown_table(pd.DataFrame(rows)), "",
             "- error: rms of prediction - simulated value over points and observables, in units of each observable's "
             "spread over the design" + (" (it includes the simulations' noise, as the stated error does: noise shared "
                                         "between design points)" if info["error_includes_simulation_noise"] else
                                         "" if not ok["noise"].max() > 0 else
                                         "; the simulations' own noise is subtracted, "
                                         f"{ok['noise'].max():.2g} in these units, and errors well below it are uncertain")
             + ".",
             "- stated error: the same average of the emulator's own standard deviations. The two need not be equal for "
             "a good emulator: what matters for a posterior is the factor.",
             "- factor needed: on the emulator's covariance, for its errors along the directions the parameters move the "
             "prediction in to be as large as stated. Above 1 the emulator is overconfident; it is measured from "
             f"{info['n_points']} points, so differences of a few tens of per cent mean little. Before any "
             "`likelihood.emulator_inflation`."]
    if info["judged_by"] == "validation_points":
        lines.append("- jointly: the same with the emulator's covariance between the points, and the range of factors "
                     "the points allow. Compare emulators by the other column, which all of them have.")
    lines += [f"- fit: on the whole design; prediction: {info['points_per_timed_prediction']} points at once (one emcee "
              "call), on this machine.", ""]
    failed = result.table[result.table["failed"].notna()]
    if len(failed):
        lines += ["## Not compared", ""] + [f"- {r['emulator']}: {r['failed']}" for _, r in failed.iterrows()] + [""]
    noted = [e for e in result.entries if e["warnings"]]
    if noted:
        lines += ["## Warnings by emulator", ""]
        lines += [f"- {e['emulator']}: {message}" for e in noted for message in e["warnings"]] + [""]
    return lines


def run_comparison(config: str | Path | Config, output_root: str | Path | None = None):
    """``bpk compare-emulators``: writes ``<output_root>/<run.name>-emulators/<timestamp>`` and returns the
    record, whose ``comparison`` is the :class:`EmulatorComparison`."""
    from .runner import (
        RunRecord,
        _archive_inputs,
        _now,
        _stage,
        _study,
        _write_json,
        create_run_directory,
        derive_seeds,
    )

    @dataclass(eq=False)
    class ComparisonRecord(RunRecord):
        """A `bpk compare-emulators` run: the run record plus its result."""

        comparison: EmulatorComparison | None = None

    started = _now()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if not isinstance(config, Config):
            config = load_config(config, output_root)
        elif output_root is not None:
            raise ValueError("output_root override requires a configuration path")
        dataset = load_dataset(config)
    out = create_run_directory(config.output_root / f"{config.run.name}-emulators")
    record = ComparisonRecord(run_dir=out, config=config, dataset=dataset, seeds=derive_seeds(config.run.seed),
                              preflight={}, started=started)
    with _study(record, "comparison", "bpk compare-emulators", caught):
        with _stage(record, "archive"):
            _archive_inputs(record, [settings for _, settings, _ in _entries(config) if settings is not None])
        with _stage(record, "comparison"):
            result = compare(config, dataset, record.seeds)
            record.comparison = result
            result.table.to_csv(out / "emulators.csv", index=False)
            _write_json(out / "comparison.json", {**result.info, "emulators": [
                {**entry, **{k: (None if pd.isna(v) else v) for k, v in row.items() if k != "emulator"}}
                for entry, row in zip(result.entries, result.table.to_dict("records"))]})
        with _stage(record, "report"):
            (out / "figures").mkdir()
            figure = drawn(plot_comparison, result, out / "figures" / "emulators.png")
            record.figures = [] if figure is None else [figure]
            lines = [f"# Emulators compared: {config.run.name}", ""] + summary_lines(result)
            lines += [f"![{Path(name).stem}](figures/{name})" for name in record.figures] + [""]
            if record.warnings:
                lines += ["## Warnings", ""] + [f"- [{w['stage']}] {w['message']}" for w in record.warnings] + [""]
            (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return record


__all__ = ["EmulatorComparison", "compare", "run_comparison", "standard_emulators"]
