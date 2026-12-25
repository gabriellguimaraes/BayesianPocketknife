"""Figures and the Markdown run summary."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import corner
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from scipy import stats

from ._figures import drawn, new_figure, save, subplots
from .emulator import single_best_run
from .inference import significant_digits
from .validation import inflation_text

if TYPE_CHECKING:
    from .runner import RunRecord

DETERMINISTIC_ASSUMPTION = (
    "Simulator outputs are deterministic (no training noise); the GP jitter is numerical regularization only."
)
_NOISY_COMMON = (
    "The projected noise variance is fixed per-point GP observation noise of each retained component "
    "(cross-component noise correlation neglected); its expected contribution is subtracted from the "
    "truncation covariance. The emulator predicts the latent mean."
)
_LEARNED_NOISE = ("a learned noise term independent between design points (capped at the supplied noise; left out of "
                  "predictions)")
_SET_NOISE = ("a noise term independent between design points (set to the share of the supplied noise that the other runs' "
              "noise does not predict; left out of predictions)")
_LEARNED_SOURCE_NOISE = "a learned noise term independent between runs"
_SET_SOURCE_NOISE = ("a noise term independent between runs (set to the share of their supplied noise that the other "
                     "source runs' noise does not predict)")
NOISY_ASSUMPTIONS = {
    "independent_standard_errors": (
        "Simulated values = latent simulator mean + Gaussian noise with the supplied standard errors, "
        "treated as known and independent between observables and design points (correlations between "
        "observables computed from the same simulated events are neglected). " + _NOISY_COMMON
    ),
    "correlated_standard_errors": (
        "Simulated values = latent simulator mean + Gaussian noise with the supplied standard errors and "
        "the supplied correlation between observables, treated as known (one matrix shared by all design "
        "points, whose variation across the design is then neglected, or one matrix per design point); "
        "noise is independent between design points. " + _NOISY_COMMON
    ),
    "design_correlated_standard_errors": (
        "Simulated values = latent simulator mean + Gaussian noise with the supplied standard errors, "
        "correlated between observables and between design points (common random numbers) as given by the "
        "supplied factor. The noise shared between design points is a smooth function of the parameters "
        "that the data cannot tell apart from the simulator: the emulator models the realized output (the "
        "simulator plus this realization of the shared noise) as one function, with " + _LEARNED_NOISE + " and the "
        "training-residual truncation covariance, nothing subtracted. The latent prediction adds the realized "
        "noise at each point, Phi(x) Phi(x)^T, with Phi the supplied factor averaged over nearby design points "
        "(Gaussian kernel weights, length scales chosen by leave-one-out). Validation, cross-validation and "
        "closure mocks compare held-out simulations that share the training random numbers with the emulated "
        "realized output, plus their own noise not shared between runs (the share of their supplied noise "
        "covariance that the other runs' noise does not predict: the leave-one-out error fraction)."
    ),
}
_PLUG_IN_HYPERPARAMETERS = "plug-in (maximum marginal likelihood) hyperparameters."
LIKELIHOOD_ASSUMPTION = (
    "Gaussian likelihood with C_total(theta) = C_measurement + C_emulator(theta): measurement and "
    "emulator errors are assumed independent; no model discrepancy term."
)
EXACT_EMULATOR_ASSUMPTION = (
    "Gaussian likelihood with C_total = C_measurement: likelihood.emulator_uncertainty is false, so the emulator "
    "covariance is left out (it is used in the validation only) and the emulator mean is taken as exact; no model "
    "discrepancy term."
)
EMULATOR_ASSUMPTION = (
    "Emulator: per-observable output scaling (training spread, or the measurement standard errors with "
    "output_scaling: measurement_sd), PCA truncated to k components, one independent GP per "
    "retained component (ARD Matern-5/2), " + _PLUG_IN_HYPERPARAMETERS
)
AVERAGED_HYPERPARAMETERS = (
    "hyperparameters{rho} averaged over draws from their posterior ({prior} prior), so that the emulator covariance includes "
    "their uncertainty.")
SURMISE_ASSUMPTION = (
    "Emulator: surmise's {method} on outputs scaled to unit training spread: its principal components and one independent "
    "GP per component (products of Matern-3/2 kernels) with plug-in (penalized maximum likelihood) hyperparameters."
)
COVARIANCE_ASSUMPTION = (
    "Emulator covariance = GP component variances propagated through PCA reconstruction and output "
    "scaling + a constant PCA-truncation covariance estimated from training residuals (in-sample)."
)
_MULTIFIDELITY_BASIS = (
    "Emulator: two fidelities, trained on the target runs (the design) and the runs of a source model, predicting the "
    "target. Per-observable output scaling common to both (their mean variance, or the measurement standard errors "
    "with output_scaling: measurement_sd), each centred on its own mean, and one PCA basis common to both (each "
    "fidelity weighing equally), truncated to k components. "
)
#: By emulator.settings.multifidelity.model; each replaces EMULATOR_ASSUMPTION.
MULTIFIDELITY_ASSUMPTIONS = {
    "linear": _MULTIFIDELITY_BASIS + (
        "Per retained component, independently: target = rho x source + discrepancy (autoregressive model; Kennedy and "
        "O'Hagan 2000), with rho constant in the parameters, and the source and the discrepancy independent GPs (ARD "
        "Matern-5/2), fitted jointly; " + _PLUG_IN_HYPERPARAMETERS),
    "nonlinear": _MULTIFIDELITY_BASIS + (
        "Per retained component, independently: target(x) = g(x, source(x)) (nonlinear autoregressive model; Perdikaris "
        "et al. 2017), with the source and g GPs (ARD Matern-5/2), fitted one after the other, and the source's "
        "uncertainty propagated by Monte Carlo; plug-in (maximum marginal likelihood) hyperparameters."),
}
MULTIFIDELITY_COVARIANCE_ASSUMPTION = COVARIANCE_ASSUMPTION.replace(
    "training residuals (in-sample)", "the target runs' residuals (in-sample)")
ASSUMPTIONS = [
    "Independent uniform priors on finite intervals.",  # replaced per run by _prior_assumption
    DETERMINISTIC_ASSUMPTION,
    EMULATOR_ASSUMPTION,
    COVARIANCE_ASSUMPTION,
    LIKELIHOOD_ASSUMPTION,
    "Inference uses the emulator refit on all design points unless validation.refit_on_all_data is false; "
    "the holdout validation describes the emulator fitted on the training subset.",
    "emcee walkers of one ensemble are not independent chains; convergence is judged from integrated "
    "autocorrelation times and acceptance fractions with heuristic thresholds.",
]


SCALE_ASSUMPTION = (
    "Scale parameters multiply selected observables of the model as value ** power: the emulator mean "
    "and the emulator covariance are scaled; the measurement covariance is not. The emulator is "
    "evaluated at the emulated parameters only."
)


def _prior_assumption(parameters) -> str:
    if all(p.prior.kind == "uniform" for p in parameters):
        return ASSUMPTIONS[0]
    described = "; ".join(f"{p.name}: {p.prior.describe()}" for p in parameters)
    return f"Independent priors (truncated ones renormalized): {described}."


def _treated_noise(record: RunRecord) -> tuple[str, str]:
    """How the noise of the design runs and of the source runs was treated: the configured mode, except that runs
    which share no noise under design_correlated_standard_errors are treated as independent ones."""
    mode, d = record.config.emulator.settings.training_noise, record.dataset
    if mode != "design_correlated_standard_errors":
        return mode, mode
    return tuple("correlated_standard_errors" if corr is not None else mode
                 for corr in (d.simulation_corr, d.source_simulation_corr))


def _noise_assumption(record: RunRecord) -> str | None:
    mode, source_mode = _treated_noise(record)
    text = NOISY_ASSUMPTIONS.get(mode)
    if record.dataset.source_design is None or mode == source_mode:
        return text
    if source_mode == "design_correlated_standard_errors":
        return text + (
            " This describes the target runs. The source runs' noise is also correlated between runs (common random "
            "numbers): their realized output, the simulator plus this realization of the shared noise, is emulated, "
            "with " + _LEARNED_SOURCE_NOISE + "."
        )
    return text + (" This describes the target runs. The source runs share no noise: theirs is known noise, "
                   "independent between runs.")


def assumptions(record: RunRecord) -> list[str]:
    noisy = _noise_assumption(record)
    result = [noisy if a is DETERMINISTIC_ASSUMPTION and noisy else a for a in ASSUMPTIONS]
    result[0] = _prior_assumption(record.dataset.parameters)
    mf = record.config.emulator.settings.multifidelity
    if mf is not None:
        result[result.index(EMULATOR_ASSUMPTION)] = MULTIFIDELITY_ASSUMPTIONS[mf.model]
        result[result.index(COVARIANCE_ASSUMPTION)] = MULTIFIDELITY_COVARIANCE_ASSUMPTION
    settings = record.config.emulator.settings
    if settings.hyperparameters == "averaged":
        prior = settings.averaging.prior if settings.averaging else "saas"
        for learned, instead in ((_LEARNED_NOISE, _SET_NOISE), (_LEARNED_SOURCE_NOISE, _SET_SOURCE_NOISE),
                                 (_PLUG_IN_HYPERPARAMETERS, AVERAGED_HYPERPARAMETERS.format(
                                     prior=prior, rho="" if mf is None else " (rho among them)"))):
            result = [text.replace(learned, instead) for text in result]
    if settings.backend == "surmise":
        result[result.index(EMULATOR_ASSUMPTION)] = SURMISE_ASSUMPTION.format(method=settings.method)
        if settings.truncation_error == "library":
            result[result.index(COVARIANCE_ASSUMPTION)] = (
                "Emulator covariance = surmise's own: the GP component variances propagated to the observables"
                + (" + its residual variance per observable." if settings.method == "PCGP" else
                   "; the error of the components left out is not included."))
        if settings.training_noise != "deterministic":
            from .backends import _SURMISE_NOISE

            text = _SURMISE_NOISE[settings.method]
            result[1] = f"Training noise in the emulator: {text}."
    if not record.config.likelihood.emulator_uncertainty:
        result[result.index(LIKELIHOOD_ASSUMPTION)] = EXACT_EMULATOR_ASSUMPTION
    inflation = _inflation_assumption(record)
    if inflation:
        result.insert(4, inflation)
    if any(p.is_scale for p in record.dataset.parameters):
        result.insert(4, SCALE_ASSUMPTION)
    return result


def _inflation_assumption(record: RunRecord) -> str | None:
    likelihood = record.config.likelihood
    setting = likelihood.emulator_inflation
    if setting == "none" or record.validation is None or not likelihood.emulator_uncertainty:
        return None
    from .runner import emulator_inflation

    # A run stopped inside its cross-validation has no factor yet.
    known = setting != "cross_validated" or "cross_validation" in record.validation.metrics
    factor = f"{emulator_inflation(record):.3g}" if known else "a factor that this run did not get to"
    how = ("estimated by cross-validation along the directions the parameters move the prediction in, at least 1"
           if setting == "cross_validated" else "given in the configuration")
    return (f"The likelihood multiplies the emulator covariance by {factor} "
            f"(likelihood.emulator_inflation, {how}): the GP variances and the truncation covariance (and, with "
            "noise shared between design points, the terms driven by the noise model) are taken to understate "
            "the emulator error by one common factor.")


def _label(parameter) -> str:
    return f"{parameter.label} [{parameter.unit}]" if parameter.unit else parameter.label


# --------------------------------------------------------------------------- figures


def plot_design(record: RunRecord, path: Path) -> str:
    dataset = record.dataset
    parameters = dataset.emulated_parameters  # the design columns
    p = len(parameters)
    test = set(record.validation.test.design_ids) if record.validation else set()
    is_test = np.array([d in test for d in dataset.design_ids])
    truth = dataset.truth_vector()
    if truth is not None:
        truth = truth[dataset.emulated_index]
    size = max(p - 1, 1)
    fig, axes = subplots(size, size, figsize=(3.2 * size + 0.8, 3.2 * size), squeeze=False)
    if p == 1:
        ax = axes[0, 0]
        x = dataset.design[:, 0]
        ax.plot(x[~is_test], np.zeros((~is_test).sum()), "o", ms=4, label="training")
        ax.plot(x[is_test], np.zeros(is_test.sum()), "x", ms=6, label="held out")
        ax.axvspan(parameters[0].lower, parameters[0].upper, color="0.9", zorder=0, label="prior")
        if truth is not None:
            ax.axvline(truth[0], color="C3", label="truth")
        ax.set_yticks([])
        ax.set_xlabel(_label(parameters[0]))
        ax.legend(fontsize=8)
        return save(fig, path)
    for i in range(1, p):
        for j in range(p - 1):
            ax = axes[i - 1, j]
            if j >= i:
                ax.axis("off")
                continue
            px, py = parameters[j], parameters[i]
            ax.add_patch(Rectangle((px.lower, py.lower), px.width, py.width, fill=False, ls="--",
                                   color="0.5", label="prior support"))
            ax.plot(dataset.design[~is_test, j], dataset.design[~is_test, i], "o", ms=3, label="training")
            ax.plot(dataset.design[is_test, j], dataset.design[is_test, i], "x", ms=6, label="held out")
            if truth is not None:
                ax.plot(truth[j], truth[i], "*", color="C3", ms=12, label="truth")
            if i == p - 1:
                ax.set_xlabel(_label(px))
            if j == 0:
                ax.set_ylabel(_label(py))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Design points and prior support")
    return save(fig, path)


def plot_validation(record: RunRecord, path: Path) -> str:
    result = record.validation
    labels = dict(zip(record.dataset.observables["observable_id"], record.dataset.observables["label"]))
    m = len(result.test.observable_ids)
    ncols = math.ceil(math.sqrt(m + 1))
    nrows = math.ceil((m + 1) / ncols)
    fig, axes = subplots(nrows, ncols, figsize=(2.8 * ncols, 2.6 * nrows), squeeze=False)
    flat = axes.ravel()
    sd, se = result.prediction.sd, result.target_se
    included = result.prediction_includes_target_noise
    noisy = result.test.output_se is not None and not included
    for j, obs in enumerate(result.test.observable_ids):
        ax = flat[j]
        truth, mean = result.test.outputs[:, j], result.prediction.mean[:, j]
        ax.errorbar(truth, mean, yerr=2 * sd[:, j], xerr=2 * se[:, j] if noisy else None,
                    fmt="o", ms=3, lw=1, capsize=2)
        low, high = min(truth.min(), mean.min()), max(truth.max(), mean.max())
        ax.plot([low, high], [low, high], color="0.5", lw=0.8)
        ax.set_title(labels.get(obs) or obs, fontsize=8)
        ax.tick_params(labelsize=7)
    z = ((result.test.outputs - result.prediction.mean) / result.comparison_sd).ravel()
    ax = flat[m]
    ax.hist(z, bins=int(np.clip(np.sqrt(z.size), 5, 30)), density=True, color="C1", alpha=0.7)
    grid = np.linspace(min(-4, z.min()), max(4, z.max()), 200)
    ax.plot(grid, stats.norm.pdf(grid), color="k", lw=1)
    ax.set_title("standardized errors z", fontsize=8)
    for ax in flat[m + 1 :]:
        ax.axis("off")
    fig.suptitle(
        "Held-out emulator predictions (±2 sd) vs simulator outputs"
        + (" (±2 standard errors); z includes both" if noisy else "")
        + ("; predictions of the noisy values, given the training noise" if included else "")
    )
    fig.supxlabel("simulated", fontsize=9)
    fig.supylabel("predicted", fontsize=9)
    fig.tight_layout()
    return save(fig, path)


def plot_trace(record: RunRecord, path: Path) -> str:
    result, dataset = record.inference, record.dataset
    p = dataset.n_parameter
    fig, axes = subplots(p + 1, 1, figsize=(8, 1.8 * (p + 1)), sharex=True, squeeze=False)
    for j, parameter in enumerate(dataset.parameters):
        ax = axes[j, 0]
        ax.plot(result.chain[:, :, j], color="k", alpha=0.15, lw=0.4)
        ax.axvline(result.discard, color="C3", lw=1)
        ax.set_ylabel(parameter.name)
    log_prob = result.log_prob
    finite = np.isfinite(log_prob)
    axes[p, 0].plot(np.where(finite, log_prob, np.nan), color="k", alpha=0.15, lw=0.4)
    axes[p, 0].axvline(result.discard, color="C3", lw=1)
    post = log_prob[result.discard :][finite[result.discard :]]
    if post.size:
        low, high = np.percentile(post, [0.5, 100.0])
        pad = 0.15 * max(high - low, 1e-9)
        axes[p, 0].set_ylim(low - pad, high + pad)
    axes[p, 0].set_ylabel("log posterior\n(post-burn-in range)")
    axes[p, 0].set_xlabel("step (red line: end of discarded burn-in)")
    fig.suptitle("emcee walker traces")
    return save(fig, path)


def _math_number(x: float, digits: int) -> str:
    """``x`` with ``digits`` significant digits for a formula: 0.050, 1235, but 1.2 x 10^-5."""
    if x == 0 or 1e-4 <= abs(x) < 1e6:
        return f"{x:.{0 if x == 0 else max(0, digits - 1 - math.floor(math.log10(abs(x))))}f}"
    mantissa, exponent = f"{x:.{digits - 1}e}".split("e")
    return rf"{mantissa} \times 10^{{{int(exponent)}}}"


def plot_corner(record: RunRecord, path: Path) -> str:
    dataset = record.dataset
    samples = record.inference.flat_samples()
    size = 2.8 * dataset.n_parameter + 1.2
    fig = corner.corner(
        samples,
        fig=new_figure(figsize=(size, size)),
        label_kwargs={"fontsize": 9},
        labels=[_label(p) for p in dataset.parameters],
        # corner cannot draw truth lines on a single panel: with one parameter the line is added below.
        truths=dataset.truth_vector() if dataset.n_parameter > 1 else None,
        truth_color="C3",
        quantiles=[0.16, 0.5, 0.84],
    )
    # Not corner's own titles: they have a fixed number of digits, whatever the width.  Names, as the long labels
    # overlap the neighbouring panels.
    for i, (name, x) in enumerate(zip(dataset.parameter_names, samples.T)):
        low, middle, high = np.quantile(x, [0.16, 0.5, 0.84])
        value = _math_number(middle, significant_digits(middle, min(middle - low, high - middle), 3))
        fig.axes[i * (dataset.n_parameter + 1)].set_title(
            f"{name} = ${{{value}}}_{{-{_math_number(middle - low, 2)}}}^{{+{_math_number(high - middle, 2)}}}$",
            fontsize=9)
    if dataset.truth is not None and dataset.n_parameter == 1:
        fig.axes[0].axvline(dataset.truth_vector()[0], color="C3")
    fig.suptitle("Posterior" + (" (red: truth)" if dataset.truth else ""), y=1.04)
    return save(fig, path)


def plot_model_vs_measurement(record: RunRecord, path: Path) -> str:
    table = record.predictive.summary_table()
    observables = record.dataset.observables
    group_of = [g if g else "(ungrouped)" for g in observables["group"]]
    groups = list(dict.fromkeys(group_of))
    members = {g: [o for o, h in zip(observables["observable_id"], group_of) if h == g] for g in groups}
    if len(groups) <= 4:
        ratios = [max(len(members[g]), 2) for g in groups]
        fig, axes = subplots(1, len(groups), figsize=(min(0.6 * sum(ratios) + 2.5, 24), 4.0),
                                 gridspec_kw={"width_ratios": ratios}, squeeze=False)
    else:
        ncols = 3
        nrows = math.ceil(len(groups) / ncols)
        fig, axes = subplots(nrows, ncols, figsize=(15, 3.8 * nrows), squeeze=False)
    levels = {lv: table[table["level"] == lv].set_index("observable_id") for lv in
              ("emulator_mean", "latent", "replicate")}
    for ax, group in zip(axes.ravel(), groups):
        ids = members[group]
        x = np.arange(len(ids))
        rep, lat, mean = (levels[lv].loc[ids] for lv in ("replicate", "latent", "emulator_mean"))
        ax.vlines(x, rep["q050"], rep["q950"], lw=12, color="C0", alpha=0.2, label="new measurement, 90%")
        ax.vlines(x, lat["q050"], lat["q950"], lw=6, color="C0", alpha=0.6, label="simulator output, 90%")
        ax.plot(x, mean["q500"], "_", color="C0", ms=14, mew=2, label="emulator mean, median")
        ax.errorbar(x + 0.25, lat["measured"], yerr=lat["measurement_sd"], fmt="o", color="k", ms=4,
                    capsize=2, label="measurement ±1 sd")
        ax.set_xlim(-0.6, len(ids) - 0.3)
        ax.set_xticks(x, ids, rotation=60, ha="right", fontsize=7)
        ax.set_title(group, fontsize=9)
    for ax in axes.ravel()[len(groups) :]:
        ax.axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Posterior predictive vs measurement")
    fig.tight_layout()
    return save(fig, path)


def make_figures(record: RunRecord) -> list[str]:
    directory = record.run_dir / "figures"
    directory.mkdir(exist_ok=True)
    figures = [
        drawn(plot_design, record, directory / "design_coverage.png"),
        drawn(plot_validation, record, directory / "validation.png"),
        drawn(plot_trace, record, directory / "trace.png"),
        drawn(plot_corner, record, directory / "corner.png"),
        drawn(plot_model_vs_measurement, record, directory / "model_vs_measurement.png"),
    ]
    return [name for name in figures if name is not None]


# --------------------------------------------------------------------------- summary


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(value)
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "n/a" if np.isnan(value) else str(value)
        return f"{value:.{digits}g}"
    return str(value)


def _with_sd(value: float, sd: float, digits: int = 4) -> str:
    """``value`` with at least ``digits`` significant digits, and as many as show two digits of its ``sd``."""
    return _fmt(float(value), significant_digits(value, sd, digits))


def markdown_table(frame: pd.DataFrame, digits: int = 4) -> str:
    def line(cells) -> str:  # a name such as dN/d|eta| or <pT> must not end the cell or start an HTML tag
        return "| " + " | ".join(re.sub(r"\||<(?=[A-Za-z/!?])", r"\\\g<0>", cell) for cell in cells) + " |"

    rows = [line(_fmt(v, digits) for v in row) for row in frame.itertuples(index=False)]
    return "\n".join([line(str(c) for c in frame.columns), line("---" for _ in frame.columns), *rows])


def _section_inputs(record: RunRecord) -> list[str]:
    d, pre = record.dataset, record.preflight
    lines = ["## Inputs", ""]
    lines.append(
        f"{d.n_parameter} parameters, {d.n_observable} observables, {d.n_design} design points "
        f"({pre['n_train']} training / {pre['n_test']} held out). Measurement covariance: "
        f"`{d.measurement_cov_mode}`. Training noise: `{pre.get('training_noise', 'deterministic')}`."
        + (f" The {' and '.join(pre['runs_that_share_no_noise'])} runs share no noise (no two have a common column in "
           "their factor), so they are treated as independent runs, not as common random numbers."
           if "runs_that_share_no_noise" in pre else "")
    )
    if "simulation_se_over_measurement_sd" in pre:
        r = pre["simulation_se_over_measurement_sd"]
        lines.append("")
        lines.append(
            f"Simulation standard error / measurement sd (median over design points, per observable): "
            f"median {_fmt(r['median_over_observables'], 3)} over observables, largest "
            f"{_fmt(r['max'], 3)} (`{r['max_observable']}`)."
        )
    lines.append("")
    lines.append(f"Parameter order: {', '.join(d.parameter_names)}.")
    scale = [p for p in d.parameters if p.is_scale]
    if scale:
        lines.append(
            "Scale parameters (sampled, not emulated; they multiply the model prediction and its emulator "
            "covariance, not the measurement covariance): "
            + "; ".join(f"`{p.name}` on {', '.join(t.describe() for t in p.scales)}" for p in scale)
            + "."
        )
    obs = list(d.observable_ids)
    shown = ", ".join(obs[:30]) + (f", ... ({len(obs)} in total)" if len(obs) > 30 else "")
    lines.append(f"Observable order: {shown}.")
    extra = [c for c in d.observables.columns if c not in ("observable_id", "label", "unit", "group")]
    if extra:
        lines.append(f"Observable metadata columns carried through: {', '.join(extra)}.")
    if record.provenance.get("inputs"):
        lines += ["", "| input | stored as | sha256 (first 16) |", "| --- | --- | --- |"]
        for role, info in record.provenance["inputs"].items():
            lines.append(f"| {role} | `{info['stored_as']}` | `{info['sha256'][:16]}` |")
    return lines + [""]


def _section_coverage(record: RunRecord) -> list[str]:
    if record.coverage is None:
        return []
    c = record.coverage

    def limits(low: float, high: float) -> str:
        return f"[{_with_sd(low, high - low)}, {_with_sd(high, high - low)}]"

    rows = [
        {
            "parameter": name,
            "prior": v.get("distribution") or limits(*v["prior"]),
            "design range": limits(*v["design_range"]),
            "prior fraction uncovered": v["prior_fraction_below_design"] + v["prior_fraction_above_design"],
        }
        for name, v in c["per_parameter"].items()
    ]
    lines = ["## Prior support vs design coverage", "", markdown_table(pd.DataFrame(rows), 3), ""]
    lines.append(
        f"Fraction of prior volume farther than 2x the median design spacing ({_fmt(c['median_design_spacing'], 3)}, "
        f"prior-scaled units) from any design point: {_fmt(c['prior_fraction_far_from_design'], 3)}."
    )
    if record.posterior_coverage is not None:
        pc = record.posterior_coverage
        whose = ""
        if record.dataset.source_design is not None:
            target_only = record.emulator.metadata()["input_scaling"].get("target_lower")
            whose = (" (the target runs')" if target_only else
                     " (of the target and source runs together: this emulator was saved without the target runs' own)")
        lines.append(
            f"Posterior samples outside the emulator training bounds" + whose + ": "
            f"{_fmt(pc['fraction_outside_training_bounds'], 3)}."
        )
    return lines + [""]


def _emulator_name(settings) -> str:
    return {"sklearn": "scikit-learn PCA-GP", "gpy": "PCA-GP with GPy's GPs"}.get(
        settings.backend) or f"surmise's {settings.method}"


def _section_emulator(record: RunRecord) -> list[str]:
    if record.emulator is None:
        return []
    meta = record.emulator.metadata()
    pca, trunc = meta["pca"], meta["truncation"]
    lines = ["## Emulator", ""]
    mf = meta.get("multifidelity")
    averaged = record.config.emulator.settings.hyperparameters == "averaged"
    if mf:
        refit = record.config.validation.refit_on_all_data

        def ranges(name):
            return mf.get(name + "_68") or [None] * len(mf[name])

        lines.append(
            f"Multifidelity PCA-GP ({mf['implementation']}, {mf['model']} model) fitted on {mf['n_target']} target "
            f"runs ({'the design' if refit else 'the training part of the holdout split'}) and {mf['n_source']} source runs ({mf['nested_target_points']} of the target points "
            f"also have a source run); one PCA basis for both fidelities, whose {pca['n_components']} components "
            f"retain {_fmt(pca['target_retained_variance_fraction'], 6)} of the target runs' scaled variance. "
            + ("Per component" + (" (median and 68 % range of the hyperparameter draws)" if averaged else "")
               + ", rho (source coefficient) " + ", ".join(map(_with_range, mf["rho"], ranges("rho")))
               + ("" if None in mf["source_share_of_target_variance"] else
                  ("; source share of the variation over the target runs " if averaged else
                   "; source share of the target variance ")
                  + ", ".join(map(_with_range, mf["source_share_of_target_variance"],
                                  ranges("source_share_of_target_variance")))) + "."
               if None not in mf["rho"] else "")
        )
        if absent := mf.get("parameters_absent_from_source"):
            lines += ["", f"The source model does not have {', '.join(f'`{name}`' for name in absent)} (its runs give one "
                      "value for it, far from the design): the effect is learned from the target runs alone."]
        rescale = mf.get("source_output_rescale")
        if rescale:
            lines.append("")
            lines.append(
                "The spread of the source outputs over their runs differs from the target's by more than a factor 3 for "
                "at least one observable (other units or normalization?): before the fit, each observable's source "
                f"outputs were multiplied by the target's spread over the source's ({_fmt(min(rescale), 3)} to "
                f"{_fmt(max(rescale), 3)}).")
        lines.append("")
    lines.append(
        (f"Output scaling: `{record.config.emulator.settings.output_scaling}`. " if mf else
         f"{_emulator_name(record.config.emulator.settings)} fitted on {meta['n_train']} design points; {pca['n_components']} components retain "
         f"{_fmt(pca['retained_variance_fraction'], 6)} of the scaled output variance "
         f"(output scaling: `{record.config.emulator.settings.output_scaling}`). ")
        + f"Truncation covariance ({'surmise' if trunc['method'] == 'library' else 'training residuals'}): trace fraction {_fmt(trunc['fraction_of_standardized_variance'], 3)}, "
        f"rank {trunc['rank']}."
        + (f" GP jitter {_fmt(meta['jitter']['value'])} (numerical regularization)."
           if meta["jitter"]["value"] is not None else "")
    )
    if averaged:
        chains = [gp["averaging"] for gp in meta["gaussian_processes"]]
        effective = min(c["effective_draws"] or 0 for c in chains)
        lines += ["", f"GP hyperparameters averaged over {chains[0]['draws']} posterior draws per component "
                  f"({chains[0]['prior']} prior; {chains[0]['steps']} emcee steps, at least {effective:.0f} independent "
                  "draws). The table gives the draws' medians."]
    noise = meta["training_noise"]
    if noise["mode"] != "deterministic":
        lines.append("")
        shared = noise["mode"] == "design_correlated_standard_errors"
        if shared:
            source = (record.dataset.simulation_corr_info or {}) if record.dataset is not None else {}
            estimated = source.get("source") == "replicates"
            origin = (("Training noise: standard errors and noise correlation between design points estimated from "
                       f"{source.get('n_replicates')} "
                       f"{'banks' if source.get('kind') == 'banks' else 'bootstrap replicates'}")
                      if estimated else
                      "Training noise: supplied standard errors, correlated between design points (factor of rank "
                      f"{noise['noise_correlation']['rank']})")
            interpolation = noise["factor_interpolation"]
            lines.append(
                origin + "; the emulator models the realized output (the simulator plus this realization of the "
                "shared noise), and the latent prediction adds the realized noise at each point, the factor "
                "averaged over nearby design points (length scales "
                + ", ".join(_fmt(v, 3) for v in interpolation["length_scales_unit_inputs"]) + " in unit inputs; "
                f"leave-one-out error fraction {_fmt(interpolation['leave_one_out_error_fraction'], 3)}: the share "
                "of a run's noise not shared with its neighbours, added for held-out runs that share the training "
                "random numbers). "
                + ("Noise independent between design points, in every component: set to that share of the supplied noise, "
                   "not learned" if noise.get("independent_noise_set") else
                   "Learned noise independent between design points: "
                   f"{_fmt(noise['independent_noise_share'], 3)} of the supplied noise in the retained components (by "
                   "component " + ", ".join(_fmt(v, 3) for v in noise["independent_noise_share_by_component"]) + ")")
                + ". Mean noise "
                f"variance / output variance {_fmt(noise['mean_noise_variance_over_output_variance'], 3)}. "
                f"Truncation covariance trace (standardized) {_fmt(noise['truncation_trace'], 3)}, nothing "
                "subtracted."
                + _source_noise_text(record, noise)
            )
        else:
            lines.append(
                ("Training noise: supplied standard errors are fixed per-point GP observation noise"
                 if record.config.emulator.settings.backend != "surmise" else f"Training noise: {noise['model']}")
                + ". Mean noise "
                f"variance / output variance {_fmt(noise['mean_noise_variance_over_output_variance'], 3)}. "
                f"Truncation covariance trace (standardized) {_fmt(noise['truncation_trace_uncorrected'], 3)} "
                f"before and {_fmt(noise['truncation_trace_corrected'], 3)} after removing the expected noise "
                f"contribution ({_fmt(noise['truncation_noise_trace_removed'], 3)})."
                + _source_noise_text(record, noise)
            )
    rows, notes = [], []
    for gp in meta["gaussian_processes"]:
        if "rho" in gp:  # multifidelity: the source GP, rho and the discrepancy GP
            row = {"component": gp["component"], "source variance (normalized)": gp["signal_variance_normalized"],
                   "rho": gp["rho"]}
            row.update({f"source length scale {k}": v for k, v in gp["length_scales_unit_inputs"].items()})
            if gp.get("discrepancy_variance_normalized") is not None:
                row["discrepancy variance (normalized)"] = gp["discrepancy_variance_normalized"]
                row.update({f"discrepancy length scale {k}": v
                            for k, v in gp["discrepancy_length_scales_unit_inputs"].items()})
            row["log marginal likelihood"] = gp["log_marginal_likelihood"]
            row["bound hits"] = "; ".join(gp["bound_hits"]) or "none"
            rows.append({key: value for key, value in row.items() if value is not None})  # Emukit nonlinear
            notes += gp.get("notes", [])
            continue
        row = {"component": gp["component"], "signal variance (normalized)": gp["signal_variance_normalized"]}
        if "training_noise_fraction_of_score_variance" in gp:
            row["noise / score variance"] = gp["training_noise_fraction_of_score_variance"]
        if "training_noise_mean_between_point_correlation" in gp:
            row["noise correlation between points"] = gp["training_noise_mean_between_point_correlation"]
        if gp.get("independent_noise_cap_normalized"):
            row["independent noise / its cap"] = gp["independent_noise_normalized"] / gp["independent_noise_cap_normalized"]
        if "training_noise_factor_fitted" in gp:
            row["fitted factor on the noise variance"] = gp["training_noise_factor_fitted"]
        row.update({f"length scale {k}": v for k, v in gp["length_scales_unit_inputs"].items()})
        if gp["log_marginal_likelihood"] is not None:
            row["log marginal likelihood"] = gp["log_marginal_likelihood"]
        row["bound hits"] = "; ".join(gp["bound_hits"]) or "none"
        rows.append(row)
        notes += gp.get("notes", [])
    if alone := [str(gp["component"]) for gp in meta["gaussian_processes"] if single_best_run(gp.get("optimizer_runs"))]:
        nonlinear = bool(mf) and mf["model"] == "nonlinear"
        notes.append(
            f"for {len(alone)} of the {len(rows)} components ({', '.join(alone)}) only one optimizer run reached the best "
            "hyperparameters found. That is common" + (" with the nonlinear model, whose fits often miss a somewhat "
                                                       "better one" if nonlinear else
                                                       ", and seldom means that a much better fit was missed")
            + "; more emulator.settings.optimizer_restarts would tell")
    lines += ["", markdown_table(pd.DataFrame(rows), 4), ""]
    lines += [f"- Note: {note}." for note in notes]
    return lines + ([""] if notes else [])


def _with_range(value: float, bounds) -> str:
    return _fmt(value, 3) + ("" if bounds is None else f" ({_fmt(bounds[0], 3)} to {_fmt(bounds[1], 3)})")


def _source_noise_text(record: RunRecord, noise: dict) -> str:
    """The multifidelity source runs' noise, for the emulator section (empty where it is treated as the target's
    known noise is)."""
    if "source_independent_noise_share" not in noise:
        return (" Source runs: they share no noise; their supplied standard errors are fixed per-run GP observation "
                "noise." if noise["mode"] != noise.get("source_mode", noise["mode"]) else "")
    info = (record.dataset.source_simulation_corr_info or {}) if record.dataset is not None else {}
    if info.get("source") == "replicates":
        origin = f"estimated from {info.get('n_replicates')} {'banks' if info.get('kind') == 'banks' else 'bootstrap replicates'}"
    else:
        correlation = noise["noise_correlation"]
        rank = correlation["source"]["rank"] if "source" in correlation else correlation.get("source_rank")
        origin = f"a supplied factor of rank {rank}"
    how = ("emulated the same way (their realized output)" if noise["mode"] == "design_correlated_standard_errors"
           else "correlated between runs, so their realized output is emulated")
    share = _fmt(noise["source_independent_noise_share"], 3)
    return f" Source runs: noise {origin}, {how}; " + (
        f"noise independent between runs: set to {share} of their supplied noise, the share that the other source runs' "
        "noise does not predict, not learned." if noise.get("independent_noise_set") else
        f"learned noise independent between runs: {share} of their supplied noise.")


def _section_validation(record: RunRecord) -> list[str]:
    if record.validation is None:
        return []
    v = record.validation.metrics
    marginal, retained, trunc = v["marginal"], v["retained_components"], v["truncation"]
    lines = ["## Emulator validation (holdout)", ""]
    lines.append(
        f"Fitted on {v['n_train']} training points, evaluated on {v['n_test']} held-out simulator runs."
        + (
            " The held-out values are noisy, and their noise is correlated with the training noise: every "
            "comparison is with the prediction of the noisy values, given the training values."
            if v.get("training_noise") == "design_correlated_standard_errors"
            else " The held-out values are noisy: every comparison adds their own noise variance to the "
            "predicted one."
            if v.get("training_noise", "deterministic") != "deterministic"
            else ""
        )
    )
    lines.append("")
    lines.append(
        f"- Marginal standardized errors: RMS z = {_fmt(marginal['rms_z'], 3)}; within 1 sd "
        f"{_fmt(marginal['fraction_within_1sd'], 3)}, within 2 sd {_fmt(marginal['fraction_within_2sd'], 3)} "
        f"of {marginal['n_values']} values (correlated)."
    )
    lines.append(
        f"- Retained components: chi2/dof = {_fmt(retained['ratio'], 3)} (dof {retained['dof']}, 95% band "
        f"{_fmt(retained['band_95'][0], 3)}-{_fmt(retained['band_95'][1], 3)}): {retained['verdict']}."
    )
    if v["pca_components"] >= v["n_observable"]:
        lines.append("- PCA truncation: n/a (every component is kept).")
    elif trunc["energy_ratio"] is not None:
        lines.append(
            f"- PCA truncation: held-out / predicted residual energy = {_fmt(trunc['energy_ratio'], 3)}; "
            f"held-out residual outside the covariance range: {_fmt(trunc['heldout_energy_fraction_outside_covariance_range'], 3)}."
        )
    if "error_vs_measurement" in v:
        evm = v["error_vs_measurement"]
        lines.append(
            f"- Emulator mean error relative to measurement covariance: mean chi2 per observable = "
            f"{_fmt(evm['mean_chi2_per_observable'], 3)}"
            + (
                f" ({_fmt(evm['expected_from_target_noise'], 3)} expected from the held-out targets' own noise)."
                if "expected_from_target_noise" in evm
                else "."
            )
        )
    for note in v.get("notes", []):
        lines.append(f"- Note: {note}.")
    if "cross_validation" in v:
        cv = v["cross_validation"]
        plain = cv.get("without_inflation")
        inflated = "" if plain is None else (
            f", with the emulator covariance multiplied by {_fmt(cv['emulator_inflation']['applied'], 3)} as in the "
            f"likelihood; without it {_fmt(plain['likelihood_chi2_per_observable'], 3)}, excess z = "
            f"{_fmt(plain['excess_z'], 2)}"
            + ("" if cv["likelihood_chi2_per_observable"] is not None else
               "; n/a: the version that wrote this run computed it without the factor only"))
        lines.append(
            f"- Cross-validation ({cv['folds']} folds, all {cv['n_points']} points): expected likelihood "
            f"chi2/m at the true parameters = {_fmt(cv['likelihood_chi2_per_observable'], 3)} (1 if the "
            f"emulator error is as large as the likelihood assumes; excess z = {_fmt(cv['excess_z'], 2)}{inflated})"
            + ("." if "warning" not in cv else ". **Posteriors are likely overconfident; "
               "check with `bpk closure`.**")
        )
        inflation = cv.get("emulator_inflation") or {}
        if inflation.get("no_estimate") and inflation["setting"] == "cross_validated":
            lines.append(f"- Cross-validated emulator-covariance inflation: no estimate, so the factor applied is "
                         f"{_fmt(inflation['applied'], 3)}: {inflation['no_estimate']}")
        if inflation.get("factor") is not None:
            se = inflation.get("factor_se")
            per_fold = ", ".join(inflation_text(f, ".2g") for f in inflation.get("per_fold", []))
            lines.append(
                f"- Cross-validated emulator error along the directions the parameters move the prediction in: "
                f"{inflation_text(inflation['factor'])}" + ("" if se is None else f" ± {_fmt(se, 2)}")
                + f" x the emulator covariance (per fold {per_fold}; chi2 {_fmt(inflation['chi2_observed'], 4)} "
                f"against {_fmt(inflation['chi2_expected'], 4)} at 1, excess z = {_fmt(inflation['excess_z'], 2)}). "
                f"Applied in the likelihood: {_fmt(inflation['applied'], 3)} "
                f"(`likelihood.emulator_inflation: {inflation['setting']}`)"
                + ("." if "warning" not in inflation else
                   ". **Posteriors are likely overconfident; consider `cross_validated`.**"
                   if inflation["setting"] == "none" else
                   ". **The factor stopped at the largest one searched: posteriors may be overconfident.**")
            )
            split = inflation.get("shared_noise")
            if split and split.get("factor_if_noise_model_exact") is not None:
                exact_se = split.get("factor_se_if_noise_model_exact")
                lines.append(
                    "  With noise shared between design points, the factor assumes the noise-model terms of the "
                    "emulator covariance are understated like the GP and truncation terms. If the noise model "
                    f"were exact: {inflation_text(split['factor_if_noise_model_exact'])}"
                    + ("" if exact_se is None else f" ± {_fmt(exact_se, 2)}")
                    + " on the GP and truncation terms, about "
                    f"{_fmt(split['effective_latent_factor_if_noise_model_exact'], 3)} on the likelihood's emulator "
                    f"covariance along the parameter directions (noise-model share "
                    f"{_fmt(split['noise_model_share_targets'], 2)} for the held-out values, "
                    f"{_fmt(split['noise_model_share_latent'], 2)} for the latent output)."
                )
        mf = cv.get("multifidelity")
        if mf:
            lines.append(
                f"- Multifidelity against the target runs alone (same folds; {mf['n_source']} source runs, held-out "
                f"points' source counterparts {'dropped' if mf['source_counterparts'] == 'drop' else 'kept'}): "
                f"error ratio {_fmt(mf['typical_error_ratio'], 3)} typical, {_fmt(mf['error_ratio'], 3)} RMS "
                f"({mf['points_better_with_source']} of {mf['n_points']} points better with the source runs; "
                f"paired log-ratio z = {_fmt(mf['log_ratio_z'], 2)}), likelihood "
                f"chi2/m {_fmt(mf['likelihood_chi2_per_observable'], 3)} against "
                f"{_fmt(mf['target_only_likelihood_chi2_per_observable'], 3)}"
                + ("" if plain is None else ", both without inflation") + ": "
                + (f"**{mf['verdict']}**." if "warning" in mf else f"{mf['verdict']}.")
            )
        if "caveat" in cv:
            lines.append(f"- **Caveat:** {cv['caveat']}.")
    columns = ["observable_id", "rmse_over_training_sd", "rms_z", "within_2sd", "n_test",
               "truncation_heldout_over_predicted"]
    if "rmse_over_measurement_sd" in record.validation.by_observable:
        columns.insert(2, "rmse_over_measurement_sd")
    lines += ["", markdown_table(record.validation.by_observable[columns], 3), ""]
    return lines


def _describe_initialization(info: dict[str, Any]) -> str:
    if info.get("method") != "optimized":
        return "walkers started from independent prior draws."
    settings = info["settings"]
    text = (
        f"walkers started near the best posterior optimum (log posterior {_fmt(info['best_log_posterior'], 6)}), "
        f"found by {len(info['optima'])} L-BFGS-B runs from the best of {settings['candidates']} prior draws; initial "
        f"ball sd {info['initial_scale_used']:.3g} x the prior width (x sqrt(12) prior sds for normal and lognormal "
        f"priors) around {info['centers']} connected optimum/optima, "
        f"every walker within {settings['window']:g} nats of the best."
        + (" The optimum lies at several prior bounds: starting points outside the prior were reflected at them."
           if info.get("reflected_at_prior_bounds") else "")
    )
    if info["optima_far_below_window"]:
        text += (
            f" {info['optima_far_below_window']} optimizer run(s) ended in local optima more than "
            f"{settings['window']:g} nats below the best; no walker started there."
        )
    if separate := info.get("separate_optima"):  # runs before 1.0 have no such record
        text += (
            f" {len(separate)} other optimum/optima within {settings['window']:g} nats lie(s) behind a dip of the log "
            "posterior; near them are " + ", ".join(f"{o['share_of_samples']:.1%}" for o in separate)
            + " of the samples, and the posterior probability there is about "
            + ", ".join(f"{o['expected_share_of_samples']:.1%}" for o in separate) + "."
        )
    return text


def _describe_move_mixture(settings: dict[str, Any]) -> str:
    moves = settings.get("moves") or [{"type": "stretch", "probability": 1.0}]  # runs saved before moves existed
    return " + ".join(f"{m['type']} ({m['probability']:.2g})" for m in moves)


def _section_inference(record: RunRecord) -> list[str]:
    if record.inference is None:
        return []
    s, diag = record.inference.settings, record.inference.diagnostics
    acc = diag["acceptance_fraction"]
    lines = ["## Inference (emcee)", ""]
    lines.append(
        f"{s['nwalkers']} walkers x {s['nsteps']} steps, discard {s['discard']}, thin {s['thin']}; moves: "
        f"{_describe_move_mixture(s)}; "
        f"{_describe_initialization(diag.get('initialization', {'method': 'prior'}))} Mean acceptance "
        f"{_fmt(acc['mean'], 3)} (min {_fmt(acc['min'], 3)}, max {_fmt(acc['max'], 3)})."
    )
    rows = pd.DataFrame(
        {
            "parameter": record.inference.parameter_names,
            "autocorrelation time": diag["autocorrelation_time"],
            "effective sample size": diag["effective_sample_size"],
        }
    )
    lines += ["", markdown_table(rows, 4), ""]
    if diag["flags"]:
        lines.append("Diagnostic flags:")
        lines += [f"- {flag}" for flag in diag["flags"]]
    else:
        lines.append("No sampler diagnostic flags (thresholds in `inference/diagnostics.json`).")
    lines.append("")
    for resume in diag.get("resumes", []):
        lines.append(
            f"The chain was continued from step {resume['from_step']} to {resume['to_step']}, from "
            "the saved walker positions, log posteriors and random state, as an uninterrupted chain would continue. "
            f"The log posterior recomputed at the restart agreed with the stored values to "
            f"{resume['log_posterior_max_abs_difference']:.2g} nats."
        )
    if diag.get("resumes"):
        lines.append("")
    if record.error_type == "SamplerCheckError":
        lines += ["**The sampler checks failed (`on_diagnostic_flags: fail`). The posterior below comes from "
                  "that chain and is shown for diagnosis only.**", ""]
    summary = record.inference.summary_table(record.dataset.truth)
    columns = ["parameter", "mean", "sd", "q025", "q500", "q975"]
    if record.dataset.truth is not None:
        columns += ["truth", "truth_percentile", "truth_in_68", "truth_in_95"]
    shown = summary[columns].astype(object)
    for name in {"mean", "q025", "q500", "q975", "truth"} & set(columns):
        shown[name] = [_with_sd(value, sd) for value, sd in zip(summary[name], summary["sd"])]
    lines += ["### Posterior", "", markdown_table(shown, 4), ""]
    if record.closure is not None:
        level = record.closure["hpd_level_of_truth"]
        verdict = "consistent" if record.closure["inside_95_hpd"] else "**not consistent**"
        lines.append(
            f"Closure check: the generating parameters lie on the {level:.1%} highest-posterior-density "
            f"contour (joint; {verdict} at the 95% level). Marginal percentiles of the truth: "
            + ", ".join(f"{n} {p:.3f}" for n, p in zip(summary["parameter"], summary["truth_percentile"]))
            + ". One closure point with one noise realization is a single check, not calibration."
        )
        lines.append("")
    return lines


def _section_predictive(record: RunRecord) -> list[str]:
    if record.predictive is None:
        return []
    table = record.predictive.summary_table()
    latent = table[table["level"] == "latent"].set_index("observable_id")
    replicate = table[table["level"] == "replicate"].set_index("observable_id")

    def intervals(level: pd.DataFrame) -> list[str]:
        return [f"[{_with_sd(a, sd)}, {_with_sd(b, sd)}]" for a, b, sd in zip(level["q050"], level["q950"], level["sd"])]

    rows = pd.DataFrame(
        {
            "observable": latent.index,
            "measured": [_with_sd(v, sd) for v, sd in zip(latent["measured"], latent["measurement_sd"])],
            "measurement sd": latent["measurement_sd"].to_numpy(),
            "simulator output median": [_with_sd(v, sd) for v, sd in zip(latent["q500"], latent["sd"])],
            "simulator output 90%": intervals(latent),
            "new measurement 90%": intervals(replicate),
        }
    )
    lines = ["## Posterior predictive", ""]
    lines.append(
        f"{len(record.predictive.parameters)} posterior draws. 'Simulator output' includes "
        + ("parameter and emulator uncertainty (latent simulator output)"
           if record.config.likelihood.emulator_uncertainty else
           "the parameter uncertainty only: likelihood.emulator_uncertainty is false, so the emulator mean is taken as "
           "the simulator output")
        + "; 'new measurement' adds the measurement covariance."
    )
    lines += ["", markdown_table(rows, 4), ""]
    return lines


def _section_sensitivity(record: RunRecord) -> list[str]:
    if record.sensitivity is None:
        return []
    from .sensitivity import summary_lines

    return ["## Sensitivity", ""] + summary_lines(record.sensitivity)


def write_summary(record: RunRecord) -> Path:
    from .runner import continue_hint

    lines = [f"# Run summary: {record.config.run.name}", ""]
    status = record.status if record.status in ("completed", "running") else f"**{record.status}**"
    lines.append(f"- Status: {status}")
    lines.append(f"- Run directory: `{record.run_dir}`")
    lines.append(f"- Started: {record.started}; finished: {record.finished or 'n/a'}")
    if record.status == "interrupted":
        lines.append(f"- Stopped {record.stopped_where} ({record.error}); " + continue_hint(record.run_dir))
    elif record.error:
        lines.append(f"- Failed {record.stopped_where}; error: `{record.error}` (see `run.log`)")
    for entry in record.resumed:
        lines.append(f"- Resumed {entry['at']} (was {entry['previous_status']}"
                     + (f" in stage `{entry['previous_failed_stage']}`" if entry.get("previous_failed_stage") else "")
                     + ")")
    if record.extended_from:
        e = record.extended_from
        lines.append(f"- Extends run `{e['run']}` ({e['chain_steps_copied']} chain steps copied; nsteps "
                     f"{e['nsteps'][0]} -> {e['nsteps'][1]}, discard {e['discard'][0]} -> {e['discard'][1]})")
    revision = record.provenance.get("code_revision", {})
    if revision:
        if revision.get("available"):
            dirty = " (with uncommitted changes)" if revision.get("uncommitted_changes") else ""
            lines.append(f"- Code revision: `{revision['commit'][:12]}`{dirty}")
        else:
            lines.append(f"- Code revision: unavailable ({revision.get('reason')})")
    if record.timings:
        lines.append("- Timings (s): " + ", ".join(f"{k} {v:.2f}" for k, v in record.timings.items()))
    lines.append("")
    lines.append("## Warnings")
    lines.append("")
    if record.warnings:
        lines += [f"- [{w['stage']}] {w['message']}" for w in record.warnings]
    else:
        lines.append("None.")
    lines.append("")
    for section in (_section_inputs, _section_coverage, _section_emulator, _section_validation,
                    _section_inference, _section_predictive, _section_sensitivity):
        try:
            lines += section(record)
        except Exception as error:  # noqa: BLE001 - keep the summary usable if one section fails
            lines += [f"(section {section.__name__} unavailable: {error})", ""]
    lines += ["## Statistical assumptions", ""] + [f"- {a}" for a in assumptions(record)] + [""]
    if record.figures:
        lines += ["## Figures", ""] + [f"![{name}](figures/{name})" for name in record.figures] + [""]
    path = record.run_dir / "summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
