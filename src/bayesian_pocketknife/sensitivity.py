"""Sensitivity analysis: which parameters drive the observables, and which observables constrain
the parameters.

**Sobol indices** (variance-based global sensitivity, computed with SALib):

- The inputs are all parameters, emulated and scale, drawn from their priors.  The emulated
  parameters are restricted to the emulator's training bounds (the prior truncated there), so
  the emulator never extrapolates.
- SALib samples the prior-quantile cube u_j = F_j(theta_j), mapped to the parameters by the
  inverse prior CDFs.  Sobol indices are unchanged by such per-parameter monotone maps, so this
  gives the indices under the (non-uniform) priors themselves.
- The model is the emulator mean times the scale factors.
- For every observable and every retained principal component, the first-order index S1 is
  the variance share of a parameter alone, and the total index ST includes its interactions.
- **Group indices** combine the observables of a group (and ``all``), weighted by their variance
  over the prior in units of the measurement standard deviation:
  S_group = sum_l V_l S_l / sum_l V_l, with V_l = Var(y_l) / sigma_l^2.
- **Uncertainty:** confidence intervals from SALib's bootstrap.  Optionally the indices are also
  recomputed on joint draws of the emulator's GP functions (emulator-uncertainty bands).  The
  PCA truncation error is not a function of the parameters and is not part of the draws; its
  size is in the emulator-variance share.

**Constraints**, which observables constrain which parameters:

- *fast*: a linearized (Fisher-information) Gaussian approximation.  With J(theta) the Jacobian
  of the model mean and C(theta) = C_meas + F C_emu F the likelihood covariance, the information
  of a set S of observables at a point is I_S = J_S^T C_SS^-1 J_S, and the posterior covariance for a
  truth there is about (I_S + P)^-1, with P = diag(1 / prior variance) (uniform: 12 / width^2).
- The variances on its diagonal are averaged over the points: posterior draws (after inference) or
  prior draws (before any data).
- It ignores the parameter dependence of C, and is accurate where these posteriors are close to
  Gaussian and not cut by the limits of a prior.
- *exact*: the MCMC rerun with each observable group left out (needs a posterior).
- **Reported per group (and optionally per observable):**
  - the sd with the group *alone*, relative to the prior sd;
  - the sd *without* the group, relative to the sd with all observables.  This is the group's
    unique contribution.
"""

from __future__ import annotations

import json
import logging
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ._figures import drawn, legend_label, line_styles, save, subplots
from .config import Config, SensitivityConfig, load_config
from .data import ALL_OBSERVABLES as ALL
from .data import Dataset, load_dataset, read_saved_table
from .errors import ConfigError, PocketknifeWarning
from .jsonio import json_text

logger = logging.getLogger("bayesian_pocketknife")

#: Central finite-difference step for the Jacobian, relative to each parameter's range.
FD_STEP = 1e-4
_EXACT_NEEDS_POSTERIOR = ("exact constraints rerun the inference and need a posterior: use them in `bpk run` or with "
                          "`bpk sensitivity --run <run directory>`")


# --------------------------------------------------------------------------- helpers


def observable_groups(dataset: Dataset) -> list[str]:
    """Group of each observable; an observable without a group is its own group."""
    table = dataset.observables
    return [g if isinstance(g, str) and g else o for g, o in zip(table["group"], table["observable_id"])]


def _group_index(dataset: Dataset) -> dict[str, np.ndarray]:
    groups = observable_groups(dataset)
    order = list(dict.fromkeys(groups))
    return {g: np.flatnonzero(np.array(groups) == g) for g in order}


def scale_factors(dataset: Dataset, theta: np.ndarray) -> np.ndarray:
    """Per-observable scale factors at full parameter points, (n, m); ones without scale parameters."""
    theta = np.atleast_2d(theta)
    factors = np.ones((theta.shape[0], dataset.n_observable))
    for j, parameter in enumerate(dataset.parameters):
        if parameter.is_scale:
            factors *= theta[:, [j]] ** dataset.scale_powers[parameter.name][None, :]
    return factors


def sobol_bounds(dataset: Dataset, emulator) -> pd.DataFrame:
    """Ranges sampled for the Sobol analysis: the prior, truncated to the training bounds.

    ``unit_lower``/``unit_upper`` are the same range in prior-quantile units (what SALib samples);
    ``clipped_fraction`` is the prior probability removed.
    """
    lower, upper = emulator.training_bounds
    rows, k = [], 0
    for parameter in dataset.parameters:
        lo, hi = parameter.lower, parameter.upper
        if not parameter.is_scale:
            lo, hi = max(lo, float(lower[k])), min(hi, float(upper[k]))
            k += 1
        u_lo, u_hi = float(parameter.prior.cdf(lo)), float(parameter.prior.cdf(hi))
        if not u_lo < u_hi:
            raise ConfigError(f"the prior of {parameter.name}, {parameter.prior.describe()}, has no probability inside "
                              f"the range of the design's runs, [{float(lower[k - 1]):g}, {float(upper[k - 1]):g}]. The "
                              "sensitivity analysis varies the parameters where both cover them: check the units")
        rows.append({"parameter": parameter.name, "kind": "scale" if parameter.is_scale else "emulated",
                     "prior": parameter.prior.describe(),
                     "prior_lower": parameter.lower, "prior_upper": parameter.upper, "lower": lo, "upper": hi,
                     "unit_lower": u_lo, "unit_upper": u_hi, "clipped_fraction": 1 - (u_hi - u_lo)})
    return pd.DataFrame(rows)


def _from_unit(dataset: Dataset, unit: np.ndarray) -> np.ndarray:
    """Parameter points from prior-quantile points (columns in parameters.yaml order)."""
    return np.column_stack([p.prior.ppf(unit[:, j]) for j, p in enumerate(dataset.parameters)])


def _model_mean(dataset: Dataset, emulator, theta: np.ndarray, batch: int = 20000):
    """Emulator mean times scale factors and the predictive variance, at full parameter points."""
    means, variances = [], []
    for start in range(0, len(theta), batch):
        chunk = theta[start:start + batch]
        mean, var = emulator.predict_marginal(chunk[:, dataset.emulated_index])
        factors = scale_factors(dataset, chunk)
        means.append(mean * factors)
        variances.append(var * factors**2)
    return np.concatenate(means), np.concatenate(variances)


# --------------------------------------------------------------------------- Sobol (SALib)


def _salib_problem(bounds: pd.DataFrame) -> dict[str, Any]:
    return {"num_vars": len(bounds), "names": bounds["parameter"].tolist(),
            "bounds": bounds[["unit_lower", "unit_upper"]].to_numpy().tolist()}


def _analyze(problem, Y: np.ndarray, second_order: bool, resamples: int, seed: int) -> dict[str, np.ndarray]:
    """SALib Sobol indices of every column of Y, with the bootstrap resamples (shared across columns)."""
    from SALib.analyze import sobol

    D = problem["num_vars"]
    n_out = Y.shape[1]
    out = {key: np.zeros((n_out, D)) for key in ("S1", "S1_conf", "ST", "ST_conf")}
    out["S1_all"] = np.zeros((n_out, resamples, D))
    out["ST_all"] = np.zeros((n_out, resamples, D))
    if second_order:
        out["S2"] = np.zeros((n_out, D, D))
        out["S2_conf"] = np.zeros((n_out, D, D))
    for i in range(n_out):
        size = float(np.abs(Y[:, i]).max())
        if size == 0 or np.ptp(Y[:, i]) <= 1e-12 * size:
            continue  # constant output (relative to its own size): no variance to apportion
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = sobol.analyze(problem, Y[:, i], calc_second_order=second_order, num_resamples=resamples,
                              keep_resamples=True, seed=seed)
        for key in ("S1", "S1_conf", "ST", "ST_conf"):
            out[key][i] = r[key]
        out["S1_all"][i] = r["S1_conf_all"]
        out["ST_all"][i] = r["ST_conf_all"]
        if second_order:
            out["S2"][i] = np.nan_to_num(r["S2"])
            out["S2_conf"][i] = np.nan_to_num(r["S2_conf"])
    return out


def _aggregate(indices: dict[str, np.ndarray], weights: np.ndarray, members: dict[str, np.ndarray]):
    """Variance-weighted group indices; confidence half-widths from the shared bootstrap resamples."""
    z = 1.959963984540054
    result = {}
    for name, idx in members.items():
        w = weights[idx]
        if w.sum() <= 0:
            result[name] = None
            continue
        w = w / w.sum()
        entry = {}
        for key in ("S1", "ST"):
            entry[key] = w @ indices[key][idx]
            entry[f"{key}_conf"] = z * np.einsum("l,lrd->rd", w, indices[f"{key}_all"][idx]).std(axis=0, ddof=1)
        if "S2" in indices:
            entry["S2"] = np.einsum("l,lij->ij", w, indices["S2"][idx])
        result[name] = entry
    return result


@dataclass(eq=False)
class SobolResult:
    bounds: pd.DataFrame
    indices: pd.DataFrame  # long: output, kind, parameter, S1, S1_conf, ST, ST_conf[, draw bands]
    outputs: pd.DataFrame  # per observable: group, prior spread / measurement sd, emulator variance share
    second_order: pd.DataFrame | None = None
    settings: dict[str, Any] = field(default_factory=dict)


def sobol_analysis(dataset: Dataset, emulator, settings: SensitivityConfig, seed: int,
                   emulator_inflation: float = 1.0) -> SobolResult:
    """Sobol indices of the observables, principal components and observable groups.  The emulator-variance share
    and the emulator-draw bands use the emulator covariance times ``emulator_inflation``."""
    from SALib.sample import sobol as sobol_sample

    bounds = sobol_bounds(dataset, emulator)
    problem = _salib_problem(bounds)
    names = problem["names"]
    seeds = np.random.SeedSequence(seed).generate_state(4)
    X = _from_unit(dataset, sobol_sample.sample(problem, settings.samples, calc_second_order=settings.second_order,
                                                seed=int(seeds[0])))
    mean, var = _model_mean(dataset, emulator, X)
    var = emulator_inflation * var
    components, _ = emulator.predict_components(X[:, dataset.emulated_index])
    sigma = np.sqrt(np.diag(dataset.measurement_cov))
    resample_seed = int(seeds[1]) or 1  # SALib treats seed 0 as unseeded

    obs = _analyze(problem, mean, settings.second_order, settings.bootstrap, resample_seed)
    comp = _analyze(problem, components, settings.second_order, settings.bootstrap, resample_seed)
    weights = mean.var(axis=0) / sigma**2
    members = {**_group_index(dataset), ALL: np.arange(dataset.n_observable)}
    groups = _aggregate(obs, weights, members)

    rows: list[dict[str, Any]] = []

    def add(kind, output, entry):
        for j, name in enumerate(names):
            rows.append({"kind": kind, "output": output, "parameter": name, "S1": entry["S1"][j],
                         "S1_conf": entry["S1_conf"][j], "ST": entry["ST"][j], "ST_conf": entry["ST_conf"][j]})

    for name, entry in groups.items():
        if entry is not None:
            add("group", name, entry)
    for i, oid in enumerate(dataset.observable_ids):
        add("observable", oid, {key: obs[key][i] for key in ("S1", "S1_conf", "ST", "ST_conf")})
    for i in range(components.shape[1]):
        add("component", f"PC{i + 1}", {key: comp[key][i] for key in ("S1", "S1_conf", "ST", "ST_conf")})
    table = pd.DataFrame(rows)

    if settings.emulator_draws > 0:
        table = _add_draw_bands(table, dataset, emulator, settings, problem, members, sigma, seeds[2:],
                                emulator_inflation)

    second = None
    if settings.second_order:
        second_rows = []
        for name, entry in groups.items():
            if entry is None:
                continue
            for a in range(len(names)):
                for b in range(a + 1, len(names)):
                    second_rows.append({"kind": "group", "output": name, "parameter_1": names[a],
                                        "parameter_2": names[b], "S2": entry["S2"][a, b]})
        for i, oid in enumerate(dataset.observable_ids):
            for a in range(len(names)):
                for b in range(a + 1, len(names)):
                    second_rows.append({"kind": "observable", "output": oid, "parameter_1": names[a],
                                        "parameter_2": names[b], "S2": obs["S2"][i, a, b],
                                        "S2_conf": obs["S2_conf"][i, a, b]})
        columns = ["kind", "output", "parameter_1", "parameter_2", "S2", "S2_conf"]
        second = pd.DataFrame(second_rows, columns=columns)  # no pairs with one parameter: the header alone

    outputs = pd.DataFrame({
        "observable_id": dataset.observable_ids,
        "group": observable_groups(dataset),
        "prior_sd_over_measurement_sd": np.sqrt(weights),
        "emulator_variance_share": var.mean(axis=0) / (mean.var(axis=0) + var.mean(axis=0)),
    })
    info = {"samples": settings.samples, "evaluations": int(len(X)), "second_order": settings.second_order,
            "bootstrap": settings.bootstrap, "emulator_draws": settings.emulator_draws,
            "draw_samples": settings.draw_samples if settings.emulator_draws else None}
    return SobolResult(bounds=bounds, indices=table, outputs=outputs, second_order=second, settings=info)


def _add_draw_bands(table, dataset, emulator, settings, problem, members, sigma, seeds,
                    emulator_inflation: float = 1.0) -> pd.DataFrame:
    """Recompute the indices on joint GP function draws; 2.5-97.5% bands over the draws.  With an inflation factor
    the draws are spread about their mean by its square root.

    The draws are taken on a smaller sample than the indices of ``table``, with a sampling error of its own: the bands
    are the draws' differences from the emulator mean's indices on the same sample, about the indices of ``table``."""
    from SALib.sample import sobol as sobol_sample

    X = _from_unit(dataset, sobol_sample.sample(problem, settings.draw_samples, calc_second_order=False,
                                                seed=int(seeds[0])))
    rng = np.random.default_rng(int(seeds[1]))
    draws = emulator.sample_component_functions(X[:, dataset.emulated_index], settings.emulator_draws, rng)
    mean, _ = emulator.predict_components(X[:, dataset.emulated_index])
    if emulator_inflation != 1.0:
        draws = mean + np.sqrt(emulator_inflation) * (draws - mean)
    factors = scale_factors(dataset, X)
    collected: dict[tuple[str, str], list[np.ndarray]] = {}
    for u in [mean, *draws]:
        y = emulator.outputs_from_components(u) * factors
        obs = _analyze(problem, y, False, 10, 1)
        comp = _analyze(problem, u, False, 10, 1)
        groups = _aggregate(obs, y.var(axis=0) / sigma**2, members)
        for name, entry in groups.items():
            if entry is not None:
                collected.setdefault(("group", name), []).append(np.stack([entry["S1"], entry["ST"]]))
        for i, oid in enumerate(dataset.observable_ids):
            collected.setdefault(("observable", oid), []).append(np.stack([obs["S1"][i], obs["ST"][i]]))
        for i in range(u.shape[1]):
            collected.setdefault(("component", f"PC{i + 1}"), []).append(np.stack([comp["S1"][i], comp["ST"][i]]))
    bands = []
    names = problem["names"]
    for (kind, output), values in collected.items():
        values = np.array(values)  # (1 + draws, 2, D), the emulator mean first
        lo, hi = np.percentile(values[1:] - values[0], [2.5, 97.5], axis=0)
        for j, name in enumerate(names):
            bands.append({"kind": kind, "output": output, "parameter": name,
                          "S1_draws_low": lo[0, j], "S1_draws_high": hi[0, j],
                          "ST_draws_low": lo[1, j], "ST_draws_high": hi[1, j]})
    table = table.merge(pd.DataFrame(bands), on=["kind", "output", "parameter"], how="left")
    for key in ("S1", "ST"):
        for end in ("low", "high"):
            table[f"{key}_draws_{end}"] += table[key]
    return table


# --------------------------------------------------------------------------- constraints


def _prior_sd(dataset: Dataset) -> np.ndarray:
    return np.array([p.prior.sd for p in dataset.parameters])


def _jacobian(dataset: Dataset, emulator, theta: np.ndarray) -> np.ndarray:
    """Central-difference Jacobian of the model mean, (n_point, m, D), staying inside the prior."""
    lower = np.array([p.lower for p in dataset.parameters])
    upper = np.array([p.upper for p in dataset.parameters])
    n, D = theta.shape
    # The limits can lie far outside the prior's bulk (a normal prior between -1e6 and 1e6), or be infinite.
    h = np.broadcast_to(FD_STEP * np.minimum(upper - lower, np.sqrt(12.0) * _prior_sd(dataset)), (n, D))
    # Scale parameters enter as powers: their step stays small compared with their value.
    scale = np.array([p.is_scale for p in dataset.parameters])
    h = np.where(scale[None, :], np.minimum(h, FD_STEP * theta), h)
    # Lognormal priors reaching down to 0: step in proportion to the value (a fixed step in ln theta,
    # sized like the uniform case: FD_STEP x sqrt(12) x sigma), and never to 0 or below, where
    # value ** (negative power) is infinite.
    open_at_zero = np.array([p.prior.positive and p.lower <= 0 for p in dataset.parameters])
    log_step = np.array([FD_STEP * np.sqrt(12.0) * p.prior.params["sigma"] if open else 0.0
                         for p, open in zip(dataset.parameters, open_at_zero)])
    h = np.where(open_at_zero[None, :], log_step[None, :] * theta, h)
    floor = np.where(open_at_zero[None, :], 0.5 * theta, lower[None, :])
    plus = np.repeat(theta[:, None, :], D, axis=1)
    minus = plus.copy()
    idx = np.arange(D)
    plus[:, idx, idx] = np.minimum(theta + h, upper)
    minus[:, idx, idx] = np.maximum(theta - h, floor)
    step = plus[:, idx, idx] - minus[:, idx, idx]  # (n, D)
    f_plus, _ = _model_mean(dataset, emulator, plus.reshape(-1, D))
    f_minus, _ = _model_mean(dataset, emulator, minus.reshape(-1, D))
    diff = (f_plus - f_minus).reshape(n, D, -1) / step[:, :, None]
    return np.swapaxes(diff, 1, 2)


def _likelihood_covariances(dataset: Dataset, emulator, theta: np.ndarray, emulator_uncertainty: bool,
                            emulator_inflation: float = 1.0) -> np.ndarray:
    C = np.asarray(dataset.measurement_cov)
    if not emulator_uncertainty:
        return np.broadcast_to(C, (theta.shape[0],) + C.shape)
    prediction = emulator.predict(theta[:, dataset.emulated_index])
    factors = scale_factors(dataset, theta)
    return C + emulator_inflation * prediction.cov * factors[:, :, None] * factors[:, None, :]


#: Points per chunk when forming the (points, m, m) likelihood covariances (bounds the memory).
POINT_CHUNK = 16
#: Below this ratio of the leave-out information to the full information (largest entries), the
#: Schur-complement subtraction has lost too many digits and the direct solve is used instead.
SCHUR_CANCELLATION = 1e-4
#: Information (prior variance over the variance it leaves) beyond which its matrix has lost the digits of the weakly
#: constrained directions beside the best one: likewise.
MAX_INFORMATION = 1e10


def _ratios(J: np.ndarray, C: np.ndarray) -> np.ndarray:
    """The diagonals of (J^T C^-1 J + 1)^-1, summed over the points: from the singular values of the whitened J, which
    keep the digits of a weakly constrained direction beside a strongly constrained one."""
    m, D = J.shape[1:]
    _, s, Vt = np.linalg.svd(np.linalg.solve(np.linalg.cholesky(C), J), full_matrices=m < D)
    left = np.ones(Vt.shape[:2])  # the variance along each direction; without data along it, the prior's
    left[:, :s.shape[1]] = 1.0 / (1.0 + s**2)
    return np.einsum("ikj,ik->j", Vt**2, left)


def _ratios_of(information: np.ndarray) -> np.ndarray:
    """As :func:`_ratios`, from the matrices J^T C^-1 J."""
    w, V = np.linalg.eigh(information)
    return np.einsum("ijk,ik->j", V**2, 1.0 / (1.0 + np.clip(w, 0.0, None)))


def _variance_ratios(dataset: Dataset, emulator, points: np.ndarray, J: np.ndarray, emulator_uncertainty: bool,
                     units: list[tuple[str, str, np.ndarray]],
                     emulator_inflation: float = 1.0) -> tuple[np.ndarray, list, list]:
    """Each parameter's approximate posterior variance over its prior variance, averaged over the points: with all
    observables, with each unit alone and without each unit.

    At a point it is the diagonal of (J^T C^-1 J + 1)^-1, with J and C in units of the prior's and the measurement's
    sds.  Not the information J^T C^-1 J is averaged: the direction in which an observable constrains the parameters
    changes from point to point, and the information would add up as if the data had come from all of them.

    With A = C^-1 at a point, leaving out the observables g gives, by the Schur complement,
    J_r^T C_rr^-1 J_r = J^T A J - V_g^T A_gg^-1 V_g with V_g = (A J)_g, so each leave-out costs
    O(|g|^3) instead of a new O(m^3) solve.  Where the subtraction cancels (the left-out observables
    carry almost all the information), or the information is extreme, the direct solve is used.  Points are
    processed in chunks of POINT_CHUNK.
    """
    n, m, D = J.shape
    sigma = np.sqrt(np.diag(dataset.measurement_cov))
    J = J * _prior_sd(dataset) / sigma[:, None]
    total, only, without = np.zeros(D), [np.zeros(D) for _ in units], [np.zeros(D) for _ in units]
    for start in range(0, n, POINT_CHUNK):
        Jc = J[start:start + POINT_CHUNK]
        C = _likelihood_covariances(dataset, emulator, points[start:start + POINT_CHUNK], emulator_uncertainty,
                                    emulator_inflation) / np.outer(sigma, sigma)
        A = np.linalg.inv(C)
        AJ = A @ Jc  # (k, m, D)
        full = np.swapaxes(Jc, 1, 2) @ AJ  # (k, D, D)
        total += _ratios(Jc, C)
        for u, (_, _, idx) in enumerate(units):
            only[u] += _ratios(Jc[:, idx], C[:, idx][:, :, idx])
            if idx.size < m:
                V = AJ[:, idx, :]
                rest_info = full - np.swapaxes(V, 1, 2) @ np.linalg.solve(A[:, idx][:, :, idx], V)
                rest_info = 0.5 * (rest_info + np.swapaxes(rest_info, 1, 2))
                size = np.abs(full).max(axis=(1, 2))
                lossy = (np.abs(rest_info).max(axis=(1, 2)) < SCHUR_CANCELLATION * size) | (size > MAX_INFORMATION)
                without[u] += _ratios_of(rest_info[~lossy])
                if lossy.any():
                    rest = np.setdiff1d(np.arange(m), idx)
                    without[u] += _ratios(Jc[lossy][:, rest], C[lossy][:, rest][:, :, rest])
    return total / n, [x / n for x in only], [x / n for x in without]


def constraint_units(dataset: Dataset, by_observable: bool) -> list[tuple[str, str, np.ndarray]]:
    """(kind, name, observable indices) for every group, and every observable if requested."""
    units = [("group", name, idx) for name, idx in _group_index(dataset).items()]
    if by_observable:
        units += [("observable", oid, np.array([i])) for i, oid in enumerate(dataset.observable_ids)]
    return units


def response_profiles(dataset: Dataset, J: np.ndarray) -> pd.DataFrame:
    """How many measurement sd each observable moves per prior sd of each parameter (signed), from the
    Jacobian at the analysis points: mean and spread over the points."""
    sigma = np.sqrt(np.diag(dataset.measurement_cov))
    R = J * _prior_sd(dataset)[None, None, :] / sigma[None, :, None]  # (n_point, m, D)
    mean, spread = R.mean(axis=0), R.std(axis=0)
    groups = observable_groups(dataset)
    rows = []
    for l, oid in enumerate(dataset.observable_ids):
        for j, parameter in enumerate(dataset.parameter_names):
            rows.append({"observable_id": oid, "group": groups[l], "parameter": parameter,
                         "response": mean[l, j], "response_spread": spread[l, j]})
    return pd.DataFrame(rows)


def linearized_constraints(dataset: Dataset, emulator, points: np.ndarray, emulator_uncertainty: bool,
                           by_observable: bool, J: np.ndarray | None = None,
                           emulator_inflation: float = 1.0) -> pd.DataFrame:
    """Approximate posterior sd of each parameter with each observable set alone, and without it
    (the emulator covariance times ``emulator_inflation``, as in the likelihood)."""
    if J is None:
        J = _jacobian(dataset, emulator, points)
    units = constraint_units(dataset, by_observable)
    total, only, without = _variance_ratios(dataset, emulator, points, J, emulator_uncertainty, units,
                                            emulator_inflation)
    prior_sd = _prior_sd(dataset)
    m = dataset.n_observable
    sd_all = prior_sd * np.sqrt(total)
    rows = []

    def add(kind, name, subset_kind, sd):
        for j, parameter in enumerate(dataset.parameter_names):
            rows.append({"kind": kind, "unit": name, "subset": subset_kind, "parameter": parameter,
                         "method": "linearized", "sd": sd[j], "sd_over_prior_sd": sd[j] / prior_sd[j],
                         "sd_over_sd_all": sd[j] / sd_all[j]})

    add("all", ALL, "all", sd_all)
    for u, (kind, name, idx) in enumerate(units):
        add(kind, name, "only", prior_sd * np.sqrt(only[u]))
        add(kind, name, "without", prior_sd.copy() if idx.size == m else prior_sd * np.sqrt(without[u]))
    return pd.DataFrame(rows)


class ObservableSubset:
    """An emulator restricted to some observables (for leave-out inference)."""

    def __init__(self, emulator, index: np.ndarray) -> None:
        self.emulator = emulator
        self.index = np.asarray(index)

    def predict(self, points):
        p = self.emulator.predict(points)
        i = self.index
        return replace(p, mean=p.mean[:, i], cov=p.cov[:, i][:, :, i],
                       observable_ids=tuple(p.observable_ids[k] for k in i), component_mean=None, component_var=None)


def exact_constraints(config: Config, dataset: Dataset, emulator, samples: np.ndarray, seed: int,
                      emulator_inflation: float = 1.0) -> pd.DataFrame:
    """Posterior sd with each observable group left out, by rerunning the MCMC.

    The reruns use inference.settings, but always start from optimized positions (with the
    configured optimization settings, or the defaults). Leaving observables out moves and widens
    the posterior, and walkers started from the prior can strand in a low-probability region
    without crossing the stranded-walker threshold, which inflates the sd.
    """
    from .config import OptimizationSettings
    from .inference import OptimizedStart, run_emcee
    from .likelihood import Problem
    from .priors import Prior

    settings = config.inference.settings
    start = OptimizedStart(**(settings.optimization or OptimizationSettings()).model_dump())
    prior_sd = _prior_sd(dataset)
    sd_all = samples.std(axis=0)
    rows = []
    for j, parameter in enumerate(dataset.parameter_names):
        rows.append({"kind": "all", "unit": ALL, "subset": "all", "parameter": parameter, "method": "mcmc",
                     "sd": sd_all[j], "sd_over_prior_sd": sd_all[j] / prior_sd[j], "sd_over_sd_all": 1.0})
    units = [u for u in constraint_units(dataset, False)]
    seeds = np.random.SeedSequence([seed, 3]).generate_state(2 * len(units))
    for u, (kind, name, idx) in enumerate(units):
        rest = np.setdiff1d(np.arange(dataset.n_observable), idx)
        if rest.size == 0:
            continue
        problem = Problem(
            Prior.from_parameters(dataset.parameters),
            ObservableSubset(emulator, rest),
            dataset.measurement[rest],
            np.asarray(dataset.measurement_cov)[np.ix_(rest, rest)],
            emulator_uncertainty=config.likelihood.emulator_uncertainty,
            scale_powers={k: v[rest] for k, v in dataset.scale_powers.items()},
            emulator_inflation=emulator_inflation,
        )
        logger.info("sensitivity: MCMC without group %s", name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = run_emcee(
                problem, nwalkers=settings.nwalkers, nsteps=settings.nsteps, discard=settings.discard,
                thin=settings.thin, init_seed=int(seeds[2 * u]), sampler_seed=int(seeds[2 * u + 1]),
                initialization="optimized", optimization=start,
                moves=[(m.type, m.weight) for m in settings.moves],
            )
        sd = result.flat_samples().std(axis=0)
        flags = "; ".join(result.diagnostics["flags"])
        if flags:
            warnings.warn(f"exact constraints: the MCMC without the group {name!r} failed its sampler checks, so its sd "
                          f"ratios are not reliable: {flags}", PocketknifeWarning, stacklevel=2)
        for j, parameter in enumerate(dataset.parameter_names):
            rows.append({"kind": kind, "unit": name, "subset": "without", "parameter": parameter, "method": "mcmc",
                         "sd": sd[j], "sd_over_prior_sd": sd[j] / prior_sd[j], "sd_over_sd_all": sd[j] / sd_all[j],
                         "sampler_flags": flags})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- the analysis


@dataclass(eq=False)
class SensitivityResult:
    mode: str  # "posterior" or "prior"
    sobol: SobolResult
    constraints: pd.DataFrame
    info: dict[str, Any]
    #: Signed response of each observable to each parameter (measurement sd per prior sd).
    responses: pd.DataFrame | None = None
    figures: list[str] = field(default_factory=list)

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.sobol.indices.to_csv(directory / "sobol_indices.csv", index=False)
        self.sobol.outputs.to_csv(directory / "observables.csv", index=False)
        self.sobol.bounds.to_csv(directory / "sobol_bounds.csv", index=False)
        if self.sobol.second_order is not None:
            self.sobol.second_order.to_csv(directory / "sobol_second_order.csv", index=False)
        self.constraints.to_csv(directory / "constraints.csv", index=False)
        if self.responses is not None:
            self.responses.to_csv(directory / "derivatives.csv", index=False)
        (directory / "info.json").write_text(json_text(self.info, default=float))


def analyse(
    config: Config,
    dataset: Dataset,
    emulator,
    seed: int,
    samples: np.ndarray | None = None,
    exact: bool | None = None,
    emulator_inflation: float = 1.0,
) -> SensitivityResult:
    """Sobol indices and constraints.  With posterior ``samples`` the constraints are evaluated at
    posterior draws; without, at prior draws inside the training bounds (no data used).  The
    constraints use the emulator covariance times ``emulator_inflation``, as the likelihood does."""
    settings = config.sensitivity
    requested = exact
    if exact is None:
        exact = settings.constraints in ("exact", "both")
    if exact and samples is None:
        if requested:
            raise ConfigError(_EXACT_NEEDS_POSTERIOR)
        warnings.warn(f"sensitivity.constraints is {settings.constraints!r}, but exact constraints need a posterior; "
                      "this prior-based analysis computes the linearized constraints only", PocketknifeWarning,
                      stacklevel=2)
        exact = False
    fast = exact is False or settings.constraints in ("fast", "both")
    seeds = np.random.SeedSequence(seed).generate_state(3)
    logger.info("sensitivity: Sobol indices (%d base samples)", settings.samples)
    sobol = sobol_analysis(dataset, emulator, settings, int(seeds[0]), emulator_inflation)
    rng = np.random.default_rng(int(seeds[1]))
    mode = "posterior" if samples is not None else "prior"
    if samples is not None:
        points = samples[rng.choice(len(samples), size=min(settings.constraint_points, len(samples)), replace=False)]
    else:
        b = sobol.bounds
        points = _from_unit(dataset, rng.uniform(b["unit_lower"].to_numpy(), b["unit_upper"].to_numpy(),
                                                 size=(settings.constraint_points, len(b))))
    tables = []
    J = _jacobian(dataset, emulator, points)
    responses = response_profiles(dataset, J)
    if fast:
        logger.info("sensitivity: linearized constraints at %d %s points", len(points), mode)
        tables.append(linearized_constraints(dataset, emulator, points, config.likelihood.emulator_uncertainty,
                                             settings.by_observable, J=J, emulator_inflation=emulator_inflation))
    if exact:
        tables.append(exact_constraints(config, dataset, emulator, samples, int(seeds[2]), emulator_inflation))
    constraints = pd.concat(tables, ignore_index=True)
    info: dict[str, Any] = {
        "mode": mode,
        "sobol": sobol.settings,
        "constraint_points": int(len(points)),
        "constraint_methods": sorted(constraints["method"].unique().tolist()),
        "emulator_uncertainty_in_likelihood": config.likelihood.emulator_uncertainty,
        "emulator_inflation": emulator_inflation,
        # Prior range removed by clipping to the training bounds (fractions above 1%).
        "clipped_to_training_bounds": {
            row.parameter: round(float(row.clipped_fraction), 4)
            for row in sobol.bounds.itertuples() if row.clipped_fraction > 0.01
        },
    }
    if samples is not None and fast:
        lin = constraints[(constraints["method"] == "linearized") & (constraints["subset"] == "all")]
        info["linearized_sd_over_posterior_sd"] = dict(zip(lin["parameter"], (lin["sd"].to_numpy()
                                                                               / samples.std(axis=0)).round(3)))
    return SensitivityResult(mode=mode, sobol=sobol, constraints=constraints, info=info, responses=responses)


# --------------------------------------------------------------------------- figures


def plot_sobol(result: SensitivityResult, path: Path) -> str:
    """Heatmap of total indices (first-order in brackets): observable groups x parameters."""
    table = result.sobol.indices[result.sobol.indices["kind"] == "group"]
    groups = list(dict.fromkeys(table["output"]))
    params = list(dict.fromkeys(table["parameter"]))
    ST = table.pivot(index="output", columns="parameter", values="ST").loc[groups, params].to_numpy()
    S1 = table.pivot(index="output", columns="parameter", values="S1").loc[groups, params].to_numpy()
    fig, ax = subplots(figsize=(1.0 + 0.9 * len(params), 0.9 + 0.45 * len(groups)))
    image = ax.imshow(np.clip(ST, 0, 1), vmin=0, vmax=1, cmap="Blues", aspect="auto")
    for i in range(len(groups)):
        for j in range(len(params)):
            ax.text(j, i, f"{ST[i, j]:.2f}\n({S1[i, j]:.2f})", ha="center", va="center", fontsize=7,
                    color="white" if ST[i, j] > 0.6 else "black")
    ax.set_xticks(range(len(params)), params, rotation=45, ha="right")
    ax.set_yticks(range(len(groups)), groups)
    fig.colorbar(image, ax=ax, label="total Sobol index")
    ax.set_title("Which parameters drive each group: total index (first-order)", fontsize=9)
    return save(fig, path)


#: Marks a group whose exact constraints come from an MCMC that failed its checks.
_UNRELIABLE = " (!)"
_UNRELIABLE_NOTE = "(!) The MCMC without this group failed its sampler checks (see the warnings): not reliable."


def _unreliable_groups(constraints: pd.DataFrame) -> set[str]:
    if "sampler_flags" not in constraints:
        return set()
    return set(constraints.loc[constraints["sampler_flags"].fillna("") != "", "unit"])


def plot_constraints(result: SensitivityResult, path: Path) -> str | None:
    """Two heatmaps per method: sd with the group alone / prior sd, and sd without it / sd with all."""
    table = result.constraints[result.constraints["kind"] == "group"]
    method = "linearized" if "linearized" in set(table["method"]) else "mcmc"
    table = table[table["method"] == method]
    if table.empty:  # e.g. exact constraints only, with a single observable group (nothing to leave out)
        return None
    groups = list(dict.fromkeys(table["unit"]))
    params = list(dict.fromkeys(table["parameter"]))
    flagged = _unreliable_groups(result.constraints) if method == "mcmc" else set()
    only = table[table["subset"] == "only"]
    without = table[table["subset"] == "without"]
    panels = []
    if len(only):
        panels.append((only.pivot(index="unit", columns="parameter", values="sd_over_prior_sd").loc[groups, params],
                       "group alone: sd / prior sd\n(small = the group constrains it)", "Greens_r", (0, 1)))
    panels.append((without.pivot(index="unit", columns="parameter", values="sd_over_sd_all").loc[groups, params],
                   "without the group: sd / sd with all\n(large = the group is needed)", "Oranges", (1, None)))
    fig, axes = subplots(1, len(panels), figsize=(len(panels) * (1.6 + 0.8 * len(params)),
                                                      1.6 + 0.45 * len(groups)), squeeze=False, layout="constrained")
    for ax, (frame, title, cmap, (vmin, vmax)) in zip(axes[0], panels):
        values = frame.to_numpy()
        top = vmax if vmax is not None else max(1.5, float(np.nanmax(values)))
        ax.imshow(values, vmin=vmin, vmax=top, cmap=cmap, aspect="auto")
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                shade = (values[i, j] - vmin) / (top - vmin)
                dark = shade < 0.35 if cmap.endswith("_r") else shade > 0.6
                ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if dark else "black")
        ax.set_xticks(range(len(params)), params, rotation=45, ha="right")
        ax.set_yticks(range(len(groups)), [g + _UNRELIABLE * (g in flagged) for g in groups])
        ax.set_title(title, fontsize=8)
    how = f"linearized, {result.mode} points" if method == "linearized" else "MCMC without each group"
    fig.suptitle(f"Which observable groups constrain which parameters ({how})"
                 + (f"\n{_UNRELIABLE_NOTE}" if flagged else ""), fontsize=9)
    return save(fig, path)


def _group_layout(result: SensitivityResult):
    """Observables of each group, in file order, and a panel grid for them."""
    outputs = result.sobol.outputs
    groups = list(dict.fromkeys(outputs["group"]))
    members = {g: outputs.loc[outputs["group"] == g, "observable_id"].tolist() for g in groups}
    cols = min(3, len(groups))
    rows = -(-len(groups) // cols)
    return groups, members, rows, cols


def plot_sobol_observables(result: SensitivityResult, path: Path) -> str:
    """Total (solid, with 95% bootstrap band) and first-order (dotted) indices along the observables."""
    table = result.sobol.indices[result.sobol.indices["kind"] == "observable"]
    params = list(dict.fromkeys(table["parameter"]))
    styles = line_styles(params)
    shown = [p for p in params if table.loc[table["parameter"] == p, "ST"].max() >= 0.01]
    groups, members, rows, cols = _group_layout(result)
    fig, axes = subplots(rows, cols, figsize=(4.2 * cols, 3.0 * rows), squeeze=False, layout="constrained")
    for ax, group in zip(axes.ravel(), groups):
        ids = members[group]
        x = np.arange(len(ids))
        part = table.set_index(["output", "parameter"])
        for p in shown:
            st = part.loc[[(o, p) for o in ids], "ST"].to_numpy()
            conf = part.loc[[(o, p) for o in ids], "ST_conf"].to_numpy()
            s1 = part.loc[[(o, p) for o in ids], "S1"].to_numpy()
            ax.plot(x, st, "-", **styles[p], lw=1.4, ms=3, label=legend_label(p))
            ax.fill_between(x, st - conf, st + conf, color=styles[p]["color"], alpha=0.15, lw=0)
            ax.plot(x, s1, ":", color=styles[p]["color"], lw=1.2)
        ax.set_title(group, fontsize=9)
        ax.set_ylim(-0.02, 1.05)
        ax.set_xticks(x, ids, rotation=60, ha="right", fontsize=6)
        ax.set_xlim(-0.5, len(ids) - 0.5)
    for ax in axes.ravel()[len(groups):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("Sobol index")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside right center", fontsize=8,
               title="total (solid)\nfirst-order (dotted)", title_fontsize=7)
    omitted = [p for p in params if p not in shown]
    fig.suptitle("Sobol indices by observable" + (f" (omitted, ST < 0.01 everywhere: {', '.join(omitted)})"
                                                  if omitted else ""), fontsize=9)
    return save(fig, path)


def plot_constraints_observables(result: SensitivityResult, path: Path) -> str | None:
    """The constraint heatmaps with one row per observable (linearized analysis)."""
    c = result.constraints
    table = c[(c["kind"] == "observable") & (c["method"] == "linearized")]
    if table.empty:
        return None
    groups, members, _, _ = _group_layout(result)
    ids = [o for g in groups for o in members[g]]
    params = list(dict.fromkeys(table["parameter"]))
    panels = [
        (table[table["subset"] == "only"].pivot(index="unit", columns="parameter", values="sd_over_prior_sd")
         .loc[ids, params], "observable alone: sd / prior sd\n(small = it constrains the parameter alone)",
         "Greens_r", 0.0, 1.0),
        (table[table["subset"] == "without"].pivot(index="unit", columns="parameter", values="sd_over_sd_all")
         .loc[ids, params], "without the observable: sd / sd with all\n(above 1 = not replaced by the others)",
         "Oranges", 1.0, None),
    ]
    annotate = len(ids) <= 60 and len(params) <= 12
    fig, axes = subplots(1, 2, figsize=(2 * (1.8 + 0.75 * len(params)), 1.5 + 0.24 * len(ids)), squeeze=False,
                             layout="constrained")
    boundaries = np.cumsum([len(members[g]) for g in groups])[:-1] - 0.5
    for ax, (frame, title, cmap, vmin, vmax) in zip(axes[0], panels):
        values = frame.to_numpy()
        top = vmax if vmax is not None else max(1.2, float(np.nanmax(values)))
        image = ax.imshow(values, vmin=vmin, vmax=top, cmap=cmap, aspect="auto")
        if annotate:
            for i in range(values.shape[0]):
                for j in range(values.shape[1]):
                    shade = (values[i, j] - vmin) / (top - vmin)
                    dark = shade < 0.35 if cmap.endswith("_r") else shade > 0.6
                    ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                            color="white" if dark else "black")
        for b in boundaries:
            ax.axhline(b, color="0.3", lw=0.8)
        ax.set_xticks(range(len(params)), params, rotation=45, ha="right")
        ax.set_yticks(range(len(ids)), ids, fontsize=6)
        ax.set_title(title, fontsize=8)
        fig.colorbar(image, ax=ax, shrink=0.6)
    fig.suptitle(f"Which observables constrain which parameters (linearized, {result.mode} points)", fontsize=9)
    return save(fig, path)


def plot_responses(result: SensitivityResult, path: Path) -> str | None:
    """Signed response of each observable to each parameter, in measurement sd per prior sd."""
    table = result.responses
    if table is None or table.empty:
        return None
    params = list(dict.fromkeys(table["parameter"]))
    styles = line_styles(params)
    shown = [p for p in params if table.loc[table["parameter"] == p, "response"].abs().max() >= 0.05]
    groups, members, rows, cols = _group_layout(result)
    part = table.set_index(["observable_id", "parameter"])
    fig, axes = subplots(rows, cols, figsize=(4.2 * cols, 3.0 * rows), squeeze=False, layout="constrained")
    for ax, group in zip(axes.ravel(), groups):
        ids = members[group]
        x = np.arange(len(ids))
        for p in shown:
            r = part.loc[[(o, p) for o in ids], "response"].to_numpy()
            s = part.loc[[(o, p) for o in ids], "response_spread"].to_numpy()
            ax.plot(x, r, "-", **styles[p], lw=1.4, ms=3, label=legend_label(p))
            ax.fill_between(x, r - s, r + s, color=styles[p]["color"], alpha=0.15, lw=0)
        ax.axhline(0, color="0.4", lw=0.8)
        for level in (-1, 1):
            ax.axhline(level, color="0.6", lw=0.6, ls="--")
        ax.set_yscale("symlog", linthresh=1.0)
        ax.set_title(group, fontsize=9)
        ax.set_xticks(x, ids, rotation=60, ha="right", fontsize=6)
        ax.set_xlim(-0.5, len(ids) - 0.5)
    for ax in axes.ravel()[len(groups):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("measurement sd per prior sd")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside right center", fontsize=8)
    omitted = [p for p in params if p not in shown]
    fig.suptitle(f"Response of each observable to each parameter (mean ± spread over {result.mode} points; "
                 "symmetric log scale, linear within ±1)"
                 + (f"; omitted, below 0.05 everywhere: {', '.join(omitted)}" if omitted else ""), fontsize=9)
    return save(fig, path)


def make_figures(result: SensitivityResult, directory: Path, prefix: str = "sensitivity") -> list[str]:
    directory.mkdir(parents=True, exist_ok=True)
    figures = [
        drawn(plot_sobol, result, directory / f"{prefix}_sobol.png"),
        drawn(plot_sobol_observables, result, directory / f"{prefix}_sobol_observables.png"),
        drawn(plot_constraints, result, directory / f"{prefix}_constraints.png"),
        drawn(plot_constraints_observables, result, directory / f"{prefix}_constraints_observables.png"),
        drawn(plot_responses, result, directory / f"{prefix}_derivatives.png"),
    ]
    result.figures = [f for f in figures if f is not None]
    return result.figures


# --------------------------------------------------------------------------- report text


def summary_lines(result: SensitivityResult, figure_dir: str = "figures") -> list[str]:
    from .report import markdown_table

    lines = []
    sobol = result.sobol
    info = result.info
    lines.append(
        f"Sobol indices (SALib, {sobol.settings['samples']} base samples, {sobol.settings['evaluations']} emulator "
        "evaluations) over the prior"
        + (", clipped to the emulator's training bounds ("
           + ", ".join(f"{k}: {100 * v:.0f}% of the prior probability removed"
                       for k, v in info["clipped_to_training_bounds"].items()) + ")"
           if info["clipped_to_training_bounds"] else "")
        + ". Group indices weight each observable by its variance in units of the measurement sd. "
        "After ±: the half-width of the 95% bootstrap interval"
        + (f"; in brackets: the 95% range over {sobol.settings['emulator_draws']} draws of the emulator's functions"
           if sobol.settings["emulator_draws"] else "")
        + "."
    )
    table = sobol.indices[sobol.indices["kind"] == "group"].copy()
    params = list(dict.fromkeys(table["parameter"]))
    rows = []
    for group, part in table.groupby("output", sort=False):
        row = {"group": group}
        for r in part.itertuples():
            text = f"{r.ST:.2f} ± {r.ST_conf:.2f}"
            if "ST_draws_low" in part.columns and np.isfinite(r.ST_draws_low):
                text += f" [{r.ST_draws_low:.2f}, {r.ST_draws_high:.2f}]"
            row[r.parameter] = text
        rows.append(row)
    lines += ["", "Total Sobol indices by observable group:", "", markdown_table(pd.DataFrame(rows)[["group"] + params]),
              ""]
    outputs = sobol.outputs
    worst = outputs.loc[outputs["emulator_variance_share"].idxmax()]
    lines.append(
        f"Emulator-variance share (emulator variance / total, over the prior): median "
        f"{outputs['emulator_variance_share'].median():.3f}, largest {worst['emulator_variance_share']:.3f} "
        f"({worst['observable_id']})"
        + ("" if info["emulator_inflation"] == 1.0 else
           f", with the emulator variance times the likelihood's inflation factor {info['emulator_inflation']:.3g}")
        + ". Small values mean the indices describe the simulator, not emulator noise."
    )
    c = result.constraints
    method = "linearized" if "linearized" in set(c["method"]) else "mcmc"
    groups = c[(c["kind"] == "group") & (c["method"] == method)]
    flagged = _unreliable_groups(c)
    note = [_UNRELIABLE_NOTE, ""] if flagged else []
    if len(groups):
        lines += ["", (f"Constraints (linearized, at {info['constraint_points']} {result.mode} points): sd with each "
                       "group alone relative to the prior sd, and sd" if method == "linearized" else
                       "Constraints (exact: the MCMC repeated without each group): sd")
                  + " without it relative to the sd with all observables (values well above 1 mark the groups a "
                  "parameter's constraint depends on).", ""]
        rows = []
        for (group, subset), part in groups.groupby(["unit", "subset"], sort=False):
            column = "sd_over_prior_sd" if subset == "only" else "sd_over_sd_all"
            row = {"group": group + _UNRELIABLE * (method == "mcmc" and group in flagged),
                   "measure": "alone: sd / prior sd" if subset == "only" else "without: sd / sd all"}
            row.update({r.parameter: f"{getattr(r, column):.2f}" for r in part.itertuples()})
            rows.append(row)
        lines += [markdown_table(pd.DataFrame(rows)[["group", "measure"] + params]), ""]
        lines += note if method == "mcmc" else []
    exact = c[(c["method"] == "mcmc") & (c["subset"] == "without")]
    if len(exact) and method == "linearized":
        rows = []
        for group, part in exact.groupby("unit", sort=False):
            row = {"group": group + _UNRELIABLE * (group in flagged)}
            row.update({r.parameter: f"{r.sd_over_sd_all:.2f}" for r in part.itertuples()})
            rows.append(row)
        lines += ["Exact (MCMC) check, without each group: sd / sd with all observables:", "",
                  markdown_table(pd.DataFrame(rows)[["group"] + params]), "", *note]
    if "linearized_sd_over_posterior_sd" in info:
        ratios = info["linearized_sd_over_posterior_sd"]
        lines.append("Linearized sd / MCMC posterior sd with all observables (1 if the Gaussian approximation holds): "
                     + ", ".join(f"{k} {v:.2f}" for k, v in ratios.items()) + ".")
    lines += [""] + [f"![{Path(f).stem}]({figure_dir}/{Path(f).name})" for f in result.figures] + [""]
    return lines


# --------------------------------------------------------------------------- standalone command


def _check_source_run(run_dir: Path) -> None:
    """Refuse a run whose posterior is missing or invalid (status.json and the inference outputs)."""
    import json

    from .runner import _POST_INFERENCE_STAGES, continue_hint, refuse_study, run_in_use

    refuse_study(run_dir)
    status_path = run_dir / "status.json"
    status = json.loads(status_path.read_text()) if status_path.is_file() else {}

    owner = run_in_use(run_dir)
    if owner is not None:
        raise ConfigError(f"{run_dir} is in use by another process ({owner}); wait until it has finished")
    state, stage = status.get("status"), status.get("failed_stage")
    # The inference stage writes this file last, after its sampler checks passed: then the posterior is valid.
    inferred = (run_dir / "inference" / "extrapolation.json").is_file()
    if state in ("failed", "interrupted") and stage not in _POST_INFERENCE_STAGES and not (stage is None and inferred):
        what = "was interrupted" if state == "interrupted" else "failed"
        hint = f"; {continue_hint(run_dir)}" if state == "interrupted" else ""
        raise ConfigError(
            f"{run_dir} {what} {f'in its {stage!r} stage' if stage else 'before its inference had finished'} "
            f"({status.get('error') or 'see its status.json'}); "
            f"its posterior samples are not valid for a sensitivity analysis{hint}"
        )
    if not (run_dir / "inference" / "posterior_samples.csv").is_file():
        raise ConfigError(f"{run_dir} has no inference/posterior_samples.csv")
    if state not in ("completed", "failed", "interrupted"):
        # Killed (out of memory, a batch time limit) before status.json was finalized.
        if not inferred:
            raise ConfigError(f"{run_dir} has not completed (status {state!r} in status.json) and its inference "
                              "stage did not finish")
        warnings.warn(f"{run_dir} was interrupted after its inference (status {state!r} in status.json); "
                      "using its posterior, which passed the sampler checks", PocketknifeWarning, stacklevel=3)
    if not (run_dir / "emulator").is_dir():
        raise ConfigError(f"{run_dir} has no emulator/ directory")


def _sensitivity_record_class():
    from .runner import RunRecord

    @dataclass(eq=False)
    class SensitivityRecord(RunRecord):
        """A `bpk sensitivity` run: the run record plus its result."""

        sensitivity: SensitivityResult | None = None

    return SensitivityRecord


def _sensitivity_inflation(config: Config, run_dir: Path | None) -> float:
    """The emulator-covariance factor: the run's (from its cross-validation) with --run; without a run,
    a number given in the configuration, and 1 for 'cross_validated' (nothing is cross-validated here)."""
    from .validation import applied_emulator_inflation

    setting = config.likelihood.emulator_inflation
    if run_dir is not None and setting == "cross_validated":
        path = run_dir / "validation" / "metrics.json"
        if not path.is_file():
            raise ConfigError(f"{path} is missing: it holds the factor of likelihood.emulator_inflation "
                              "'cross_validated' that the run applied")
        return applied_emulator_inflation(setting, json.loads(path.read_text()).get("cross_validation"))
    if setting == "cross_validated":
        warnings.warn("likelihood.emulator_inflation is 'cross_validated', but a sensitivity analysis from a "
                      "configuration does not cross-validate: the emulator covariance is not inflated "
                      "(use --run <run directory> for the run's factor)", PocketknifeWarning, stacklevel=2)
        return 1.0
    return applied_emulator_inflation(setting, None)


def run_sensitivity(
    config: str | Path | None = None,
    run_dir: str | Path | None = None,
    output_root: str | Path | None = None,
    exact: bool | None = None,
):
    """`bpk sensitivity`: from a configuration (prior-based, fits the emulator) or from a completed
    run (its emulator and posterior).  Writes ``<output_root>/<run.name>-sensitivity/<timestamp>``."""
    from .emulator import output_scale_for
    from .multifidelity import load_emulator, make_emulator
    from .runner import (
        _archive_inputs,
        _check_archived_inputs,
        _now,
        _stage,
        _study,
        create_run_directory,
        derive_seeds,
        preflight,
    )

    if (config is None) == (run_dir is None):
        raise ConfigError("give either a configuration or --run <run directory>")
    if exact and run_dir is None:
        raise ConfigError(_EXACT_NEEDS_POSTERIOR)
    SensitivityRecord = _sensitivity_record_class()
    started = _now()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        samples = None
        if run_dir is not None:
            run_dir = Path(run_dir).expanduser().resolve()
            resolved = run_dir / "config" / "resolved.yaml"
            if not resolved.is_file():
                raise ConfigError(f"{run_dir} is not a run directory (no config/resolved.yaml)")
            _check_source_run(run_dir)
            provenance = run_dir / "provenance.json"
            _check_archived_inputs(run_dir, json.loads(provenance.read_text()) if provenance.is_file() else {})
            config = load_config(resolved, output_root)
            table = read_saved_table(run_dir / "inference" / "posterior_samples.csv")
            dataset = load_dataset(config)
            samples = table[list(dataset.parameter_names)].to_numpy()
        else:
            config = load_config(config, output_root)
            dataset = load_dataset(config)
        summary = preflight(config, dataset, cross_validation=False, fitted=())
        inflation = _sensitivity_inflation(config, run_dir)
        if exact and config.sensitivity.constraints == "fast":  # the archived configuration records --exact
            config = config.model_copy(update={"sensitivity": config.sensitivity.model_copy(
                update={"constraints": "both"})})
    out_dir = create_run_directory(config.output_root / f"{config.run.name}-sensitivity")
    record = SensitivityRecord(run_dir=out_dir, config=config, dataset=dataset, seeds=derive_seeds(config.run.seed),
                       preflight=summary, started=started)
    with _study(record, "sensitivity analysis", "bpk sensitivity", caught):
        with _stage(record, "archive"):
            _archive_inputs(record)
        with _stage(record, "emulator"):
            if run_dir is not None:
                emulator = load_emulator(run_dir / "emulator")
            else:
                settings = config.emulator.settings
                emulator = make_emulator(settings, seed=record.seeds["emulator_final"]).fit(
                    dataset.training_data(), output_scale_for(settings, dataset.measurement_cov))
                emulator.save(out_dir / "emulator")
            record.emulator = emulator
        with _stage(record, "sensitivity"):
            result = analyse(config, dataset, emulator, record.seeds["sensitivity"], samples, exact,
                             emulator_inflation=inflation)
            result.info["source_run"] = str(run_dir) if run_dir is not None else None
            result.save(out_dir / "sensitivity")
            make_figures(result, out_dir / "figures")
        lines = [f"# Sensitivity analysis: {config.run.name}", ""]
        lines.append(f"Source: {'run ' + str(run_dir) + ' (its emulator and posterior)' if run_dir else 'configuration; emulator fitted on all design points; constraints at prior draws (no measured values used)'}.")
        lines += [""] + summary_lines(result)
        if record.warnings:
            lines += ["## Warnings", ""] + [f"- [{w['stage']}] {w['message']}" for w in record.warnings] + [""]
        (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
        record.sensitivity = result
    return record


__all__ = ["SensitivityResult", "analyse", "linearized_constraints", "run_sensitivity", "sobol_analysis"]
