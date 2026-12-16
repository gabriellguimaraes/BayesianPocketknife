"""Emulator validation on a reproducible holdout split, a cross-validated check of the emulator
error in the likelihood's metric, and design-coverage diagnostics.

All preprocessing and hyperparameters are fitted on the training subset only.
Warnings raised here rest on explicit heuristic thresholds (module constants)
that are recorded with the metrics.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree

from .config import PCAGPSettings
from .data import Dataset, TrainingData
from .emulator import (
    PCAGPEmulator,
    Prediction,
    check_pca_components,
    ignored_noise_error,
    ignored_noise_message,
    output_scale_for,
)
from .errors import ConfigError, PocketknifeWarning

#: Heuristic thresholds (recorded in outputs).
THRESHOLDS = {
    "marginal_coverage_95_min": 0.80,
    "truncation_energy_ratio_max": 2.0,
    "prior_uncovered_fraction_max": 0.05,
    "far_from_design_factor": 2.0,
    "far_from_design_fraction_max": 0.05,
    "posterior_outside_training_max": 0.01,
    "cv_likelihood_chi2_excess_max": 0.10,
    "cv_likelihood_chi2_excess_z_min": 3.0,
}


def _warn(message: str) -> None:
    warnings.warn(message, PocketknifeWarning, stacklevel=3)


# --------------------------------------------------------------------------- split


def holdout_size(n_design: int, fraction: float) -> int:
    """Number of held-out points: round half up of fraction * n_design."""
    return int(np.floor(fraction * n_design + 0.5))


def holdout_split(design_ids: Sequence[str], fraction: float, seed: int) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split design IDs into (train, test), independent of the input row order.

    IDs are sorted before a ``numpy.random.default_rng(seed)`` permutation; the
    saved split file, not the generator, is the durable record.
    """
    ids = sorted(design_ids)
    n_test = holdout_size(len(ids), fraction)
    if n_test < 1 or n_test >= len(ids):
        raise ConfigError(
            f"validation.fraction = {fraction} gives {n_test} held-out points out of {len(ids)}; "
            "need at least one held-out and one training point"
        )
    permutation = np.random.default_rng(seed).permutation(len(ids))
    test = sorted(ids[i] for i in permutation[:n_test])
    train = sorted(ids[i] for i in permutation[n_test:])
    return tuple(train), tuple(test)


def check_holdout_feasible(n_design: int, n_observable: int, fraction: float, k: int) -> None:
    n_test = holdout_size(n_design, fraction)
    if n_test < 1 or n_test >= n_design:
        raise ConfigError(
            f"validation.fraction = {fraction} gives {n_test} held-out points out of {n_design}"
        )
    check_pca_components(k, n_design - n_test, n_observable)


def check_cross_validation_feasible(n_design: int, n_observable: int, folds: int | None, k: int) -> None:
    if folds is None:
        return
    if folds > n_design:
        raise ConfigError(f"validation.cross_validation_folds = {folds} exceeds the {n_design} design points")
    try:
        check_pca_components(k, n_design - -(-n_design // folds), n_observable)
    except ConfigError as error:
        raise ConfigError(f"{error}; for cross-validation, raise validation.cross_validation_folds or set it "
                          "to null") from None


# --------------------------------------------------------------------------- holdout


@dataclass(eq=False)
class ValidationResult:
    emulator: PCAGPEmulator
    train_ids: tuple[str, ...]
    test: TrainingData
    prediction: Prediction
    metrics: dict[str, Any]
    by_observable: pd.DataFrame
    by_point: pd.DataFrame
    component_truth: np.ndarray = field(repr=False)
    cross_validation: pd.DataFrame | None = None
    #: True with training noise correlated between design points: ``prediction`` is then of the noisy
    #: held-out values (their noise is correlated with the training noise) and already includes it.
    prediction_includes_target_noise: bool = False

    @property
    def target_se(self) -> np.ndarray:
        """Standard errors of the held-out simulated values (zeros for deterministic outputs)."""
        if self.test.output_se is None:
            return np.zeros_like(self.test.outputs)
        return np.asarray(self.test.output_se)

    @property
    def comparison_sd(self) -> np.ndarray:
        """Standard deviation of (simulated - predicted mean): emulator sd combined with target noise."""
        if self.prediction_includes_target_noise:
            return self.prediction.sd
        return np.sqrt(self.prediction.sd**2 + self.target_se**2)

    def predictions_table(self) -> pd.DataFrame:
        rows = []
        sd, se, total = self.prediction.sd, self.target_se, self.comparison_sd
        for p, design_id in enumerate(self.test.design_ids):
            for j, obs in enumerate(self.test.observable_ids):
                truth, mean = self.test.outputs[p, j], self.prediction.mean[p, j]
                rows.append(
                    {
                        "design_id": design_id,
                        "observable_id": obs,
                        "simulated": truth,
                        "simulated_se": se[p, j],
                        "predicted_mean": mean,
                        "predicted_sd": sd[p, j],
                        "z": (truth - mean) / total[p, j],
                    }
                )
        return pd.DataFrame(rows)

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        split = [{"design_id": d, "subset": "train"} for d in self.train_ids]
        split += [{"design_id": d, "subset": "test"} for d in self.test.design_ids]
        pd.DataFrame(split).sort_values("design_id").to_csv(directory / "split.csv", index=False)
        self.predictions_table().to_csv(directory / "predictions.csv", index=False)
        np.savez(
            directory / "predictions.npz",
            train_ids=np.array(self.train_ids, dtype=str),
            noisy=np.array(self.test.output_se is not None),
            prediction_includes_target_noise=np.array(self.prediction_includes_target_noise),
            design_ids=np.array(self.test.design_ids),
            observable_ids=np.array(self.test.observable_ids),
            parameter_names=np.array(self.test.parameter_names),
            design=self.test.design,
            simulated=self.test.outputs,
            simulated_se=self.target_se,
            mean=self.prediction.mean,
            cov=self.prediction.cov,
            component_mean=self.prediction.component_mean,
            component_var=self.prediction.component_var,
            component_simulated=self.component_truth,
        )
        self.by_observable.to_csv(directory / "metrics_by_observable.csv", index=False)
        self.by_point.to_csv(directory / "metrics_by_point.csv", index=False)
        (directory / "metrics.json").write_text(json.dumps(self.metrics, indent=2) + "\n")
        if self.cross_validation is not None:
            self.cross_validation.to_csv(directory / "cross_validation.csv", index=False)

    @classmethod
    def load(cls, directory: str | Path, emulator: PCAGPEmulator) -> ValidationResult:
        """Read a result written by :meth:`save`; ``emulator`` is the holdout emulator, loaded separately.

        The noise correlations and factors of the held-out points are not stored (they are only used
        while validating), so the loaded ``test.output_corr`` and ``test.output_noise_factor`` are None.
        """
        directory = Path(directory)
        with np.load(directory / "predictions.npz") as saved:
            arrays = {key: saved[key] for key in saved.files}

        def ids(key: str) -> tuple[str, ...]:
            return tuple(str(v) for v in arrays[key])

        test = TrainingData(
            design_ids=ids("design_ids"),
            parameter_names=ids("parameter_names"),
            observable_ids=ids("observable_ids"),
            design=arrays["design"],
            outputs=arrays["simulated"],
            output_se=arrays["simulated_se"] if bool(arrays["noisy"]) else None,
        )
        prediction = Prediction(mean=arrays["mean"], cov=arrays["cov"], observable_ids=test.observable_ids,
                                component_mean=arrays["component_mean"], component_var=arrays["component_var"])

        def table(name: str) -> pd.DataFrame:
            return pd.read_csv(directory / name, dtype={"design_id": str, "observable_id": str},
                               float_precision="round_trip")

        cross_validation = directory / "cross_validation.csv"
        return cls(
            emulator=emulator,
            train_ids=ids("train_ids"),
            test=test,
            prediction=prediction,
            metrics=json.loads((directory / "metrics.json").read_text()),
            by_observable=table("metrics_by_observable.csv"),
            by_point=table("metrics_by_point.csv"),
            component_truth=arrays["component_simulated"],
            cross_validation=table("cross_validation.csv") if cross_validation.is_file() else None,
            prediction_includes_target_noise=bool(arrays.get("prediction_includes_target_noise", False)),
        )


def validate_holdout(
    training: TrainingData,
    settings: PCAGPSettings,
    fraction: float,
    split_seed: int,
    fit_seed: int | None = None,
    measurement_cov: np.ndarray | None = None,
) -> ValidationResult:
    """Fit on a holdout training subset and evaluate predictions on the held-out points."""
    train_ids, test_ids = holdout_split(training.design_ids, fraction, split_seed)
    train, test = training.subset(train_ids), training.subset(test_ids)
    emulator = PCAGPEmulator(settings, seed=fit_seed).fit(train, output_scale_for(settings, measurement_cov))
    # With noise correlated between design points, the held-out values' noise is correlated with the
    # training noise: predict the noisy values themselves, given the noisy training values.
    shared = test.output_noise_factor is not None
    if shared:
        prediction = emulator.predict(test.design, noise_factor=test.output_noise_factor)
    else:
        prediction = emulator.predict(test.design)
    component_truth, residual_truth = emulator.transform_outputs(test.outputs)
    metrics, by_observable, by_point = _holdout_metrics(
        emulator, train, test, prediction, component_truth, residual_truth, measurement_cov
    )
    return ValidationResult(
        emulator=emulator,
        train_ids=train_ids,
        test=test,
        prediction=prediction,
        metrics=metrics,
        by_observable=by_observable,
        by_point=by_point,
        component_truth=component_truth,
        prediction_includes_target_noise=shared,
    )


def _noise_covariances(data: TrainingData) -> np.ndarray:
    """Covariance of each design point's own simulation noise, (n, m, m); zeros if deterministic."""
    n, m = data.outputs.shape
    if data.output_se is None:
        return np.zeros((n, m, m))
    if data.output_noise_factor is not None:
        F = np.asarray(data.output_noise_factor)
        return np.einsum("ilr,iqr->ilq", F, F)
    se = np.asarray(data.output_se)
    corr = np.broadcast_to(np.eye(m) if data.output_corr is None else data.output_corr, (n, m, m))
    return se[:, :, None] * corr * se[:, None, :]


def cross_validate(
    training: TrainingData,
    settings: PCAGPSettings,
    folds: int,
    split_seed: int,
    fit_seed: int,
    measurement_cov: np.ndarray,
    emulator_uncertainty: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """K-fold check of the emulator error in the likelihood's own metric.

    For every design point, predicted by an emulator fitted without its fold, with
    A = (C_meas + S)^-1 and S the covariance the likelihood assigns to (simulation - emulator mean)
    (emulator covariance if included, plus the point's own simulation noise), the expected likelihood
    chi2 at the true parameters is tr(A C_meas) + e^T A e.  Under a calibrated emulator its mean over
    points is m (chi2/m = 1); an excess means the likelihood is too narrow there and the posterior is
    likely overconfident.  Scale parameters are taken at 1.

    With training noise correlated between design points, a point's noise is correlated with the
    noise of the other folds, so the emulator predicts the point's noisy value given them, and S is
    that prediction's covariance (with the emulator uncertainty off: only its part driven by the
    noise, ``PCAGPEmulator.noise_covariance``). That combination cannot see the error the shared noise
    leaves in the latent emulator mean, which the likelihood ignores: its size is measured instead
    (``ignored_noise_error``, at each fold's held-out points) and reported in a warning.
    """
    n, m = training.outputs.shape
    order = np.random.default_rng([split_seed, 1]).permutation(n)
    fold = np.empty(n, dtype=int)
    fold[order] = np.arange(n) % folds
    seeds = np.random.SeedSequence(fit_seed).generate_state(folds)
    output_scale = output_scale_for(settings, measurement_cov)
    noise = _noise_covariances(training)
    C = np.asarray(measurement_cov)
    ids = np.array(training.design_ids)
    rows = []
    ignored: list[np.ndarray] = []
    for k in range(folds):
        test = np.flatnonzero(fold == k)
        emulator = PCAGPEmulator(settings, seed=int(seeds[k])).fit(training.subset(ids[fold != k].tolist()),
                                                                   output_scale)
        shared = training.output_noise_factor is not None
        if shared:
            prediction = emulator.predict(training.design[test], noise_factor=training.output_noise_factor[test])
        else:
            prediction = emulator.predict(training.design[test])
        if shared and not emulator_uncertainty:
            noise_part = emulator.noise_covariance(training.design[test], training.output_noise_factor[test])
            ignored.append(emulator.noise_covariance(training.design[test]))
        for j, i in enumerate(test):
            if shared:
                S = prediction.cov[j] if emulator_uncertainty else noise_part[j]
            else:
                S = noise[i] + (prediction.cov[j] if emulator_uncertainty else 0.0)
            A = np.linalg.inv(C + S)
            e = training.outputs[i] - prediction.mean[j]
            AS = A @ S
            rows.append({
                "design_id": ids[i],
                "fold": k,
                "likelihood_chi2_per_observable": (np.trace(A @ C) + e @ A @ e) / m,
                "emulator_term_observed": float(e @ A @ e),
                "emulator_term_expected": float(np.trace(AS)),
                "emulator_term_variance": float(2 * np.trace(AS @ AS)),
            })
    table = pd.DataFrame(rows).sort_values("design_id").reset_index(drop=True)
    excess = float(table["emulator_term_observed"].sum() - table["emulator_term_expected"].sum())
    sd = float(np.sqrt(table["emulator_term_variance"].sum()))
    # No assumed spread at all (deterministic data, emulator uncertainty off): any excess is significant.
    z = excess / sd if sd > 0 else None
    significant = z is None or z >= THRESHOLDS["cv_likelihood_chi2_excess_z_min"]
    chi2 = 1.0 + excess / (n * m)
    worst = table.nlargest(min(3, n), "likelihood_chi2_per_observable")
    metrics: dict[str, Any] = {
        "folds": folds,
        "n_points": n,
        "likelihood_chi2_per_observable": chi2,
        "excess_z": None if z is None else float(z),
        "largest_points": dict(zip(worst["design_id"], worst["likelihood_chi2_per_observable"].round(3))),
        "emulator_uncertainty_in_likelihood": emulator_uncertainty,
        "note": "mean over design points (each predicted without its fold) of the likelihood chi2 per "
        "observable expected at the true parameters, in the likelihood's covariance; 1 if the emulator "
        "error is as large as the likelihood assumes. z: significance of the excess (Gaussian errors). "
        "Scale parameters at 1",
    }
    if chi2 - 1 > THRESHOLDS["cv_likelihood_chi2_excess_max"] and significant:
        z_text = "" if z is None else f" (excess z = {z:.1f})"
        metrics["warning"] = (
            f"cross-validated emulator errors are larger than the likelihood assumes: expected likelihood "
            f"chi2/m at the true parameters is {chi2:.2f} instead of 1{z_text}; posteriors are "
            "likely overconfident. Common with few design points per parameter; check with `bpk closure`"
            + ("" if emulator_uncertainty else ", or include the emulator uncertainty in the likelihood")
        )
        _warn(metrics["warning"])
    if ignored:
        metrics["ignored_shared_noise_error"] = ignored_noise_error(
            np.concatenate(ignored), C, training.observable_ids
        )
        metrics["caveat"] = ignored_noise_message(metrics["ignored_shared_noise_error"])
        warnings.warn(metrics["caveat"], PocketknifeWarning, stacklevel=2)
    return metrics, table


def _chi2_band(total: float, dof: int) -> dict[str, Any]:
    low, high = stats.chi2.ppf([0.025, 0.975], dof) / dof
    ratio = total / dof
    verdict = "consistent" if low <= ratio <= high else ("too_large" if ratio > high else "too_small")
    return {"ratio": float(ratio), "dof": int(dof), "band_95": [float(low), float(high)], "verdict": verdict}


def _holdout_metrics(emulator, train, test, prediction, component_truth, residual_truth, measurement_cov):
    """Held-out metrics.  With noisy training data the held-out targets are themselves noisy: every
    comparison adds the target's own noise variance (supplied standard errors) to the predicted one.
    With noise correlated between design points, ``prediction`` is already of the noisy held-out
    values (see :meth:`PCAGPEmulator.predict` with ``noise_factor``) and includes their noise."""
    obs_ids = test.observable_ids
    n_test, m = test.outputs.shape
    noisy = test.output_se is not None
    factor = test.output_noise_factor
    included = factor is not None
    target_se = np.asarray(test.output_se) if noisy else np.zeros_like(test.outputs)
    error = test.outputs - prediction.mean
    sd = prediction.sd
    z = error / (sd if included else np.sqrt(sd**2 + target_se**2))
    train_sd = train.outputs.std(axis=0, ddof=1)
    baseline = test.outputs - train.outputs.mean(axis=0)

    by_observable = pd.DataFrame(
        {
            "observable_id": obs_ids,
            "rmse": np.sqrt((error**2).mean(axis=0)),
            "rmse_over_training_sd": np.sqrt((error**2).mean(axis=0)) / train_sd,
            "rmse_mean_predictor_over_training_sd": np.sqrt((baseline**2).mean(axis=0)) / train_sd,
            "mean_predicted_sd": sd.mean(axis=0),
            "rms_simulated_se": np.sqrt((target_se**2).mean(axis=0)),
            "truncation_sd": np.sqrt(np.clip(np.diag(emulator.truncation_cov), 0, None)),
            "rms_z": np.sqrt((z**2).mean(axis=0)),
            "within_1sd": (np.abs(z) <= 1.0).sum(axis=0),
            "within_2sd": (np.abs(z) <= 1.96).sum(axis=0),
            "n_test": n_test,
        }
    )

    # Retained components: GP calibration in score space.
    u, v = prediction.component_mean, prediction.component_var
    k = u.shape[1]
    target_corr = test.output_corr  # the held-out points' own noise correlation (shared or per point)
    target_component_var = (emulator.component_noise_variance(target_se, target_corr) if noisy and not included
                            else np.zeros_like(v))
    component_z2 = (component_truth - u) ** 2 / (v + target_component_var)
    retained = _chi2_band(float(component_z2.sum()), n_test * k)
    retained["rms_z_by_component"] = np.sqrt(component_z2.mean(axis=0)).tolist()

    # Discarded components: held-out projection residual vs training-residual covariance.
    S = emulator.truncation_cov_standardized
    target_residual_var = (emulator.residual_noise_variance(target_se, target_corr, noise_factor=factor) if noisy
                           else np.zeros_like(residual_truth))
    trace = float(np.trace(S))
    expected_energy = trace + float(target_residual_var.sum(axis=1).mean())
    energy = (residual_truth**2).sum(axis=1)
    eigval, eigvec = np.linalg.eigh(S)
    keep = eigval > 1e-10 * max(eigval.max(), 1e-300)
    projected = residual_truth @ eigvec[:, keep]
    outside = float(1.0 - (projected**2).sum() / energy.sum()) if energy.sum() > 0 else 0.0
    expected_by_obs = np.diag(S) + target_residual_var.mean(axis=0)
    per_obs_ratio = (residual_truth**2).mean(axis=0) / np.where(expected_by_obs > 0, expected_by_obs, np.nan)
    by_observable["truncation_heldout_over_predicted"] = per_obs_ratio
    truncation = {
        "predicted_trace_standardized": trace,
        "heldout_mean_energy_standardized": float(energy.mean()),
        "energy_ratio": float(energy.mean() / expected_energy) if expected_energy > 0 else None,
        "heldout_energy_fraction_outside_covariance_range": outside,
        "rank": int(keep.sum()),
    }
    if noisy:
        truncation["expected_target_noise_energy_standardized"] = expected_energy - trace
        truncation["note"] = (
            "energy_ratio compares the held-out residual energy with tr(S) plus the expected energy of "
            "the held-out targets' own noise in the discarded directions; noise also puts energy outside "
            "the range of S"
        )

    lower, upper = emulator.training_bounds
    unit_train = (train.design - lower) / (upper - lower)
    unit_test = (test.design - lower) / (upper - lower)
    nn_distance = cKDTree(unit_train).query(unit_test)[0]
    by_point = pd.DataFrame(
        {
            "design_id": test.design_ids,
            "nearest_training_distance_unit": nn_distance,
            "outside_training_bounds": np.any((unit_test < 0) | (unit_test > 1), axis=1),
            "retained_component_chi2": component_z2.sum(axis=1),
            "truncation_energy_standardized": energy,
        }
    )

    metrics: dict[str, Any] = {
        "n_train": train.n_design,
        "n_test": n_test,
        "training_noise": emulator.training_noise,
        "n_observable": m,
        "pca_components": k,
        "marginal": {
            "rms_z": float(np.sqrt((z**2).mean())),
            "fraction_within_1sd": float((np.abs(z) <= 1.0).mean()),
            "fraction_within_2sd": float((np.abs(z) <= 1.96).mean()),
            "n_values": int(z.size),
            "note": "observables are correlated; the effective number of independent checks is smaller"
            + ("; z includes the held-out targets' own noise" if noisy else "")
            + ("; predictions are of the noisy held-out values, given the training values their noise is "
               "correlated with" if included else ""),
        },
        "retained_components": retained,
        "truncation": truncation,
        "thresholds": THRESHOLDS,
    }

    if measurement_cov is not None:
        meas_sd = np.sqrt(np.diag(measurement_cov))
        by_observable["rmse_over_measurement_sd"] = by_observable["rmse"] / meas_sd
        by_observable["truncation_sd_over_measurement_sd"] = by_observable["truncation_sd"] / meas_sd
        L = np.linalg.cholesky(measurement_cov)
        white = np.linalg.solve(L, error.T)
        metrics["error_vs_measurement"] = {
            "mean_chi2_per_observable": float((white**2).sum(axis=0).mean() / m),
            "note": "emulator mean error in units of the measurement covariance; << 1 means "
            "emulator error is small compared with measurement uncertainty",
        }
        if included:
            metrics["error_vs_measurement"]["note"] += (
                "; the errors are of predictions of the noisy held-out values, whose noise is correlated "
                "with the training noise"
            )
        elif noisy:
            L_inv = np.linalg.solve(L, np.eye(m))
            C_inv = L_inv.T @ L_inv
            R = test.output_corr
            # tr(C^-1 diag(se) R_i diag(se)) = se^T (C^-1 o R_i) se; R = identity for independent noise.
            if R is None:
                per_point = np.einsum("il,l,il->i", target_se, np.diag(C_inv), target_se)
            elif R.ndim == 3:
                per_point = np.einsum("il,lq,ilq,iq->i", target_se, C_inv, R, target_se)
            else:
                per_point = np.einsum("il,lq,iq->i", target_se, C_inv * R, target_se)
            from_noise = float(per_point.mean() / m)
            metrics["error_vs_measurement"]["expected_from_target_noise"] = from_noise
            metrics["error_vs_measurement"]["note"] += (
                "; the held-out targets are noisy, and expected_from_target_noise is the part of "
                "mean_chi2_per_observable their own noise accounts for"
            )

    warnings_list = []
    if metrics["marginal"]["fraction_within_2sd"] < THRESHOLDS["marginal_coverage_95_min"]:
        warnings_list.append(
            f"held-out marginal 95% interval coverage is {metrics['marginal']['fraction_within_2sd']:.2f} "
            f"(< {THRESHOLDS['marginal_coverage_95_min']}); emulator uncertainty may be underestimated"
        )
    if retained["verdict"] == "too_large":
        warnings_list.append(
            f"retained-component GP errors exceed their predicted variance (chi2/dof = {retained['ratio']:.2f}, "
            f"95% band {retained['band_95'][0]:.2f}-{retained['band_95'][1]:.2f}): GP uncertainty underestimated"
        )
    notes = []
    if retained["verdict"] == "too_small":
        notes.append(
            f"retained-component GP errors are smaller than predicted (chi2/dof = {retained['ratio']:.2f}, "
            f"95% band {retained['band_95'][0]:.2f}-{retained['band_95'][1]:.2f}): GP uncertainty is conservative"
        )
    ratio = truncation["energy_ratio"]
    if ratio is not None and ratio > THRESHOLDS["truncation_energy_ratio_max"]:
        warnings_list.append(
            f"held-out PCA truncation error is {ratio:.2f} times the training-residual estimate; "
            "the truncation covariance is underestimated (consider more components)"
        )
    metrics["warnings"] = warnings_list
    metrics["notes"] = notes
    for message in warnings_list:
        _warn(message)
    return metrics, by_observable, by_point


# --------------------------------------------------------------------------- coverage


def _unit_by_prior(points: np.ndarray, dataset: Dataset) -> np.ndarray:
    """Emulated-parameter points scaled to the unit cube of their prior."""
    lower, upper = dataset.design_prior_lower, dataset.design_prior_upper
    return (points - lower) / (upper - lower)


def design_coverage(dataset: Dataset, rng: np.random.Generator, n_samples: int = 20000) -> dict[str, Any]:
    """Compare the prior with design coverage (prior-scaled unit cube of the emulated parameters).

    The fractions of the prior below and above the design are prior probabilities (for a uniform
    prior: fractions of its range); the distance check uses prior draws.
    """
    design = _unit_by_prior(dataset.design, dataset)
    per_parameter = {}
    messages = []
    for j, parameter in enumerate(dataset.emulated_parameters):
        below = float(parameter.prior.cdf(dataset.design[:, j].min()))
        above = float(1.0 - parameter.prior.cdf(dataset.design[:, j].max()))
        per_parameter[parameter.name] = {
            "prior": [parameter.lower, parameter.upper],
            "distribution": parameter.prior.describe(),
            "design_range": [float(dataset.design[:, j].min()), float(dataset.design[:, j].max())],
            "prior_fraction_below_design": below,
            "prior_fraction_above_design": above,
        }
        if below + above > THRESHOLDS["prior_uncovered_fraction_max"]:
            messages.append(
                f"{below + above:.1%} of the prior {'range' if parameter.prior.kind == 'uniform' else 'probability'} "
                f"of {parameter.name} lies outside the design range"
            )
    tree = cKDTree(design)
    spacing = float(np.median(tree.query(design, k=2)[0][:, 1]))
    unit = rng.uniform(size=(n_samples, len(dataset.emulated_parameters)))
    if not all(p.prior.kind == "uniform" for p in dataset.emulated_parameters):
        prior = [p.prior for p in dataset.emulated_parameters]
        unit = _unit_by_prior(np.column_stack([d.ppf(unit[:, j]) for j, d in enumerate(prior)]), dataset)
    distance = tree.query(unit)[0]
    far = float(np.mean(distance > THRESHOLDS["far_from_design_factor"] * spacing))
    if far > THRESHOLDS["far_from_design_fraction_max"]:
        messages.append(
            f"{far:.1%} of the prior volume is farther than {THRESHOLDS['far_from_design_factor']}x the median "
            "design spacing from any design point"
        )
    for message in messages:
        _warn(message)
    return {
        "scaling": "unit cube defined by the prior bounds",
        "per_parameter": per_parameter,
        "median_design_spacing": spacing,
        "prior_samples": n_samples,
        "prior_distance_to_design_quantiles": {
            q: float(np.quantile(distance, float(q))) for q in ("0.5", "0.95", "1.0")
        },
        "prior_fraction_far_from_design": far,
        "warnings": messages,
    }


def posterior_coverage(samples: np.ndarray, dataset: Dataset, training_bounds) -> dict[str, Any]:
    """Fraction of posterior samples outside the emulator's training bounds, and distance to design.

    ``samples`` hold all parameters; only the emulated ones are checked (scale parameters are not
    emulator inputs).
    """
    samples = np.asarray(samples)[:, dataset.emulated_index]
    lower, upper = training_bounds
    outside = (samples < lower) | (samples > upper)
    design = _unit_by_prior(dataset.design, dataset)
    tree = cKDTree(design)
    spacing = float(np.median(tree.query(design, k=2)[0][:, 1]))
    distance = tree.query(_unit_by_prior(samples, dataset))[0]
    result = {
        "fraction_outside_training_bounds": float(outside.any(axis=1).mean()),
        "fraction_outside_by_parameter": dict(
            zip(dataset.emulated_names, outside.mean(axis=0).astype(float).tolist())
        ),
        "distance_to_design_over_spacing_quantiles": {
            q: float(np.quantile(distance, float(q)) / spacing) for q in ("0.5", "0.95", "1.0")
        },
        "warnings": [],
    }
    if result["fraction_outside_training_bounds"] > THRESHOLDS["posterior_outside_training_max"]:
        result["warnings"].append(
            f"{result['fraction_outside_training_bounds']:.1%} of posterior samples lie outside the emulator "
            "training bounds (extrapolation)"
        )
    for message in result["warnings"]:
        _warn(message)
    return result
