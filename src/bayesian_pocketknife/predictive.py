"""Posterior predictive distributions at three named levels.

For posterior draws theta_s:

* ``emulator_mean``: mu(theta_s) — parameter uncertainty only (with scale
  parameters, mu is the emulator mean times the scale factors);
* ``latent``: f_s ~ N(mu(theta_s), C_emulator(theta_s)) — the (deterministic)
  simulator output, including emulator uncertainty;
* ``replicate``: y_s ~ N(f_s, C_measurement) — a new measurement with the same
  error model (correlated systematics in C_measurement are redrawn too).

When the likelihood ignores emulator uncertainty, ``latent`` equals
``emulator_mean``, consistent with the statistical model used for inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .likelihood import Problem

LEVELS = ("emulator_mean", "latent", "replicate")
QUANTILES = (0.025, 0.05, 0.16, 0.5, 0.84, 0.95, 0.975)


def _psd_sqrt(cov: np.ndarray) -> np.ndarray:
    """Symmetric square root of (batched) PSD matrices; tiny negative eigenvalues clipped."""
    eigval, eigvec = np.linalg.eigh(cov)
    return eigvec * np.sqrt(np.clip(eigval, 0.0, None))[..., None, :]


@dataclass(eq=False)
class PosteriorPredictive:
    observable_ids: tuple[str, ...]
    parameters: np.ndarray  # (n_draw, n_parameter)
    draws: dict[str, np.ndarray]  # level -> (n_draw, n_observable)
    measurement: np.ndarray
    measurement_sd: np.ndarray

    def summary_table(self) -> pd.DataFrame:
        rows = []
        for level in LEVELS:
            values = self.draws[level]
            q = np.quantile(values, QUANTILES, axis=0)
            for j, obs in enumerate(self.observable_ids):
                row = {"observable_id": obs, "level": level, "mean": values[:, j].mean(), "sd": values[:, j].std(ddof=1)}
                row.update({f"q{int(round(p * 1000)):03d}": q[i, j] for i, p in enumerate(QUANTILES)})
                row["measured"] = self.measurement[j]
                row["measurement_sd"] = self.measurement_sd[j]
                rows.append(row)
        return pd.DataFrame(rows)

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.summary_table().to_csv(directory / "posterior_predictive.csv", index=False)
        np.savez(
            directory / "posterior_predictive_draws.npz",
            observable_ids=np.array(self.observable_ids),
            parameters=self.parameters,
            **self.draws,
        )


def posterior_predictive(
    problem: Problem,
    samples: np.ndarray,
    n_draws: int,
    rng: np.random.Generator,
    observable_ids,
    chunk: int = 256,
) -> PosteriorPredictive:
    """Draw posterior predictive values for a random subset of posterior samples."""
    n_draws = min(n_draws, len(samples))
    index = np.sort(rng.choice(len(samples), size=n_draws, replace=False))
    thetas = samples[index]
    m = problem.data.shape[0]
    out = {level: np.empty((n_draws, m)) for level in LEVELS}
    for start in range(0, n_draws, chunk):
        part = slice(start, min(start + chunk, n_draws))
        prediction = problem.predict(thetas[part])  # emulator times scale factors, if any
        mean = prediction.mean
        n = mean.shape[0]
        latent = mean + np.einsum("pij,pj->pi", _psd_sqrt(prediction.cov), rng.standard_normal((n, m)))
        replicate = latent + rng.standard_normal((n, m)) @ problem.measurement_chol.T
        out["emulator_mean"][part] = mean
        out["latent"][part] = latent
        out["replicate"][part] = replicate
    return PosteriorPredictive(
        observable_ids=tuple(observable_ids),
        parameters=thetas,
        draws=out,
        measurement=problem.data,
        measurement_sd=np.sqrt(np.diag(problem.measurement_cov)),
    )
