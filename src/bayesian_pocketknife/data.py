"""Input files: loading, validation and canonical ordering.

Tables are joined by identifiers, never by file order.  The canonical orders are

* parameters: the order of ``parameters.yaml``;
* observables: the order of ``observables.csv``;
* design points: ``design_id`` sorted as strings.

so shuffling the rows of the design, simulation, measurement or covariance
tables yields bit-identical arrays.  Array orientation:
design ``(n_design, n_parameter)``, simulations ``(n_design, n_observable)``,
measurement ``(n_observable,)``, covariance ``(n_observable, n_observable)``.

Training noise: with ``emulator.settings.training_noise`` set to
``independent_standard_errors`` or ``correlated_standard_errors``, ``simulations.csv``
carries a ``standard_error`` column (the standard error of each simulated value as an
estimate of the simulator mean); the correlated mode adds the noise correlation between
observables (``simulation_correlation.csv``): one matrix shared by all design points, or,
with a ``design_id`` column, one matrix per design point.  ``design_correlated_standard_errors``
also correlates the noise between design points (common random numbers): an HDF5 file gives
the correlation of all design points and observables in factored form (see
:func:`load_simulation_noise_factor`), or replicates of every value (banks or bootstrap
replicates) from which BPK estimates the standard errors and that factor (see
:func:`load_simulation_replicates`).  A factor file in which no two runs share a column describes
independent runs, and is turned into one correlation matrix per run.
With ``deterministic`` a ``standard_error`` column is rejected rather than ignored.
"""

from __future__ import annotations

import csv
import warnings
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import h5py
import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ._yaml import load_yaml
from .errors import InputError, PocketknifeWarning
from .priors import Distribution

if TYPE_CHECKING:
    from .config import Config

#: What the sensitivity analysis calls all the observables together, next to the names of their groups.
ALL_OBSERVABLES = "all"

NOISE_MODES = (
    "deterministic",
    "independent_standard_errors",
    "correlated_standard_errors",
    "design_correlated_standard_errors",
)
#: The datasets of the HDF5 training-noise correlation file (design_correlated_standard_errors).
NOISE_FACTOR_DATASETS = ("design_id", "observable_id", "factor")
NOISE_REPLICATE_DATASETS = ("design_id", "observable_id", "replicates")
REPLICATE_KINDS = ("banks", "bootstrap")
#: Replicates below which the noise factor is estimated too poorly (realized-output model:
#: on the synthetic CRN example with 40 design points, full chi2/m 1.9 with 10 banks, 1.0-1.1 from 20;
#: a multifidelity toy agreed at 40 and 120 points).  It does not grow with the design, unlike the rule for the
#: treatment before version 0.9 (3 per design point).
MIN_REPLICATES = 20
#: A simulated value further than this many standard errors from its replicates' mean is reported.
REPLICATE_VALUE_Z_MAX = 4.0
#: Validation points whose replicates correlate more than this between points (median over observables of
#: the mean correlation, and beyond 4 sd of independent points) are reported: their noise must be independent.
VALIDATION_NOISE_CORRELATION_MAX = 0.1
#: Largest accepted |R_ii - 1|, |R_ij - R_ji| and negative eigenvalue of a supplied correlation matrix.
CORRELATION_TOLERANCE = 1e-8
#: Two runs are at the same parameters if every coordinate agrees within this fraction of the parameter's range:
#: loose enough for a design file written with about five significant digits.
SAME_POINT_TOLERANCE = 1e-4
#: Points that agree within this fraction only are reported when many target runs have such a source run (designs
#: rounded further, which the pairing above misses).
NEAR_POINT_TOLERANCE = 5e-3
PARAMETER_NAME_PATTERN = r"^[A-Za-z_][A-Za-z0-9_.\-]*$"
RESERVED_NAMES = frozenset(
    {"design_id", "observable_id", "walker", "step", "log_prob", "log_prior", "log_likelihood", "joint"}
)
#: Largest accepted |C_ij - C_ji| / sqrt(C_ii C_jj) in a supplied covariance.
COVARIANCE_SYMMETRY_TOLERANCE = 1e-8
#: A measurement covariance whose correlation matrix has a smaller eigenvalue is reported: written with 8 digits, a
#: singular one is accepted with 1e-9 to 1e-8, and moved posteriors by up to 3 sd.
NEARLY_SINGULAR = 1e-6
#: A scale parameter that multiplies or divides an observable by more than this is reported: in the middle of a prior that
#: hardly allows 1, and at the median of the posterior (if the prior did not show it).
SCALE_PRIOR_FAR, SCALE_POSTERIOR_FAR = 1.5, 2.0
#: Simulated values that vary by less than this, relative to their size, are constant up to rounding.
ROUNDING = 1e-13
_PREVIEW = 5


# --------------------------------------------------------------------------- containers


@dataclass(frozen=True)
class ScaleTerm:
    """Observables multiplied by ``parameter ** power``: those of one ``group`` or listed ``observables``."""

    power: float
    group: str | None = None
    observables: tuple[str, ...] | None = None

    def describe(self) -> str:
        target = f"group {self.group!r}" if self.group is not None else f"observables {list(self.observables)}"
        return f"{target} ^ {self.power:g}"


@dataclass(frozen=True)
class Parameter:
    """A model parameter with an independent prior (``prior``), whose support is [lower, upper].

    The prior defaults to uniform on [lower, upper].  ``lower``/``upper`` may be infinite for
    a scale parameter with an untruncated normal or lognormal prior.

    An *emulated* parameter is an input of the simulator (a column of the design).  A *scale*
    parameter (non-empty ``scales``) is not emulated: it multiplies selected observables of the
    model prediction by ``value ** power``.
    """

    name: str
    label: str
    unit: str
    lower: float
    upper: float
    scales: tuple[ScaleTerm, ...] = ()
    prior: Distribution | None = None

    def __post_init__(self) -> None:
        if self.prior is None:
            object.__setattr__(self, "prior", Distribution.uniform(self.lower, self.upper))
        elif (self.prior.lower, self.prior.upper) != (self.lower, self.upper):
            raise ValueError(f"parameter {self.name!r}: lower/upper must equal the prior's support")

    @property
    def width(self) -> float:
        return self.upper - self.lower

    @property
    def is_scale(self) -> bool:
        return bool(self.scales)


@dataclass(frozen=True, eq=False)
class TrainingData:
    """Design points and simulator outputs used to fit an emulator."""

    design_ids: tuple[str, ...]
    parameter_names: tuple[str, ...]
    observable_ids: tuple[str, ...]
    design: np.ndarray  # (n_design, n_parameter)
    outputs: np.ndarray  # (n_design, n_observable)
    #: Standard errors of the simulated values (training noise), or None if deterministic.
    output_se: np.ndarray | None = None
    #: Noise correlation between observables: (m, m) shared by all points, (n_design, m, m) per point,
    #: or None (independent noise).  With design_correlated_standard_errors: these runs share no noise
    #: (see :meth:`recognize_independent_runs`).
    output_corr: np.ndarray | None = None
    #: Noise correlated between design points too, (n_design, m, r) in output units: the noise of
    #: value (i, l) is F[i, l] . xi with xi ~ N(0, I_r) shared by all design points, so
    #: Cov(noise_il, noise_jq) = F[i, l] . F[j, q] and |F[i, l]| = output_se[i, l].  None otherwise.
    output_noise_factor: np.ndarray | None = None
    #: Runs of a cheaper, possibly biased model at the source fidelity (multifidelity emulation):
    #: same parameters and observables, their own design.  These rows are then the target fidelity.
    source: TrainingData | None = None
    #: With a source, :meth:`subset` drops the source runs at the parameters of the target points it leaves
    #: out (validation.source_counterparts: drop), so that held-out points are predicted as new points.
    drop_source_counterparts: bool = True

    def __post_init__(self) -> None:
        n, p, m = len(self.design_ids), len(self.parameter_names), len(self.observable_ids)
        if self.design.shape != (n, p):
            raise ValueError(f"design has shape {self.design.shape}, expected {(n, p)}")
        if self.outputs.shape != (n, m):
            raise ValueError(f"outputs have shape {self.outputs.shape}, expected {(n, m)}")
        if self.output_se is not None:
            if self.output_se.shape != (n, m):
                raise ValueError(f"output standard errors have shape {self.output_se.shape}, expected {(n, m)}")
            if not np.all(np.isfinite(self.output_se) & (self.output_se >= 0)):
                raise ValueError("output standard errors must be finite and non-negative")
        if self.output_corr is not None:
            if self.output_se is None:
                raise ValueError("a noise correlation matrix requires output standard errors")
            if self.output_corr.shape not in ((m, m), (n, m, m)):
                raise ValueError(
                    f"noise correlation has shape {self.output_corr.shape}, expected {(m, m)} (shared) "
                    f"or {(n, m, m)} (per design point)"
                )
        if self.output_noise_factor is not None:
            if self.output_se is None:
                raise ValueError("a noise factor requires output standard errors")
            if self.output_corr is not None:
                raise ValueError("give either a noise correlation matrix or a noise factor, not both")
            if self.output_noise_factor.ndim != 3 or self.output_noise_factor.shape[:2] != (n, m):
                raise ValueError(
                    f"noise factor has shape {self.output_noise_factor.shape}, expected {(n, m)} + (rank,)"
                )
        if self.source is not None:
            if self.source.source is not None:
                raise ValueError("source runs cannot have a source of their own (two fidelities only)")
            if (self.source.parameter_names != self.parameter_names
                    or self.source.observable_ids != self.observable_ids):
                raise ValueError("source runs must have the target's parameters and observables, in its order")

    @property
    def n_design(self) -> int:
        return len(self.design_ids)

    def subset(self, design_ids: Sequence[str]) -> TrainingData:
        """Rows for ``design_ids`` (kept in canonical sorted order)."""
        wanted = set(design_ids)
        unknown = wanted.difference(self.design_ids)
        if unknown:
            raise ValueError(f"unknown design IDs: {_preview(sorted(unknown))}")
        rows = [i for i, d in enumerate(self.design_ids) if d in wanted]
        source = self.source
        if source is not None and self.drop_source_counterparts:
            left_out = [i for i, d in enumerate(self.design_ids) if d not in wanted]
            source = source.without_points(self.design[left_out])
        return TrainingData(
            design_ids=tuple(self.design_ids[i] for i in rows),
            parameter_names=self.parameter_names,
            observable_ids=self.observable_ids,
            design=self.design[rows],
            outputs=self.outputs[rows],
            output_se=None if self.output_se is None else self.output_se[rows],
            output_corr=self.output_corr if self.output_corr is None or self.output_corr.ndim == 2
            else self.output_corr[rows],
            output_noise_factor=None if self.output_noise_factor is None else self.output_noise_factor[rows],
            source=source,
            drop_source_counterparts=self.drop_source_counterparts,
        )

    def without_points(self, points: np.ndarray) -> TrainingData:
        """These source runs without those at any of ``points`` (n, n_parameter), as :func:`source_runs_at` finds
        them."""
        if len(points) == 0:
            return self
        drop = source_runs_at(np.asarray(points, dtype=float), self.design).any(axis=0)
        return self.subset([d for d, out in zip(self.design_ids, drop) if not out]) if drop.any() else self

    def recognize_independent_runs(self) -> TrainingData:
        """These data, with a noise factor that no two runs share given as per-run correlations instead.

        If every column of ``output_noise_factor`` belongs to at most one run, no noise is shared: the
        same noise is then ``output_se`` with the runs' own ``output_corr`` (n, m, m), and is treated as
        such.  The source runs are looked at separately, so either fidelity may be the independent one.
        """
        source = None if self.source is None else self.source.recognize_independent_runs()
        corr = None
        if self.output_noise_factor is not None:
            corr = independent_run_correlations(self.output_noise_factor)
        if corr is None:
            return self if source is self.source else replace(self, source=source)
        return replace(self, output_corr=corr, output_noise_factor=None, source=source)

    def constant_columns(self) -> str | None:
        """The parameters and observables that are the same in all runs, in words (None if all vary): no emulator can
        be fitted to them.  With source runs each must vary over the target runs or over the source runs: one value
        here and another there tells nothing (in the source runs it may be a placeholder)."""
        runs = [self] if self.source is None else [self, self.source]
        # Not a zero variance: the computed variance of a constant 0.1 is a rounding error.
        fixed, flat = (np.all([np.ptp(getattr(r, name), axis=0) == 0 for r in runs], axis=0)
                       for name in ("design", "outputs"))
        found = [f"{what}(s) constant over the training runs: {[name for name, x in zip(names, same) if x]}"
                 for what, names, same in (("parameter", self.parameter_names, fixed),
                                           ("observable", self.observable_ids, flat)) if same.any()]
        return "; ".join(found) or None

    def without_noise(self) -> TrainingData:
        """The runs' parameters and values alone."""
        source = None if self.source is None else self.source.without_noise()
        return replace(self, output_se=None, output_corr=None, output_noise_factor=None, source=source)

    def without_source(self) -> TrainingData:
        """The target runs alone (for a target-only emulator)."""
        return TrainingData(design_ids=self.design_ids, parameter_names=self.parameter_names,
                            observable_ids=self.observable_ids, design=self.design, outputs=self.outputs,
                            output_se=self.output_se, output_corr=self.output_corr,
                            output_noise_factor=self.output_noise_factor)


def independent_run_correlations(factor: np.ndarray) -> np.ndarray | None:
    """The noise correlations between observables of each run, (n, m, m), if no two runs share a column of the
    noise factor (n, m, r); None if any two do."""
    factor = np.asarray(factor, dtype=float)
    used = np.any(factor != 0, axis=1)  # (n, r)
    if np.any(used.sum(axis=0) > 1):
        return None
    n, m, _ = factor.shape
    corr = np.empty((n, m, m))
    for i in range(n):  # a run's own columns only: there are about n m in all
        rows = factor[i][:, used[i]]
        norm = np.sqrt((rows**2).sum(axis=1, keepdims=True))
        unit = np.divide(rows, norm, out=np.zeros_like(rows), where=norm > 0)
        corr[i] = unit @ unit.T
        np.fill_diagonal(corr[i], 1.0)  # also where the noise is zero
    return corr


def matching_points(a: np.ndarray, b: np.ndarray, tolerance: float = SAME_POINT_TOLERANCE) -> np.ndarray:
    """(len(a), len(b)) mask of rows of ``a`` and ``b`` at the same parameters: every coordinate equal within
    ``tolerance`` times that parameter's range over both."""
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    both = np.vstack([a, b])
    span = np.ptp(both, axis=0)
    span = np.where(span > 0, span, 1.0)
    return np.all(np.abs(a[:, None, :] - b[None, :, :]) <= tolerance * span, axis=2)


def source_runs_at(points: np.ndarray, source_design: np.ndarray, tolerance: float = SAME_POINT_TOLERANCE) -> np.ndarray:
    """(len(points), len(source_design)) mask of the source runs at the same parameters as each point, compared in the
    parameters that vary over the source runs: the source model may not have the others (a constant column)."""
    points, source_design = np.atleast_2d(points), np.atleast_2d(source_design)
    varied = np.ptp(source_design, axis=0) > 0
    if not varied.any():
        varied[:] = True
    return matching_points(points[:, varied], source_design[:, varied], tolerance)


def absent_from_source(design: np.ndarray, source_design: np.ndarray) -> np.ndarray:
    """Mask of the parameters that the source model does not have, as its runs' column says: one value, further from the
    design than the design is wide (a placeholder such as -999).  One value nearer is the one it was run at."""
    low, high, value = np.min(design, axis=0), np.max(design, axis=0), np.asarray(source_design)[0]
    return (np.ptp(source_design, axis=0) == 0) & (np.maximum(low - value, value - high) > high - low)


def _warn_constant_in_source(path: Path, names: Sequence[str], design: np.ndarray, source_design: np.ndarray) -> None:
    """Warn of the parameters that the source runs do not vary, and say how the emulator takes them."""
    constant, absent = np.ptp(source_design, axis=0) == 0, absent_from_source(design, source_design)
    for which, meaning in ((constant & ~absent, "taken as the value(s) at which they were run"),
                           (absent, "so far from the design that the source model is taken not to have them")):
        if which.any():
            values = ", ".join(f"{names[j]} = {source_design[0, j]:g}" for j in np.flatnonzero(which)[:5])
            _warn(f"{path}: parameter column(s) {_preview([names[j] for j in np.flatnonzero(which)])} are constant across "
                  f"these runs ({values}), {meaning}; only the target runs inform the emulator of their effect")


def _expected_by_chance(n_points: int, design: np.ndarray) -> float:
    """How many of ``n_points`` unrelated points lie within NEAR_POINT_TOLERANCE of a run of ``design`` (both uniform)."""
    p = max(1, int((np.ptp(design, axis=0) > 0).sum()))
    return n_points * min(1.0, len(design) * (2 * NEAR_POINT_TOLERANCE) ** p)


def _warn_almost_matching(path: Path, design: np.ndarray, source_design: np.ndarray) -> None:
    """Warn when many target runs have a source run close to them but not at the same parameters: the same design
    rounded differently, whose source counterparts validation then keeps in training."""
    same = source_runs_at(design, source_design).any(axis=1)
    near = source_runs_at(design, source_design, NEAR_POINT_TOLERANCE).any(axis=1) & ~same
    n = len(design)
    chance = _expected_by_chance(n, source_design)
    if near.sum() >= max(2, 0.2 * n, 3 * chance):
        _warn(
            f"{path}: {int(near.sum())} of {n} target runs have a source run within {NEAR_POINT_TOLERANCE:g} of the "
            f"parameter ranges but not at the same parameters (within {SAME_POINT_TOLERANCE:g}). If these are the same "
            "points written with different numbers of digits, use the same values in both files: otherwise the source "
            "runs at held-out target points stay in the training data, and validation errors come out too small"
        )


def _warn_validation_on_design(path: Path, points: np.ndarray, design: np.ndarray) -> None:
    """Warn when validation points repeat design points, as with the same seed for both designs."""
    near = int(matching_points(points, design, NEAR_POINT_TOLERANCE).any(axis=1).sum())
    n = len(points)
    if near >= max(1, 0.1 * n, 3 * _expected_by_chance(n, design)):
        _warn(
            f"{path}: {near} of {n} validation points lie at design points (within {NEAR_POINT_TOLERANCE:g} of the "
            "parameter ranges). The emulator is fitted to the runs there, so they cannot show how wrong it is between "
            "them: the checks at the validation points come out too good. Use other points, for example from another "
            "random seed"
        )


@dataclass(frozen=True, eq=False)
class Dataset:
    """All validated inputs of one analysis, in canonical order."""

    parameters: tuple[Parameter, ...]
    design_ids: tuple[str, ...]
    design: np.ndarray
    observables: pd.DataFrame
    simulations: np.ndarray
    measurement: np.ndarray
    measurement_cov: np.ndarray
    measurement_cov_mode: str
    truth: dict[str, float] | None = None
    #: Standard errors of the simulated values (n_design, n_observable), or None if deterministic.
    simulation_se: np.ndarray | None = None
    #: Training-noise correlation between observables: (m, m) shared, (n_design, m, m) per point, or None.
    #: Per point also with design_correlated_standard_errors, when no two runs share noise in the factor given.
    simulation_corr: np.ndarray | None = None
    #: Training noise correlated between design points: (n_design, n_observable, r), see TrainingData.
    simulation_noise_factor: np.ndarray | None = None
    #: Replicates of every simulated value (inputs.simulation_replicates), if given.
    simulation_replicates: SimulationReplicates | None = None
    #: Per-bank values for closure mocks (inputs.simulation_banks), if given.
    simulation_banks: SimulationReplicates | None = None
    #: Points simulated apart from the design (inputs.validation_*), for closure at validation points.
    validation_points: ValidationPoints | None = None
    #: Source-fidelity runs (inputs.source_*, multifidelity emulation): design IDs, parameters
    #: (n_source, n_emulated), values and standard errors (None if deterministic).
    source_design_ids: tuple[str, ...] | None = None
    source_design: np.ndarray | None = None
    source_simulations: np.ndarray | None = None
    source_simulation_se: np.ndarray | None = None
    #: The source runs' training-noise correlation between observables, noise factor (n_source, m, r) and
    #: replicates, as simulation_corr, simulation_noise_factor and simulation_replicates are the target's.
    source_simulation_corr: np.ndarray | None = None
    source_simulation_noise_factor: np.ndarray | None = None
    source_simulation_replicates: SimulationReplicates | None = None
    source_simulation_corr_info: dict[str, Any] | None = None
    #: validation.source_counterparts: drop (default) or keep a held-out target point's source run.
    source_counterparts: str = "drop"
    simulation_corr_info: dict[str, Any] | None = None
    covariance_info: dict[str, Any] = field(default_factory=dict)
    sources: dict[str, Path] = field(default_factory=dict)
    #: Scale parameter name -> power per observable (n_observable,); empty without scale parameters.
    scale_powers: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """All sampled parameters, in parameters.yaml order (emulated and scale)."""
        return tuple(p.name for p in self.parameters)

    @property
    def emulated_parameters(self) -> tuple[Parameter, ...]:
        """Simulator inputs: the design columns, in parameters.yaml order."""
        return tuple(p for p in self.parameters if not p.is_scale)

    @property
    def emulated_names(self) -> tuple[str, ...]:
        return tuple(p.name for p in self.emulated_parameters)

    @property
    def emulated_index(self) -> np.ndarray:
        """Positions of the emulated parameters among all parameters."""
        return np.array([j for j, p in enumerate(self.parameters) if not p.is_scale], dtype=int)

    @property
    def observable_ids(self) -> tuple[str, ...]:
        return tuple(self.observables["observable_id"])

    @property
    def n_design(self) -> int:
        return len(self.design_ids)

    @property
    def n_parameter(self) -> int:
        return len(self.parameters)

    @property
    def n_observable(self) -> int:
        return len(self.observables)

    @property
    def prior_lower(self) -> np.ndarray:
        return np.array([p.lower for p in self.parameters])

    @property
    def prior_upper(self) -> np.ndarray:
        return np.array([p.upper for p in self.parameters])

    @property
    def design_prior_lower(self) -> np.ndarray:
        """Prior lower bounds of the emulated parameters (design columns)."""
        return np.array([p.lower for p in self.emulated_parameters])

    @property
    def design_prior_upper(self) -> np.ndarray:
        return np.array([p.upper for p in self.emulated_parameters])

    @property
    def measurement_sd(self) -> np.ndarray:
        return np.sqrt(np.diag(self.measurement_cov))

    @property
    def bank_values(self) -> SimulationReplicates | None:
        """Per-bank values for closure mocks: inputs.simulation_banks, or the replicates if they are banks."""
        if self.simulation_banks is not None:
            return self.simulation_banks
        if self.simulation_replicates is not None and self.simulation_replicates.kind == "banks":
            return self.simulation_replicates
        return None

    @property
    def noise_from_banks(self) -> bool:
        """Whether the training noise was estimated from the banks themselves."""
        return self.simulation_replicates is not None and self.simulation_replicates.kind == "banks"

    @property
    def paired_source_banks(self) -> SimulationReplicates | None:
        """The source runs' banks if there are as many as the target's (:attr:`bank_values`), else None.  Bank b
        may then use the same random numbers at both fidelities, which nothing in the inputs declares."""
        source, target = self.source_simulation_replicates, self.bank_values
        if source is None or target is None or source.kind != "banks":
            return None
        return source if source.replicates.shape[2] == target.replicates.shape[2] else None

    def truth_vector(self) -> np.ndarray | None:
        if self.truth is None:
            return None
        return np.array([self.truth[name] for name in self.parameter_names])

    def training_data(self) -> TrainingData:
        source = None
        if self.source_design is not None:
            source = TrainingData(
                design_ids=self.source_design_ids,
                parameter_names=self.emulated_names,
                observable_ids=self.observable_ids,
                design=self.source_design,
                outputs=self.source_simulations,
                output_se=self.source_simulation_se,
                output_corr=self.source_simulation_corr,
                output_noise_factor=self.source_simulation_noise_factor,
            )
        return TrainingData(
            design_ids=self.design_ids,
            parameter_names=self.emulated_names,
            observable_ids=self.observable_ids,
            design=self.design,
            outputs=self.simulations,
            output_se=self.simulation_se,
            output_corr=self.simulation_corr,
            output_noise_factor=self.simulation_noise_factor,
            source=source,
            drop_source_counterparts=self.source_counterparts == "drop",
        )

    @property
    def n_source(self) -> int:
        return 0 if self.source_design_ids is None else len(self.source_design_ids)

    def ordering(self) -> dict[str, list[str]]:
        return {
            "parameters": list(self.parameter_names),
            "emulated_parameters": list(self.emulated_names),
            "scale_parameters": [p.name for p in self.parameters if p.is_scale],
            "observables": list(self.observable_ids),
            "design_ids": list(self.design_ids),
        }


# --------------------------------------------------------------------------- YAML schemas


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _UniformSpec(_Strict):
    distribution: Literal["uniform"]
    minimum: float
    maximum: float


class _NormalSpec(_Strict):
    distribution: Literal["normal"]
    mean: float
    sd: float
    minimum: float | None = None
    maximum: float | None = None


class _LognormalSpec(_Strict):
    distribution: Literal["lognormal"]
    median: float
    sigma: float
    minimum: float | None = None
    maximum: float | None = None


_PriorSpec = Annotated[_UniformSpec | _NormalSpec | _LognormalSpec, Field(discriminator="distribution")]


class _ScaleSpec(_Strict):
    group: str | None = None
    observables: Annotated[list[str], Field(min_length=1)] | None = None
    power: float = 1.0

    @model_validator(mode="after")
    def _one_selector(self) -> _ScaleSpec:
        if (self.group is None) == (self.observables is None):
            raise ValueError("give exactly one of 'group' or 'observables'")
        return self


class _ParameterSpec(_Strict):
    name: Annotated[str, Field(pattern=PARAMETER_NAME_PATTERN)]
    label: str | None = None
    unit: str | None = None
    prior: _PriorSpec
    scales: Annotated[list[_ScaleSpec], Field(min_length=1)] | None = None


class _ParameterFile(_Strict):
    schema_version: Literal[1]
    parameters: Annotated[list[_ParameterSpec], Field(min_length=1)]


class _TruthFile(_Strict):
    schema_version: Literal[1]
    parameters: dict[str, float]


def _validate_yaml_file(path: Path, model: type[BaseModel], what: str) -> Any:
    if not path.is_file():
        raise InputError(f"{what} file not found: {path}")
    try:
        data = load_yaml(path)
    except yaml.YAMLError as error:
        raise InputError(f"{path}: cannot parse YAML: {error}") from None
    try:
        return model.model_validate(data)
    except ValidationError as error:
        lines = []
        for item in error.errors():
            location = ".".join(str(part) for part in item["loc"]) or "(top level)"
            message = item["msg"]
            if item["type"] == "extra_forbidden":
                message = "unknown key"
            elif item["type"] == "literal_error":
                message += "; other values are not supported in this version"
            lines.append(f"  {location}: {message}")
        raise InputError(f"{path} is invalid:\n" + "\n".join(lines)) from None


# --------------------------------------------------------------------------- helpers


def _preview(items: Sequence[Any]) -> str:
    items = list(items)
    shown = ", ".join(repr(x) for x in items[:_PREVIEW])
    return shown + (f", ... ({len(items)} in total)" if len(items) > _PREVIEW else "")


def _csv_header(path: Path) -> tuple[list[str], str | None]:
    """The column names of a CSV file, and what is wrong with the first row that has more fields than them.

    pandas reads a table with such rows shifted by one column, without a message, if all its rows have them."""
    try:
        with open(path, newline="", encoding="utf-8-sig") as handle:
            rows = csv.reader(handle)
            header = next((row for row in rows if row), [])  # pandas skips blank lines too
            for row in rows:
                if len(row) > len(header):
                    return header, (f"line {rows.line_num} has {len(row)} fields, and the header has {len(header)}: is "
                                    "there a comma in a value (a text with a comma needs quotes, and numbers have a "
                                    "decimal point) or at the end of the line?")
    except UnicodeDecodeError as error:
        raise InputError(f"{path}: the file is not UTF-8 text ({error}); save it as UTF-8") from None
    except csv.Error as error:
        raise InputError(f"{path}: cannot parse CSV: {error}, up to line {rows.line_num}; is a quote never "
                         "closed?") from None
    return header, None


def _read_table(
    path: Path,
    what: str,
    required: Sequence[str],
    optional: Sequence[str] = (),
    allow_extra: bool = False,
    extra_hint: str | None = None,
) -> pd.DataFrame:
    """Read a CSV file as strings after checking its header."""
    if not path.is_file():
        raise InputError(f"{what} file not found: {path}")
    header, long_row = _csv_header(path)
    if not header:
        raise InputError(f"{path}: file is empty")
    duplicated = sorted(name for name, count in Counter(header).items() if count > 1)
    if duplicated:
        raise InputError(f"{path}: duplicate column name(s) {_preview(duplicated)}")
    missing = [c for c in required if c not in header]
    if missing:
        raise InputError(f"{path}: missing required column(s) {_preview(missing)}; found {header}")
    extra = [c for c in header if c not in required and c not in optional]
    if extra and not allow_extra:
        hint = extra_hint or "remove them; unsupported columns are never ignored"
        raise InputError(f"{path}: unsupported column(s) {_preview(extra)}: {hint}")
    if long_row:
        raise InputError(f"{path}: {long_row}")
    try:
        table = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except (pd.errors.ParserError, ValueError) as error:
        raise InputError(f"{path}: cannot parse CSV: {error}") from None
    if table.empty:
        raise InputError(f"{path}: no data rows")
    # Rows with too few fields produce missing values; represent them as empty strings.
    table = table.astype(object).where(table.notna(), "")
    return table


# pandas 3 reads every number exactly, and deprecates the option pandas 2 needs for it.
_EXACT_NUMBERS = {} if int(pd.__version__.split(".")[0]) >= 3 else {"float_precision": "round_trip"}


def read_saved_table(path: Path, **options: Any) -> pd.DataFrame:
    """A CSV table that BPK wrote, with the very numbers and names that were saved: only an empty cell is missing."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""], **_EXACT_NUMBERS, **options)


def _id_column(table: pd.DataFrame, column: str, path: Path) -> list[str]:
    values = [str(v) for v in table[column]]
    empty = [i + 1 for i, v in enumerate(values) if v == ""]
    if empty:
        raise InputError(f"{path}: column {column!r} is empty in data row(s) {_preview(empty)} (the header and blank "
                         "lines are not counted)")
    _refuse_padded(values, column, path)
    return values


def _refuse_padded(values: Sequence[str], column: str, path: Path) -> None:
    padded = [v for v in values if v != v.strip()]
    if padded:
        raise InputError(
            f"{path}: column {column!r} has value(s) with leading/trailing whitespace: "
            f"{_preview(padded)}"
        )


def _require_unique(keys: Sequence[Any], path: Path, what: str) -> None:
    duplicated = [key for key, count in Counter(keys).items() if count > 1]
    if duplicated:
        raise InputError(f"{path}: duplicate {what}: {_preview(duplicated)}")


def _parse_float(text: str) -> float:
    """Decimal text -> the correctly rounded double; NaN if it is not a plain number.

    Python's float() is used instead of pd.to_numeric, which in pandas 2.x is off by one
    ulp for about a third of inputs: the same file must give the same arrays with every
    pandas version.  Digit-group underscores, which float() accepts, are refused.
    """
    text = str(text).strip()
    if "_" in text:
        return float("nan")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _float_column(table: pd.DataFrame, column: str, path: Path, keys: Sequence[str]) -> np.ndarray:
    raw = table[column]
    values = np.fromiter((_parse_float(v) for v in raw), dtype=float, count=len(raw))
    bad = ~np.isfinite(values)
    if bad.any():
        entries = [f"{keys[i]}={raw.iloc[i]!r}" for i in np.flatnonzero(bad)]
        raise InputError(
            f"{path}: column {column!r} must contain finite numbers (decimal point, no "
            f"thousands separators); invalid or missing entries: {_preview(entries)}"
        )
    return values


def _check_known(ids: Sequence[str], known: Sequence[str], path: Path, what: str) -> None:
    unknown = sorted(set(ids).difference(known))
    if unknown:
        raise InputError(f"{path}: unknown {what}(s) {_preview(unknown)}")


def _readonly(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


def _warn(message: str) -> None:
    warnings.warn(message, PocketknifeWarning, stacklevel=3)


# --------------------------------------------------------------------------- loaders


def load_parameters(path: Path) -> tuple[Parameter, ...]:
    """Read ``parameters.yaml``: names, labels, units, priors and scale terms."""
    spec = _validate_yaml_file(Path(path), _ParameterFile, "parameters")
    names = [p.name for p in spec.parameters]
    _require_unique(names, path, "parameter name(s)")
    reserved = sorted(RESERVED_NAMES.intersection(names))
    if reserved:
        raise InputError(f"{path}: reserved parameter name(s) {_preview(reserved)}")
    parameters = []
    for p in spec.parameters:
        prior = _parse_prior(p.prior, p.name, is_scale=p.scales is not None, path=path)
        lo, hi = prior.lower, prior.upper
        scales = ()
        if p.scales is not None:
            if not prior.positive:
                raise InputError(
                    f"{path}: scale parameter {p.name!r}: the prior must be positive (minimum {lo} <= 0), "
                    "because it multiplies observables as value ** power"
                )
            for term in p.scales:
                if not np.isfinite(term.power) or term.power == 0:
                    raise InputError(f"{path}: scale parameter {p.name!r}: power must be finite and non-zero")
            scales = tuple(
                ScaleTerm(power=float(t.power), group=t.group,
                          observables=tuple(t.observables) if t.observables is not None else None)
                for t in p.scales
            )
        parameters.append(
            Parameter(name=p.name, label=p.label or p.name, unit=p.unit or "", lower=lo, upper=hi, scales=scales,
                      prior=prior)
        )
    if all(p.is_scale for p in parameters):
        raise InputError(f"{path}: at least one parameter must be emulated (have no 'scales' entry)")
    return tuple(parameters)


def _parse_prior(spec, name: str, is_scale: bool, path: Path) -> Distribution:
    """The prior of one parameter; emulated parameters need a finite minimum and maximum."""
    where = f"{path}: parameter {name!r}"
    for key in ("minimum", "maximum", "mean", "sd", "median", "sigma"):
        value = getattr(spec, key, None)
        if value is not None and not np.isfinite(value):
            raise InputError(f"{where}: prior {key} must be finite")
    if spec.distribution != "uniform" and not is_scale and (spec.minimum is None or spec.maximum is None):
        raise InputError(
            f"{where}: a {spec.distribution} prior of an emulated parameter needs 'minimum' and 'maximum' "
            "(it is truncated to them), so the emulator is never used far outside its design"
        )
    lower = -np.inf if spec.minimum is None else float(spec.minimum)
    upper = np.inf if spec.maximum is None else float(spec.maximum)
    if spec.distribution == "lognormal" and spec.minimum is None:
        lower = 0.0
    if not lower < upper:
        raise InputError(f"{where}: prior minimum ({lower}) must be below maximum ({upper})")
    if spec.distribution == "uniform":
        return Distribution.uniform(lower, upper)
    if spec.distribution == "normal":
        params = {"mean": float(spec.mean), "sd": float(spec.sd)}
    else:
        params = {"median": float(spec.median), "sigma": float(spec.sigma)}
    try:
        return Distribution(spec.distribution, params, lower, upper)
    except ValueError as error:
        raise InputError(f"{where}: {error}") from None


def resolve_scale_powers(
    parameters: Sequence[Parameter], observables: pd.DataFrame, path: Path | None = None
) -> dict[str, np.ndarray]:
    """Power of each scale parameter for every observable (0 where it does not apply)."""
    where = f"{path}: " if path is not None else ""
    ids = list(observables["observable_id"])
    groups = list(observables["group"])
    known_groups = sorted({g for g in groups if g})
    powers = {}
    for parameter in parameters:
        if not parameter.is_scale:
            continue
        power = np.zeros(len(ids))
        selected: dict[str, str] = {}
        for term in parameter.scales:
            if term.group is not None:
                if term.group not in known_groups:
                    raise InputError(
                        f"{where}scale parameter {parameter.name!r}: unknown observable group {term.group!r} "
                        f"(groups in observables.csv: {_preview(known_groups) if known_groups else 'none'})"
                    )
                chosen = [i for i, g in enumerate(groups) if g == term.group]
            else:
                unknown = [o for o in term.observables if o not in ids]
                if unknown:
                    raise InputError(
                        f"{where}scale parameter {parameter.name!r}: unknown observable(s) {_preview(unknown)}"
                    )
                _require_unique(list(term.observables), path or "parameters.yaml",
                                f"observable(s) in a scales entry of {parameter.name!r}")
                chosen = [ids.index(o) for o in term.observables]
            for i in chosen:
                if ids[i] in selected:
                    raise InputError(
                        f"{where}scale parameter {parameter.name!r}: observable {ids[i]!r} is selected by both "
                        f"{selected[ids[i]]} and {term.describe()}; give each observable one power"
                    )
                selected[ids[i]] = term.describe()
                power[i] = term.power
        powers[parameter.name] = _readonly(power)
    return powers


def load_design(path: Path, parameters: Sequence[Parameter], role: str = "design",
                allow_constant: bool = False) -> tuple[tuple[str, ...], np.ndarray]:
    """Read ``design.csv`` (or another table of its format, named ``role`` in messages); return sorted design
    IDs and the design matrix.  ``allow_constant`` (source runs): a parameter may have one value in the whole
    design (:func:`_warn_constant_in_source` then reports it)."""
    path = Path(path)
    names = [p.name for p in parameters]
    table = _read_table(
        path,
        role,
        required=["design_id", *names],
        extra_hint="design columns must be exactly 'design_id' plus the emulated parameters in parameters.yaml "
        "(scale parameters, those with a 'scales' entry, are not part of the design)",
    )
    ids = _id_column(table, "design_id", path)
    _require_unique(ids, path, "design_id(s)")
    design = np.column_stack([_float_column(table, name, path, ids) for name in names])
    order = sorted(range(len(ids)), key=ids.__getitem__)
    ids = [ids[i] for i in order]
    design = design[order]

    constant = [names[j] for j in range(len(names)) if np.ptp(design[:, j]) == 0.0]
    if constant and not allow_constant:
        raise InputError(
            f"{path}: parameter column(s) {_preview(constant)} are constant across the design; "
            "a fixed parameter cannot be emulated or inferred (fixed parameters are not supported yet)"
        )
    groups: dict[tuple[float, ...], list[str]] = {}
    for design_id, row in zip(ids, map(tuple, design)):
        groups.setdefault(row, []).append(design_id)
    repeated = [d for group in groups.values() if len(group) > 1 for d in group]
    if repeated:
        raise InputError(
            f"{path}: repeated parameter points (design IDs {_preview(repeated)}); design points must be "
            "distinct (replicated runs are not supported yet: they need a holdout split that keeps "
            "replicates together; combine replicates into one value with its standard error instead)"
        )
    lower = np.array([p.lower for p in parameters])
    upper = np.array([p.upper for p in parameters])
    outside = (design < lower) | (design > upper)
    if outside.any():
        counts_outside = {names[j]: int(outside[:, j].sum()) for j in range(len(names)) if outside[:, j].any()}
        _warn(f"{path}: design points outside the prior support (count per parameter): {counts_outside}")
    return tuple(ids), _readonly(design)


def load_observables(path: Path) -> pd.DataFrame:
    """Read ``observables.csv``; extra metadata columns are kept unchanged."""
    path = Path(path)
    table = _read_table(
        path, "observables", required=["observable_id", "label", "unit"], optional=["group"], allow_extra=True
    )
    ids = _id_column(table, "observable_id", path)
    _require_unique(ids, path, "observable_id(s)")
    if "group" not in table.columns:
        table.insert(3, "group", "")
    _refuse_padded(table["group"], "group", path)
    own_group = {o for o, group in zip(ids, table["group"]) if not group}
    if shared := sorted(own_group & set(table["group"])):
        raise InputError(f"{path}: group name(s) {_preview(shared)} are also observables without a group, and those "
                         "count as a group of their own; rename one or the other")
    in_all = sum((group or o) == ALL_OBSERVABLES for o, group in zip(ids, table["group"]))
    if 0 < in_all < len(ids):
        raise InputError(f"{path}: the group {ALL_OBSERVABLES!r} stands for all the observables together in the "
                         "sensitivity analysis; give the group of these observables another name")
    columns = ["observable_id", "label", "unit", "group"]
    columns += [c for c in table.columns if c not in columns]
    return table[columns].reset_index(drop=True)


def load_simulations(
    path: Path,
    design_ids: Sequence[str],
    observable_ids: Sequence[str],
    training_noise: str = "deterministic",
    replicates: bool = False,
    role: str = "simulations",
    allow_constant: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Read long-form ``simulations.csv`` into complete (n_design, n_observable) matrices.

    Returns the values and, for noisy training data, their standard errors (otherwise None).  With
    ``replicates`` the standard errors are estimated from the replicates instead, and a
    ``standard_error`` column is rejected.  ``allow_constant`` (source runs) turns the error for an
    observable constant across the runs into a warning.
    """
    path = Path(path)
    if training_noise not in NOISE_MODES:  # pragma: no cover - guarded by the configuration schema
        raise ValueError(f"unknown training noise mode {training_noise!r}")
    noisy = training_noise != "deterministic" and not replicates
    required = ["design_id", "observable_id", "value"] + (["standard_error"] if noisy else [])
    if replicates:
        hint = (
            "with inputs.simulation_replicates only 'design_id', 'observable_id' and 'value' are supported; "
            "the standard errors are estimated from the replicates, so remove the 'standard_error' column"
        )
    elif noisy:
        hint = "only 'design_id', 'observable_id', 'value' and 'standard_error' are supported"
    else:
        hint = (
            "with emulator.settings.training_noise = 'deterministic' only 'design_id', 'observable_id' "
            "and 'value' are supported; if the outputs carry statistical uncertainty, provide it as a "
            "'standard_error' column and set training_noise: independent_standard_errors (or "
            "correlated_standard_errors with inputs.simulation_correlation). Uncertainty columns are never "
            "discarded silently"
        )
    table = _read_table(path, role, required=required, extra_hint=hint)
    d_ids = _id_column(table, "design_id", path)
    o_ids = _id_column(table, "observable_id", path)
    _check_known(d_ids, design_ids, path, "design_id")
    _check_known(o_ids, observable_ids, path, "observable_id")
    keys = list(zip(d_ids, o_ids))
    _require_unique(keys, path, "(design_id, observable_id) pair(s)")
    labels = [f"{d}/{o}" for d, o in keys]
    values = _float_column(table, "value", path, labels)
    errors = _float_column(table, "standard_error", path, labels) if noisy else None
    if errors is not None and np.any(errors < 0):
        negative = [labels[i] for i in np.flatnonzero(errors < 0)]
        raise InputError(f"{path}: standard_error must be non-negative; negative for {_preview(negative)}")

    n_design, n_obs = len(design_ids), len(observable_ids)
    if len(keys) != n_design * n_obs:
        present = set(keys)
        missing = [(d, o) for d in design_ids for o in observable_ids if (d, o) not in present]
        raise InputError(
            f"{path}: the simulation table must be complete (every design point x every observable); "
            f"missing pair(s) {_preview(missing)}. Missing outputs are not supported yet"
        )
    d_index = {d: i for i, d in enumerate(design_ids)}
    o_index = {o: j for j, o in enumerate(observable_ids)}
    rows = [d_index[d] for d in d_ids]
    cols = [o_index[o] for o in o_ids]
    outputs = np.empty((n_design, n_obs))
    outputs[rows, cols] = values
    output_se = None
    if errors is not None:
        output_se = np.empty((n_design, n_obs))
        output_se[rows, cols] = errors
        if not np.any(output_se > 0):
            _warn(f"{path}: all simulation standard errors are zero; the training data are effectively deterministic")

    spread = np.ptp(outputs, axis=0)
    scale = np.max(np.abs(outputs), axis=0)
    flat = spread <= ROUNDING * scale
    constant = [observable_ids[j] for j in np.flatnonzero(flat)]
    if constant and allow_constant:
        outputs[:, flat] = outputs[0, flat]
        # A source model may leave an effect out; the multifidelity emulator scales by both fidelities' spread.
        _warn(f"{path}: observable(s) {_preview(constant)} are constant across these runs, which carry no "
              "information on how they vary")
    elif constant:
        raise InputError(
            f"{path}: observable(s) {_preview(constant)} are constant across the design and cannot be "
            "standardized or emulated; remove them from observables.csv and the other tables"
        )
    tiny = [observable_ids[j] for j in np.flatnonzero(~flat & (spread <= 1e-10 * scale))]
    if tiny:
        _warn(f"{path}: observable(s) {_preview(tiny)} vary by less than 1e-10 relative to their magnitude")
    return _readonly(outputs), (None if output_se is None else _readonly(output_se))


def load_measurements(
    path: Path, observable_ids: Sequence[str], mode: str
) -> tuple[np.ndarray, np.ndarray | None]:
    """Read ``measurements.csv``; return values and (diagonal mode) standard errors."""
    path = Path(path)
    if mode == "diagonal_from_standard_errors":
        required = ["observable_id", "value", "standard_error"]
        hint = "only 'observable_id', 'value' and 'standard_error' are supported in diagonal mode"
    elif mode == "full":
        required = ["observable_id", "value"]
        if path.is_file() and "standard_error" in _csv_header(path)[0]:
            raise InputError(
                f"{path}: has a 'standard_error' column but the likelihood uses the full covariance "
                "file, which is authoritative; remove the column to avoid two conflicting error models"
            )
        hint = "only 'observable_id' and 'value' are supported in full-covariance mode"
    else:  # pragma: no cover - guarded by the configuration schema
        raise ValueError(f"unknown measurement covariance mode {mode!r}")
    table = _read_table(path, "measurements", required=required, extra_hint=hint)
    ids = _id_column(table, "observable_id", path)
    _require_unique(ids, path, "observable_id(s)")
    _check_known(ids, observable_ids, path, "observable_id")
    missing = [o for o in observable_ids if o not in set(ids)]
    if missing:
        raise InputError(f"{path}: no measurement for observable(s) {_preview(missing)}")
    order = [ids.index(o) for o in observable_ids]
    values = _float_column(table, "value", path, ids)[order]
    if mode != "diagonal_from_standard_errors":
        return _readonly(values), None
    errors = _float_column(table, "standard_error", path, ids)[order]
    nonpositive = [observable_ids[j] for j in np.flatnonzero(errors <= 0.0)]
    if nonpositive:
        raise InputError(f"{path}: standard_error must be positive for {_preview(nonpositive)}")
    return _readonly(values), _readonly(errors)


def _read_pair_matrix(path: Path, role: str, value_column: str, observable_ids: Sequence[str]) -> np.ndarray:
    """Read a long-form (observable_id_i, observable_id_j, value) table into a complete matrix."""
    table = _read_table(path, role, required=["observable_id_i", "observable_id_j", value_column])
    ids_i = _id_column(table, "observable_id_i", path)
    ids_j = _id_column(table, "observable_id_j", path)
    _check_known(ids_i + ids_j, observable_ids, path, "observable_id")
    keys = list(zip(ids_i, ids_j))
    _require_unique(keys, path, "ordered pair(s)")
    values = _float_column(table, value_column, path, [f"{i}/{j}" for i, j in keys])
    n = len(observable_ids)
    if len(keys) != n * n:
        present = set(keys)
        missing = [(a, b) for a in observable_ids for b in observable_ids if (a, b) not in present]
        raise InputError(
            f"{path}: every ordered observable pair, including diagonal entries, is required "
            f"({n * n} rows); missing {_preview(missing)}. Missing entries are never taken as zero"
        )
    index = {o: k for k, o in enumerate(observable_ids)}
    matrix = np.empty((n, n))
    matrix[[index[i] for i in ids_i], [index[j] for j in ids_j]] = values
    return matrix


def load_measurement_covariance(
    path: Path, observable_ids: Sequence[str]
) -> tuple[np.ndarray, dict[str, Any]]:
    """Read the long-form covariance file; every ordered pair is required."""
    path = Path(path)
    cov, info = check_covariance(
        _read_pair_matrix(path, "measurement covariance", "covariance", observable_ids), observable_ids, str(path))
    if info["correlation_min_eigenvalue"] < NEARLY_SINGULAR:
        _warn(f"{path}: the covariance is nearly singular (smallest eigenvalue of its correlation matrix: "
              f"{info['correlation_min_eigenvalue']:.2g}): it says that a combination of the observables has almost no "
              "uncertainty, and the posterior then depends on the last digits of the files. Leave out an observable "
              "that the others determine (one bin of a normalized spectrum, a sum or a mean), or write the file with "
              "all digits if the covariance is right")
    return _readonly(cov), info


def check_covariance(cov: np.ndarray, observable_ids: Sequence[str], where: str) -> tuple[np.ndarray, dict[str, Any]]:
    """(``cov`` symmetrized, facts about it); InputError if it is not symmetric or not positive definite."""
    n = len(observable_ids)
    if cov.shape != (n, n):
        raise InputError(f"{where}: covariance has shape {cov.shape}, expected {(n, n)}")
    if not np.all(np.isfinite(cov)):
        raise InputError(f"{where}: covariance has values that are not finite")
    diag = np.diag(cov)
    nonpositive = [observable_ids[k] for k in np.flatnonzero(diag <= 0.0)]
    if nonpositive:
        raise InputError(f"{where}: diagonal variances must be positive for {_preview(nonpositive)}")
    scale = np.sqrt(np.outer(diag, diag))
    asym = np.abs(cov - cov.T) / scale
    worst = np.unravel_index(np.argmax(asym), asym.shape)
    if asym[worst] > COVARIANCE_SYMMETRY_TOLERANCE:
        a, b = observable_ids[worst[0]], observable_ids[worst[1]]
        raise InputError(
            f"{where}: covariance is not symmetric: ({a!r}, {b!r}) and ({b!r}, {a!r}) differ by "
            f"{asym[worst]:.3g} in correlation units (tolerance {COVARIANCE_SYMMETRY_TOLERANCE:g})"
        )
    cov = 0.5 * (cov + cov.T)
    corr = cov / scale
    if np.abs(corr).max() > 1.0 + 1e-12:
        k = np.unravel_index(np.argmax(np.abs(corr)), corr.shape)
        raise InputError(
            f"{where}: implied correlation of ({observable_ids[k[0]]!r}, {observable_ids[k[1]]!r}) "
            f"is {corr[k]:.10g}, outside [-1, 1]"
        )
    eigenvalues = np.linalg.eigvalsh(corr)
    # Singular to rounding: then it is chance whether the Cholesky factorization fails.
    singular = eigenvalues[0] <= n * np.finfo(float).eps * eigenvalues[-1]
    try:
        np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        singular = True
    if singular:
        raise InputError(
            f"{where}: covariance is not positive definite (smallest eigenvalue of the correlation matrix: "
            f"{eigenvalues[0]:.3g}). If that is zero up to rounding, one observable follows from the others (a bin of "
            "a normalized spectrum, a sum or a mean): leave it out. A covariance estimated from samples needs more "
            "samples than observables, and one written with few digits needs more of them"
        )
    info = {
        "max_relative_asymmetry": float(asym[worst]),
        "symmetrized": True,
        "correlation_min_eigenvalue": float(eigenvalues[0]),
        "correlation_condition_number": float(eigenvalues[-1] / eigenvalues[0]),
    }
    return cov, info


def load_simulation_correlation(
    path: Path, observable_ids: Sequence[str], design_ids: Sequence[str]
) -> tuple[np.ndarray, dict[str, Any]]:
    """Read the training-noise correlation (long form, every ordered pair required).

    Without a ``design_id`` column the file holds one matrix shared by all design points
    (returned with shape (m, m)). With a ``design_id`` column it holds one matrix per design
    point, and every design point is required (returned with shape (n_design, m, m), in
    canonical design order).  Each matrix must have a unit diagonal, be symmetric, have
    entries in [-1, 1] and be positive semidefinite (it is only used in quadratic forms,
    never inverted).
    """
    path = Path(path)
    table = _read_table(path, "simulation correlation",
                        required=["observable_id_i", "observable_id_j", "correlation"], optional=["design_id"])
    per_point = "design_id" in table.columns
    ids_i = _id_column(table, "observable_id_i", path)
    ids_j = _id_column(table, "observable_id_j", path)
    _check_known(ids_i + ids_j, observable_ids, path, "observable_id")
    if per_point:
        point_ids = _id_column(table, "design_id", path)
        _check_known(point_ids, design_ids, path, "design_id")
        keys = list(zip(point_ids, ids_i, ids_j))
        labels = list(design_ids)
    else:
        point_ids = [""] * len(ids_i)
        keys = list(zip(ids_i, ids_j))
        labels = [""]
    _require_unique(keys, path, "row(s) for the same design point and ordered pair" if per_point else "ordered pair(s)")
    values = _float_column(table, "correlation", path, ["/".join(k) for k in keys])

    m, n_points = len(observable_ids), len(labels)
    obs_index = {o: k for k, o in enumerate(observable_ids)}
    point_index = {d: k for k, d in enumerate(labels)}
    corr = np.full((n_points, m, m), np.nan)
    corr[[point_index[d] for d in point_ids], [obs_index[i] for i in ids_i], [obs_index[j] for j in ids_j]] = values
    where = lambda b: f"design point {labels[b]!r}: " if per_point else ""  # noqa: E731
    if len(keys) != n_points * m * m:
        b, a, c = (int(x[0]) for x in np.nonzero(np.isnan(corr)))
        count = int(np.isnan(corr).sum())
        scope = f"for every design point ({n_points} x {m * m} rows)" if per_point else f"({m * m} rows)"
        raise InputError(
            f"{path}: every ordered observable pair, including diagonal entries, is required {scope}; "
            f"{count} missing, e.g. {where(b)}({observable_ids[a]!r}, {observable_ids[c]!r}). "
            "Missing entries are never taken as zero"
        )

    diagonal = np.abs(np.diagonal(corr, axis1=1, axis2=2) - 1.0)
    if diagonal.max() > CORRELATION_TOLERANCE:
        b, a = np.unravel_index(np.argmax(diagonal), diagonal.shape)
        raise InputError(f"{path}: {where(b)}diagonal correlations must be 1; not for {observable_ids[a]!r}")
    asym = np.abs(corr - np.swapaxes(corr, 1, 2))
    worst = np.unravel_index(np.argmax(asym), asym.shape)
    if asym[worst] > CORRELATION_TOLERANCE:
        b, a, c = worst
        raise InputError(
            f"{path}: {where(b)}correlation matrix is not symmetric: ({observable_ids[a]!r}, {observable_ids[c]!r}) "
            f"and ({observable_ids[c]!r}, {observable_ids[a]!r}) differ by {asym[worst]:.3g} "
            f"(tolerance {CORRELATION_TOLERANCE:g})"
        )
    corr = 0.5 * (corr + np.swapaxes(corr, 1, 2))
    corr[:, np.arange(m), np.arange(m)] = 1.0
    if np.abs(corr).max() > 1.0 + CORRELATION_TOLERANCE:
        b, a, c = np.unravel_index(np.argmax(np.abs(corr)), corr.shape)
        raise InputError(
            f"{path}: {where(b)}correlation of ({observable_ids[a]!r}, {observable_ids[c]!r}) is {corr[b, a, c]:.10g}, "
            "outside [-1, 1]"
        )
    corr = np.clip(corr, -1.0, 1.0)  # cov / (sd sd') of proportional observables is 1 up to rounding
    eigenvalues = np.linalg.eigvalsh(corr)[:, 0]
    if eigenvalues.min() < -CORRELATION_TOLERANCE:
        b = int(np.argmin(eigenvalues))
        raise InputError(
            f"{path}: {where(b)}correlation matrix is not positive semidefinite "
            f"(smallest eigenvalue {eigenvalues[b]:.3g}); if it was estimated from fewer samples than observables, "
            "write it with at least 10 digits"
        )
    off = ~np.eye(m, dtype=bool)
    info = {
        "per_design_point": per_point,
        "max_relative_asymmetry": float(asym[worst]),
        "symmetrized": True,
        "min_eigenvalue": float(eigenvalues.min()),
        "max_abs_offdiagonal": float(np.abs(corr[:, off]).max()) if m > 1 else 0.0,
    }
    if per_point:
        info["design_points"] = n_points
        spread = corr.max(axis=0) - corr.min(axis=0)
        info["max_spread_over_design"] = float(spread[off].max()) if m > 1 else 0.0
        return _readonly(corr), info
    return _readonly(corr[0]), info


def _h5_ids(path: Path, data: Any, name: str) -> list[str]:
    values = data[()]
    if np.ndim(values) != 1 or len(values) == 0:
        raise InputError(f"{path}: dataset {name!r} must be a non-empty 1-D array of identifiers")
    if values.dtype.kind == "O" or values.dtype.kind == "S":
        try:
            ids = [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values]
        except UnicodeDecodeError:
            raise InputError(f"{path}: dataset {name!r} holds identifiers that are not UTF-8") from None
    elif values.dtype.kind == "U":
        ids = [str(v) for v in values]
    else:
        raise InputError(f"{path}: dataset {name!r} must hold strings, not {values.dtype}")
    empty = [k for k, v in enumerate(ids) if not v.strip()]
    if empty:
        raise InputError(f"{path}: dataset {name!r} has empty identifier(s) at position(s) {_preview(empty)}")
    duplicated = sorted(v for v, count in Counter(ids).items() if count > 1)
    if duplicated:
        raise InputError(f"{path}: duplicate {name}(s) {_preview(duplicated)}")
    return ids


def _read_h5_cube(
    path: Path,
    datasets: Sequence[str],
    observable_ids: Sequence[str],
    design_ids: Sequence[str],
    purpose: str,
) -> tuple[np.ndarray, tuple[int, ...], dict[str, Any]]:
    """Read an HDF5 file holding exactly ``datasets``: ``design_id`` (n,) and ``observable_id`` (m,)
    strings and a numeric array (n, m, k) named by the last entry.  Every design point and observable
    is required, in any order.  Returns the array in canonical order, its shape in the file, and the
    file's root attributes."""
    path = Path(path)
    cube = datasets[-1]
    if not path.is_file():
        raise InputError(f"{purpose} file not found: {path}")
    try:
        handle = h5py.File(path, "r")
    except OSError as error:
        raise InputError(
            f"{path}: cannot read as HDF5 ({error}); the {purpose} file must be HDF5 with datasets "
            f"{', '.join(datasets)}"
        ) from None
    with handle:
        names = sorted(handle.keys())
        missing = [n for n in datasets if n not in names]
        if missing:
            raise InputError(f"{path}: missing dataset(s) {missing}; found {names}")
        extra = [n for n in names if n not in datasets]
        if extra:
            raise InputError(f"{path}: unsupported entries {_preview(extra)}: remove them; they are never ignored")
        try:
            for name in datasets:
                if not isinstance(handle[name], h5py.Dataset):
                    raise InputError(f"{path}: {name!r} must be a dataset, not a group")
            file_designs = _h5_ids(path, handle["design_id"], "design_id")
            file_observables = _h5_ids(path, handle["observable_id"], "observable_id")
            raw = handle[cube][()]
            attrs = {key: handle.attrs[key] for key in handle.attrs}
        except (KeyError, OSError) as error:  # a link to nothing, a compression that is not installed, damaged data
            raise InputError(f"{path}: cannot read its datasets ({error})") from None
    if raw.dtype.kind not in "fiu":
        raise InputError(f"{path}: dataset {cube!r} must hold numbers, not {raw.dtype}")
    expected = (len(file_designs), len(file_observables))
    if np.ndim(raw) != 3 or raw.shape[:2] != expected or raw.shape[2] < 1:
        raise InputError(
            f"{path}: dataset {cube!r} has shape {raw.shape}; expected (n_design_id, n_observable_id, k) = "
            f"{expected} + (k,) with k >= 1"
        )
    raw = np.asarray(raw, dtype=float)
    if not np.all(np.isfinite(raw)):
        i, l, _ = (int(x[0]) for x in np.nonzero(~np.isfinite(raw)))
        raise InputError(f"{path}: non-finite {cube} entries, e.g. for ({file_designs[i]!r}, {file_observables[l]!r})")
    _check_known(file_designs, design_ids, path, "design_id")
    _check_known(file_observables, observable_ids, path, "observable_id")
    for what, have, known in (("design_id", file_designs, design_ids), ("observable_id", file_observables,
                                                                          observable_ids)):
        absent = [k for k in known if k not in set(have)]
        if absent:
            raise InputError(f"{path}: every {what} is required; missing {_preview(absent)}")
    d_index = {d: k for k, d in enumerate(file_designs)}
    o_index = {o: k for k, o in enumerate(file_observables)}
    ordered = raw[[d_index[d] for d in design_ids]][:, [o_index[o] for o in observable_ids]]
    return ordered, raw.shape, attrs


def _between_point_correlation(factor: np.ndarray, observable_ids: Sequence[str]) -> dict[str, Any]:
    """Mean noise correlation of each observable between distinct design points, from a factor
    (n, m, r): sum_{i != j} u_i . u_j = |sum_i u_i|^2 - sum_i |u_i|^2 with u the unit rows."""
    norm = np.sqrt((factor**2).sum(axis=2))
    unit = np.divide(factor, norm[:, :, None], out=np.zeros_like(factor), where=norm[:, :, None] > 0)
    m = unit.shape[1]
    present = (norm > 0).sum(axis=0)
    total = ((unit.sum(axis=0)) ** 2).sum(axis=1)
    pairs = present * (present - 1)
    between = np.divide(total - present, pairs, out=np.full(m, np.nan), where=pairs > 0)
    finite = between[np.isfinite(between)]
    return {
        "mean_between_design_point_correlation": (
            {"min": float(finite.min()), "median": float(np.median(finite)), "max": float(finite.max())}
            if finite.size else None
        ),
        "mean_between_design_point_correlation_by_observable": dict(
            zip(observable_ids, [None if not np.isfinite(b) else float(b) for b in between])
        ),
    }


def load_simulation_noise_factor(
    path: Path, observable_ids: Sequence[str], design_ids: Sequence[str], simulation_se: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    """Read the training-noise correlation between all design points and observables (HDF5).

    The file holds exactly three datasets: ``design_id`` (n,) and ``observable_id`` (m,) strings,
    and ``factor`` (n, m, r) floats.  The noise correlation of values (i, l) and (j, q) is
    ``f_il . f_jq / (|f_il| |f_jq|)``: any factor F with F F^T proportional to the noise
    covariance, such as the deviations of B independent banks from their mean, or an eigen- or
    Cholesky factor of a full correlation matrix.  Only directions matter; the standard errors
    come from ``simulations.csv``.  Every design point and observable is required, in any order.

    Returns the factor in output units, (n_design, m, r) in canonical order, scaled so that
    ``|F[i, l]| = simulation_se[i, l]``, and a summary.
    """
    path = Path(path)
    factor, shape, _ = _read_h5_cube(path, NOISE_FACTOR_DATASETS, observable_ids, design_ids,
                                     "simulation correlation")
    se = np.asarray(simulation_se, dtype=float)
    norm = np.sqrt((factor**2).sum(axis=2))
    lacking = (norm == 0) & (se > 0)
    if lacking.any():
        i, l = (int(x[0]) for x in np.nonzero(lacking))
        raise InputError(
            f"{path}: the factor of ({design_ids[i]!r}, {observable_ids[l]!r}) is zero, but its standard error is "
            f"{se[i, l]:.6g}; its noise correlation is undefined ({int(lacking.sum())} such value(s))"
        )
    unit = np.divide(factor, norm[:, :, None], out=np.zeros_like(factor), where=norm[:, :, None] > 0)
    info: dict[str, Any] = {
        "between_design_points": True,
        "form": "factor",
        "source": "factor file",
        "rank": int(factor.shape[2]),
        "file_shape": list(shape),
        **_between_point_correlation(factor, observable_ids),
        "note": "correlation = normalized factor rows; their scale comes from the standard errors in "
        "simulations.csv",
    }
    return _readonly(se[:, :, None] * unit), info


def _load_design_correlated_noise(
    path: Path, observable_ids: Sequence[str], design_ids: Sequence[str], simulation_se: np.ndarray
) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, Any]]:
    """The noise factor of :func:`load_simulation_noise_factor`, or if no two runs share noise in it, the
    runs' own correlations between observables: (correlations or None, factor or None, summary)."""
    factor, info = load_simulation_noise_factor(path, observable_ids, design_ids, simulation_se)
    corr = independent_run_correlations(factor)
    if corr is None:
        return None, factor, info
    return _readonly(corr), None, info | {
        "between_design_points": False,
        "independent_runs": "no two runs share a column of the factor: their noise is independent, and is "
        "treated as known noise of each run (as with correlated_standard_errors), not as common random numbers",
    }


@dataclass(frozen=True, eq=False)
class SimulationReplicates:
    """Replicates of every simulated value and what BPK estimates from them (see
    :func:`load_simulation_replicates`)."""

    kind: str
    replicates: np.ndarray  # (n_design, m, R), canonical order
    standard_error: np.ndarray  # (n_design, m)
    noise_factor: np.ndarray  # (n_design, m, R), output units
    info: dict[str, Any]


def _replicate_noise(path: Path, replicates: np.ndarray, attrs: dict[str, Any], values: np.ndarray,
                     design_ids: Sequence[str], observable_ids: Sequence[str], banks_only: bool = False,
                     values_file: str = "simulations.csv"):
    """The kind, noise factor (n, m, R), standard errors (n, m), and each value's distance from its
    replicate mean in standard errors, (n, m), with the mask of those beyond REPLICATE_VALUE_Z_MAX (which
    warn), from replicates (n, m, R) and their file's root attributes (see
    :func:`load_simulation_replicates`)."""
    kind = attrs.get("kind")
    if isinstance(kind, bytes):
        kind = kind.decode("utf-8", errors="replace")
    if kind is None or str(kind) not in REPLICATE_KINDS:
        raise InputError(
            f"{path}: the root attribute 'kind' must be one of {list(REPLICATE_KINDS)}; "
            + ("it is missing" if kind is None else f"got {kind!r}")
        )
    kind = str(kind)
    if banks_only and kind != "banks":
        raise InputError(f"{path}: inputs.simulation_banks needs per-bank values (kind 'banks'); got {kind!r}")
    unknown = sorted(key for key in attrs if key != "kind")
    if unknown:
        raise InputError(f"{path}: unsupported root attribute(s) {_preview(unknown)}: remove them; they are never ignored")
    R = replicates.shape[2]
    if R < 2:
        raise InputError(f"{path}: dataset 'replicates' needs at least 2 replicates per value; got {R}")
    # The mean of identical replicates (a deterministic simulator) must be exact: rounding errors would pass for noise.
    mean = np.where(np.ptp(replicates, axis=2) == 0, replicates[:, :, 0], replicates.mean(axis=2))
    deviations = replicates - mean[:, :, None]
    factor = deviations / np.sqrt(R * (R - 1) if kind == "banks" else R - 1)
    se = np.sqrt((factor**2).sum(axis=2))
    values = np.asarray(values, dtype=float)
    offset = np.abs(values - mean)
    size = np.abs(mean)
    offset[(offset <= 1e-5 * size) | (offset <= ROUNDING * size.max(axis=0))] = 0.0  # rounding, or the file's digits
    z = np.divide(offset, se, out=np.where(offset > 0, np.inf, 0.0), where=se > 0)
    far = z > REPLICATE_VALUE_Z_MAX
    if far.any():
        i, l = np.unravel_index(int(np.argmax(np.where(np.isfinite(z), z, np.finfo(float).max))), z.shape)
        _warn(
            f"{path}: {int(far.sum())} of {z.size} simulated values lie more than {REPLICATE_VALUE_Z_MAX:g} "
            f"standard errors from the mean of their replicates (largest: {design_ids[i]}/{observable_ids[l]}, "
            f"value {values[i, l]:.6g}, replicate mean {mean[i, l]:.6g}, standard error {se[i, l]:.3g}); "
            f"check that {values_file} and the replicates belong together"
        )
    return kind, factor, se, z, far


def load_simulation_replicates(
    path: Path, observable_ids: Sequence[str], design_ids: Sequence[str], values: np.ndarray,
    banks_only: bool = False, values_file: str = "simulations.csv",
) -> SimulationReplicates:
    """Read replicates of every simulated value (HDF5) and estimate the training noise from them.

    The file holds exactly three datasets, ``design_id`` (n,) and ``observable_id`` (m,) strings and
    ``replicates`` (n, m, R) floats, and a root attribute ``kind``:

    * ``banks``: R independent banks of events; at every design point, bank b uses the same random
      numbers (common random numbers).  The value in ``simulations.csv`` is the estimate from all
      banks, whose noise covariance is that of one bank divided by R:
      factor = (O_b - mean) / sqrt(R (R - 1)).
    * ``bootstrap``: R bootstrap replicates of the value, resampling the same events at every design
      point (a paired bootstrap).  Their covariance is the value's: factor = (O_r - mean) / sqrt(R - 1).

    The standard errors are the lengths of the factor rows; ``simulations.csv`` must not repeat them.
    The factor is estimated from R - 1 deviations: fewer than ``MIN_REPLICATES`` replicates give a
    warning.

    With ``banks_only`` (``inputs.simulation_banks``: per-bank values for closure mocks, the noise
    coming from elsewhere) the kind must be ``banks``, there must be at least 2 of them, and the
    replicate count is not checked.
    """
    path = Path(path)
    replicates, shape, attrs = _read_h5_cube(path, NOISE_REPLICATE_DATASETS, observable_ids, design_ids,
                                             "simulation replicates")
    kind, factor, se, z, far = _replicate_noise(path, replicates, attrs, values, design_ids, observable_ids,
                                                banks_only=banks_only, values_file=values_file)
    if not np.any(se > 0):
        _warn(f"{path}: all replicates agree; the training data are effectively deterministic")
    n, m, R = replicates.shape
    minimum = MIN_REPLICATES
    if R < minimum and not banks_only:
        _warn(
            f"{path}: {R} replicates. The noise factor is estimated from {R - 1} deviations, too few: on the "
            "synthetic CRN example the emulator's covariance was overconfident with 10 banks (full chi2/m 1.9) "
            f"and calibrated from 20. Use at least {minimum}, for example with a paired bootstrap"
        )
    info: dict[str, Any] = {
        "between_design_points": True,
        "form": "factor",
        "source": "replicates",
        "kind": kind,
        "n_replicates": int(R),
        "recommended_minimum_replicates": int(minimum),
        "rank": int(R),
        "file_shape": list(shape),
        **_between_point_correlation(factor, observable_ids),
        "value_vs_replicate_mean": {
            "max_abs_z": float(np.max(z)) if z.size else 0.0,
            "n_beyond": int(far.sum()),
            "threshold": REPLICATE_VALUE_Z_MAX,
        },
        "note": (
            "factor = (replicate - mean) / sqrt(R (R - 1)) (banks: the value is estimated from all R banks) "
            if kind == "banks" else
            "factor = (replicate - mean) / sqrt(R - 1) (bootstrap replicates of the value) "
        ) + "; standard errors = lengths of the factor rows",
    }
    return SimulationReplicates(
        kind=kind,
        replicates=_readonly(replicates),
        standard_error=_readonly(se),
        noise_factor=_readonly(factor),
        info=info,
    )


@dataclass(frozen=True, eq=False)
class ValidationPoints:
    """Points simulated apart from the design, with random numbers of their own: mock truths for
    ``closure.truths: validation_points``.  Canonical order: sorted by ``design_id``."""

    ids: tuple[str, ...]
    design: np.ndarray  # (n, d) emulated parameters, parameters.yaml order
    simulations: np.ndarray  # (n, m) simulated values
    noise_cov: np.ndarray  # (n, m, m) each value's simulation-noise covariance, from its replicates
    info: dict[str, Any]

    @property
    def n_point(self) -> int:
        return len(self.ids)


def load_validation_points(design_path: Path, simulations_path: Path, replicates_path: Path,
                           parameters: Sequence[Parameter], observable_ids: Sequence[str]) -> ValidationPoints:
    """Read the validation points: ``validation_design`` (the columns of design.csv),
    ``validation_simulations`` (long form ``design_id,observable_id,value``, every point x observable) and
    ``validation_replicates`` (the replicates format, kind ``banks`` or ``bootstrap``), from which each
    point's noise covariance F F^T is estimated as for the training values.

    The points must lie inside the prior support, since they are mock truths.  Their noise is taken to
    be independent of the design's and of each other's, so they must be simulated with random numbers
    of their own.  BPK cannot check independence from the design.  Between the points it measures the
    replicates' mean correlation (replicate r of every point paired) and warns when it is clearly
    positive, as when every point reuses the same random numbers per bank; bootstrap replicates resampled
    separately per point cannot show it.
    """
    design_path, simulations_path = Path(design_path), Path(simulations_path)
    emulated = [p for p in parameters if not p.is_scale]
    names = [p.name for p in emulated]
    table = _read_table(
        design_path, "validation design", required=["design_id", *names],
        extra_hint="the columns must be exactly 'design_id' plus the emulated parameters, as in design.csv",
    )
    ids = _id_column(table, "design_id", design_path)
    _require_unique(ids, design_path, "design_id(s)")
    points = np.column_stack([_float_column(table, name, design_path, ids) for name in names])
    order = sorted(range(len(ids)), key=ids.__getitem__)
    ids = [ids[i] for i in order]
    points = points[order]
    lower = np.array([p.lower for p in emulated])
    upper = np.array([p.upper for p in emulated])
    outside = [ids[i] for i in np.flatnonzero(np.any((points < lower) | (points > upper), axis=1))]
    if outside:
        raise InputError(f"{design_path}: validation point(s) {_preview(outside)} lie outside the prior support; "
                         "they are mock truths, so every one must lie inside it")

    table = _read_table(
        simulations_path, "validation simulations", required=["design_id", "observable_id", "value"],
        extra_hint="only 'design_id', 'observable_id' and 'value' are supported; the noise of each value comes "
        "from inputs.validation_replicates",
    )
    d_ids = _id_column(table, "design_id", simulations_path)
    o_ids = _id_column(table, "observable_id", simulations_path)
    _check_known(d_ids, ids, simulations_path, "design_id")
    _check_known(o_ids, observable_ids, simulations_path, "observable_id")
    keys = list(zip(d_ids, o_ids))
    _require_unique(keys, simulations_path, "(design_id, observable_id) pair(s)")
    values = _float_column(table, "value", simulations_path, [f"{d}/{o}" for d, o in keys])
    if len(keys) != len(ids) * len(observable_ids):
        present = set(keys)
        missing = [(d, o) for d in ids for o in observable_ids if (d, o) not in present]
        raise InputError(f"{simulations_path}: every validation point x every observable is required; missing "
                         f"{_preview(missing)}")
    d_index = {d: i for i, d in enumerate(ids)}
    o_index = {o: j for j, o in enumerate(observable_ids)}
    simulations = np.empty((len(ids), len(observable_ids)))
    simulations[[d_index[d] for d in d_ids], [o_index[o] for o in o_ids]] = values

    replicates_path = Path(replicates_path)
    replicates, shape, attrs = _read_h5_cube(replicates_path, NOISE_REPLICATE_DATASETS, observable_ids, ids,
                                             "validation replicates")
    kind, factor, se, z, far = _replicate_noise(replicates_path, replicates, attrs, simulations, ids,
                                                observable_ids, values_file="the validation simulations")
    R, m = replicates.shape[2], len(observable_ids)
    if R - 1 < m:
        _warn(f"{replicates_path}: {R} replicates per validation point estimate each point's {m} x {m} noise "
              f"covariance from {R - 1} deviations, fewer than the {m} observables; use more")
    noise_cov = np.einsum("ilr,ikr->ilk", factor, factor)
    between = _between_point_correlation(factor, observable_ids)["mean_between_design_point_correlation"]
    n = len(ids)
    # Independent points: each pair's correlation scatters by ~1/sqrt(R - 1), the mean of n(n-1)/2 pairs less.
    null_sd = float(np.sqrt(2.0 / ((R - 1) * n * (n - 1)))) if n > 1 else None
    if between is not None and between["median"] > max(VALIDATION_NOISE_CORRELATION_MAX, 4 * null_sd):
        _warn(f"{replicates_path}: the validation points' noise is correlated between points (mean correlation "
              f"between points {between['median']:.2f}, median over observables; about +-{null_sd:.2f} if "
              "independent); the joint check at the validation points and the closure's shared-error tests take "
              "it as independent. Simulate each point with random numbers of its own")
    info = {
        "n_points": n,
        "kind": kind,
        "n_replicates": int(R),
        "file_shape": list(shape),
        "simulation_se_median": float(np.median(se)),
        "value_vs_replicate_mean": {"max_abs_z": float(np.max(z)), "n_beyond": int(far.sum()),
                                    "threshold": REPLICATE_VALUE_Z_MAX},
        "noise_correlation_between_points": None if between is None else {**between, "sd_if_independent": null_sd},
        "note": "each point's noise covariance F F^T with F = (replicate - mean) / sqrt(R (R - 1)) (banks) or "
        "/ sqrt(R - 1) (bootstrap); taken as independent of the design's noise and of the other points'",
    }
    return ValidationPoints(ids=tuple(ids), design=_readonly(points), simulations=_readonly(simulations),
                            noise_cov=_readonly(noise_cov), info=info)


def load_truth(path: Path, parameters: Sequence[Parameter]) -> dict[str, float]:
    """Read ``truth.yaml`` (generating parameters of a synthetic closure example)."""
    path = Path(path)
    spec = _validate_yaml_file(path, _TruthFile, "truth")
    names = [p.name for p in parameters]
    missing = [n for n in names if n not in spec.parameters]
    unknown = [n for n in spec.parameters if n not in names]
    if missing or unknown:
        raise InputError(
            f"{path}: parameters must match parameters.yaml exactly; missing {missing}, unknown {unknown}"
        )
    truth = {n: float(spec.parameters[n]) for n in names}
    bad = [n for n, v in truth.items() if not np.isfinite(v)]
    if bad:
        raise InputError(f"{path}: non-finite values for {bad}")
    outside = [p.name for p in parameters if not p.lower <= truth[p.name] <= p.upper]
    if outside:
        _warn(f"truth value(s) outside the prior support: {outside}")
    return truth


def _multiplies_by(p: Parameter, value: float) -> float:
    """How far from 1, as a factor above it, the scale parameter's factor on an observable is at ``value``."""
    return float(np.exp(max(abs(term.power * np.log(value)) for term in p.scales)))


def _prior_far_from_one(p: Parameter) -> bool:
    return not 0.025 <= float(p.prior.cdf(1.0)) <= 0.975 and _multiplies_by(p, float(p.prior.ppf(0.5))) > SCALE_PRIOR_FAR


def _scale_message(p: Parameter, what: str, middle: float) -> str:
    return (f"the {what} of the scale parameter {p.name!r} is centred at {middle:.3g}. The checks of the emulator against "
            "the measurement errors (the inflation factor too) and output_scaling: measurement_sd take scale parameters "
            "as 1, so here they use the wrong scale. Multiply the simulated values that it scales, and their errors, by "
            f"{middle:.3g} to its power, and give the prior relative to that value")


def _warn_scale_far_from_one(parameters: Sequence[Parameter], path: Path) -> None:
    """The checks of the emulator compare it with the measurement at scale parameters of 1."""
    for p in parameters:
        if p.is_scale and _prior_far_from_one(p):
            _warn(f"{path}: {_scale_message(p, 'prior', float(p.prior.ppf(0.5)))}")


def warn_posterior_scale_far_from_one(parameters: Sequence[Parameter], samples: np.ndarray) -> None:
    """The same after the sampling (``samples``: one row per draw), for a prior so wide that it did not show it."""
    for p, median in zip(parameters, np.median(samples, axis=0)):
        if p.is_scale and not _prior_far_from_one(p) and _multiplies_by(p, float(median)) > SCALE_POSTERIOR_FAR:
            _warn(_scale_message(p, "posterior", float(median)) + ", then run again")


def _check_variation(simulations: np.ndarray, measurement_sd: np.ndarray, observable_ids: Sequence[str],
                     path: Path) -> None:
    """Refuse observables whose simulated values vary by nothing but rounding around zero."""
    flat = np.ptp(simulations, axis=0) <= 1e-10 * measurement_sd
    if flat.any():
        raise InputError(
            f"{path}: observable(s) {_preview([observable_ids[j] for j in np.flatnonzero(flat)])} vary over the design "
            "by less than 1e-10 of their measurement error: rounding, not a signal, which the emulator would scale up "
            "to the size of the others. Remove them from observables.csv and the other tables"
        )


def _warn_source_variation(simulations: np.ndarray, source_simulations: np.ndarray, observable_ids: Sequence[str],
                           path: Path) -> None:
    """Warn when the source varies so much less than the target that it may be rounding: it is scaled to the target."""
    spread, source = np.ptp(simulations, axis=0), np.ptp(source_simulations, axis=0)
    small = (source > 0) & (source < 1e-8 * spread)
    if small.any():
        _warn(
            f"{path}: over the source runs observable(s) {_preview([observable_ids[j] for j in np.flatnonzero(small)])} "
            "vary by less than 1e-8 of their variation over the target runs, to which they are scaled up. If that is "
            "the rounding of an effect that the source model leaves out, write 0 for them: scaled up, it spoils the "
            "emulator of the other observables"
        )


def load_dataset(config: Config) -> Dataset:
    """Load and cross-validate every input named in ``config``."""
    try:
        return _load_dataset(config)
    except OSError as error:
        raise InputError(f"cannot read an input file: {error}") from None


def _load_dataset(config: Config) -> Dataset:
    paths = config.input_paths()
    parameters = load_parameters(paths["parameters"])
    training_noise = config.emulator.settings.training_noise
    design_ids, design = load_design(paths["design"], [p for p in parameters if not p.is_scale])
    observables = load_observables(paths["observables"])
    scale_powers = resolve_scale_powers(parameters, observables, paths["parameters"])
    _warn_scale_far_from_one(parameters, paths["parameters"])
    observable_ids = tuple(observables["observable_id"])
    from_replicates = "simulation_replicates" in paths
    simulations, simulation_se = load_simulations(
        paths["simulations"], design_ids, observable_ids, training_noise, replicates=from_replicates
    )
    simulation_corr, simulation_noise_factor, simulation_corr_info = None, None, None
    replicates = None
    if training_noise == "correlated_standard_errors":
        simulation_corr, simulation_corr_info = load_simulation_correlation(
            paths["simulation_correlation"], observable_ids, design_ids
        )
    elif from_replicates:
        replicates = load_simulation_replicates(paths["simulation_replicates"], observable_ids, design_ids,
                                                simulations)
        simulation_se, simulation_noise_factor = replicates.standard_error, replicates.noise_factor
        simulation_corr_info = replicates.info
    elif training_noise == "design_correlated_standard_errors":
        simulation_corr, simulation_noise_factor, simulation_corr_info = _load_design_correlated_noise(
            paths["simulation_correlation"], observable_ids, design_ids, simulation_se
        )
    banks = None
    if "simulation_banks" in paths:
        if replicates is not None and replicates.kind == "banks":
            raise InputError(
                f"{paths['simulation_banks']}: inputs.simulation_replicates already holds banks; remove "
                "inputs.simulation_banks"
            )
        banks = load_simulation_replicates(paths["simulation_banks"], observable_ids, design_ids, simulations,
                                           banks_only=True)
    mode = config.likelihood.measurement_covariance
    measurement, standard_errors = load_measurements(paths["measurements"], observable_ids, mode)
    if mode == "full":
        cov, info = load_measurement_covariance(paths["measurement_covariance"], observable_ids)
    else:
        cov = _readonly(np.diag(standard_errors**2))
        info = {"note": "diagonal covariance built from measurement standard errors"}
    info = {"mode": mode, **info}
    _check_variation(simulations, np.sqrt(np.diag(cov)), observable_ids, paths["simulations"])
    truth = load_truth(paths["truth"], parameters) if "truth" in paths else None
    validation_points = None
    if "validation_design" in paths:
        validation_points = load_validation_points(paths["validation_design"], paths["validation_simulations"],
                                                   paths["validation_replicates"], parameters, observable_ids)
        _warn_validation_on_design(paths["validation_design"], validation_points.design, design)
    source_ids = source_design = source_simulations = source_se = None
    source_corr = source_factor = source_replicates = source_info = None
    if "source_design" in paths:
        source_ids, source_design = load_design(paths["source_design"], [p for p in parameters if not p.is_scale],
                                                role="source design", allow_constant=True)
        _warn_constant_in_source(paths["source_design"], [p.name for p in parameters if not p.is_scale], design,
                                 source_design)
        if config.validation.source_counterparts == "drop":
            _warn_almost_matching(paths["source_design"], design, source_design)
        source_from_replicates = "source_simulation_replicates" in paths
        source_simulations, source_se = load_simulations(paths["source_simulations"], source_ids, observable_ids,
                                                         training_noise, replicates=source_from_replicates,
                                                         role="source simulations", allow_constant=True)
        _warn_source_variation(simulations, source_simulations, observable_ids, paths["source_simulations"])
        if training_noise == "correlated_standard_errors":
            source_corr, source_info = load_simulation_correlation(paths["source_simulation_correlation"],
                                                                   observable_ids, source_ids)
        elif source_from_replicates:
            source_replicates = load_simulation_replicates(paths["source_simulation_replicates"], observable_ids,
                                                           source_ids, source_simulations,
                                                           values_file="source_simulations.csv")
            source_se, source_factor = source_replicates.standard_error, source_replicates.noise_factor
            source_info = source_replicates.info
        elif training_noise == "design_correlated_standard_errors":
            source_corr, source_factor, source_info = _load_design_correlated_noise(
                paths["source_simulation_correlation"], observable_ids, source_ids, source_se)
    return Dataset(
        parameters=parameters,
        design_ids=design_ids,
        design=design,
        observables=observables,
        simulations=simulations,
        measurement=measurement,
        measurement_cov=cov,
        measurement_cov_mode=mode,
        truth=truth,
        simulation_se=simulation_se,
        simulation_corr=simulation_corr,
        simulation_noise_factor=simulation_noise_factor,
        simulation_replicates=replicates,
        simulation_banks=banks,
        validation_points=validation_points,
        source_design_ids=source_ids,
        source_design=source_design,
        source_simulations=source_simulations,
        source_simulation_se=source_se,
        source_simulation_corr=source_corr,
        source_simulation_noise_factor=source_factor,
        source_simulation_replicates=source_replicates,
        source_simulation_corr_info=source_info,
        source_counterparts=config.validation.source_counterparts,
        simulation_corr_info=simulation_corr_info,
        covariance_info=info,
        sources=paths,
        scale_powers=scale_powers,
    )
