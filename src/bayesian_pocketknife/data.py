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
estimate of the simulator mean); the correlated mode adds one noise-correlation matrix
between observables, shared by all design points (``simulation_correlation.csv``).
With ``deterministic`` a ``standard_error`` column is rejected rather than ignored.
"""

from __future__ import annotations

import csv
import warnings
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ._yaml import load_yaml
from .errors import InputError, PocketknifeWarning

if TYPE_CHECKING:
    from .config import Config

NOISE_MODES = ("deterministic", "independent_standard_errors", "correlated_standard_errors")
#: Largest accepted |R_ii - 1|, |R_ij - R_ji| and negative eigenvalue of a supplied correlation matrix.
CORRELATION_TOLERANCE = 1e-8
PARAMETER_NAME_PATTERN = r"^[A-Za-z_][A-Za-z0-9_.\-]*$"
RESERVED_NAMES = frozenset(
    {"design_id", "observable_id", "walker", "step", "log_prob", "log_prior", "log_likelihood"}
)
#: Largest accepted |C_ij - C_ji| / sqrt(C_ii C_jj) in a supplied covariance.
COVARIANCE_SYMMETRY_TOLERANCE = 1e-8
_PREVIEW = 5


# --------------------------------------------------------------------------- containers


@dataclass(frozen=True)
class Parameter:
    """A model parameter with an independent uniform prior on [lower, upper]."""

    name: str
    label: str
    unit: str
    lower: float
    upper: float

    @property
    def width(self) -> float:
        return self.upper - self.lower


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
    #: Noise correlation between observables shared by all points, or None (independent noise).
    output_corr: np.ndarray | None = None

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
            if self.output_corr.shape != (m, m):
                raise ValueError(f"noise correlation has shape {self.output_corr.shape}, expected {(m, m)}")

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
        return TrainingData(
            design_ids=tuple(self.design_ids[i] for i in rows),
            parameter_names=self.parameter_names,
            observable_ids=self.observable_ids,
            design=self.design[rows],
            outputs=self.outputs[rows],
            output_se=None if self.output_se is None else self.output_se[rows],
            output_corr=self.output_corr,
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
    #: Training-noise correlation between observables (shared by all design points), or None.
    simulation_corr: np.ndarray | None = None
    simulation_corr_info: dict[str, Any] | None = None
    covariance_info: dict[str, Any] = field(default_factory=dict)
    sources: dict[str, Path] = field(default_factory=dict)

    @property
    def parameter_names(self) -> tuple[str, ...]:
        return tuple(p.name for p in self.parameters)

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
    def measurement_sd(self) -> np.ndarray:
        return np.sqrt(np.diag(self.measurement_cov))

    def truth_vector(self) -> np.ndarray | None:
        if self.truth is None:
            return None
        return np.array([self.truth[name] for name in self.parameter_names])

    def training_data(self) -> TrainingData:
        return TrainingData(
            design_ids=self.design_ids,
            parameter_names=self.parameter_names,
            observable_ids=self.observable_ids,
            design=self.design,
            outputs=self.simulations,
            output_se=self.simulation_se,
            output_corr=self.simulation_corr,
        )

    def ordering(self) -> dict[str, list[str]]:
        return {
            "parameters": list(self.parameter_names),
            "observables": list(self.observable_ids),
            "design_ids": list(self.design_ids),
        }


# --------------------------------------------------------------------------- YAML schemas


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _PriorSpec(_Strict):
    distribution: Literal["uniform"]
    minimum: float
    maximum: float


class _ParameterSpec(_Strict):
    name: Annotated[str, Field(pattern=PARAMETER_NAME_PATTERN)]
    label: str | None = None
    unit: str | None = None
    prior: _PriorSpec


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
    with open(path, newline="", encoding="utf-8-sig") as handle:
        header = next(csv.reader(handle), None)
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
    try:
        table = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except (pd.errors.ParserError, ValueError) as error:
        raise InputError(f"{path}: cannot parse CSV: {error}") from None
    if table.empty:
        raise InputError(f"{path}: no data rows")
    # Rows with too few fields produce missing values; represent them as empty strings.
    table = table.astype(object).where(table.notna(), "")
    return table


def _id_column(table: pd.DataFrame, column: str, path: Path) -> list[str]:
    values = [str(v) for v in table[column]]
    empty = [i + 2 for i, v in enumerate(values) if v == ""]
    if empty:
        raise InputError(f"{path}: column {column!r} is empty on line(s) {_preview(empty)}")
    padded = [v for v in values if v != v.strip()]
    if padded:
        raise InputError(
            f"{path}: column {column!r} has value(s) with leading/trailing whitespace: "
            f"{_preview(padded)}"
        )
    return values


def _require_unique(keys: Sequence[Any], path: Path, what: str) -> None:
    duplicated = [key for key, count in Counter(keys).items() if count > 1]
    if duplicated:
        raise InputError(f"{path}: duplicate {what}: {_preview(duplicated)}")


def _float_column(table: pd.DataFrame, column: str, path: Path, keys: Sequence[str]) -> np.ndarray:
    raw = table[column]
    values = np.asarray(pd.to_numeric(raw, errors="coerce"), dtype=float)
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
    """Read ``parameters.yaml``: names, labels, units and uniform prior bounds."""
    spec = _validate_yaml_file(Path(path), _ParameterFile, "parameters")
    names = [p.name for p in spec.parameters]
    _require_unique(names, path, "parameter name(s)")
    reserved = sorted(RESERVED_NAMES.intersection(names))
    if reserved:
        raise InputError(f"{path}: reserved parameter name(s) {_preview(reserved)}")
    parameters = []
    for p in spec.parameters:
        lo, hi = p.prior.minimum, p.prior.maximum
        if not (np.isfinite(lo) and np.isfinite(hi)):
            raise InputError(f"{path}: parameter {p.name!r}: prior bounds must be finite")
        if not lo < hi:
            raise InputError(
                f"{path}: parameter {p.name!r}: prior minimum ({lo}) must be below maximum ({hi})"
            )
        parameters.append(
            Parameter(name=p.name, label=p.label or p.name, unit=p.unit or "", lower=lo, upper=hi)
        )
    return tuple(parameters)


def load_design(path: Path, parameters: Sequence[Parameter]) -> tuple[tuple[str, ...], np.ndarray]:
    """Read ``design.csv``; return sorted design IDs and the design matrix."""
    path = Path(path)
    names = [p.name for p in parameters]
    table = _read_table(
        path,
        "design",
        required=["design_id", *names],
        extra_hint="design columns must be exactly 'design_id' plus the parameters in parameters.yaml",
    )
    ids = _id_column(table, "design_id", path)
    _require_unique(ids, path, "design_id(s)")
    design = np.column_stack([_float_column(table, name, path, ids) for name in names])
    order = sorted(range(len(ids)), key=ids.__getitem__)
    ids = [ids[i] for i in order]
    design = design[order]

    constant = [names[j] for j in range(len(names)) if np.ptp(design[:, j]) == 0.0]
    if constant:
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
        _warn(f"design points outside the prior support (count per parameter): {counts_outside}")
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
    columns = ["observable_id", "label", "unit", "group"]
    columns += [c for c in table.columns if c not in columns]
    return table[columns].reset_index(drop=True)


def load_simulations(
    path: Path,
    design_ids: Sequence[str],
    observable_ids: Sequence[str],
    training_noise: str = "deterministic",
) -> tuple[np.ndarray, np.ndarray | None]:
    """Read long-form ``simulations.csv`` into complete (n_design, n_observable) matrices.

    Returns the values and, for ``training_noise = 'independent_standard_errors'``, their
    standard errors (otherwise None).
    """
    path = Path(path)
    if training_noise not in NOISE_MODES:  # pragma: no cover - guarded by the configuration schema
        raise ValueError(f"unknown training noise mode {training_noise!r}")
    noisy = training_noise != "deterministic"
    required = ["design_id", "observable_id", "value"] + (["standard_error"] if noisy else [])
    if noisy:
        hint = "only 'design_id', 'observable_id', 'value' and 'standard_error' are supported"
    else:
        hint = (
            "with emulator.settings.training_noise = 'deterministic' only 'design_id', 'observable_id' "
            "and 'value' are supported; if the outputs carry statistical uncertainty, provide it as a "
            "'standard_error' column and set training_noise: independent_standard_errors (or "
            "correlated_standard_errors with inputs.simulation_correlation). Uncertainty columns are never "
            "discarded silently"
        )
    table = _read_table(path, "simulations", required=required, extra_hint=hint)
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
    constant = [observable_ids[j] for j in np.flatnonzero(spread == 0.0)]
    if constant:
        raise InputError(
            f"{path}: observable(s) {_preview(constant)} are constant across the design and cannot be "
            "standardized or emulated; remove them from observables.csv and the other tables"
        )
    scale = np.max(np.abs(outputs), axis=0)
    tiny = [observable_ids[j] for j in np.flatnonzero(spread <= 1e-10 * scale)]
    if tiny:
        _warn(f"observable(s) {_preview(tiny)} vary by less than 1e-10 relative to their magnitude")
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
        header: list[str] = []
        if path.is_file():
            with open(path, newline="", encoding="utf-8-sig") as handle:
                header = next(csv.reader(handle), [])
        if "standard_error" in header:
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
    cov = _read_pair_matrix(path, "measurement covariance", "covariance", observable_ids)

    diag = np.diag(cov)
    nonpositive = [observable_ids[k] for k in np.flatnonzero(diag <= 0.0)]
    if nonpositive:
        raise InputError(f"{path}: diagonal variances must be positive for {_preview(nonpositive)}")
    scale = np.sqrt(np.outer(diag, diag))
    asym = np.abs(cov - cov.T) / scale
    worst = np.unravel_index(np.argmax(asym), asym.shape)
    if asym[worst] > COVARIANCE_SYMMETRY_TOLERANCE:
        a, b = observable_ids[worst[0]], observable_ids[worst[1]]
        raise InputError(
            f"{path}: covariance is not symmetric: ({a!r}, {b!r}) and ({b!r}, {a!r}) differ by "
            f"{asym[worst]:.3g} in correlation units (tolerance {COVARIANCE_SYMMETRY_TOLERANCE:g})"
        )
    cov = 0.5 * (cov + cov.T)
    corr = cov / scale
    if np.abs(corr).max() > 1.0 + 1e-12:
        k = np.unravel_index(np.argmax(np.abs(corr)), corr.shape)
        raise InputError(
            f"{path}: implied correlation of ({observable_ids[k[0]]!r}, {observable_ids[k[1]]!r}) "
            f"is {corr[k]:.6g}, outside [-1, 1]"
        )
    eigenvalues = np.linalg.eigvalsh(corr)
    try:
        np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        raise InputError(
            f"{path}: covariance is not positive definite (smallest eigenvalue of the correlation "
            f"matrix: {eigenvalues[0]:.3g})"
        ) from None
    info = {
        "max_relative_asymmetry": float(asym[worst]),
        "symmetrized": True,
        "correlation_min_eigenvalue": float(eigenvalues[0]),
        "correlation_condition_number": float(eigenvalues[-1] / eigenvalues[0]),
    }
    return _readonly(cov), info


def load_simulation_correlation(
    path: Path, observable_ids: Sequence[str]
) -> tuple[np.ndarray, dict[str, Any]]:
    """Read the training-noise correlation matrix (long form, every ordered pair required).

    The matrix must have a unit diagonal, be symmetric, have entries in [-1, 1] and be positive
    semidefinite (it is only used in quadratic forms, never inverted).
    """
    path = Path(path)
    corr = _read_pair_matrix(path, "simulation correlation", "correlation", observable_ids)
    off_diagonal = np.abs(np.diag(corr) - 1.0)
    if off_diagonal.max() > CORRELATION_TOLERANCE:
        bad = [observable_ids[k] for k in np.flatnonzero(off_diagonal > CORRELATION_TOLERANCE)]
        raise InputError(f"{path}: diagonal correlations must be 1; not for {_preview(bad)}")
    asym = np.abs(corr - corr.T)
    worst = np.unravel_index(np.argmax(asym), asym.shape)
    if asym[worst] > CORRELATION_TOLERANCE:
        a, b = observable_ids[worst[0]], observable_ids[worst[1]]
        raise InputError(
            f"{path}: correlation matrix is not symmetric: ({a!r}, {b!r}) and ({b!r}, {a!r}) differ by "
            f"{asym[worst]:.3g} (tolerance {CORRELATION_TOLERANCE:g})"
        )
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    if np.abs(corr).max() > 1.0:
        k = np.unravel_index(np.argmax(np.abs(corr)), corr.shape)
        raise InputError(
            f"{path}: correlation of ({observable_ids[k[0]]!r}, {observable_ids[k[1]]!r}) is {corr[k]:.6g}, "
            "outside [-1, 1]"
        )
    eigenvalues = np.linalg.eigvalsh(corr)
    if eigenvalues[0] < -CORRELATION_TOLERANCE:
        raise InputError(
            f"{path}: correlation matrix is not positive semidefinite (smallest eigenvalue {eigenvalues[0]:.3g})"
        )
    off = ~np.eye(len(observable_ids), dtype=bool)
    info = {
        "max_relative_asymmetry": float(asym[worst]),
        "symmetrized": True,
        "min_eigenvalue": float(eigenvalues[0]),
        "max_abs_offdiagonal": float(np.abs(corr[off]).max()) if off.any() else 0.0,
    }
    return _readonly(corr), info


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


def load_dataset(config: Config) -> Dataset:
    """Load and cross-validate every input named in ``config``."""
    paths = config.input_paths()
    parameters = load_parameters(paths["parameters"])
    training_noise = config.emulator.settings.training_noise
    design_ids, design = load_design(paths["design"], parameters)
    observables = load_observables(paths["observables"])
    observable_ids = tuple(observables["observable_id"])
    simulations, simulation_se = load_simulations(
        paths["simulations"], design_ids, observable_ids, training_noise
    )
    simulation_corr, simulation_corr_info = None, None
    if training_noise == "correlated_standard_errors":
        simulation_corr, simulation_corr_info = load_simulation_correlation(
            paths["simulation_correlation"], observable_ids
        )
    mode = config.likelihood.measurement_covariance
    measurement, standard_errors = load_measurements(paths["measurements"], observable_ids, mode)
    if mode == "full":
        cov, info = load_measurement_covariance(paths["measurement_covariance"], observable_ids)
    else:
        cov = _readonly(np.diag(standard_errors**2))
        info = {"note": "diagonal covariance built from measurement standard errors"}
    info = {"mode": mode, **info}
    truth = load_truth(paths["truth"], parameters) if "truth" in paths else None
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
        simulation_corr_info=simulation_corr_info,
        covariance_info=info,
        sources=paths,
    )
