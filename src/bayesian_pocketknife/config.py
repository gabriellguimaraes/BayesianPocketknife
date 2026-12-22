"""Analysis configuration: schema, validation, defaults and path resolution.

Every section forbids unknown keys and every option that has only one
supported value is still spelled out, so that an unsupported choice fails with
a clear message instead of being ignored.  ``Config.resolved()`` returns the
full configuration including all defaults; it is saved with every run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, model_validator

from ._yaml import load_yaml
from .errors import ConfigError

SCHEMA_VERSION = 1

NonNegInt = Annotated[int, Field(ge=0)]
PosInt = Annotated[int, Field(ge=1)]


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class RunConfig(_Section):
    name: Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")]
    seed: NonNegInt
    output_root: str = "results"


class InputsConfig(_Section):
    parameters: str
    design: str
    observables: str
    simulations: str
    measurements: str
    measurement_covariance: str | None = None
    simulation_correlation: str | None = None
    #: Replicates of every simulated value (HDF5: banks or bootstrap replicates), from which the standard
    #: errors and the noise correlation between design points are estimated; replaces
    #: simulation_correlation and the standard_error column for design_correlated_standard_errors.
    simulation_replicates: str | None = None
    #: Per-bank values (HDF5, the replicates format with kind "banks") for closure mocks from held-out
    #: banks, when the noise comes from elsewhere (a factor or bootstrap replicates).
    simulation_banks: str | None = None
    truth: str | None = None
    #: Points simulated apart from the design, with random numbers of their own, for closure at validation
    #: points (closure.truths: validation_points): their parameters (the columns of design.csv), their values
    #: (long form, no standard_error) and replicates of every value (the replicates format), from which each
    #: point's noise covariance is estimated.
    validation_design: str | None = None
    validation_simulations: str | None = None
    validation_replicates: str | None = None
    #: Runs of a cheaper, possibly biased model at the source fidelity, for multifidelity emulation
    #: (emulator.settings.multifidelity, decision 43): their parameters (the columns of design.csv, their own
    #: points, nested in the target design or not) and their values (the format of simulations.csv, with a
    #: standard_error column when the training noise needs one).  design.csv and simulations.csv stay the
    #: target fidelity, at which the analysis is made.
    source_design: str | None = None
    source_simulations: str | None = None
    #: The source runs' training noise, as inputs.simulation_correlation and inputs.simulation_replicates are
    #: the target's (same formats, the source design's IDs): their correlation between observables (CSV)
    #: or noise factor (HDF5), or replicates from which BPK estimates it.
    source_simulation_correlation: str | None = None
    source_simulation_replicates: str | None = None


class MultiFidelitySettings(_Section):
    """Multifidelity emulation (decision 43): source runs (inputs.source_*) help emulate the target."""

    #: linear: autoregressive co-kriging per PCA component, target(x) = rho source(x) + delta(x)
    #: (Kennedy and O'Hagan).  nonlinear: target(x) = g(x, source(x)) (NARGP, Perdikaris et al. 2017;
    #: implementation emukit only).
    model: Literal["linear", "nonlinear"] = "linear"
    #: builtin: BPK's own kernel on scikit-learn (every training-noise mode).  emukit: Emukit's models
    #: (optional dependency, pip install bayesian-pocketknife[emukit]; deterministic training data only).
    implementation: Literal["builtin", "emukit"] = "builtin"
    #: Monte Carlo samples per prediction of the nonlinear model (Emukit's n_samples).
    samples: Annotated[int, Field(ge=10)] = 100

    @model_validator(mode="after")
    def _check_model(self) -> MultiFidelitySettings:
        if self.model == "nonlinear" and self.implementation != "emukit":
            raise ValueError("the nonlinear multifidelity model is Emukit's: set implementation: emukit")
        # Defaults are tolerated: saved settings and resolved configurations hold every field.
        if self.samples != type(self).model_fields["samples"].default and self.model != "nonlinear":
            raise ValueError("samples applies to the nonlinear model only; remove it")
        return self


class PCAGPSettings(_Section):
    input_scaling: Literal["training_bounds"] = "training_bounds"
    #: standard: divide each observable by its spread over the training points (ddof=0).
    #: measurement_sd: divide by its measurement standard error (sqrt of the measurement covariance
    #: diagonal); PCA then favours what the data constrain.  Measured values are never used.
    output_scaling: Literal["standard", "measurement_sd"] = "standard"
    pca_components: PosInt
    kernel: Literal["matern52"] = "matern52"
    optimizer_restarts: NonNegInt = 3
    training_noise: Literal[
        "deterministic",
        "independent_standard_errors",
        "correlated_standard_errors",
        "design_correlated_standard_errors",
    ] = "deterministic"
    truncation_error: Literal["training_residual"] = "training_residual"
    jitter: Annotated[float, Field(gt=0.0, lt=1.0)] = 1.0e-8
    #: Multifidelity emulation with source runs (inputs.source_design, inputs.source_simulations); None: the
    #: design's runs only.
    multifidelity: MultiFidelitySettings | None = None

    @model_validator(mode="after")
    def _check_multifidelity(self) -> PCAGPSettings:
        mf = self.multifidelity
        if mf is None:
            return self
        if mf.implementation == "emukit" and self.training_noise != "deterministic":
            raise ValueError(
                f"training_noise {self.training_noise!r} is not supported with multifidelity implementation "
                "emukit: Emukit's models take one noise level per fidelity, not per-point standard errors; use "
                "deterministic training data or implementation builtin"
            )
        return self


class EmulatorConfig(_Section):
    backend: Literal["sklearn"] = "sklearn"
    method: Literal["pca_gp"] = "pca_gp"
    settings: PCAGPSettings


class ValidationConfig(_Section):
    method: Literal["holdout"] = "holdout"
    fraction: Annotated[float, Field(gt=0.0, lt=1.0)]
    seed: NonNegInt
    refit_on_all_data: bool = True
    cross_validation_folds: Annotated[int, Field(ge=2)] | None = 5
    #: With multifidelity emulation: whether a held-out target point's source run at the same parameters is
    #: dropped from the training runs (drop: the point is predicted as at a new parameter point, the task
    #: inference faces) or kept.  Applies to the holdout and the cross-validation.
    source_counterparts: Literal["drop", "keep"] = "drop"


class LikelihoodConfig(_Section):
    family: Literal["gaussian"] = "gaussian"
    measurement_covariance: Literal["diagonal_from_standard_errors", "full"]
    emulator_uncertainty: bool = True
    #: Factor on the emulator covariance in the likelihood (decision 40): "none" (1), a number >= 1, or
    #: "cross_validated": the factor at which the cross-validated emulator errors, projected on the
    #: directions the parameters move the prediction in, match the emulator covariance (at least 1).
    emulator_inflation: (
        Literal["none", "cross_validated"] | Annotated[float, Field(ge=1.0, allow_inf_nan=False)]
    ) = "none"
    discrepancy: Literal["none"] = "none"

    @model_validator(mode="after")
    def _check_inflation(self) -> LikelihoodConfig:
        if not self.emulator_uncertainty and self.emulator_inflation not in ("none", 1.0):
            raise ValueError(
                "likelihood.emulator_inflation multiplies the emulator covariance, which "
                "likelihood.emulator_uncertainty: false leaves out; set it to 'none'"
            )
        return self


class OptimizationSettings(_Section):
    """Walker initialization by multi-start optimization (``initialization: optimized``)."""

    #: Prior draws scored by the log posterior.
    candidates: PosInt = 4096
    #: Best-scoring candidates refined by bounded L-BFGS-B.
    starts: PosInt = 16
    #: Log-posterior window (nats): optima this close to the best one seed walkers, and every walker
    #: starts within this distance of the best log posterior.
    window: Annotated[float, Field(gt=0.0)] = 20.0
    #: Standard deviation of the initial ball, as a fraction of each prior width; halved (up to
    #: six times) until enough walkers fall inside the window.
    initial_scale: Annotated[float, Field(gt=0.0, le=0.5)] = 0.02

    @model_validator(mode="after")
    def _check_starts(self) -> OptimizationSettings:
        if self.starts > self.candidates:
            raise ValueError(f"starts ({self.starts}) cannot exceed candidates ({self.candidates})")
        return self


class MoveSettings(_Section):
    """One emcee proposal in the mixture; each step uses one move, chosen with probability ~ weight."""

    # emcee's DESnookerMove (3.1.6) is not offered: it samples a measurably wrong posterior.
    type: Literal["stretch", "de"]
    weight: Annotated[float, Field(gt=0.0)] = 1.0


class EmceeSettings(_Section):
    nwalkers: Annotated[int, Field(ge=2)]
    nsteps: PosInt
    discard: NonNegInt
    thin: PosInt = 1
    initialization: Literal["prior", "optimized"] = "prior"
    optimization: OptimizationSettings | None = None
    on_diagnostic_flags: Literal["warn", "fail"] = "warn"
    #: Proposal mixture; the default is emcee's stretch move alone.
    moves: Annotated[list[MoveSettings], Field(min_length=1)] = Field(
        default_factory=lambda: [MoveSettings(type="stretch")]
    )

    @model_validator(mode="after")
    def _check_budget(self) -> EmceeSettings:
        if self.discard >= self.nsteps:
            raise ValueError(f"discard ({self.discard}) must be smaller than nsteps ({self.nsteps})")
        if self.initialization == "optimized" and self.optimization is None:
            self.optimization = OptimizationSettings()
        if self.initialization == "prior" and self.optimization is not None:
            raise ValueError(
                "optimization settings are only used with initialization: optimized; "
                "set initialization: optimized or remove the optimization entry"
            )
        types = [m.type for m in self.moves]
        if len(set(types)) != len(types):
            raise ValueError(f"each move type may appear once in moves; got {types}")
        return self


class InferenceConfig(_Section):
    engine: Literal["direct"] = "direct"
    sampler: Literal["emcee"] = "emcee"
    settings: EmceeSettings


class ClosureConfig(_Section):
    """Closure (calibration) study (``bpk closure``): held-out design points or validation points as mock truths.
    Not available with multifidelity emulation."""

    #: design_points: held-out design points, each emulated without its fold.  validation_points: the
    #: points of inputs.validation_*, simulated apart from the design, emulated by the full-design
    #: emulator, which is also checked jointly at all of them (decision 42).
    truths: Literal["design_points", "validation_points"] = "design_points"
    #: Number of mock analyses; at most the number of design points inside the prior, or of validation points.
    #: Default: min(100, that number).
    mocks: PosInt | None = None
    #: Folds of the design points: each mock is emulated by an emulator fitted without its fold.  Not used with
    #: validation points.
    folds: Annotated[int, Field(ge=2)] = 5
    #: Overrides of inference.settings for the mock analyses (e.g. shorter chains); the merged
    #: settings are validated like inference.settings.
    inference: dict[str, Any] = Field(default_factory=dict)
    #: warn: report calibration flags; fail: also end with an error (exit code 3).
    on_diagnostic_flags: Literal["warn", "fail"] = "warn"
    #: With per-bank values (noise correlated between design points): banks held out of each mock's
    #: emulator, whose mean is the mock's simulated data, so its noise is independent of the training
    #: noise.  Default: with per-bank values, about 1 / r groups of banks and at least 5 (r: the simulation
    #: noise variance over the measurement variance), which gives the mocks about the measurement variance as
    #: simulation noise (resolve_held_out_banks); otherwise 0 (mocks from the design points' values, whose noise the
    #: emulator has partly learned).
    held_out_banks: NonNegInt | None = None


class PredictionsConfig(_Section):
    posterior_draws: PosInt = 500


class SensitivityConfig(_Section):
    """Sensitivity analysis: Sobol indices (SALib) and observable constraints."""

    #: Run the analysis as a stage of `bpk run` (posterior-based constraints).
    enabled: bool = True
    #: Sobol base sample size N (a power of 2); SALib evaluates N (D + 2) points, or
    #: N (2 D + 2) with second-order indices.
    samples: PosInt = 4096
    second_order: bool = False
    #: Bootstrap resamples for the confidence intervals of the indices.
    bootstrap: Annotated[int, Field(ge=10)] = 200
    #: Emulator function draws for emulator-uncertainty bands of the indices (0: off), each
    #: analysed with base sample size draw_samples.
    emulator_draws: NonNegInt = 0
    draw_samples: PosInt = 256
    #: fast: linearized (Fisher-information) constraints; exact: one MCMC per left-out
    #: observable group; both.
    constraints: Literal["fast", "exact", "both"] = "fast"
    #: Parameter points (posterior or prior draws) over which the linearized information is averaged.
    constraint_points: Annotated[int, Field(ge=10)] = 200
    #: Also analyse the linearized constraints per observable (not only per group); the exact reruns
    #: are per group only.
    by_observable: bool = True

    @model_validator(mode="after")
    def _check_powers_of_two(self) -> SensitivityConfig:
        for name in ("samples", "draw_samples"):
            value = getattr(self, name)
            if value & (value - 1):
                raise ValueError(f"{name} = {value} must be a power of 2 (Sobol' sequences)")
        return self


class Config(_Section):
    schema_version: Literal[1]
    run: RunConfig
    inputs: InputsConfig
    emulator: EmulatorConfig
    validation: ValidationConfig
    likelihood: LikelihoodConfig
    inference: InferenceConfig
    predictions: PredictionsConfig = Field(default_factory=PredictionsConfig)
    closure: ClosureConfig = Field(default_factory=ClosureConfig)
    sensitivity: SensitivityConfig = Field(default_factory=SensitivityConfig)

    _path: Path | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _check_covariance_inputs(self) -> Config:
        mode = self.likelihood.measurement_covariance
        has_file = self.inputs.measurement_covariance is not None
        if mode == "full" and not has_file:
            raise ValueError(
                "likelihood.measurement_covariance is 'full' but inputs.measurement_covariance "
                "is not given; supply the covariance file"
            )
        if mode != "full" and has_file:
            raise ValueError(
                f"inputs.measurement_covariance is given but likelihood.measurement_covariance is "
                f"{mode!r}; set it to 'full' to use the file, or remove the file entry"
            )
        noise = self.emulator.settings.training_noise
        has_correlation = self.inputs.simulation_correlation is not None
        has_replicates = self.inputs.simulation_replicates is not None
        correlated = noise in ("correlated_standard_errors", "design_correlated_standard_errors")
        if has_replicates and noise != "design_correlated_standard_errors":
            raise ValueError(
                f"inputs.simulation_replicates is given but emulator.settings.training_noise is {noise!r}; "
                "replicates are supported for 'design_correlated_standard_errors' only"
            )
        if self.inputs.simulation_banks is not None and noise != "design_correlated_standard_errors":
            raise ValueError(
                f"inputs.simulation_banks is given but emulator.settings.training_noise is {noise!r}; "
                "per-bank values are used only with 'design_correlated_standard_errors'"
            )
        if has_replicates and has_correlation:
            raise ValueError(
                "give either inputs.simulation_correlation (a noise factor) or inputs.simulation_replicates "
                "(replicates from which BPK estimates it), not both"
            )
        if correlated and not (has_correlation or has_replicates):
            raise ValueError(
                f"emulator.settings.training_noise is {noise!r} but "
                "inputs.simulation_correlation is not given; supply the correlation file"
                + (" (or inputs.simulation_replicates)" if noise == "design_correlated_standard_errors" else "")
            )
        if not correlated and has_correlation:
            raise ValueError(
                f"inputs.simulation_correlation is given but emulator.settings.training_noise is {noise!r}; "
                "set it to 'correlated_standard_errors' (correlation between observables, CSV) or "
                "'design_correlated_standard_errors' (also between design points, HDF5) to use the file, "
                "or remove the file entry"
            )
        files = ("validation_design", "validation_simulations", "validation_replicates")
        given = [name for name in files if getattr(self.inputs, name) is not None]
        if self.closure.truths == "validation_points" and len(given) < len(files):
            missing = ", ".join(f"inputs.{name}" for name in files if name not in given)
            raise ValueError(f"closure.truths is 'validation_points' but {missing} is not given; supply the "
                             "validation points' design, simulations and replicates")
        if self.closure.truths != "validation_points" and given:
            raise ValueError(f"{', '.join(f'inputs.{name}' for name in given)} is given but closure.truths is "
                             f"{self.closure.truths!r}; set it to 'validation_points' to use the validation points, "
                             "or remove the file entries")
        if self.closure.truths == "validation_points" and self.closure.held_out_banks:
            raise ValueError("closure.held_out_banks applies to design-point mocks; with closure.truths "
                             "'validation_points' the mocks' noise comes from their own replicates: remove it")
        multifidelity = self.emulator.settings.multifidelity
        source_noise = [name for name in ("source_simulation_correlation", "source_simulation_replicates")
                        if getattr(self.inputs, name) is not None]
        if multifidelity is None and source_noise:
            raise ValueError(f"{', '.join(f'inputs.{n}' for n in source_noise)} is given but emulator.settings."
                             "multifidelity is not set; the source files go with multifidelity emulation only")
        if multifidelity is not None:
            if self.inputs.source_simulation_replicates is not None and noise != "design_correlated_standard_errors":
                raise ValueError(
                    f"inputs.source_simulation_replicates is given but emulator.settings.training_noise is {noise!r}; "
                    "replicates are supported for 'design_correlated_standard_errors' only"
                )
            if len(source_noise) == 2:
                raise ValueError("give either inputs.source_simulation_correlation or inputs."
                                 "source_simulation_replicates, not both")
            if correlated and not source_noise:
                raise ValueError(
                    f"emulator.settings.training_noise is {noise!r}, which both fidelities follow, but "
                    "inputs.source_simulation_correlation is not given; supply the source runs' correlation file"
                    + (" (or inputs.source_simulation_replicates)"
                       if noise == "design_correlated_standard_errors" else "")
                )
            if not correlated and self.inputs.source_simulation_correlation is not None:
                raise ValueError(
                    "inputs.source_simulation_correlation is given but emulator.settings.training_noise is "
                    f"{noise!r}; it is used with 'correlated_standard_errors' or 'design_correlated_standard_errors' "
                    "only: remove the file entry"
                )
        sources = [name for name in ("source_design", "source_simulations") if getattr(self.inputs, name) is not None]
        if multifidelity is not None and len(sources) < 2:
            missing = ", ".join(f"inputs.{n}" for n in ("source_design", "source_simulations") if n not in sources)
            raise ValueError(f"emulator.settings.multifidelity is set but {missing} is not given; supply the source "
                             "runs' design and simulations")
        if multifidelity is None and sources:
            raise ValueError(f"{', '.join(f'inputs.{n}' for n in sources)} is given but emulator.settings."
                             "multifidelity is not set; add it (for example multifidelity: {model: linear}) to use "
                             "the source runs, or remove the file entries")
        if multifidelity is None and self.validation.source_counterparts != "drop":
            raise ValueError("validation.source_counterparts applies to multifidelity emulation only; remove it")
        if multifidelity is not None and self.likelihood.emulator_inflation == "cross_validated":
            raise ValueError("likelihood.emulator_inflation 'cross_validated' is not available with multifidelity "
                             "emulation yet (decision 43, phase 3); the cross-validation still reports the factor")
        # Whatever sensitivity.enabled says: `bpk sensitivity` runs the analysis regardless.
        if (multifidelity is not None and multifidelity.model == "nonlinear"
                and self.sensitivity.emulator_draws > 0):
            raise ValueError("sensitivity.emulator_draws needs joint draws of the emulator, which the nonlinear "
                             "multifidelity model does not give: set it to 0")
        if self.likelihood.emulator_inflation == "cross_validated" and self.validation.cross_validation_folds is None:
            raise ValueError(
                "likelihood.emulator_inflation is 'cross_validated' but validation.cross_validation_folds is null; "
                "the factor is estimated from the cross-validation"
            )
        self.closure_inference_settings()  # validate the overrides now
        return self

    def closure_inference_settings(self) -> EmceeSettings:
        """inference.settings with closure.inference applied, validated."""
        overrides = self.closure.inference
        base = self.inference.settings.model_dump(exclude_unset=True)
        # An override to prior initialization cannot keep the base optimization block (it is rejected
        # with prior starts); any other override keeps it.
        if overrides.get("initialization") == "prior" and "optimization" not in overrides:
            base.pop("optimization", None)
        try:
            return EmceeSettings.model_validate({**base, **overrides})
        except ValidationError as error:
            raise ValueError(
                "closure.inference (overrides of inference.settings) is invalid:\n"
                + _format_validation_error(error)
            ) from None

    # -- paths ---------------------------------------------------------------

    @property
    def path(self) -> Path | None:
        """Absolute path of the configuration file, if loaded from disk."""
        return self._path

    @property
    def base_dir(self) -> Path:
        """Directory against which relative paths are resolved."""
        return self._path.parent if self._path is not None else Path.cwd()

    def resolve_path(self, value: str) -> Path:
        path = Path(value).expanduser()
        return path if path.is_absolute() else (self.base_dir / path).resolve()

    def input_paths(self) -> dict[str, Path]:
        """Absolute paths of all given input files, keyed by role."""
        return {
            role: self.resolve_path(value)
            for role, value in self.inputs.model_dump().items()
            if value is not None
        }

    @property
    def output_root(self) -> Path:
        return self.resolve_path(self.run.output_root)

    def resolved(self) -> dict[str, Any]:
        """Plain mapping of the configuration including every default value."""
        return self.model_dump(mode="json")


def _format_validation_error(error: ValidationError) -> str:
    lines = []
    for item in error.errors():
        location = ".".join(str(part) for part in item["loc"]) or "(top level)"
        message = item["msg"].removeprefix("Value error, ")
        if item["type"] == "extra_forbidden":
            message = "unknown key (not part of the configuration schema)"
        elif item["type"] == "literal_error":
            message += "; other values are not supported in this version"
        elif item["type"] == "missing":
            message = "required key is missing"
        lines.append(f"  {location}: {message}")
    return "\n".join(lines)


def config_from_mapping(data: Any, path: Path | None = None) -> Config:
    """Validate a configuration mapping.  Relative paths resolve against ``path``'s folder."""
    source = str(path) if path is not None else "configuration"
    if not isinstance(data, dict):
        raise ConfigError(f"{source}: expected a mapping at the top level")
    version = data.get("schema_version")
    if version != SCHEMA_VERSION:
        raise ConfigError(
            f"{source}: schema_version must be {SCHEMA_VERSION} (found {version!r})"
        )
    try:
        config = Config.model_validate(data)
    except ValidationError as error:
        raise ConfigError(f"{source} is invalid:\n{_format_validation_error(error)}") from None
    if path is not None:
        config._path = Path(path).resolve()
    return config


def load_config(path: str | Path, output_root: str | Path | None = None) -> Config:
    """Load and validate a configuration file.

    ``output_root`` overrides ``run.output_root``; a relative override is
    interpreted relative to the current working directory.
    """
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"configuration file not found: {path}")
    try:
        data = load_yaml(path)
    except yaml.YAMLError as error:
        raise ConfigError(f"{path}: cannot parse YAML: {error}") from None
    if output_root is not None and isinstance(data, dict) and isinstance(data.get("run"), dict):
        data["run"]["output_root"] = str(Path(output_root).expanduser().resolve())
    return config_from_mapping(data, path)
