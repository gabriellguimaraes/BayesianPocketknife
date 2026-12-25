"""Analysis configuration: schema, validation, defaults and path resolution.

Every section forbids unknown keys and every option that has only one
supported value is still spelled out, so that an unsupported choice fails with
a clear message instead of being ignored.  ``Config.resolved()`` returns the
full configuration including all defaults; it is saved with every run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, Union

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    PrivateAttr,
    Tag,
    ValidationError,
    model_validator,
)

from ._yaml import load_yaml
from .errors import ConfigError

SCHEMA_VERSION = 1

NonNegInt = Annotated[int, Field(ge=0)]
PosInt = Annotated[int, Field(ge=1)]


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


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
    #: (emulator.settings.multifidelity): their parameters (the columns of design.csv, their own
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
    """Multifidelity emulation: source runs (inputs.source_*) help emulate the target."""

    #: linear: autoregressive co-kriging per PCA component, target(x) = rho source(x) + delta(x)
    #: (Kennedy and O'Hagan).  nonlinear: target(x) = g(x, source(x)) (NARGP, Perdikaris et al. 2017;
    #: implementation emukit only).
    model: Literal["linear", "nonlinear"] = "linear"
    #: builtin: BPK's own kernel on scikit-learn (every training-noise mode).  emukit: Emukit's models
    #: (optional dependency, pip install 'emukit[gpy]'; deterministic training data only).
    implementation: Literal["builtin", "emukit"] = "builtin"
    #: Values of the source over which a prediction of the nonlinear model is averaged (Emukit's n_samples).
    samples: Annotated[int, Field(ge=10)] = 100

    @model_validator(mode="after")
    def _check_model(self) -> MultiFidelitySettings:
        if self.model == "nonlinear" and self.implementation != "emukit":
            raise ValueError("the nonlinear multifidelity model is Emukit's: set implementation: emukit")
        # Defaults are tolerated: saved settings and resolved configurations hold every field.
        if self.samples != type(self).model_fields["samples"].default and self.model != "nonlinear":
            raise ValueError("samples applies to the nonlinear model only; remove it")
        return self


#: Walkers of the chain that samples a component's hyperparameters, at least (:mod:`.averaging`).
AVERAGING_WALKERS = 32


class AveragingSettings(_Section):
    """How ``hyperparameters: averaged`` averages each GP over its hyperparameters."""

    #: Prior on the length scales (inputs scaled to the unit box) and the signal variance.
    #: saas: sparse axis-aligned subspaces (Eriksson and Jankowiak 2021): each parameter is taken as irrelevant to a
    #: component unless the runs show otherwise.  weak: ln(length scale) ~ N(ln 2, 1), every parameter alike.
    prior: Literal["saas", "weak"] = "saas"
    #: Posterior draws of the hyperparameters averaged in every prediction, whose cost grows with them; at most the
    #: samples that the chain keeps.
    draws: Annotated[int, Field(ge=8)] = 32
    #: emcee steps of each component's chain (32 walkers, more from 14 parameters, or 6 with source runs; the first
    #: third is discarded).
    steps: Annotated[int, Field(ge=300)] = 1000

    @model_validator(mode="after")
    def _check_draws(self) -> AveragingSettings:
        kept = (self.steps - self.steps // 3) * AVERAGING_WALKERS
        if self.draws > kept:
            raise ValueError(f"draws ({self.draws}) cannot exceed the {kept} samples that a chain of {self.steps} "
                             "steps keeps")
        return self


class PCAGPSettings(_Section):
    #: The library that fits and predicts (emulator.backend).
    backend: ClassVar[str] = "sklearn"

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
    #: optimized: each GP's hyperparameters are the single best fit (maximum marginal likelihood).
    #: averaged: predictions average over their posterior, so that their uncertainty widens the emulator's
    #: (see averaging); for few runs, whose best fit is overconfident.
    hyperparameters: Literal["optimized", "averaged"] = "optimized"
    #: With hyperparameters: averaged only (None then means the defaults).
    averaging: AveragingSettings | None = None
    #: Multifidelity emulation with source runs (inputs.source_design, inputs.source_simulations); None: the
    #: design's runs only.
    multifidelity: MultiFidelitySettings | None = None

    @property
    def min_components(self) -> int:
        """The fewest PCA components the fit may use (for the checks that a split leaves enough runs)."""
        return self.pca_components

    @model_validator(mode="after")
    def _check_averaging(self) -> PCAGPSettings:
        if self.hyperparameters == "averaged":
            if self.multifidelity is not None and self.multifidelity.implementation != "builtin":
                raise ValueError("hyperparameters: averaged goes with multifidelity implementation builtin (its linear "
                                 "model) only: Emukit's models are best fits; use hyperparameters: optimized")
            if "optimizer_restarts" in self.model_fields_set and self.optimizer_restarts != type(
                    self).model_fields["optimizer_restarts"].default:
                raise ValueError("optimizer_restarts applies to hyperparameters: optimized only; remove it")
        elif self.averaging is not None:
            raise ValueError("averaging is given but hyperparameters is 'optimized'; set hyperparameters: averaged to "
                             "use it, or remove it")
        return self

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


class GPySettings(PCAGPSettings):
    """``emulator.backend: gpy``: BPK's emulator with GPy's GPs in place of scikit-learn's (a cross-check)."""

    backend: ClassVar[str] = "gpy"

    @model_validator(mode="after")
    def _check_gpy(self) -> GPySettings:
        if self.hyperparameters != "optimized":
            raise ValueError("backend gpy fits optimized hyperparameters only; hyperparameters: averaged goes with "
                             "backend sklearn")
        if self.multifidelity is not None:
            raise ValueError("multifidelity goes with backend sklearn (its implementation: emukit uses GPy)")
        return self


class SurmiseSettings(PCAGPSettings):
    """``emulator.backend: surmise``: an emulator of the BAND collaboration's surmise, with its own PCA and fit."""

    backend: ClassVar[str] = "surmise"

    #: PCSK: principal components with stochastic kriging, which uses every run's standard errors.
    #: PCGP: principal component GPs (Higdon et al. 2008), which has no input for them.
    method: Literal["PCSK", "PCGP"]
    #: auto: surmise's own choice (PCGP always chooses itself).
    pca_components: PosInt | Literal["auto"] = "auto"
    #: training_residual: the covariance of the components left out, from the training residuals, as with the other
    #: back ends.  library: what surmise includes itself: a variance per observable (PCGP), or nothing (PCSK).
    truncation_error: Literal["training_residual", "library"] = "training_residual"
    #: PCGP with noisy runs (training_noise other than deterministic): fit them as if they were exact.
    ignore_training_noise: bool = False

    @property
    def min_components(self) -> int:
        return 1 if self.pca_components == "auto" else self.pca_components

    @model_validator(mode="after")
    def _check_surmise(self) -> SurmiseSettings:
        # Defaults are tolerated: saved settings and resolved configurations hold every field.
        for name in ("output_scaling", "optimizer_restarts", "jitter", "hyperparameters", "averaging", "multifidelity"):
            if getattr(self, name) != PCAGPSettings.model_fields[name].default:
                raise ValueError(f"{name} is not an option of backend surmise, which scales, fits and predicts its own "
                                 "way; remove it")
        noisy = self.training_noise != "deterministic"
        if self.method == "PCSK":
            if not noisy:
                raise ValueError("method PCSK needs the runs' standard errors (training_noise other than "
                                 "deterministic); use method PCGP for exact runs")
            if self.ignore_training_noise:
                raise ValueError("ignore_training_noise applies to method PCGP only; PCSK uses the noise")
        else:
            if self.pca_components != "auto":
                raise ValueError("method PCGP chooses the number of components itself: set pca_components: auto")
            if noisy and not self.ignore_training_noise:
                raise ValueError(f"training_noise is {self.training_noise!r}, but method PCGP has no input for the runs' "
                                 "noise; use method PCSK, or set ignore_training_noise: true to fit the noisy runs as "
                                 "if they were exact")
            if self.ignore_training_noise and not noisy:
                raise ValueError("ignore_training_noise is set but training_noise is 'deterministic'; remove it")
        return self


class EmulatorConfig(_Section):
    backend: Literal["sklearn"] = "sklearn"
    method: Literal["pca_gp"] = "pca_gp"
    settings: PCAGPSettings


class GPyEmulatorConfig(_Section):
    backend: Literal["gpy"]
    method: Literal["pca_gp"] = "pca_gp"
    settings: GPySettings


class SurmiseEmulatorConfig(_Section):
    backend: Literal["surmise"]
    method: Literal["pca_gp"] = "pca_gp"
    settings: SurmiseSettings


SETTINGS_CLASSES = {cls.backend: cls for cls in (PCAGPSettings, GPySettings, SurmiseSettings)}


def _backend_of(emulator: Any) -> str:
    return emulator.get("backend", "sklearn") if isinstance(emulator, dict) else getattr(emulator, "backend", "sklearn")


AnyEmulatorConfig = Annotated[
    Union[Annotated[EmulatorConfig, Tag("sklearn")], Annotated[GPyEmulatorConfig, Tag("gpy")],
          Annotated[SurmiseEmulatorConfig, Tag("surmise")]],
    Discriminator(_backend_of)]


class ComparedEmulator(_Section):
    """One emulator of ``bpk compare-emulators``."""

    name: Annotated[str, Field(min_length=1, max_length=60)]
    #: None: emulator.backend.
    backend: Literal["sklearn", "gpy", "surmise"] | None = None
    #: Changes to emulator.settings.  With another backend than emulator.backend, only training_noise carries over
    #: (and between sklearn and gpy: pca_components, output_scaling, jitter, optimizer_restarts); with another
    #: surmise method, all but pca_components and ignore_training_noise.
    settings: dict[str, Any] = Field(default_factory=dict)


class ComparisonConfig(_Section):
    #: The emulators to compare; None: a standard list of what the data and the installed libraries support.
    emulators: Annotated[list[ComparedEmulator], Field(min_length=1)] | None = None

    @model_validator(mode="after")
    def _check_names(self) -> ComparisonConfig:
        names = [e.name for e in self.emulators or []]
        if len(set(names)) < len(names):
            raise ValueError("the names of the compared emulators must differ")
        return self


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
    #: Factor on the emulator covariance in the likelihood: "none" (1), a number >= 1, or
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
    #: Candidates refined by bounded L-BFGS-B: the best of those that are better than their nearest neighbours.
    starts: PosInt = 16
    #: Log-posterior window (nats): optima this close to the best one seed walkers, and every walker
    #: starts within this distance of the best log posterior.
    window: Annotated[float, Field(gt=0.0)] = 20.0
    #: Standard deviation of the initial ball, as a fraction of each prior width; halved until enough
    #: walkers fall inside the window.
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
    initialization: Literal["prior", "optimized"] = "optimized"
    optimization: OptimizationSettings | None = None
    on_diagnostic_flags: Literal["warn", "fail"] = "warn"
    #: Proposal mixture; the default is differential evolution alone.
    moves: Annotated[list[MoveSettings], Field(min_length=1)] = Field(
        default_factory=lambda: [MoveSettings(type="de")]
    )

    @model_validator(mode="after")
    def _check_budget(self) -> EmceeSettings:
        if self.discard >= self.nsteps:
            raise ValueError(f"discard ({self.discard}) must be smaller than nsteps ({self.nsteps})")
        if self.thin > self.nsteps - self.discard:
            raise ValueError(f"thin ({self.thin}) is larger than the {self.nsteps - self.discard} steps kept after "
                             "discard")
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
    With multifidelity emulation the design points are the target runs."""

    #: design_points: held-out design points, each emulated without its fold.  validation_points: the
    #: points of inputs.validation_*, simulated apart from the design, emulated by the full-design
    #: emulator, which is also checked jointly at all of them.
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
    posterior_draws: Annotated[int, Field(ge=2)] = 500


class SensitivityConfig(_Section):
    """Sensitivity analysis: Sobol indices (SALib) and observable constraints."""

    #: Run the analysis as a stage of `bpk run` (posterior-based constraints).
    enabled: bool = True
    #: Sobol base sample size N (a power of 2); SALib evaluates N (D + 2) points, or
    #: N (2 D + 2) with second-order indices.  With fewer than 32 the bootstrap intervals are too narrow.
    samples: Annotated[int, Field(ge=32)] = 4096
    second_order: bool = False
    #: Bootstrap resamples for the confidence intervals of the indices.
    bootstrap: Annotated[int, Field(ge=10)] = 200
    #: Emulator function draws for emulator-uncertainty bands of the indices (0: off; at least 2), each
    #: analysed with base sample size draw_samples.
    emulator_draws: NonNegInt = 0
    draw_samples: Annotated[int, Field(ge=32)] = 256
    #: fast: linearized (Fisher-information) constraints; exact: one MCMC per left-out
    #: observable group; both.
    constraints: Literal["fast", "exact", "both"] = "fast"
    #: Parameter points (posterior or prior draws) over which the linearized posterior variances are averaged.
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

    @model_validator(mode="after")
    def _check_draws(self) -> SensitivityConfig:
        if self.emulator_draws == 1:
            raise ValueError("emulator_draws must be 0 (no uncertainty bands) or at least 2: one draw gives no band")
        return self


class Config(_Section):
    schema_version: Literal[1]
    run: RunConfig
    inputs: InputsConfig
    emulator: AnyEmulatorConfig
    validation: ValidationConfig
    likelihood: LikelihoodConfig
    inference: InferenceConfig
    predictions: PredictionsConfig = Field(default_factory=PredictionsConfig)
    closure: ClosureConfig = Field(default_factory=ClosureConfig)
    sensitivity: SensitivityConfig = Field(default_factory=SensitivityConfig)
    comparison: ComparisonConfig = Field(default_factory=ComparisonConfig)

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
        # Whatever sensitivity.enabled says: `bpk sensitivity` runs the analysis regardless.
        if (multifidelity is not None and multifidelity.model == "nonlinear"
                and self.sensitivity.emulator_draws > 0):
            raise ValueError("sensitivity.emulator_draws needs joint draws of the emulator, which the nonlinear "
                             "multifidelity model does not give: set it to 0")
        if self.emulator.backend == "surmise" and self.sensitivity.emulator_draws > 0:
            raise ValueError("sensitivity.emulator_draws needs joint draws of the emulator, which backend surmise does "
                             "not give: set it to 0")
        for entry in self.comparison.emulators or []:
            try:
                self.compared_settings(entry)
            except ValueError as error:
                raise ValueError(f"comparison.emulators, {entry.name!r}: {error}") from None
        if self.likelihood.emulator_inflation == "cross_validated" and self.validation.cross_validation_folds is None:
            raise ValueError(
                "likelihood.emulator_inflation is 'cross_validated' but validation.cross_validation_folds is null; "
                "the factor is estimated from the cross-validation"
            )
        self.closure_inference_settings()  # validate the overrides now
        return self

    def compared_settings(self, entry: ComparedEmulator) -> PCAGPSettings:
        """The settings of a compared emulator: ``entry``'s changes applied to emulator.settings, ``averaging`` key by
        key and ``multifidelity`` as a whole (ValueError if they do not fit together)."""
        base = self.emulator.settings.model_dump(exclude_unset=True)
        backend = entry.backend or self.emulator.backend
        if backend != self.emulator.backend:
            carried = ("training_noise",) if backend == "surmise" else (
                "training_noise", "pca_components", "output_scaling", "jitter", "optimizer_restarts")
            base = {name: base[name] for name in carried if name in base and base[name] != "auto"}
        elif backend == "surmise" and entry.settings.get("method", base["method"]) != base["method"]:
            for name in ("pca_components", "ignore_training_noise"):  # each fits one of the methods only
                base.pop(name, None)
        if entry.settings.get("hyperparameters") == "optimized":
            base.pop("averaging", None)
        elif entry.settings.get("hyperparameters") == "averaged":
            base.pop("optimizer_restarts", None)
        try:
            return SETTINGS_CLASSES[backend].model_validate(_changed(base, entry.settings, "averaging"))
        except ValidationError as error:
            raise ValueError("; ".join(line.strip().removeprefix("(top level): ")
                                       for line in _format_validation_error(error).splitlines())) from None

    def closure_inference_settings(self) -> EmceeSettings:
        """inference.settings with closure.inference applied (``optimization`` key by key), validated."""
        overrides = self.closure.inference
        if "on_diagnostic_flags" in overrides:
            raise ValueError("closure.inference.on_diagnostic_flags would have no effect: the sampler flags of the mock "
                             "analyses are counted in the study's report. To make a study with calibration flags fail, "
                             "set closure.on_diagnostic_flags")
        base = self.inference.settings.model_dump(exclude_unset=True)
        # An override to prior initialization cannot keep the base optimization block (it is rejected
        # with prior starts); any other override keeps it.
        if overrides.get("initialization") == "prior" and "optimization" not in overrides:
            base.pop("optimization", None)
        try:
            return EmceeSettings.model_validate(_changed(base, overrides, "optimization"))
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


def _changed(settings: dict[str, Any], changes: dict[str, Any], section: str) -> dict[str, Any]:
    """``settings`` with ``changes`` in their place; of the nested ``section`` only the keys that are given."""
    changed = {**settings, **changes}
    if isinstance(settings.get(section), dict) and isinstance(changes.get(section), dict):
        changed[section] = {**settings[section], **changes[section]}
    return changed


def _format_validation_error(error: ValidationError) -> str:
    lines = []
    for item in error.errors():
        loc = item["loc"]
        if len(loc) > 1 and loc[0] == "emulator" and loc[1] in SETTINGS_CLASSES:
            loc = (loc[0], *loc[2:])  # pydantic names the schema chosen by emulator.backend: not a key of the file
        location = ".".join(str(part) for part in loc) or "(top level)"
        message = item["msg"].removeprefix("Value error, ")
        if item["type"] == "extra_forbidden":
            message = "unknown key (not part of the configuration schema)"
        elif item["type"] == "literal_error":
            message += "; other values are not supported in this version"
        elif item["type"] in ("union_tag_invalid", "union_tag_not_found"):
            location += ".backend"
            message = f"Input should be one of {list(SETTINGS_CLASSES)}; other values are not supported in this version"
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
    except OSError as error:
        raise ConfigError(f"cannot read the configuration file: {error}") from None
    if output_root is not None and isinstance(data, dict) and isinstance(data.get("run"), dict):
        data["run"]["output_root"] = str(Path(output_root).expanduser().resolve())
    return config_from_mapping(data, path)
