"""BayesianPocketknife: a small toolkit for emulator-based Bayesian inference.

Typical Python use::

    import bayesian_pocketknife as bpk

    record = bpk.run_analysis("config.yaml")          # full analysis into a run directory
    record = bpk.resume_run(record.run_dir, nsteps=8000)  # its chain continued, in a new run directory

    config = bpk.load_config("config.yaml")           # or step by step
    data = bpk.load_dataset(config)
    settings = config.emulator.settings
    emulator = bpk.make_emulator(settings, seed=1).fit(  # multifidelity too
        data.training_data(), bpk.output_scale_for(settings, data.measurement_cov))
    problem = bpk.Problem(bpk.Prior.from_parameters(data.parameters), emulator,
                          data.measurement, data.measurement_cov, observable_ids=data.observable_ids)
    result = bpk.run_emcee(problem, nwalkers=32, nsteps=2000, discard=500, init_seed=1, sampler_seed=2)
"""

__version__ = "0.13.0"

from .backends import GPyEmulator, SurmiseEmulator
from .closure import ClosureRecord, run_closure
from .comparison import EmulatorComparison, run_comparison
from .config import Config, load_config
from .sensitivity import SensitivityResult, run_sensitivity
from .data import Dataset, Parameter, TrainingData, load_dataset
from .emulator import PCAGPEmulator, Prediction, output_scale_for
from .errors import (
    CalibrationCheckError,
    ConfigError,
    InputError,
    PocketknifeError,
    PocketknifeWarning,
    RunInterrupted,
    SamplerCheckError,
)
from .inference import EmceeResult, SamplerResult, run_emcee
from .likelihood import Problem, gaussian_loglike
from .multifidelity import EmukitMultiFidelityEmulator, MultiFidelityEmulator, load_emulator, make_emulator
from .priors import Distribution, Prior, UniformPrior
from .predictive import PosteriorPredictive, posterior_predictive
from .runner import RunRecord, check_inputs, resume_run, run_analysis
from .validation import ValidationResult, design_coverage, holdout_split, validate_holdout

__all__ = [
    "CalibrationCheckError",
    "ClosureRecord",
    "Config",
    "SensitivityResult",
    "ConfigError",
    "Dataset",
    "EmceeResult",
    "EmukitMultiFidelityEmulator",
    "EmulatorComparison",
    "GPyEmulator",
    "InputError",
    "MultiFidelityEmulator",
    "PCAGPEmulator",
    "Parameter",
    "PocketknifeError",
    "PocketknifeWarning",
    "PosteriorPredictive",
    "Prediction",
    "Problem",
    "RunRecord",
    "SurmiseEmulator",
    "RunInterrupted",
    "SamplerCheckError",
    "SamplerResult",
    "TrainingData",
    "UniformPrior",
    "Prior",
    "Distribution",
    "ValidationResult",
    "check_inputs",
    "design_coverage",
    "gaussian_loglike",
    "output_scale_for",
    "holdout_split",
    "load_config",
    "load_dataset",
    "load_emulator",
    "make_emulator",
    "posterior_predictive",
    "resume_run",
    "run_analysis",
    "run_closure",
    "run_comparison",
    "run_sensitivity",
    "run_emcee",
    "validate_holdout",
]
