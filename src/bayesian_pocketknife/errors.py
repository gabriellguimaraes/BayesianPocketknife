"""Exception and warning types.

Errors are raised for inputs or configurations that are invalid or unsupported;
they carry an actionable message and are never silently ignored.
"""


class PocketknifeError(Exception):
    """Base class for errors raised by BayesianPocketknife."""


class ConfigError(PocketknifeError):
    """The configuration file is invalid or requests an unsupported option."""


class InputError(PocketknifeError):
    """An input data file is invalid or inconsistent with the other inputs."""


class PocketknifeWarning(UserWarning):
    """A condition that does not stop the analysis but must be reported."""


class SamplerCheckError(PocketknifeError):
    """The sampler diagnostics raised flags and ``inference.settings.on_diagnostic_flags`` is ``fail``."""


class CalibrationCheckError(PocketknifeError):
    """A closure study found miscalibrated posteriors and ``closure.on_diagnostic_flags`` is ``fail``."""
