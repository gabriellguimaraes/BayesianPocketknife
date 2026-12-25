"""Every name, argument and attribute of the page "Python API" of version 1.0. Runs in a copy of this folder."""

from pathlib import Path

import numpy as np

import bayesian_pocketknife as bpk

# ------------------------------------------------------------------ the commands as functions

check = bpk.check_inputs("defaults.yaml", output_root="results")
assert check.warnings and check.config and check.dataset and not Path("results").exists()
config = bpk.load_config("defaults.yaml", output_root="results")
record = bpk.run_analysis(config, progress=False)
assert isinstance(record.run_dir, Path) and record.status == "completed" and record.warnings
assert record.config and record.emulator and record.problem
assert list(record.predictive.summary_table()["observable_id"][:5]) == list(record.dataset.observable_ids)
assert {level: draws.shape for level, draws in record.predictive.draws.items()} == {
    "emulator_mean": (500, 5), "latent": (500, 5), "replicate": (500, 5)}
assert record.validation.metrics and len(record.validation.by_observable) == 5
assert len(record.validation.cross_validation) == 12
assert len(record.sensitivity.constraints) and len(record.sensitivity.responses)
assert len(record.sensitivity.sobol.indices)

longer = bpk.resume_run(record.run_dir, nsteps=1100, discard=250, progress=False, output_root="longer")
assert longer.inference.chain.shape == (1100, 16, 2) and len(longer.inference.flat_samples()) == (1100 - 250) * 16
sensitivity = bpk.run_sensitivity(config=None, run_dir=record.run_dir, output_root="results", exact=False)
assert len(sensitivity.sensitivity.constraints)
study = bpk.run_closure("exact_runs.yaml", output_root="results", mocks=2, jobs=1)
assert len(study.mocks) == 2 and study.calibration["n_mocks"] == 2
comparison = bpk.run_comparison("exact_runs.yaml", output_root="results")
assert {"emulator", "error", "stated_error", "factor_needed"} <= set(comparison.comparison.table.columns)

# ------------------------------------------------------------------ errors

assert issubclass(bpk.ConfigError, bpk.PocketknifeError) and issubclass(bpk.InputError, bpk.PocketknifeError)
assert issubclass(bpk.PocketknifeWarning, UserWarning) and issubclass(bpk.RunInterrupted, KeyboardInterrupt)
for function, error in ((bpk.run_analysis, bpk.SamplerCheckError), (bpk.run_closure, bpk.CalibrationCheckError)):
    assert issubclass(error, bpk.PocketknifeError)
    try:
        function("too_short.yaml", output_root="results")
    except error:
        pass
    else:
        raise AssertionError(f"{function.__name__} raised no {error.__name__}")

# ------------------------------------------------------------------ step by step

data = bpk.load_dataset(config)
assert data.parameter_names == ("theta_1", "theta_2") and len(data.parameters) == 2
assert len(data.design_ids) == 12 and data.design.shape == (12, 2) and data.simulations.shape == (12, 5)
assert data.truth is None and data.scale_powers == {} and data.simulation_noise_factor is None
scaled = bpk.load_dataset(bpk.load_config("exact_runs.yaml"))
assert scaled.truth == {"theta_1": 0.35, "theta_2": 1.2, "norm": 1.03} and scaled.design.shape == (12, 2)
assert list(scaled.scale_powers) == ["norm"] and list(scaled.scale_powers["norm"]) == [1, 1, 1, 1, 2]
training = data.training_data()
settings = config.emulator.settings
validation = bpk.validate_holdout(training, settings, fraction=0.2, split_seed=1, fit_seed=2,
                                  measurement_cov=data.measurement_cov)
assert validation.metrics["marginal"]["rms_z"] > 0
scale = bpk.output_scale_for(settings, data.measurement_cov)
emulator = bpk.make_emulator(settings, seed=3).fit(training, scale)
prediction = emulator.predict([[0.3, 1.0], [0.4, 1.1]])
assert prediction.mean.shape == (2, 5) and prediction.cov.shape == (2, 5, 5)
assert tuple(prediction.observable_ids) == tuple(data.observable_ids) and emulator.metadata()
emulator.save("my_emulator")
np.testing.assert_allclose(bpk.load_emulator("my_emulator").predict([[0.3, 1.0]]).mean, prediction.mean[:1])

prior = bpk.Prior.from_parameters(data.parameters)
problem = bpk.Problem(prior, emulator, data.measurement, data.measurement_cov, emulator_uncertainty=True,
                      emulator_inflation=1.2, scale_powers=data.scale_powers, observable_ids=data.observable_ids)
at = problem.predict([[0.3, 1.0]])
np.testing.assert_allclose(at.cov, 1.2 * prediction.cov[:1])
np.testing.assert_allclose(problem.log_likelihood([[0.3, 1.0]]),
                           bpk.gaussian_loglike(data.measurement, at.mean, at.cov + data.measurement_cov))
np.testing.assert_allclose(problem.log_posterior([[0.3, 1.0]]), problem.log_likelihood([[0.3, 1.0]]) - np.log(2.0))
result = bpk.run_emcee(problem, nwalkers=12, nsteps=600, discard=100, init_seed=4, sampler_seed=5, thin=2,
                       backend_path="chain.h5", progress=False, initialization="optimized",
                       moves=[("de", 0.8), ("stretch", 0.2)])
assert Path("chain.h5").exists()
predictive = bpk.posterior_predictive(problem, result.flat_samples(), 50, np.random.default_rng(6), data.observable_ids)
assert list(predictive.summary_table()["level"].unique()) == ["emulator_mean", "latent", "replicate"]

# ------------------------------------------------------------------ posterior samples

for samples in (result, record.inference):
    assert isinstance(samples, bpk.SamplerResult)
    draws = samples.flat_samples()
    assert draws.shape[1] == 2 and samples.flat_log_prob().shape == draws.shape[:1]
    assert {"theta_1", "theta_2", "log_prob"} <= set(samples.samples_table().columns)
    table = samples.summary_table(truth={"theta_1": 0.35, "theta_2": 1.2})
    np.testing.assert_allclose(table["mean"], draws.mean(axis=0))
    assert tuple(samples.parameter_names) == ("theta_1", "theta_2") and samples.settings
    assert isinstance(samples.diagnostics["flags"], list) and samples.diagnostics["effective_sample_size"]
    assert samples.chain.shape[1:] == (*samples.log_prob.shape[1:], 2)  # emcee's: step, walker, parameter
    assert len(samples.acceptance_fraction) == samples.chain.shape[1]


# ------------------------------------------------------------------ a model and a prior of one's own

class Line:
    """y = a + b x at three values of x."""

    def predict(self, points):
        points = np.atleast_2d(points)
        return bpk.Prediction(mean=points @ np.array([[1.0, 1.0, 1.0], [0.0, 1.0, 2.0]]),
                              cov=np.zeros((len(points), 3, 3)), observable_ids=("y0", "y1", "y2"))


prior = bpk.Prior(["a", "b", "c"], [bpk.Distribution("uniform", lower=-1, upper=1),
                                    bpk.Distribution("normal", {"mean": 0.5, "sd": 0.2}),
                                    bpk.Distribution("lognormal", {"median": 1.0, "sigma": 0.1}, lower=0.5, upper=2)])
assert np.isfinite(prior.log_prob([[0.0, 0.5, 1.0]])).all()
prior = bpk.Prior(["a", "b"], [bpk.Distribution("uniform", lower=-1, upper=1),
                               bpk.Distribution("normal", {"mean": 0.5, "sd": 0.2})])
problem = bpk.Problem(prior, Line(), data=np.array([0.1, 0.6, 1.2]), measurement_cov=0.01 * np.eye(3))
result = bpk.run_emcee(problem, nwalkers=16, nsteps=1500, discard=300, init_seed=1, sampler_seed=2)
weight = np.array([[1.0, 1.0, 1.0], [0.0, 1.0, 2.0]]) / 0.01
precision = weight @ np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]) + np.diag([0.0, 25.0])
exact = np.linalg.solve(precision, weight @ np.array([0.1, 0.6, 1.2]) + np.array([0.0, 12.5]))
np.testing.assert_allclose(result.flat_samples().mean(axis=0), exact, atol=0.03)

# ------------------------------------------------------------------ noise shared between design points

config = bpk.load_config("shared_noise_factor.yaml")
data = bpk.load_dataset(config)
emulator = bpk.make_emulator(config.emulator.settings, seed=7).fit(data.training_data())
shared = emulator.predict(data.design[:2], noise_factor=data.simulation_noise_factor[:2])
noise_free = emulator.predict(data.design[:2])
assert (np.einsum("pll->pl", shared.cov) < np.einsum("pll->pl", noise_free.cov)).all()
