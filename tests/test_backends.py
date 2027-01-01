"""Averaged hyperparameters, the GPy and surmise back ends, and `bpk compare-emulators`."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern

import bayesian_pocketknife as bpk
from bayesian_pocketknife import averaging, backends
from bayesian_pocketknife.config import (
    AveragingSettings,
    GPySettings,
    PCAGPSettings,
    SurmiseSettings,
    config_from_mapping,
)
from bayesian_pocketknife.data import TrainingData
from bayesian_pocketknife.errors import ConfigError, PocketknifeError, PocketknifeWarning

from .conftest import EXAMPLE, edit_yaml

SHORT = {"draws": 16, "steps": 400}
NOISY = "independent_standard_errors"


def _function(X):
    a, b, c = X.T
    return np.column_stack([np.sin(3 * a) + 0.2 * b, a * b, np.exp(-a) + 0.1 * c, b**2 + a, np.cos(2 * a + b),
                            a - 0.3 * b])


def _runs(n=24, se=0.0, corr=None, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (n, 3))
    Y = _function(X)
    m = Y.shape[1]
    if se:
        R = np.eye(m) if corr is None else corr
        Y = Y + se * rng.standard_normal((n, m)) @ np.linalg.cholesky(R).T
    return TrainingData(design_ids=tuple(f"d{i:02d}" for i in range(n)), parameter_names=("a", "b", "c"),
                        observable_ids=tuple(f"o{j}" for j in range(m)), design=X, outputs=Y,
                        output_se=np.full((n, m), se) if se else None, output_corr=corr)


def _averaged(prior="saas", **settings):
    return PCAGPSettings(pca_components=3, hyperparameters="averaged",
                         averaging=AveragingSettings(prior=prior, **SHORT), **settings)


def _noise(se):
    return {"training_noise": "independent_standard_errors"} if se else {}


# --------------------------------------------------------------------------- averaging


def test_averaging_is_off_by_default_and_saas_is_its_default_prior():
    assert PCAGPSettings(pca_components=2).hyperparameters == "optimized"
    assert AveragingSettings().prior == "saas"


@pytest.mark.parametrize("noise", [1e-6, 0.03])
def test_one_draw_is_the_gp_with_that_kernel(noise):
    """Against scikit-learn's GP with the same kernel plus the constant that integrates the mean out."""
    rng = np.random.default_rng(1)
    X, Xs = rng.uniform(0, 1, (15, 3)), rng.uniform(0, 1, (7, 3))
    y = np.sin(4 * X[:, 0]) + X[:, 1]
    theta = np.log([[1.7, 0.4, 0.9, 3.0]])
    kernel = ConstantKernel(1.7) * Matern([0.4, 0.9, 3.0], nu=2.5) + ConstantKernel(averaging.MEAN_VARIANCE)
    reference = GaussianProcessRegressor(kernel, alpha=noise, optimizer=None).fit(X, y)
    gp = averaging.AveragedGP(X, y, np.full(15, noise), theta, 0.5, 2.0)
    mean, cov = reference.predict(Xs, return_cov=True)
    got_mean, got_cov = gp.predict(Xs, return_cov=True)
    np.testing.assert_allclose(got_mean, 0.5 + 2 * mean, rtol=1e-6)
    np.testing.assert_allclose(got_cov, 4 * cov, atol=1e-7)
    np.testing.assert_allclose(gp.predict(Xs, return_std=True)[1], np.sqrt(np.diag(got_cov)), rtol=1e-4)
    np.testing.assert_allclose(gp.predict(Xs), got_mean, rtol=1e-10)


def test_the_likelihood_is_the_marginal_likelihood():
    rng = np.random.default_rng(2)
    X = rng.uniform(0, 1, (12, 2))
    y = rng.standard_normal(12)
    values = []
    for ell in (0.3, 2.0):
        kernel = ConstantKernel(1.4) * Matern([ell, 0.8], nu=2.5) + ConstantKernel(averaging.MEAN_VARIANCE)
        reference = GaussianProcessRegressor(kernel, alpha=0.1, optimizer=None).fit(X, y)
        K = averaging.matern52(np.log([[1.4, ell, 0.8]]), (X[:, None] - X[None]) ** 2) + averaging.MEAN_VARIANCE
        K = K[0] + 0.1 * np.eye(12)
        augmented = np.block([[K, y[:, None]], [y[None, :], np.array([[1e4]])]])[None]
        values.append((reference.log_marginal_likelihood_value_, averaging._log_likelihoods(augmented, 12)[0]))
    (a, b), (c, d) = values
    assert a - c == pytest.approx(b - d, rel=1e-8)
    assert a - b == pytest.approx(-6 * np.log(2 * np.pi))


@pytest.mark.parametrize("prior", ["saas", "weak"])
def test_priors_have_the_documented_form(prior):
    """The log prior's differences against the densities written out (in the logs of the parameters)."""
    from scipy import stats

    rng = np.random.default_rng(3)
    q = rng.normal(0, 1, (5, 4 if prior == "saas" else 3))
    log_theta, got = averaging.PRIORS[prior](q)
    if prior == "saas":
        s2, rho, t2 = np.exp(q[:, 0]), np.exp(q[:, 1:-1]), np.exp(q[:, -1])
        expected = (stats.gamma(2, scale=1 / 0.15).logpdf(s2) + stats.halfcauchy(scale=0.1).logpdf(t2)
                    + stats.halfcauchy.logpdf(rho).sum(1) + q.sum(1))
        np.testing.assert_allclose(np.exp(-2 * log_theta[:, 1:]), rho * t2[:, None])
    else:
        expected = stats.norm(np.log(2), 1).logpdf(q[:, 1:]).sum(1)
        np.testing.assert_allclose(log_theta, q)
    np.testing.assert_allclose(np.diff(got), np.diff(expected), rtol=1e-9)


def test_a_walker_still_stranded_is_reported():
    X = np.random.default_rng(4).uniform(0, 1, (20, 2))
    y = np.sin(3 * X[:, 0])
    y = (y - y.mean()) / y.std()
    noise = np.full(20, 1e-6)
    draws, chain = averaging.sample_hyperparameters(X, y, noise, AveragingSettings(prior="weak", **SHORT), 1)
    gp = averaging.AveragedGP(X, y, noise, draws, 0, 1)
    assert not averaging.describe(gp, chain, 0, 1, ("a", "b"))["warnings"]
    [message] = averaging.describe(gp, {**chain, "stranded_walkers": 2}, 0, 1, ("a", "b"))["warnings"]
    assert "2 of the 32 walkers" in message and "averaging.steps" in message


def _linear(p, n, seed):
    rng = np.random.default_rng(seed)
    X = rng.random((n, p))
    y = X @ rng.normal(size=p)
    return X, (y - y.mean()) / y.std(), np.full(n, 1e-8)


def test_a_short_chain_does_not_collapse():
    """Moving stranded walkers onto fewer than dimension + 1 others leaves the ensemble in a subspace that no move
    leaves: with one other, every draw was the same, and nothing was reported."""
    for seed in (3, 4):  # these two did
        X, y, noise = _linear(10, 80, seed)
        draws, _ = averaging.sample_hyperparameters(X, y, noise, AveragingSettings(steps=300), seed)
        assert np.linalg.matrix_rank(draws - draws.mean(axis=0), tol=1e-6) == 11
    walkers = np.random.default_rng(0).normal(size=(32, 4))
    assert averaging._span_every_direction(walkers[:5]) and not averaging._span_every_direction(walkers[:4])
    assert not averaging._span_every_direction(walkers[[0, 1, 2, 3] * 4])


def test_walkers_that_arrive_late_are_reported():
    """A quarter of this chain's samples precede the arrival at the posterior, no walker spends most of its steps
    there, and the error bars came out 3.4 times too wide."""
    X, y, noise = _linear(10, 60, 0)
    draws, chain = averaging.sample_hyperparameters(X, y, noise, AveragingSettings(steps=300, draws=64), 0)
    assert chain["stranded_walkers"] > 0
    messages = averaging.describe(averaging.AveragedGP(X, y, noise, draws, 0, 1), chain, 0, 0,
                                  [f"p{j}" for j in range(10)])["warnings"]
    assert any("after the burn-in" in message for message in messages)
    assert averaging.sample_hyperparameters(X, y, noise, AveragingSettings(steps=1500), 0)[1]["stranded_walkers"] == 0


def test_the_autocorrelation_time_skips_walkers_at_a_clipped_length_scale():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 8, 3))
    for i in range(1, 500):
        x[i] += 0.8 * x[i - 1]
    expected = averaging._autocorrelation_time(x)
    assert 5 < expected < 15
    x[:, 2, 2] = 10.0
    assert averaging._autocorrelation_time(x) == pytest.approx(expected, rel=0.3)
    x[:, 5, 0] = -3.0  # a walker that never moved is no sample at all
    assert np.isnan(averaging._autocorrelation_time(x))


def test_every_fold_of_the_smooth_example_is_free_of_stranded_walkers():
    """Noise-free smooth outputs have false optima about 100 below the best: without moving the walkers that
    start there, three of these five fits stated errors 10 to 50 times too large."""
    config = bpk.load_config(EXAMPLE / "config.yaml")
    data = bpk.load_dataset(config)
    training = data.training_data()
    base = config.emulator.settings
    from bayesian_pocketknife.validation import _fold_assignment

    fold = _fold_assignment(len(training.design_ids), 5, config.validation.seed)
    ids = np.array(training.design_ids)
    scale = bpk.output_scale_for(base, data.measurement_cov)
    moved = 0
    for k in range(5):
        train, test = training.subset(ids[fold != k].tolist()), training.design[fold == k]
        best = bpk.make_emulator(base, seed=1).fit(train, scale).predict(test)
        settings = base.model_copy(update={"hyperparameters": "averaged", "averaging": AveragingSettings(steps=600)})
        emulator = bpk.make_emulator(settings, seed=100 + k).fit(train, scale)
        chains = [g["averaging"] for g in emulator.metadata()["gaussian_processes"]]
        moved += sum(c["walkers_moved_in_burn_in"] for c in chains)
        assert not any(c["stranded_walkers"] for c in chains)
        ratio = np.sqrt(emulator.predict(test).component_var.mean(0) / best.component_var.mean(0))
        assert (ratio < 3).all()
    assert moved > 0  # otherwise this test no longer tests it


@pytest.mark.parametrize("prior", ["saas", "weak"])
@pytest.mark.parametrize("se", [0.0, 0.05])
def test_averaged_emulator_interface(prior, se, tmp_path):
    training = _runs(se=se)
    X = _runs(5, seed=9).design
    emulator = bpk.make_emulator(_averaged(prior, **_noise(se)), seed=3).fit(training)
    prediction = emulator.predict(X)
    mean, var = emulator.predict_marginal(X)
    np.testing.assert_allclose(mean, prediction.mean)
    np.testing.assert_allclose(var, np.einsum("nii->ni", prediction.cov), rtol=1e-8)
    joint = emulator.joint_covariance(X)
    i = np.arange(5)
    np.testing.assert_allclose(joint[i, :, i, :], prediction.cov, atol=1e-8)
    assert np.linalg.eigvalsh(joint.reshape(30, 30)).min() > -1e-9
    # Draws of the functions follow the mixture's moments.
    draws = emulator.sample_component_functions(X, 4000, np.random.default_rng(0))
    sd = np.sqrt(prediction.component_var)
    assert np.abs(draws.mean(0) - prediction.component_mean).max() < 0.1 * sd.max()
    np.testing.assert_allclose(draws.std(0), sd, rtol=0.15)
    assert "averaged over draws" in emulator.semantics and "point estimates" not in emulator.semantics
    again = bpk.make_emulator(_averaged(prior, **_noise(se)), seed=3).fit(training).predict(X)
    np.testing.assert_array_equal(again.cov, prediction.cov)  # seeded
    emulator.save(tmp_path / "e")
    loaded = bpk.load_emulator(tmp_path / "e")
    np.testing.assert_array_equal(loaded.predict(X).cov, prediction.cov)
    json.loads((tmp_path / "e" / "metadata.json").read_text())


def test_chunked_predictions_agree(monkeypatch):
    emulator = bpk.make_emulator(_averaged(), seed=1).fit(_runs())
    X = _runs(40, seed=5).design
    whole = emulator.predict(X).cov
    monkeypatch.setattr(averaging, "CHUNK_ELEMENTS", 16 * 24 * 3)
    # Covariances near zero are differences of larger numbers: their rounding error has the size of those.
    np.testing.assert_allclose(emulator.predict(X).cov, whole, rtol=1e-10, atol=1e-10 * np.abs(whole).max())


@pytest.mark.parametrize("prior", ["saas", "weak"])
def test_many_parameters(prior):
    """emcee needs at least twice as many walkers as the chain has dimensions: 32 stop at 15 parameters."""
    rng = np.random.default_rng(3)
    X, new = rng.uniform(0, 1, (60, 20)), rng.uniform(0, 1, (200, 20))
    f = lambda x: np.column_stack([np.sin(3 * x[:, 0]) + x[:, 1], x[:, 0] - x[:, 1] ** 2])  # noqa: E731
    training = TrainingData(design_ids=tuple(f"d{i:02d}" for i in range(60)),
                            parameter_names=tuple(f"p{j}" for j in range(20)), observable_ids=("a", "b"), design=X,
                            outputs=f(X), output_se=None, output_corr=None)
    settings = PCAGPSettings(pca_components=2, hyperparameters="averaged",
                             averaging=AveragingSettings(prior=prior, steps=3000))  # 1000 are too few with saas
    with warnings.catch_warnings():
        warnings.simplefilter("error", PocketknifeWarning)
        emulator = bpk.make_emulator(settings, seed=1).fit(training)
    chains = [g["averaging"] for g in emulator.metadata()["gaussian_processes"]]
    assert all(c["walkers"] >= 42 and c["stranded_walkers"] == 0 for c in chains)
    prediction = emulator.predict(new)
    z = (prediction.mean - f(new)) / np.sqrt(np.einsum("ijj->ij", prediction.cov))
    assert np.sqrt(np.mean(z**2)) < 1.6
    assert np.sqrt(np.mean((prediction.mean - f(new)) ** 2)) < 0.5 * f(new).std()


def test_few_runs_get_wider_error_bars():
    """What the averaging is for: with 10 runs in 3 parameters the best fit's errors are overconfident."""
    ratios = {"optimized": [], "averaged": []}
    X = np.random.default_rng(99).uniform(0.1, 0.9, (60, 3))
    for seed in range(6):
        training = _runs(10, seed=seed)
        for name, settings in (("optimized", PCAGPSettings(pca_components=3)), ("averaged", _averaged())):
            emulator = bpk.make_emulator(settings, seed=1).fit(training)
            u, v = emulator.predict_components(X)
            truth, _ = emulator.transform_outputs(_function(X))
            ratios[name].append(np.mean((truth - u) ** 2 / v))
    assert np.median(ratios["optimized"]) > 1.5 * np.median(ratios["averaged"])
    assert np.median(ratios["averaged"]) < 3


def test_a_short_chain_warns():
    settings = PCAGPSettings(pca_components=2, hyperparameters="averaged", averaging=AveragingSettings(steps=300))
    monkey = pytest.MonkeyPatch()
    monkey.setattr(averaging, "MIN_EFFECTIVE_DRAWS", 1e9)
    try:
        with pytest.warns(PocketknifeWarning, match="averaging.steps"):
            bpk.make_emulator(settings, seed=1).fit(_runs())
    finally:
        monkey.undo()


# --------------------------------------------------------------------------- settings


@pytest.mark.parametrize("cls, settings, message", [
    (PCAGPSettings, {"pca_components": 2, "averaging": {"prior": "weak"}}, "hyperparameters is 'optimized'"),
    (PCAGPSettings, {"pca_components": 2, "hyperparameters": "averaged", "optimizer_restarts": 9}, "optimizer_restarts"),
    (PCAGPSettings, {"pca_components": 2, "hyperparameters": "averaged",
                     "multifidelity": {"model": "linear", "implementation": "emukit"}}, "implementation builtin"),
    (GPySettings, {"pca_components": 2, "hyperparameters": "averaged"}, "gpy fits optimized"),
    (GPySettings, {"pca_components": 2, "multifidelity": {"model": "linear"}}, "goes with backend sklearn"),
    (SurmiseSettings, {"method": "PCSK"}, "needs the runs' standard errors"),
    (SurmiseSettings, {"method": "PCGP", "pca_components": 3}, "chooses the number of components itself"),
    (SurmiseSettings, {"method": "PCGP", "training_noise": "independent_standard_errors"}, "ignore_training_noise: true"),
    (SurmiseSettings, {"method": "PCGP", "ignore_training_noise": True}, "remove it"),
    (SurmiseSettings, {"method": "PCGP", "output_scaling": "measurement_sd"}, "output_scaling is not an option"),
])
def test_settings_that_do_not_fit_together(cls, settings, message):
    with pytest.raises(ValueError, match=message):
        cls.model_validate(settings)


def test_settings_survive_a_round_trip():
    for settings in (_averaged("weak"), GPySettings(pca_components=2), SurmiseSettings(method="PCGP")):
        assert type(settings).model_validate(settings.model_dump(mode="json")) == settings


def _mapping():
    import yaml

    return yaml.safe_load((EXAMPLE / "config.yaml").read_text())


def test_configuration_selects_the_settings_of_the_backend():
    data = _mapping()
    data["emulator"] = {"backend": "surmise", "settings": {"method": "PCGP"}}
    config = config_from_mapping(data)
    assert isinstance(config.emulator.settings, SurmiseSettings)
    assert isinstance(config_from_mapping(config.resolved()).emulator.settings, SurmiseSettings)
    data["emulator"]["settings"]["kernle"] = 1
    with pytest.raises(ConfigError, match="emulator.settings.kernle: unknown key"):
        config_from_mapping(data)
    data["emulator"] = {"backend": "botorch", "settings": {}}
    with pytest.raises(ConfigError, match="emulator.backend: .*not supported in this version"):
        config_from_mapping(data)


def test_noise_shared_between_runs_is_refused_by_the_other_libraries():
    training = _runs(se=0.05)
    n, m = training.outputs.shape
    factor = 0.05 * np.random.default_rng(0).standard_normal((n, m, 4))
    shared = TrainingData(**{**training.__dict__, "output_se": np.sqrt((factor**2).sum(-1)), "output_corr": None,
                             "output_noise_factor": factor})
    mode = {"training_noise": "design_correlated_standard_errors"}
    backends.check_backend(_averaged(**mode), shared)  # supported
    for settings, library in ((GPySettings(pca_components=2, **mode), "GPy"),
                              (SurmiseSettings(method="PCSK", **mode), "surmise")):
        pytest.importorskip(library)
        with pytest.raises(ConfigError, match="does not support training noise shared"):
            backends.check_backend(settings, shared)
        with pytest.raises(ConfigError, match="does not support training noise shared"):
            bpk.make_emulator(settings, seed=1).fit(shared)


# --------------------------------------------------------------------------- other libraries


def test_a_missing_library_is_named(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "GPy", None)
    monkeypatch.setitem(sys.modules, "surmise", None)
    with pytest.raises(PocketknifeError, match="pip install GPy"):
        bpk.make_emulator(GPySettings(pca_components=2)).fit(_runs())
    with pytest.raises(PocketknifeError, match="pip install surmise"):
        backends.check_backend(SurmiseSettings(method="PCGP"), _runs())


@pytest.mark.parametrize("se", [0.0, 0.05])
def test_gpy_agrees_with_scikit_learn(se, tmp_path):
    pytest.importorskip("GPy")
    training, X = _runs(se=se), _runs(6, seed=9).design
    reference = bpk.make_emulator(PCAGPSettings(pca_components=3, optimizer_restarts=6, **_noise(se)), seed=1).fit(training)
    emulator = bpk.make_emulator(GPySettings(pca_components=3, optimizer_restarts=6, **_noise(se)), seed=2).fit(training)
    values = [[g["log_marginal_likelihood"] for g in e.metadata()["gaussian_processes"]] for e in (reference, emulator)]
    np.testing.assert_allclose(values[0], values[1], atol=0.05)  # GPy adds 1e-8 to the diagonal
    a, b = reference.predict(X), emulator.predict(X)
    assert np.abs((a.mean - b.mean) / a.sd).max() < 0.1
    np.testing.assert_allclose(b.sd, a.sd, rtol=0.1)
    emulator.save(tmp_path / "e")
    loaded = bpk.load_emulator(tmp_path / "e")
    assert isinstance(loaded, bpk.GPyEmulator)
    np.testing.assert_array_equal(loaded.predict(X).cov, b.cov)
    assert emulator.sample_component_functions(X, 3, np.random.default_rng(0)).shape == (3, 6, 3)


def _direct_surmise(training, X, method, **args):
    import surmise

    lower, upper = training.design.min(0), training.design.max(0)
    with warnings.catch_warnings():
        surmise.set_RNG(np.random.default_rng(1))
        x = np.arange(training.outputs.shape[1], dtype=float)[:, None]
        emulator = surmise.emulator(x=x, theta=(training.design - lower) / (upper - lower), f=training.outputs.T,
                                    method=method, args=args)
        prediction = emulator.predict(x=x, theta=(X - lower) / (upper - lower))
        cov = np.array(prediction.covx())
        i = np.arange(len(x))
        cov[:, i, i] = prediction.var().T
        return prediction.mean().T, cov


@pytest.mark.parametrize("method", ["PCSK", "PCGP"])
def test_surmise_equals_surmise_called_directly(method, tmp_path):
    pytest.importorskip("surmise")
    se = 0.05 if method == "PCSK" else 0.0
    training, X = _runs(se=se), _runs(6, seed=9).design
    settings = SurmiseSettings(method=method, truncation_error="library", **_noise(se))
    with warnings.catch_warnings():
        warnings.simplefilter("error", PocketknifeWarning)  # surmise resets the filters: they must be restored
        before = list(warnings.filters)
        emulator = bpk.make_emulator(settings, seed=1).fit(training)
        assert warnings.filters == before
    prediction = emulator.predict(X)
    mean, cov = _direct_surmise(training, X, method, **({"simsd": training.output_se.T} if se else {}))
    np.testing.assert_allclose(prediction.mean, mean, rtol=1e-9)
    np.testing.assert_allclose(prediction.cov, cov, atol=1e-10 * np.abs(cov).max())
    emulator.save(tmp_path / "e")
    np.testing.assert_array_equal(bpk.load_emulator(tmp_path / "e").predict(X).cov, prediction.cov)
    single = emulator.predict(X[2])
    np.testing.assert_allclose(single.cov[0], prediction.cov[2], atol=1e-4 * np.abs(cov).max())  # batch rounding
    joint = emulator.joint_covariance(X)
    assert not joint[0, :, 1].any() and not emulator.gives_covariance_between_points
    with pytest.raises(PocketknifeError, match="no joint draws"):
        emulator.sample_component_functions(X, 2, np.random.default_rng(0))


def test_surmise_with_fewer_components_gets_the_truncation_covariance():
    pytest.importorskip("surmise")
    training, X = _runs(se=0.02), _runs(6, seed=9).design
    corr = 0.5 * np.eye(6) + 0.5
    fits = {name: bpk.make_emulator(SurmiseSettings(method="PCSK", pca_components=2, truncation_error=name,
                                                    **_noise(1)), seed=1).fit(training)
            for name in ("training_residual", "library")}
    reference = bpk.make_emulator(PCAGPSettings(pca_components=2, **_noise(1)), seed=1).fit(training)
    np.testing.assert_allclose(fits["training_residual"].truncation_cov, reference.truncation_cov, atol=1e-12)
    np.testing.assert_allclose(fits["training_residual"].predict(X).cov - fits["library"].predict(X).cov,
                               np.broadcast_to(reference.truncation_cov, (6, 6, 6)), atol=1e-12)
    correlated = _runs(se=0.02, corr=corr)
    with pytest.warns(PocketknifeWarning, match="left out of its fit"):
        bpk.make_emulator(SurmiseSettings(method="PCSK", training_noise="correlated_standard_errors"), seed=1).fit(correlated)


@pytest.mark.parametrize("emulator, library", [
    ({"settings": {"pca_components": 3, "hyperparameters": "averaged", "averaging": SHORT}}, None),
    ({"backend": "gpy", "settings": {"pca_components": 3}}, "GPy"),
    ({"backend": "surmise", "settings": {"method": "PCGP"}}, "surmise"),
])
def test_a_run_with_each_emulator(example_dir, emulator, library):
    if library:
        pytest.importorskip(library)

    def mutate(c):
        c["emulator"] = emulator
        c["inference"]["settings"].update(nsteps=300, discard=100, on_diagnostic_flags="warn")
        c["validation"]["cross_validation_folds"] = None
    edit_yaml(example_dir / "config.yaml", mutate)
    record = bpk.run_analysis(example_dir / "config.yaml")
    text = (record.run_dir / "summary.md").read_text()
    assert "(section " not in text  # every part of the report could be written
    assert {None: "averaged over", "GPy": "PCA-GP with GPy's GPs", "surmise": "surmise's PCGP"}[library] in text
    if library:
        assert json.loads((record.run_dir / "provenance.json").read_text())["packages"][library]
    resumed = bpk.resume_run(record.run_dir, nsteps=400)
    assert type(resumed.emulator) is type(record.emulator)


@pytest.mark.parametrize("settings, text", [
    ({"method": "PCSK"}, "times a factor fitted with it"),
    ({"method": "PCGP", "ignore_training_noise": True}, "fits one noise level of its own"),
])
def test_the_summary_states_surmises_treatment_of_the_noise(settings, text, tmp_path):
    pytest.importorskip("surmise")
    import shutil

    out = tmp_path / "noisy"
    shutil.copytree(EXAMPLE, out, ignore=shutil.ignore_patterns("results", "__pycache__"))
    rows = (out / "simulations.csv").read_text().splitlines()
    assert "standard_error" not in rows[0]
    (out / "simulations.csv").write_text("\n".join(
        [rows[0] + ",standard_error"] + [row + ",0.01" for row in rows[1:]]) + "\n")

    def mutate(c):
        c["emulator"] = {"backend": "surmise", "settings": {**settings, "training_noise": NOISY}}
        c["inference"]["settings"].update(nsteps=300, discard=100, on_diagnostic_flags="warn")
        c["validation"]["cross_validation_folds"] = None
    edit_yaml(out / "config.yaml", mutate)
    summary = (bpk.run_analysis(out / "config.yaml").run_dir / "summary.md").read_text()
    [line] = [s for s in summary.splitlines() if s.startswith("Training noise: ")]
    assert text in line and "fixed per-point" not in summary


# --------------------------------------------------------------------------- compare-emulators


def test_compare_emulators(example_dir, capsys):
    from bayesian_pocketknife.cli import main

    def mutate(c):
        c["comparison"] = {"emulators": [
            {"name": "as configured"},
            {"name": "averaged", "settings": {"hyperparameters": "averaged", "averaging": SHORT}},
            {"name": "too many components", "settings": {"pca_components": 40}},
            {"name": "GPy", "backend": "gpy"}, {"name": "surmise", "backend": "surmise", "settings": {"method": "PCGP"}},
        ]}
    edit_yaml(example_dir / "config.yaml", mutate)
    assert main(["compare-emulators", str(example_dir / "config.yaml")]) == 0
    out = capsys.readouterr().out
    assert "too many components: not compared" in out
    [run_dir] = Path(example_dir).glob("**/*-emulators/*")
    result = json.loads((run_dir / "comparison.json").read_text())
    rows = {e["emulator"]: e for e in result["emulators"]}
    assert result["judged_by"] == "cross_validation"
    # The configured emulator's factor is the one the run's cross-validation estimates.
    config = bpk.load_config(example_dir / "config.yaml")
    data = bpk.load_dataset(config)
    from bayesian_pocketknife.runner import derive_seeds
    from bayesian_pocketknife.validation import cross_validated_inflation

    factor = cross_validated_inflation(data.training_data(), config.emulator.settings,
                                       config.validation.cross_validation_folds or 5, config.validation.seed,
                                       derive_seeds(config.run.seed)["cross_validation"], data.measurement_cov,
                                       data.scale_powers)
    assert rows["as configured"]["factor_needed"] == pytest.approx(factor)
    assert rows["averaged"]["error"] == pytest.approx(rows["as configured"]["error"], rel=0.3)
    assert rows["as configured"]["noise"] == 0
    # The versions of all the libraries that were to be fitted, not only of the configured one.
    assert {"GPy", "surmise", "scikit-learn"} <= set(json.loads((run_dir / "provenance.json").read_text())["packages"])
    assert (run_dir / "figures" / "emulators.png").stat().st_size > 0
    summary = (run_dir / "summary.md").read_text()
    assert "## Not compared" in summary and "| averaged |" in summary
    assert "noise" not in summary and "this comparison's own" not in summary


def test_the_standard_list_names_the_configured_emulator_once(monkeypatch):
    from bayesian_pocketknife.comparison import _entries

    data = _mapping()
    names = [name for name, _, _ in _entries(config_from_mapping(data))]
    assert names[0] == "scikit-learn, best fit (configured)" and len(names) == 5
    data["emulator"]["settings"].update(hyperparameters="averaged")
    data["emulator"]["settings"].pop("optimizer_restarts", None)
    names = [name for name, _, _ in _entries(config_from_mapping(data))]
    assert names[0] == "averaged, SAAS prior (configured)" and len(names) == 5
    data["emulator"]["settings"]["averaging"] = {"prior": "weak", "draws": 16, "steps": 2000}
    entries = _entries(config_from_mapping(data))
    assert entries[0][0] == "averaged, weak prior (configured)" and len(entries) == 5
    saas = {name: settings for name, settings, _ in entries}["averaged, SAAS prior"].averaging
    assert (saas.prior, saas.draws, saas.steps) == ("saas", 16, 2000)


def test_comparison_settings_are_checked_with_the_configuration():
    data = _mapping()
    data["comparison"] = {"emulators": [{"name": "x", "backend": "gpy", "settings": {"hyperparameters": "averaged"}}]}
    with pytest.raises(ConfigError, match="comparison.emulators, 'x'"):
        config_from_mapping(data)
    data["comparison"] = {"emulators": [{"name": "x"}, {"name": "x"}]}
    with pytest.raises(ConfigError, match="must differ"):
        config_from_mapping(data)


def _compared(emulator, entry=None, components=None):
    """The entries of the comparison for ``emulator`` configured: {name: (settings, reason)}, in order."""
    from bayesian_pocketknife.comparison import _entries

    data = _mapping()
    data["emulator"] = emulator
    if entry is not None:
        data["comparison"] = {"emulators": [{"name": "x", **entry}]}
    return {name: (settings, reason) for name, settings, reason in _entries(config_from_mapping(data), components)}


@pytest.mark.parametrize("emulator", [
    {"settings": {"pca_components": 3}},
    {"backend": "gpy", "settings": {"pca_components": 3}},
    {"backend": "surmise", "settings": {"method": "PCGP"}},
])
def test_a_compared_emulator_without_a_backend_is_the_configured_one(emulator):
    [(settings, reason)] = _compared(emulator, {}).values()
    assert reason is None and settings.backend == emulator.get("backend", "sklearn")
    assert settings.pca_components == emulator["settings"].get("pca_components", "auto")


def test_another_surmise_method_leaves_the_options_of_the_first():
    pcgp = {"backend": "surmise", "settings": {"method": "PCGP", "training_noise": NOISY, "ignore_training_noise": True}}
    [(settings, _)] = _compared(pcgp, {"settings": {"method": "PCSK"}}).values()
    assert settings.method == "PCSK" and not settings.ignore_training_noise and settings.training_noise == NOISY
    assert _compared(pcgp)["surmise PCSK"][1] is None
    pcsk = {"backend": "surmise", "settings": {"method": "PCSK", "training_noise": NOISY, "pca_components": 4}}
    [(settings, _)] = _compared(pcsk, {"settings": {"method": "PCGP", "ignore_training_noise": True}}).values()
    assert settings.method == "PCGP" and settings.pca_components == "auto"
    [(settings, _)] = _compared(pcsk, {}).values()
    assert settings.pca_components == 4


@pytest.mark.parametrize("fails", [False, True])
def test_components_left_to_surmise_go_to_the_other_libraries(example_dir, monkeypatch, fails):
    """The standard list takes the number surmise kept, or the most the folds allow (24 runs, 5 folds: 18)."""
    from bayesian_pocketknife import comparison

    edit_yaml(example_dir / "config.yaml",
              lambda c: c.update(emulator={"backend": "surmise", "settings": {"method": "PCGP"}}))
    config = bpk.load_config(example_dir / "config.yaml")
    dataset = bpk.load_dataset(config)
    fold = dataset.n_design - -(-dataset.n_design // 5)
    for kept in (2, 1000):
        seen = []

        def measured(settings, *args):
            seen.append(settings)
            if fails and settings.backend == "surmise":
                raise PocketknifeError("needs surmise")
            return {"components": kept, "factor_needed": 1.0}

        monkeypatch.setattr(comparison, "_compare_one", measured)
        if fails:
            with pytest.raises(PocketknifeError, match="number of components the configured emulator keeps"):
                comparison.compare(config, dataset, {})
            continue
        table = comparison.compare(config, dataset, {}).table
        assert table["failed"].isna().all() and len(table) == 5
        assert {s.pca_components for s in seen[1:]} == {min(kept, fold - 1, dataset.n_observable)}


def test_surmise_configured_compares_with_the_other_libraries(example_dir):
    pytest.importorskip("surmise")
    pytest.importorskip("GPy")
    edit_yaml(example_dir / "config.yaml",
              lambda c: c.update(emulator={"backend": "surmise", "settings": {"method": "PCGP"}}))
    table = bpk.run_comparison(example_dir / "config.yaml").comparison.table
    assert table["failed"].isna().all() and len(table) == 5
    assert table["components"].nunique() == 1


def _compared_at_points(example, emulators, n=5, noise_variance=1e-6):
    """The comparison of ``emulators`` for an example, at n points with values that another fit predicts there."""
    from dataclasses import replace

    from bayesian_pocketknife.comparison import compare
    from bayesian_pocketknife.data import ValidationPoints
    from bayesian_pocketknife.runner import derive_seeds

    config = bpk.load_config(example / "config.yaml")
    dataset = bpk.load_dataset(config)
    config = config_from_mapping({**config.resolved(), "comparison": {"emulators": emulators}})
    training = dataset.training_data()
    rng = np.random.default_rng(0)
    lower, upper = training.design.min(axis=0), training.design.max(axis=0)
    X = lower + (upper - lower) * rng.random((n, len(lower)))
    points = ValidationPoints(ids=tuple(f"v{i}" for i in range(n)), design=X,
                              simulations=bpk.make_emulator(config.emulator.settings, seed=5).fit(training).predict(X).mean,
                              noise_cov=np.tile(noise_variance * np.eye(training.outputs.shape[1]), (n, 1, 1)), info={})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return compare(config, replace(dataset, validation_points=points), derive_seeds(1))


def test_nonlinear_multifidelity_is_compared_at_validation_points():
    """It gives no covariance between points: every column but the joint factor."""
    pytest.importorskip("emukit")
    table = _compared_at_points((EXAMPLE.parent / "synthetic_multifidelity").resolve(), [
        {"name": "linear"},
        {"name": "nonlinear", "settings": {"multifidelity": {"model": "nonlinear", "implementation": "emukit"}}},
    ], noise_variance=0.0).table.set_index("emulator")
    assert table["failed"].isna().all()
    assert np.isfinite(table[["error", "stated_error"]]).all().all()
    assert table.loc["linear", "factor_joint_high"] > 0 and np.isnan(table.loc["nonlinear", "factor_joint_high"])


def test_a_comparison_at_validation_points_without_source_runs(monkeypatch, tmp_path):
    """An emulator that needs them is named as not compared, and a limit of the factor's search is not written as a
    factor found, neither in the table nor in the figure."""
    from bayesian_pocketknife import comparison
    from bayesian_pocketknife.comparison import plot_comparison, summary_lines

    result = _compared_at_points(EXAMPLE, [{"name": "as configured"},
                                           {"name": "with source runs", "settings": {"multifidelity": {"model": "linear"}}}])
    table = result.table.set_index("emulator")
    assert np.isfinite(table.loc["as configured", "factor_joint_high"])
    assert "needs source runs" in table.loc["with source runs", "failed"]

    result.table = result.table.assign(factor_needed=100.0, factor_joint=0.5, factor_joint_low=0.01, factor_joint_high=100.0)
    assert "| at least 100 | 0.50 (<0.01 to >100) |" in "\n".join(summary_lines(result))
    figures = []
    monkeypatch.setattr(comparison, "save", lambda figure, path: figures.append(figure))
    plot_comparison(result, tmp_path / "emulators.png")
    assert [t.get_text() for t in figures[0].axes[1].texts] == [">100"]


def test_an_error_below_the_noise_is_not_zero(tmp_path, monkeypatch):
    """Points noisier than the emulator is wrong: nothing is left of the error, which is not an error of 0."""
    from bayesian_pocketknife import comparison
    from bayesian_pocketknife.comparison import plot_comparison, summary_lines

    result = _compared_at_points(EXAMPLE, [{"name": "as configured"}], noise_variance=100.0)
    [row] = result.table.to_dict("records")
    assert np.isnan(row["error"]) and row["noise"] > 0.1 and row["stated_error"] > 0
    text = "\n".join(summary_lines(result))
    assert f"| as configured | below the noise ({row['noise']:.2g}) |" in text
    assert "own noise is subtracted" in text and "errors well below it are uncertain" in text
    figures = []
    monkeypatch.setattr(comparison, "save", lambda figure, path: figures.append(figure))
    plot_comparison(result, tmp_path / "emulators.png")
    assert "error below the simulations' noise" in [t.get_text() for t in figures[0].axes[0].texts]


def test_a_factor_that_the_points_do_not_fix_is_not_given(monkeypatch):
    """As in the cross-validation of a run: 100, the end of the search, looked like a very overconfident emulator."""
    from bayesian_pocketknife import validation
    from bayesian_pocketknife.comparison import summary_lines

    estimate = {"factor": None, "excess_z": 0.4, "no_estimate": "no factor up to 100 makes the errors large enough"}
    monkeypatch.setattr(validation, "inflation_estimate", lambda *args, **kwargs: estimate)
    result = _compared_at_points(EXAMPLE, [{"name": "as configured"}])
    text = "\n".join(summary_lines(result))
    assert "| no estimate |" in text and "- as configured: no factor needed is given: no factor up to 100" in text


def test_a_comparison_of_few_runs_without_folds_in_the_configuration(example_dir):
    """4 design points, cross-validation switched off: `bpk run` works, and the comparison takes 4 folds of its own."""
    def fewer(c):
        c["emulator"]["settings"].update(pca_components=1)
        c["validation"]["cross_validation_folds"] = None
        c["comparison"] = {"emulators": [{"name": "as configured"}]}
    edit_yaml(example_dir / "config.yaml", fewer)
    ids = pd.read_csv(example_dir / "design.csv")["design_id"].iloc[:4]
    for name in ("design.csv", "simulations.csv"):
        table = pd.read_csv(example_dir / name)
        table[table["design_id"].isin(ids)].to_csv(example_dir / name, index=False)
    record = bpk.run_comparison(example_dir / "config.yaml")
    assert record.comparison.info["folds"] == 4 and record.comparison.table["failed"].isna().all()
    assert "with the same 4 folds (this comparison's own: validation.cross_validation_folds is null)" in (
        record.run_dir / "summary.md").read_text()


def test_an_output_root_needs_a_configuration_file(example_dir):
    """As in run_analysis and run_closure: with a loaded configuration it would be ignored."""
    config = bpk.load_config(example_dir / "config.yaml")
    with pytest.raises(ValueError, match="output_root override requires a configuration path"):
        bpk.run_comparison(config, output_root=example_dir / "elsewhere")


def test_nothing_comparable_is_an_error(example_dir):
    edit_yaml(example_dir / "config.yaml", lambda c: c.update(comparison={"emulators": [
        {"name": "too many", "settings": {"pca_components": 40}}]}))
    with pytest.raises(PocketknifeError, match="no emulator could be compared"):
        bpk.run_comparison(example_dir / "config.yaml")


# --------------------------------------------------------------------------- which class loads and fits what


def test_the_settings_of_another_back_end_are_refused():
    with pytest.raises(ConfigError, match="back end sklearn, but these are the settings of emulator.backend gpy"):
        bpk.PCAGPEmulator(GPySettings(pca_components=2))


def test_a_copy_saved_by_another_back_end_is_refused(tmp_path):
    pytest.importorskip("GPy")
    bpk.make_emulator(GPySettings(pca_components=2, optimizer_restarts=0), seed=1).fit(_runs()).save(tmp_path / "e")
    with pytest.raises(PocketknifeError, match="back end gpy, not sklearn; load it with load_emulator"):
        bpk.PCAGPEmulator.load(tmp_path / "e")


def test_independent_runs_in_the_factor_format_lose_nothing():
    """A factor without a column that two runs share describes independent runs: PCSK then leaves out only the
    correlations between observables, and says so."""
    pytest.importorskip("surmise")
    training = _runs(se=0.05)
    n, m = training.outputs.shape
    factor = np.zeros((n, m, 2 * n))
    values = 0.05 * np.random.default_rng(0).standard_normal((n, m, 2))
    for i in range(n):
        factor[i, :, 2 * i:2 * i + 2] = values[i]
    apart = TrainingData(**{**training.__dict__, "output_se": np.sqrt((factor**2).sum(-1)), "output_corr": None,
                            "output_noise_factor": factor})
    settings = SurmiseSettings(method="PCSK", training_noise="design_correlated_standard_errors")
    with pytest.warns(PocketknifeWarning, match="left out of its fit"):
        bpk.make_emulator(settings, seed=1).fit(apart)


def test_the_noise_that_pcgp_fits_is_not_its_error():
    """PCGP states the variance of a new noisy run.  With 60 runs of noise 0.3 its error is far smaller."""
    pytest.importorskip("surmise")
    training, X = _runs(60, se=0.3), _runs(40, seed=9).design
    settings = SurmiseSettings(method="PCGP", training_noise=NOISY, ignore_training_noise=True)
    emulator = bpk.make_emulator(settings, seed=1).fit(training)
    prediction = emulator.predict(X)
    error = np.sqrt(np.mean((prediction.mean - _function(X)) ** 2))
    stated = np.sqrt(np.mean(prediction.sd**2))
    assert error < 0.2 and 0.5 * error < stated < 2 * error, (error, stated)


# --------------------------------------------------------------------------- walkers that wander


def _with_source_runs(seed):
    """8 target and 15 source runs of 2 parameters, exact; the inputs' last column is the fidelity."""
    rng = np.random.default_rng(seed)
    X = np.vstack([np.column_stack([rng.uniform(size=(15, 2)), np.zeros(15)]),
                   np.column_stack([rng.uniform(size=(8, 2)), np.ones(8)])])
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2 + X[:, 2] * (0.3 * X[:, 0] - 0.2)
    return X, (y - y.mean()) / y.std(), np.full(23, 1e-8)


def test_a_walker_that_never_comes_near_the_others_is_reported():
    log_prob = np.random.default_rng(0).normal(50.0, 1.5, (600, 32))
    assert not averaging._never_near(log_prob, log_prob).any()
    log_prob[:, 5] -= 15.0  # far too little for STRANDED_MARGIN, and yet one draw in 32 from where few belong
    log_prob[:300, 7] -= 15.0  # arrives
    assert np.flatnonzero(averaging._never_near(log_prob, log_prob)).tolist() == [5]


def test_a_walker_that_wanders_below_the_others_is_moved(monkeypatch):
    """With the old rule alone some of these chains keep a walker 10 to 28 nats below the others, without a word."""
    settings = AveragingSettings(prior="weak", draws=16, steps=300)
    left = {}
    for rule in (np.inf, averaging.STRANDED_BELOW_MEDIAN):
        monkeypatch.setattr(averaging, "STRANDED_BELOW_MEDIAN", rule)
        kept = []
        for seed in range(12):
            chains = []
            original = averaging._autocorrelation_time
            monkeypatch.setattr(averaging, "_autocorrelation_time", lambda x: chains.append(x[:, :, 0]) or original(x))
            info = averaging.sample_hyperparameters(*_with_source_runs(seed), settings, seed, linked=True)[1]
            monkeypatch.setattr(averaging, "_autocorrelation_time", original)
            [log_prob] = chains
            low = int((log_prob.max(axis=0) < np.median(log_prob) - 3.0).sum())
            kept.append(low if info["stranded_walkers"] == 0 else 0)
        left[rule] = sum(kept)
    assert left[np.inf] > 0 and left[averaging.STRANDED_BELOW_MEDIAN] == 0, left


def test_ctrl_c_stops_the_averaging_between_two_steps(monkeypatch, capsys):
    """Within a step emcee would print a traceback of its own."""
    import os
    import signal

    original, calls = averaging._log_likelihoods, []

    def interrupted(*args):
        calls.append(1)
        if len(calls) == 7:
            os.kill(os.getpid(), signal.SIGINT)
        return original(*args)

    monkeypatch.setattr(averaging, "_log_likelihoods", interrupted)
    before = signal.getsignal(signal.SIGINT)
    with pytest.raises(bpk.RunInterrupted, match="SIGINT received"):
        bpk.make_emulator(_averaged(), seed=1).fit(_runs())
    out = capsys.readouterr()
    assert signal.getsignal(signal.SIGINT) is before and len(calls) <= 9
    assert "Exception while calling" not in out.out + out.err


def test_the_terminal_says_what_the_summary_says(monkeypatch, capsys, tmp_path):
    """An error below the noise was "nan" there, and no estimate of the factor "none", which reads like no need of one."""
    from types import SimpleNamespace

    from bayesian_pocketknife import comparison
    from bayesian_pocketknife.cli import main

    row = {"emulator": "a", "error": np.nan, "noise": 0.8, "stated_error": 0.1, "factor_needed": np.nan,
           "components": 2, "fit_seconds": 1.0, "predict_milliseconds": 2.0, "failed": np.nan}
    table = pd.DataFrame([row, {**row, "emulator": "b", "error": 0.25, "factor_needed": 1.234},
                          {**row, "emulator": "c", "factor_needed": 100.0}, {**row, "emulator": "d", "failed": "why"}])
    record = SimpleNamespace(comparison=SimpleNamespace(table=table), run_dir=tmp_path)
    monkeypatch.setattr(comparison, "run_comparison", lambda *args, **kwargs: record)
    assert main(["compare-emulators", "config.yaml"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == ("  a: error below the noise (0.8), stated 0.1, factor needed: no estimate, fit 1 s, prediction 2 ms")
    assert "error 0.25, stated 0.1, factor needed: 1.23," in lines[1] and "factor needed: at least 100," in lines[2]
    assert lines[3:] == ["  d: not compared: why", f"summary: {tmp_path / 'summary.md'}"]
