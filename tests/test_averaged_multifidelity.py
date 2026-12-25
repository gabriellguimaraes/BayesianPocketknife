"""Averaged hyperparameters with source runs (multifidelity)."""

from __future__ import annotations

import dataclasses
import json
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy import stats
from sklearn.gaussian_process import GaussianProcessRegressor

import bayesian_pocketknife as bpk
from bayesian_pocketknife import averaging, multifidelity
from bayesian_pocketknife.averaging import AveragedGP
from bayesian_pocketknife.closure import run_closure
from bayesian_pocketknife.config import PCAGPSettings, load_config
from bayesian_pocketknife.multifidelity import AutoregressiveKernel, MultiFidelityEmulator, level_kernel
from bayesian_pocketknife.report import assumptions
from bayesian_pocketknife.runner import resume_run, run_analysis

from .conftest import edit_yaml
from .test_multifidelity import (  # noqa: F401 - mf is a fixture
    EXAMPLE,
    _bank_runs,
    _closure_config,
    _example_training,
    _own_columns,
    _quiet,
    _runs,
    _validation_files,
    mf,
)
from .test_resume import _assert_same_results
from .test_validation_points import _use_validation_points

SHORT = {"draws": 16, "steps": 400}
CRN = "design_correlated_standard_errors"
#: (source's ln s2, ln l_1, ln l_2, ln l_3; the discrepancy's; ln rho)
ROW = np.array([0.3, -0.2, 0.5, 1.0, -1.2, 0.1, 0.4, 0.9, -0.35])


def _settings(prior="saas", components=3, **settings):
    return PCAGPSettings(pca_components=components, multifidelity={"model": "linear"}, hyperparameters="averaged",
                         averaging={"prior": prior, **SHORT}, **settings)


def _fit(training, seed=1, **settings):
    return _quiet(bpk.make_emulator(_settings(**settings), seed=seed).fit, training)


def _linked_runs(seed=0, n_source=12, n_target=7):
    rng = np.random.default_rng(seed)
    X = np.vstack([np.c_[rng.random((n_source, 3)), np.zeros(n_source)], np.c_[rng.random((n_target, 3)), np.ones(n_target)]])
    y = rng.standard_normal(len(X))
    return X, (y - y.mean()) / y.std(), 1e-3 * (1 + rng.random(len(X))), rng


def _reference(row=ROW):
    """The kernel of the best fit, at the same hyperparameters."""
    kernel = AutoregressiveKernel(level_kernel(3), level_kernel(3))
    kernel.theta = row
    return kernel


# --------------------------------------------------------------------------- the model


def test_the_kernel_is_the_best_fits():
    X, _, _, rng = _linked_runs()
    model, reference = averaging._Linked("weak", 4), _reference()
    points = np.c_[rng.random((6, 3)), [1, 1, 0, 1, 0, 1]]
    for A, B in ((X, X), (points, X), (points[2:3], X), (points, points)):
        np.testing.assert_allclose(model.kernel(ROW[None], model.geometry(A, B))[0], reference(A, B), rtol=1e-10)
    np.testing.assert_allclose(model.variance(ROW[None], points)[0], reference.diag(points), rtol=1e-12)
    # What the chain uses: the lower triangle only, also of several rows at once.
    rows = np.stack([ROW, ROW[::-1] / 2])
    K = np.zeros((2, len(X) + 1, len(X) + 1))
    model.fill(K, rows, model.pairs(X))
    for got, row in zip(K, rows):
        np.testing.assert_allclose(got[:-1, :-1], np.tril(_reference(row)(X)), rtol=1e-10)
    assert not K[:, -1].any() and not K[:, :, -1].any()


def test_one_draw_is_the_gp_with_that_kernel():
    X, y, noise, rng = _linked_runs()
    reference = GaussianProcessRegressor(_reference(), alpha=noise, optimizer=None).fit(X, y)
    gp = AveragedGP(X, y, noise, ROW[None], 0.5, 2.0, linked=True)
    points = np.c_[rng.random((5, 3)), np.ones(5)]
    mean, cov = reference.predict(points, return_cov=True)
    got_mean, got_cov = gp.predict(points, return_cov=True)
    np.testing.assert_allclose(got_mean, 0.5 + 2 * mean, rtol=1e-8)
    np.testing.assert_allclose(got_cov, 4 * cov, atol=1e-9)
    np.testing.assert_allclose(gp.predict(points, return_std=True)[1], np.sqrt(np.diag(got_cov)), rtol=1e-6)


def test_the_chain_samples_prior_times_marginal_likelihood(monkeypatch):
    """The function emcee is given, against SciPy's densities and scikit-learn's likelihood."""
    X, y, noise, rng = _linked_runs()
    given = {}

    class Captured(Exception):
        pass

    def sampler(walkers, dimension, log_posterior, **_):
        given.update(walkers=walkers, dimension=dimension, log_posterior=log_posterior)
        raise Captured

    monkeypatch.setattr(averaging.emcee, "EnsembleSampler", sampler)
    for prior in ("saas", "weak"):
        with pytest.raises(Captured):
            averaging.sample_hyperparameters(X, y, noise, bpk.config.AveragingSettings(prior=prior), 1, linked=True)
        extra = 2 if prior == "saas" else 1  # besides one number per parameter
        assert given["dimension"] == 2 * (3 + extra) + 1 and given["walkers"] >= 2 * (given["dimension"] + 1)
        q = rng.normal(0, 0.5, (4, given["dimension"]))
        expected = stats.norm.logpdf(q[:, -1])
        rows = []
        for part in (q[:, :3 + extra], q[:, 3 + extra:-1]):
            if prior == "saas":
                s2, r, t2 = np.exp(part[:, 0]), np.exp(part[:, 1:-1]), np.exp(part[:, -1])
                expected += (stats.gamma(2, scale=1 / 0.15).logpdf(s2) + stats.halfcauchy(scale=0.1).logpdf(t2)
                             + stats.halfcauchy.logpdf(r).sum(1) + part.sum(1))
                rows.append(np.c_[part[:, 0], -0.5 * np.log(r * t2[:, None])])
            else:
                expected += stats.norm(np.log(2), 1).logpdf(part[:, 1:]).sum(1)
                rows.append(part)
        rows = np.c_[rows[0], rows[1], q[:, -1]]
        expected += [GaussianProcessRegressor(_reference(row), alpha=noise, optimizer=None).fit(X, y)
                     .log_marginal_likelihood_value_ for row in rows]
        np.testing.assert_allclose(np.diff(given["log_posterior"](q)), np.diff(expected), rtol=1e-7)
        q[1, -1] = 25.0  # rho = 7e10
        assert given["log_posterior"](q)[1] == -np.inf


# --------------------------------------------------------------------------- the emulator


def _noisy(mf, noise):  # noqa: F811
    if noise == "deterministic":
        return _example_training(mf)
    training = _bank_runs(mf, 20, shared=True, rep=0)
    if noise == CRN:
        return training
    return dataclasses.replace(training, output_noise_factor=None,
                               source=dataclasses.replace(training.source, output_noise_factor=None))


@pytest.mark.parametrize("prior, noise", [("saas", "deterministic"), ("weak", "independent_standard_errors"),
                                          ("saas", CRN)])
def test_interface(mf, prior, noise, tmp_path):  # noqa: F811
    training, points = _noisy(mf, noise), mf.latin_hypercube(5, 4)
    emulator = _fit(training, prior=prior, training_noise=noise)
    assert type(emulator) is MultiFidelityEmulator and all(gp.linked for gp in emulator._state["gps"])
    prediction, joint = emulator.predict(points), emulator.joint_covariance(points)
    i = np.arange(5)
    np.testing.assert_allclose(joint[i, :, i, :], prediction.cov, rtol=1e-6, atol=1e-9 * prediction.cov.max())
    draws = emulator.sample_component_functions(points, 4000, np.random.default_rng(0))
    sd = np.sqrt(draws.var(axis=0))
    assert np.abs(draws.mean(0) - prediction.component_mean).max() < 0.1 * sd.max()
    if noise != CRN:  # there the draws add the realized noise
        np.testing.assert_allclose(sd, np.sqrt(prediction.component_var), rtol=0.15)
    np.testing.assert_array_equal(_fit(training, prior=prior, training_noise=noise).predict(points).cov, prediction.cov)
    assert "averaged over draws" in emulator.semantics and "point estimates" not in emulator.semantics
    assert "target = rho source + delta" in emulator.semantics and prediction.semantics == emulator.semantics
    emulator.save(tmp_path / "e")
    loaded = bpk.load_emulator(tmp_path / "e")
    np.testing.assert_allclose(loaded.predict(points).cov, prediction.cov, rtol=1e-12, atol=1e-14 * prediction.cov.max())
    meta = json.loads((tmp_path / "e" / "metadata.json").read_text())
    for j, gp in enumerate(meta["gaussian_processes"]):
        assert gp["rho_68"][0] <= gp["rho"] <= gp["rho_68"][1]
        low, high = gp["source_share_of_target_variance_68"]
        assert 0 <= low <= gp["source_share_of_target_variance"] <= high <= 1
        assert set(gp["discrepancy_length_scales_68"]) == set(training.parameter_names)
        assert meta["multifidelity"]["rho_68"][j] == gp["rho_68"]
    assert "hyperparameter draws" in meta["multifidelity"]["note"] and "amplitudes" not in meta["multifidelity"]["note"]


def test_the_share_of_the_source():
    """All of the target's variation, or none, whatever the signal variances of parts that do not vary."""
    X, y, noise, _ = _linked_runs()
    flat, varying = np.log([50.0, 1e4, 1e4, 1e4]), np.log([1.0, 0.3, 0.5, 0.4])
    for source, delta, expected in ((varying, flat, 1.0), (flat, varying, 0.0)):
        gp = AveragedGP(X, y, noise, np.r_[source, delta, 0.0][None], 0.0, 1.0, linked=True)
        assert averaging._source_share(gp)[0] == pytest.approx(expected, abs=1e-4)


def test_an_emulator_saved_before_source_runs_were_averaged_still_loads(mf, tmp_path):  # noqa: F811
    """0.11 and 0.12 saved the averaged GPs without the attribute that tells the two kinds apart."""
    settings = PCAGPSettings(pca_components=2, hyperparameters="averaged", averaging=SHORT)
    emulator = _quiet(bpk.make_emulator(settings, seed=1).fit, _example_training(mf).without_source())
    points = mf.latin_hypercube(5, 4)
    before = emulator.predict(points).cov
    for gp in emulator._state["gps"]:
        del gp.__dict__["linked"]
    emulator.save(tmp_path / "old")
    np.testing.assert_array_equal(bpk.load_emulator(tmp_path / "old").predict(points).cov, before)


# --------------------------------------------------------------------------- noise


@pytest.mark.parametrize("sharing", ["both", "source", "target"])
def test_the_noise_not_shared_is_set_for_each_fidelity(mf, sharing, monkeypatch):  # noqa: F811
    """A fidelity with common random numbers: the share of its mean noise that its factor's leave-one-out error
    gives, on the GP's diagonal and left out of predictions.  The other: each run's own noise."""
    training = _bank_runs(mf, 20, shared=False, rep=0)
    uneven = np.where(np.arange(training.n_design) % 4 == 0, 3.0, 1.0)[:, None]
    training = dataclasses.replace(training, output_se=training.output_se * uneven,
                                   output_noise_factor=training.output_noise_factor * uneven[:, :, None])
    if sharing == "source":
        training = _own_columns(training)
    if sharing == "target":
        training = dataclasses.replace(training, source=_own_columns(training.source))
    given, original = [], multifidelity.sample_hyperparameters

    def recorded(inputs, y, noise, *args, **kwargs):
        given.append(np.array(noise))
        return original(inputs, y, noise, *args, **kwargs)

    monkeypatch.setattr(multifidelity, "sample_hyperparameters", recorded)
    emulator = _fit(training, training_noise=CRN)
    state, nS, jitter = emulator._state, training.source.n_design, emulator.jitter
    noise, W, scale = emulator.metadata()["training_noise"], state["components"], state["output_scale"]
    unit = lambda X: (X - state["input_lower"]) / (state["input_upper"] - state["input_lower"])  # noqa: E731
    rescale = 1.0 if state["source_output_rescale"] is None else state["source_output_rescale"]
    shares = {}
    for name, runs, rows, factor in (("source", training.source, slice(0, nS), rescale),
                                     ("target", training, slice(nS, None), 1.0)):
        F = runs.output_noise_factor * np.reshape(factor / scale, (1, -1, 1))
        projected = (np.einsum("jl,ilr->ijr", W, F) ** 2).sum(axis=2)
        shared = sharing in ("both", name)
        if shared:
            from bayesian_pocketknife.emulator import _factor_length_scales

            shares[name] = _factor_length_scales(unit(runs.design), F)[1]
            assert 0 < shares[name] < 1
        for j, info in enumerate(state["gp_info"]):
            expected = projected[:, j] / state["score_sd"][j] ** 2
            if shared:
                expected = np.full(len(expected), shares[name] * expected.mean())
                assert info["independent_noise_normalized"][name] == pytest.approx(expected[0], rel=1e-8)
            else:
                assert info["independent_noise_normalized"][name] is None
            np.testing.assert_allclose(given[j][rows], jitter + expected, rtol=1e-6)
    assert noise["independent_noise_set"] and "not learned" in noise["independent_noise_note"]
    assert "learned" not in noise["model"] and "gives as not shared" in noise["model"]
    if "source" in shares:
        assert noise["source_independent_noise_share"] == pytest.approx(shares["source"], rel=1e-8)
    else:
        assert "source_independent_noise_share" not in noise
    if "target" in shares:
        assert noise["private_noise_share"] == pytest.approx(shares["target"], rel=1e-8)
        assert noise["independent_noise_share"] == pytest.approx(shares["target"], rel=1e-8)
        assert "a learned noise term" not in emulator.semantics and "set to the share" in emulator.semantics


@pytest.mark.parametrize("few", ["target", "source", "design"])
def test_two_runs_with_common_random_numbers_are_not_taken_as_exact(mf, few):  # noqa: F811
    """The noise not shared is set from the factor with two runs too: each run's is predicted by the other's."""
    training = _bank_runs(mf, 20, shared=False, rep=0)
    if few == "source":
        training = dataclasses.replace(training, source=training.source.subset(training.source.design_ids[:2]))
    else:
        training = training.subset(training.design_ids[:2])
    settings = _settings(components=1, training_noise=CRN)
    if few == "design":
        training, settings = training.without_source(), settings.model_copy(update={"multifidelity": None})
    emulator = _quiet(bpk.make_emulator(settings, seed=1).fit, training)
    state, runs = emulator._state, training.source if few == "source" else training
    rescale = state["source_output_rescale"] if few == "source" else None
    F = runs.output_noise_factor / np.reshape(state["output_scale"] / (1 if rescale is None else rescale), (1, -1, 1))
    expected = min(2 * np.sum((F[0] - F[1]) ** 2) / np.sum(F**2), 1.0)
    noise = emulator.metadata()["training_noise"]
    assert expected > 0.01
    assert noise["source_independent_noise_share" if few == "source" else "private_noise_share"] == pytest.approx(
        expected, rel=1e-8)


# --------------------------------------------------------------------------- what it is for


def _judged(emulator, mf):  # noqa: F811
    """Mean squared error over the stated variance, and rms error, of the scores at new points."""
    points = mf.latin_hypercube(200, 9)
    u, v = emulator.predict_components(points)
    truth, _ = emulator.transform_outputs(mf.target_model(points))
    return np.mean((truth - u) ** 2 / v), np.sqrt(np.mean((truth - u) ** 2))


def _error(emulator, mf, spread):  # noqa: F811
    points = mf.latin_hypercube(200, 9)
    return np.sqrt(np.mean(((emulator.predict(points).mean - mf.target_model(points)) / spread) ** 2))


def test_few_target_runs_get_wider_error_bars_and_keep_the_gain(mf):  # noqa: F811
    z2 = {"best fit": [], "averaged": []}
    gain = []
    for seed in range(5):
        target, source = mf.latin_hypercube(6, 100 + seed), mf.latin_hypercube(60, 200 + seed)
        training = _runs(target, mf.target_model(target), "t", _runs(source, mf.source_model(source), "s"))
        best = PCAGPSettings(pca_components=3, multifidelity={"model": "linear"})
        alone = PCAGPSettings(pca_components=3, hyperparameters="averaged", averaging=SHORT)
        z2["best fit"].append(_judged(_quiet(bpk.make_emulator(best, seed=1).fit, training), mf)[0])
        z, error = _judged(_fit(training), mf)
        z2["averaged"].append(z)
        gain.append(error / _judged(_quiet(bpk.make_emulator(alone, seed=1).fit, training.without_source()), mf)[1])
    assert np.median(z2["best fit"]) > 1.5 * np.median(z2["averaged"])
    assert np.median(z2["averaged"]) < 2
    assert np.median(gain) < 0.5


def test_an_unrelated_source_does_little_harm(mf):  # noqa: F811
    """If its outputs vary in the target's patterns: rho and the discrepancy then leave it out.  One with patterns of
    its own takes over part of the common PCA basis, with averaged hyperparameters as with the best fit (manual/averaging.md)."""
    ratios, z2 = [], []
    for seed in range(3):
        target, source = mf.latin_hypercube(16, 300 + seed), mf.latin_hypercube(60, 400 + seed)
        Y, rng = mf.target_model(target), np.random.default_rng(seed)
        mean, spread = Y.mean(axis=0), Y.std(axis=0)
        _, s, W = np.linalg.svd((Y - mean) / spread, full_matrices=False)
        waves = np.sin(4 * source @ rng.normal(size=(2, 4)) + rng.uniform(0, 6, 4))
        waves = (waves - waves.mean(axis=0)) / waves.std(axis=0) * s[:4] / np.sqrt(16)
        training = _runs(target, Y, "t", _runs(source, mean + spread * (waves @ W[:4]), "s"))
        alone = PCAGPSettings(pca_components=4, hyperparameters="averaged", averaging=SHORT)
        linked = _fit(training, components=4)
        ratios.append(_error(linked, mf, spread) / _error(
            _quiet(bpk.make_emulator(alone, seed=1).fit, training.without_source()), mf, spread))
        z2.append(_judged(linked, mf)[0])
    # Measured (8 designs, 1000 steps): median error ratio 1.19, z^2 0.56.
    assert np.median(ratios) < 1.6 and np.median(z2) < 2


# --------------------------------------------------------------------------- settings, comparison


def test_emukits_models_are_refused():
    for model in ("linear", "nonlinear"):
        with pytest.raises(ValueError, match="implementation builtin"):
            PCAGPSettings(pca_components=2, hyperparameters="averaged",
                          multifidelity={"model": model, "implementation": "emukit"})
    assert _settings().multifidelity.model == "linear"


def test_the_standard_comparison_has_each_fit_with_and_without_the_source_runs(tmp_path):
    from bayesian_pocketknife.comparison import _entries

    example = tmp_path / "example"
    shutil.copytree(EXAMPLE, example, ignore=shutil.ignore_patterns("results", "__pycache__"))
    config = example / "config.yaml"
    fits = ["scikit-learn, best fit", "averaged, SAAS prior", "averaged, weak prior"]
    entries = _entries(load_config(config))
    assert [name for name, _, _ in entries] == [
        f"{fits[0]}, with the source runs (configured)", *(f"{f}, with the source runs" for f in fits[1:]),
        *(f"{name}, target runs alone" for name in (*fits, "GPy, best fit", "surmise PCGP"))]
    assert all(reason is None for _, _, reason in entries)
    assert all((s.multifidelity is not None) == ("source runs" in name) for name, s, _ in entries
               if s.backend == "sklearn")

    def average(c):
        c["emulator"]["settings"].pop("optimizer_restarts", None)
        c["emulator"]["settings"].update(hyperparameters="averaged")

    edit_yaml(config, average)
    names = [name for name, _, _ in _entries(load_config(config))]
    assert names[0] == f"{fits[1]}, with the source runs (configured)" and len(names) == 8
    assert f"{fits[0]}, with the source runs" in names
    # A longer chain configured: every averaged fit gets it, and the configured one is still listed once.
    edit_yaml(config, lambda c: c["emulator"]["settings"].update(averaging={"draws": 64, "steps": 3000}))
    entries = _entries(load_config(config))
    assert [name for name, _, _ in entries] == names
    assert {(s.averaging.draws, s.averaging.steps) for _, s, _ in entries if s.hyperparameters == "averaged"} == {(64, 3000)}


# --------------------------------------------------------------------------- runs


def _averaged_config(config, results=None, **inference):
    def change(c):
        c["emulator"]["settings"].pop("optimizer_restarts", None)
        c["emulator"]["settings"].update(hyperparameters="averaged", averaging=dict(SHORT))
        c["inference"]["settings"].update(nwalkers=8, nsteps=120, discard=40)
        c["inference"]["settings"].update(inference)
        c["predictions"] = {"posterior_draws": 50}
        if results is not None:
            c["run"]["output_root"] = str(results)
            c["sensitivity"] = {"samples": 256, "emulator_draws": 2, "draw_samples": 64}

    edit_yaml(config, change)
    return config


def test_a_run_its_report_and_its_extension(mf, tmp_path):  # noqa: F811
    example = tmp_path / "example"
    shutil.copytree(EXAMPLE, example, ignore=shutil.ignore_patterns("results", "__pycache__"))
    config = _averaged_config(example / "config.yaml", tmp_path / "results")
    record = _quiet(run_analysis, config)
    assert record.status == "completed"
    summary = (Path(record.run_dir) / "summary.md").read_text()
    assert "Per component (median and 68 % range of the hyperparameter draws), rho (source coefficient) " in summary
    assert "source share of the variation over the target runs" in summary
    assert "GP hyperparameters averaged over 16 posterior draws per component (saas prior" in summary
    assert "hyperparameters (rho among them) averaged over draws from their posterior" in summary
    assert "target = rho x source + discrepancy" in summary and "plug-in" not in summary
    assert "| rho |" in summary and "log marginal likelihood" not in summary
    assert "Multifidelity against the target runs alone" in summary  # the target runs alone, averaged too
    shorter = shutil.copy(config, example / "short.yaml")
    edit_yaml(shorter, lambda c: c["inference"]["settings"].update(nsteps=80))
    run = _quiet(run_analysis, shorter)
    extended = _quiet(resume_run, run.run_dir, nsteps=120)
    _assert_same_results(Path(record.run_dir), Path(extended.run_dir))


def test_common_random_numbers_in_the_report(mf, tmp_path):  # noqa: F811
    out = tmp_path / "mf"
    mf.write_example(out, replicates=20)
    config = _averaged_config(out / "config.yaml", tmp_path / "results")
    edit_yaml(config, lambda c: c.update(sensitivity={"enabled": False}))
    record = _quiet(run_analysis, config)
    text = (Path(record.run_dir) / "summary.md").read_text()
    assert "set to that share of the supplied noise, not learned" in text
    assert "the share that the other source runs' noise does not predict, not learned." in text
    assert "learned noise" not in text and "a noise term independent between design points (set to the share" in text
    # Common random numbers at the source only: the target's assumption, with a sentence on the source runs.
    data = dataclasses.replace(record.dataset, simulation_corr=np.eye(record.dataset.n_observable))
    text = " ".join(assumptions(dataclasses.replace(record, dataset=data)))
    assert "is emulated, with a noise term independent between runs (set to the share of their supplied noise" in text


@pytest.mark.parametrize("truths", ["design_points", "validation_points"])
def test_closure(mf, tmp_path, truths):  # noqa: F811
    out = tmp_path / "mf"
    mf.write_example(out)
    _validation_files(mf, out)
    config = _closure_config(out, tmp_path / "results")
    if truths == "validation_points":
        edit_yaml(config, _use_validation_points)
    record = _quiet(run_closure, _averaged_config(config))
    assert record.status == "completed" and len(record.mocks) == 3
    assert (record.point_check is not None) == (truths == "validation_points")


def test_the_comparison_runs_with_and_without_the_source(mf, tmp_path):  # noqa: F811
    example = tmp_path / "example"
    shutil.copytree(EXAMPLE, example, ignore=shutil.ignore_patterns("results", "__pycache__"))
    config = _averaged_config(example / "config.yaml", tmp_path / "results")
    edit_yaml(config, lambda c: c.update(comparison={"emulators": [
        {"name": "with"}, {"name": "without", "settings": {"multifidelity": None}}]}))
    table = _quiet(bpk.run_comparison, config).comparison.table.set_index("emulator")
    assert table["failed"].isna().all() and table.loc["with", "error"] < table.loc["without", "error"]


def test_a_short_chain_warns(mf, monkeypatch):  # noqa: F811
    monkeypatch.setattr(averaging, "MIN_EFFECTIVE_DRAWS", 1e9)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bpk.make_emulator(_settings(components=2), seed=1).fit(_example_training(mf))
    assert any("averaging.steps" in str(w.message) for w in caught)
