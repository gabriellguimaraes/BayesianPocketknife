from __future__ import annotations

import pytest

from bayesian_pocketknife.config import load_config
from bayesian_pocketknife.errors import ConfigError

from .conftest import edit_text, edit_yaml


def test_example_config_resolves_defaults(example_dir):
    config = load_config(example_dir / "config.yaml")
    resolved = config.resolved()
    assert resolved["emulator"]["settings"]["jitter"] == 1e-8
    assert resolved["validation"]["refit_on_all_data"] is True
    assert resolved["inference"]["settings"]["thin"] == 1
    assert resolved["predictions"] == {"posterior_draws": 500}
    assert resolved["inputs"]["measurement_covariance"] is None
    assert resolved["inference"]["settings"]["initialization"] == "optimized"
    assert resolved["inference"]["settings"]["optimization"] == {
        "candidates": 4096, "starts": 16, "window": 20.0, "initial_scale": 0.02}
    assert resolved["inference"]["settings"]["on_diagnostic_flags"] == "warn"
    assert resolved["inference"]["settings"]["moves"] == [{"type": "de", "weight": 1.0}]


def test_move_mixture_is_parsed(example_dir):
    path = example_dir / "config.yaml"
    edit_yaml(path, lambda c: c["inference"]["settings"].update(
        moves=[{"type": "de", "weight": 0.8}, {"type": "stretch", "weight": 0.2}]))
    moves = load_config(path).inference.settings.moves
    assert [(m.type, m.weight) for m in moves] == [("de", 0.8), ("stretch", 0.2)]
    edit_yaml(path, lambda c: c["inference"]["settings"].update(moves=[{"type": "de"}]))
    assert load_config(path).inference.settings.moves[0].weight == 1.0


def test_optimization_settings_belong_to_the_optimized_start(example_dir):
    path = example_dir / "config.yaml"
    edit_yaml(path, lambda c: c["inference"]["settings"].update(optimization={"starts": 4, "window": 30}))
    settings = load_config(path).resolved()["inference"]["settings"]
    assert settings["optimization"] == {"candidates": 4096, "starts": 4, "window": 30.0, "initial_scale": 0.02}
    edit_yaml(path, lambda c: c["inference"]["settings"].pop("optimization"))
    edit_yaml(path, lambda c: c["inference"]["settings"].update(initialization="prior"))
    settings = load_config(path).resolved()["inference"]["settings"]
    assert settings["initialization"] == "prior" and settings["optimization"] is None


def test_paths_resolve_relative_to_config_file(example_dir, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    config = load_config(example_dir / "config.yaml")
    assert config.input_paths()["design"] == (example_dir / "design.csv").resolve()
    assert config.output_root == (example_dir / "results").resolve()
    override = load_config(example_dir / "config.yaml", output_root="elsewhere")
    assert override.output_root == (tmp_path / "elsewhere").resolve()


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda c: c.update(extra_section={}), "extra_section: unknown key"),
        (lambda c: c["run"].update(sede=1), "run.sede: unknown key"),
        (lambda c: c["emulator"]["settings"].update(n_components=2), "emulator.settings.n_components: unknown key"),
        (lambda c: c["inference"]["settings"].update(walkers=4), "inference.settings.walkers: unknown key"),
        (lambda c: c["emulator"]["settings"].update(kernel="rbf"), "not supported in this version"),
        (lambda c: c["emulator"].update(backend="gpflow"), "emulator.backend"),
        (lambda c: c["inference"].update(sampler="dynesty"), "inference.sampler"),
        (lambda c: c["emulator"]["settings"].update(training_noise="heteroscedastic"), "training_noise"),
        (lambda c: c["emulator"]["settings"].pop("pca_components"), "pca_components: required key is missing"),
        (lambda c: c["run"].pop("seed"), "run.seed: required key is missing"),
        (lambda c: c["inference"]["settings"].update(nsteps=5000.0), "valid integer"),
        (lambda c: c["run"].update(seed=True), "valid integer"),
        (lambda c: c["inference"]["settings"].update(discard=5000), "discard (5000) must be smaller"),
        (lambda c: c["inference"]["settings"].update(initialization="ball"), "inference.settings.initialization"),
        (lambda c: c["inference"]["settings"].update(initialization="prior", optimization={"starts": 4}),
         "only used with initialization: optimized"),
        (lambda c: c["inference"]["settings"].update(initialization="optimized", optimization={"starts": 10, "candidates": 5}),
         "starts (10) cannot exceed candidates (5)"),
        (lambda c: c["inference"]["settings"].update(initialization="optimized", optimization={"window": 0}),
         "inference.settings.optimization.window"),
        (lambda c: c["inference"]["settings"].update(optimization={"window": float("inf")}),
         "inference.settings.optimization.window: Input should be a finite number"),
        (lambda c: c["inference"]["settings"].update(initialization="optimized", optimization={"initial_scale": 0.6}),
         "inference.settings.optimization.initial_scale"),
        (lambda c: c["inference"]["settings"].update(initialization="optimized", optimization={"restarts": 2}),
         "inference.settings.optimization.restarts: unknown key"),
        (lambda c: c["inference"]["settings"].update(on_diagnostic_flags="ignore"), "inference.settings.on_diagnostic_flags"),
        (lambda c: c["inference"]["settings"].update(moves=[{"type": "walk"}]), "inference.settings.moves.0.type"),
        (lambda c: c["inference"]["settings"].update(moves=[{"type": "de", "weight": 0}]), "inference.settings.moves.0.weight"),
        (lambda c: c["inference"]["settings"].update(moves=[{"type": "de", "weight": float("inf")}]),
         "inference.settings.moves.0.weight: Input should be a finite number"),
        (lambda c: c["inference"]["settings"].update(moves=[{"type": "de", "a": 2}]), "inference.settings.moves.0.a: unknown key"),
        (lambda c: c["inference"]["settings"].update(moves=[]), "inference.settings.moves"),
        (lambda c: c["inference"]["settings"].update(moves=[{"type": "de"}, {"type": "de", "weight": 2}]), "appear once"),
        (lambda c: c["inference"]["settings"].update(moves=[{"type": "de_snooker"}]), "inference.settings.moves.0.type"),
        (lambda c: c["validation"].update(fraction=1.0), "validation.fraction"),
        # Too few of something for the number that the report makes of it.
        (lambda c: c.update(predictions={"posterior_draws": 1}), "predictions.posterior_draws: Input should be greater than or equal to 2"),
        (lambda c: c.update(sensitivity={"samples": 16}), "sensitivity.samples: Input should be greater than or equal to 32"),
        (lambda c: c.update(sensitivity={"draw_samples": 16}), "sensitivity.draw_samples: Input should be greater than or equal to 32"),
        (lambda c: c.update(sensitivity={"emulator_draws": 1}), "emulator_draws must be 0 (no uncertainty bands) or at least 2"),
        (lambda c: c["emulator"]["settings"].update(hyperparameters="averaged", averaging={"draws": 6401, "steps": 300}),
         "draws (6401) cannot exceed the 6400 samples that a chain of 300 steps keeps"),
        (lambda c: c["likelihood"].update(measurement_covariance="full"), "inputs.measurement_covariance is not given"),
        (lambda c: c["inputs"].update(measurement_covariance="cov.csv"), "set it to 'full'"),
        (lambda c: c["run"].update(name="../escape"), "run.name"),
        (lambda c: c.update(schema_version=2), "schema_version must be 1"),
    ],
)
def test_invalid_configurations_are_rejected(example_dir, mutate, message):
    path = example_dir / "config.yaml"
    edit_yaml(path, mutate)
    with pytest.raises(ConfigError) as error:
        load_config(path)
    assert message in str(error.value)


def test_duplicate_yaml_keys_are_rejected(example_dir):
    path = example_dir / "config.yaml"
    edit_text(path, lambda lines: [*lines, "run:", "  name: again", "  seed: 1"])
    with pytest.raises(ConfigError, match="duplicate key 'run'"):
        load_config(path)


def test_a_configuration_in_another_encoding_is_named(example_dir):
    path = example_dir / "config.yaml"
    path.write_bytes(("# par\u00e2metros\n" + path.read_text()).encode("latin-1"))
    with pytest.raises(ConfigError, match="config.yaml: .*not UTF-8 text"):
        load_config(path)


def test_exponent_floats_are_numbers(example_dir):
    path = example_dir / "config.yaml"
    edit_text(path, lambda lines: [ln.replace("truncation_error: training_residual", "truncation_error: training_residual\n    jitter: 1e-6") for ln in lines])
    assert load_config(path).emulator.settings.jitter == 1e-6


def test_missing_config_file(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def test_de_moves_need_more_walkers_than_parameters(example_dir):
    """Preflight: DE needs 2 (n_parameter + 1) walkers (the synthetic example has 2 parameters)."""
    from bayesian_pocketknife.runner import check_inputs

    path = example_dir / "config.yaml"
    edit_yaml(path, lambda c: c["inference"]["settings"].update(nwalkers=4, moves=[{"type": "de"}]))
    with pytest.raises(ConfigError, match="must be at least 2 x \\(n_parameter \\+ 1\\) with DE moves = 6"):
        check_inputs(path)
    edit_yaml(path, lambda c: c["inference"]["settings"].update(nwalkers=6))
    assert check_inputs(path).summary["moves"] == "de"
