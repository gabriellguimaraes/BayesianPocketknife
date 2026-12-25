from __future__ import annotations

import importlib.util
import os
import random
import shutil
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from bayesian_pocketknife.config import load_config
from bayesian_pocketknife.data import load_dataset, read_saved_table, warn_posterior_scale_far_from_one
from bayesian_pocketknife.errors import InputError, PocketknifeWarning
from bayesian_pocketknife.runner import run_analysis

from .conftest import EXAMPLE, edit_text, edit_yaml


def _load(example_dir, config="config.yaml"):
    return load_dataset(load_config(example_dir / config))


def _shuffle_rows(path, seed=0):
    def mutate(lines):
        body = lines[1:]
        random.Random(seed).shuffle(body)
        return [lines[0], *body]

    edit_text(path, mutate)


def test_example_dataset_shapes_and_order(example_dir, toy):
    data = _load(example_dir)
    assert data.parameter_names == ("theta_1", "theta_2")
    assert data.observable_ids == tuple(toy.OBSERVABLE_IDS)
    assert data.design_ids == tuple(sorted(data.design_ids))
    assert data.design.shape == (50, 2)
    assert data.simulations.shape == (50, 9)
    assert data.measurement.shape == (9,)
    assert data.measurement_cov.shape == (9, 9)
    np.testing.assert_allclose(data.simulations, toy.simulator(data.design), rtol=1e-9)
    assert not data.simulations.flags.writeable
    assert data.observables.columns.tolist() == ["observable_id", "label", "unit", "group", "x"]


def test_generator_reproduces_checked_in_files(tmp_path, toy):
    toy.write_example(tmp_path)
    for path in tmp_path.iterdir():
        assert path.read_bytes() == (EXAMPLE / path.name).read_bytes(), path.name


def _load_generator(path):
    spec = importlib.util.spec_from_file_location(f"{path.parent.name}_guarded", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("example, options", [
    ("synthetic", {"n_design": 20}),
    ("synthetic_crn", {"n_design": 20}),
    ("synthetic_crn", {"replicates": 24}),
    ("synthetic_multifidelity", {"n_target": 8}),
    ("synthetic_multifidelity", {"n_source": 30}),
    ("synthetic_multifidelity", {"nested": True}),
    ("synthetic_multifidelity", {"replicates": 24}),
])
def test_generator_options_never_replace_the_example(tmp_path, example, options):
    """A variant is written elsewhere only, complete with a configuration that loads."""
    here = tmp_path / example  # a copy: the generator writes next to itself
    shutil.copytree(EXAMPLE.parent / example, here, ignore=shutil.ignore_patterns("results", "__pycache__"))
    generator = _load_generator(here / "generate.py")
    before = {path.name: path.read_bytes() for path in here.iterdir() if path.is_file()}
    option = "--" + next(iter(options)).replace("_", "-")
    with pytest.raises(SystemExit, match=f"{option} writes a different example: give --out DIR"):
        generator.write_example(here, **options)
    assert {path.name: path.read_bytes() for path in here.iterdir() if path.is_file()} == before

    out = tmp_path / "variant"
    generator.write_example(out, **options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dataset = load_dataset(load_config(out / "config.yaml"))
    assert dataset.n_design == options.get("n_design", options.get("n_target", dataset.n_design))
    (out / "config.yaml").write_text("edited: true\n")
    if "replicates" not in options:  # which writes a configuration of its own
        generator.write_example(out, **options)
        assert (out / "config.yaml").read_text() == "edited: true\n"


@pytest.mark.parametrize("config", ["config.yaml", "config_full_covariance.yaml"])
def test_row_order_does_not_change_arrays(example_dir, config):
    reference = _load(example_dir, config)
    for name in ["design.csv", "simulations.csv", "measurements.csv", "measurements_full.csv",
                 "measurement_covariance.csv"]:
        _shuffle_rows(example_dir / name, seed=len(name))
    # Reorder design columns as well.
    edit_text(example_dir / "design.csv",
              lambda lines: [",".join(np.array(ln.split(","))[[2, 0, 1]]) for ln in lines])
    shuffled = _load(example_dir, config)
    assert shuffled.design_ids == reference.design_ids
    for attribute in ["design", "simulations", "measurement", "measurement_cov"]:
        assert getattr(shuffled, attribute).tobytes() == getattr(reference, attribute).tobytes()


def test_observable_order_follows_observables_file(example_dir):
    reference = _load(example_dir, "config_full_covariance.yaml")
    _shuffle_rows(example_dir / "observables.csv", seed=3)
    permuted = _load(example_dir, "config_full_covariance.yaml")
    perm = [reference.observable_ids.index(o) for o in permuted.observable_ids]
    assert perm != list(range(len(perm)))
    np.testing.assert_array_equal(permuted.simulations, reference.simulations[:, perm])
    np.testing.assert_array_equal(permuted.measurement, reference.measurement[perm])
    np.testing.assert_array_equal(permuted.measurement_cov, reference.measurement_cov[np.ix_(perm, perm)])


def _replace(name, old, new, count=1):
    def mutate(example_dir):
        path = example_dir / name
        text = path.read_text()
        assert old in text, (name, old)
        path.write_text(text.replace(old, new, count))

    return mutate


def _append(name, line):
    return lambda d: edit_text(d / name, lambda lines: [*lines, line])


def _drop_line(name, index):
    return lambda d: edit_text(d / name, lambda lines: lines[:index] + lines[index + 1:])


def _yaml(name, change):
    return lambda d: edit_yaml(d / name, change)


def _set_design_row(row_index, values):
    def mutate(example_dir):
        def change(lines):
            ident = lines[row_index].split(",")[0]
            lines[row_index] = ",".join([ident, *values])
            return lines

        edit_text(example_dir / "design.csv", change)

    return mutate


def _encode(name, encoding):
    """The file with an accent in it, in another encoding."""
    def mutate(example_dir):
        path = example_dir / name
        path.write_bytes(path.read_text().replace("theta_2", "theta_2\u00e3", 1).encode(encoding))

    return mutate


def _constant_observable(example_dir):
    edit_text(example_dir / "simulations.csv",
              lambda lines: [ln if not ln.split(",")[1] == "scalar_a" else ln.rsplit(",", 1)[0] + ",1.0"
                             for ln in lines])


REJECTIONS = [
    # design.csv
    ("dup design id", _replace("design.csv", "d001,", "d000,"), "duplicate design_id"),
    ("design extra column", _replace("design.csv", "design_id,theta_1,theta_2", "design_id,theta_1,theta_2,theta_3"), "unsupported column"),
    ("design missing column", _replace("design.csv", "design_id,theta_1,theta_2", "design_id,theta_1,theta_x"), "missing required column"),
    ("design nan", _set_design_row(1, ["nan", "1.0"]), "finite numbers"),
    ("design empty", _set_design_row(1, ["", "1.0"]), "finite numbers"),
    ("design comma decimal", _set_design_row(1, ['"0,5"', "1.0"]), "finite numbers"),
    ("design whitespace id", _replace("design.csv", "d001,", " d001,"), "whitespace"),
    ("design repeated point", lambda d: (_set_design_row(1, ["0.5", "1.0"])(d), _set_design_row(2, ["0.5", "1.0"])(d)), "repeated parameter points"),
    ("design constant column", lambda d: edit_text(d / "design.csv", lambda ls: [ls[0]] + [",".join([ln.split(",")[0], "0.5", ln.split(",")[2]]) for ln in ls[1:]]), "constant across the design"),
    ("duplicate header", _replace("design.csv", "design_id,theta_1,theta_2", "design_id,theta_1,theta_1"), "duplicate column name"),
    # pandas alone reads these rows shifted by one column, as the first one would be the index
    ("design unquoted decimal commas", _set_design_row(1, ["0,5", "1,0"]), "line 2 has 5 fields"),
    ("design commas at the end", lambda d: edit_text(d / "design.csv", lambda ls: [ls[0]] + [ln + "," for ln in ls[1:]]), "line 2 has 4 fields, and the header has 3"),
    ("design in latin-1", _encode("design.csv", "latin-1"), "not UTF-8 text"),
    ("design in utf-16", _encode("design.csv", "utf-16"), "not UTF-8 text"),
    # simulations.csv
    ("sim one long row", _append("simulations.csv", "d000,curve_00,1.0,2.0"), "has 4 fields, and the header has 3"),
    ("sim unclosed quote", lambda d: edit_text(d / "simulations.csv", lambda ls: [ls[0], '"' + ls[1], *ls[2:], *["x" * 100] * 2000]), "is a quote never closed?"),
    ("sim unknown observable", _replace("simulations.csv", "d000,curve_00,", "d000,curve_99,"), "unknown observable_id"),
    ("sim unknown design", _replace("simulations.csv", "d000,curve_00,", "d999,curve_00,"), "unknown design_id"),
    ("sim duplicate pair", _replace("simulations.csv", "d000,curve_01,", "d000,curve_00,"), "duplicate (design_id, observable_id)"),
    ("sim missing pair", _drop_line("simulations.csv", 5), "missing pair"),
    ("sim uncertainty column", lambda d: edit_text(d / "simulations.csv", lambda ls: [ls[0] + ",standard_error"] + [ln + ",0.01" for ln in ls[1:]]), "set training_noise: independent_standard_errors"),
    ("sim inf", _replace("simulations.csv", "d000,curve_00,0.", "d000,curve_00,inf#"), "finite numbers"),
    ("constant observable", _constant_observable, "constant across the design"),
    # observables.csv
    ("obs duplicate", _append("observables.csv", "curve_00,again,dimensionless,curve,0"), "duplicate observable_id"),
    ("obs missing unit column", _replace("observables.csv", "observable_id,label,unit", "observable_id,label,units"), "missing required column"),
    ("obs labels with commas", lambda d: edit_text(d / "observables.csv", lambda ls: [ls[0]] + [ln.replace("Curve at", "Curve, at").replace("Scalar", "Scalar, ") for ln in ls[1:]]), "a text with a comma needs quotes"),
    ("obs a group called all", _replace("observables.csv", ",curve,", ",all,"), "the group 'all' stands for all the observables"),
    ("obs a group called as an observable", lambda d: edit_text(d / "observables.csv", lambda ls: [ln.replace(",scalar,", ",,").replace(",curve,", ",scalar_a,") for ln in ls]), "group name(s) 'scalar_a' are also observables without a group"),
    # parameters.yaml
    ("parameters in latin-1", _encode("parameters.yaml", "latin-1"), "not UTF-8 text"),
    ("prior bounds", _yaml("parameters.yaml", lambda p: p["parameters"][0]["prior"].update(minimum=2.0)), "must be below maximum"),
    ("prior infinite", _yaml("parameters.yaml", lambda p: p["parameters"][0]["prior"].update(maximum=float("inf"))), "finite"),
    ("prior unknown distribution", _yaml("parameters.yaml", lambda p: p["parameters"][0]["prior"].update(distribution="beta")), "beta"),
    ("prior normal without parameters", _yaml("parameters.yaml", lambda p: p["parameters"][0]["prior"].update(distribution="normal")), "mean"),
    ("prior normal unbounded", _yaml("parameters.yaml", lambda p: p["parameters"][0].update(prior={"distribution": "normal", "mean": 0.5, "sd": 0.1})), "needs 'minimum' and 'maximum'"),
    ("prior normal sd", _yaml("parameters.yaml", lambda p: p["parameters"][0].update(prior={"distribution": "normal", "mean": 0.5, "sd": 0.0, "minimum": 0.0, "maximum": 1.0})), "sd > 0"),
    ("prior lognormal negative", _yaml("parameters.yaml", lambda p: p["parameters"][0].update(prior={"distribution": "lognormal", "median": 1.0, "sigma": 0.1, "minimum": -1.0, "maximum": 1.0})), "positive values"),
    ("prior no mass", _yaml("parameters.yaml", lambda p: p["parameters"][0].update(prior={"distribution": "normal", "mean": 100.0, "sd": 0.01, "minimum": 0.0, "maximum": 1.0})), "no probability mass"),
    ("parameter unknown key", _yaml("parameters.yaml", lambda p: p["parameters"][0].update(scale="log")), "unknown key"),
    ("parameter duplicate", _yaml("parameters.yaml", lambda p: p["parameters"][1].update(name="theta_1")), "duplicate parameter"),
    ("parameter reserved", _yaml("parameters.yaml", lambda p: p["parameters"][1].update(name="log_prob")), "reserved"),
    ("parameter named joint", _yaml("parameters.yaml", lambda p: p["parameters"][1].update(name="joint")), "reserved"),
    # measurements.csv
    ("meas missing", _drop_line("measurements.csv", 3), "no measurement for observable"),
    ("meas unknown", _append("measurements.csv", "curve_99,1.0,0.1"), "unknown observable_id"),
    ("meas nonpositive se", _replace("measurements.csv", ",0.0205", ",0"), "must be positive"),
    ("meas extra column", lambda d: edit_text(d / "measurements.csv", lambda ls: [ls[0] + ",sys"] + [ln + ",0.1" for ln in ls[1:]]), "unsupported column"),
    # truth.yaml
    ("truth missing", _yaml("truth.yaml", lambda t: t["parameters"].pop("theta_2")), "missing ['theta_2']"),
]


@pytest.mark.parametrize("label, mutate, message", REJECTIONS, ids=[r[0] for r in REJECTIONS])
def test_invalid_inputs_are_rejected(example_dir, label, mutate, message):
    mutate(example_dir)
    with pytest.raises(InputError) as error:
        _load(example_dir)
    assert message in str(error.value)


def _set_cov(i, j, value):
    def mutate(example_dir):
        prefix = f"{i},{j},"
        edit_text(example_dir / "measurement_covariance.csv",
                  lambda ls: [prefix + value if ln.startswith(prefix) else ln for ln in ls])

    return mutate


FULL_REJECTIONS = [
    ("standard_error in full mode", lambda d: (d / "measurements_full.csv").write_text((d / "measurements.csv").read_text()), "'standard_error' column"),
    ("cov missing pair", _drop_line("measurement_covariance.csv", 2), "every ordered observable pair"),
    ("cov duplicate pair", _replace("measurement_covariance.csv", "curve_00,curve_01,", "curve_00,curve_00,"), "duplicate ordered pair"),
    ("cov asymmetric", _set_cov("curve_00", "curve_01", "0.0001"), "not symmetric"),
    ("cov nonpositive diagonal", _set_cov("curve_02", "curve_02", "0"), "diagonal variances must be positive"),
    ("cov correlation above one", lambda d: (_set_cov("curve_00", "curve_01", "1")(d), _set_cov("curve_01", "curve_00", "1")(d)), "outside [-1, 1]"),
]


@pytest.mark.parametrize("label, mutate, message", FULL_REJECTIONS, ids=[r[0] for r in FULL_REJECTIONS])
def test_invalid_full_covariance_inputs_are_rejected(example_dir, label, mutate, message):
    mutate(example_dir)
    with pytest.raises(InputError) as error:
        _load(example_dir, "config_full_covariance.yaml")
    assert message in str(error.value)


def test_non_positive_definite_covariance_is_rejected(example_dir, toy):
    ids = toy.OBSERVABLE_IDS
    n = len(ids)
    # Correlation 0.99 everywhere except one pair with -0.99: valid entries, invalid matrix.
    corr = np.full((n, n), 0.99)
    corr[0, 1] = corr[1, 0] = -0.99
    np.fill_diagonal(corr, 1.0)
    assert np.linalg.eigvalsh(corr)[0] < 0
    rows = ["observable_id_i,observable_id_j,covariance"]
    rows += [f"{a},{b},{corr[i, j]}" for i, a in enumerate(ids) for j, b in enumerate(ids)]
    (example_dir / "measurement_covariance.csv").write_text("\n".join(rows) + "\n")
    with pytest.raises(InputError, match="not positive definite"):
        _load(example_dir, "config_full_covariance.yaml")


def test_tiny_asymmetry_is_symmetrized_and_recorded(example_dir):
    reference = _load(example_dir, "config_full_covariance.yaml")
    value = reference.measurement_cov[0, 1] * (1 + 1e-12)
    _set_cov("curve_00", "curve_01", repr(float(value)))(example_dir)
    data = _load(example_dir, "config_full_covariance.yaml")
    assert np.array_equal(data.measurement_cov, data.measurement_cov.T)
    assert 0 < data.covariance_info["max_relative_asymmetry"] < 1e-8


def test_design_outside_prior_warns(example_dir):
    _set_design_row(1, ["1.5", "1.0"])(example_dir)
    with pytest.warns(PocketknifeWarning, match=r"design\.csv: design points outside the prior support"):
        _load(example_dir)


def test_example_loads_without_warnings(example_dir):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _load(example_dir)
        _load(example_dir, "config_full_covariance.yaml")


def test_numbers_are_parsed_exactly(example_dir):
    """Every written double reads back bit-identically, whatever the pandas version."""
    from bayesian_pocketknife.data import _parse_float

    rng = np.random.default_rng(0)
    values = np.concatenate([0.6 ** np.arange(1, 40), rng.uniform(-1, 1, 2000), 10 ** rng.uniform(-20, 20, 2000)])
    parsed = np.array([_parse_float(repr(float(v))) for v in values])
    np.testing.assert_array_equal(parsed, values)
    assert _parse_float(" 2.5e-3 ") == 2.5e-3
    for text in ["1_000", "1,5", "", "abc", "0x1p3"]:
        assert np.isnan(_parse_float(text)), text


def test_saved_tables_are_read_back_exactly(tmp_path):
    """pandas 2's default is off by up to 5e-13; the option that prevents it is deprecated in pandas 3."""
    values = np.random.default_rng(5).random(2000) * 10
    pd.DataFrame({"design_id": "007", "value": values}).to_csv(tmp_path / "table.csv", index=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = read_saved_table(tmp_path / "table.csv", dtype={"design_id": str})
    np.testing.assert_array_equal(table["value"].to_numpy(), values)
    assert set(table["design_id"]) == {"007"}


def test_saved_names_are_read_back_as_they_are(tmp_path):
    """pandas takes some words as missing values: here only an empty cell is."""
    names = ["NA", "null", "None", "nan", "N/A", "n1"]
    pd.DataFrame({"observable_id": names, "value": [1.0, np.nan, 3.0, 4.0, 5.0, 6.0]}).to_csv(tmp_path / "table.csv",
                                                                                              index=False)
    table = read_saved_table(tmp_path / "table.csv", dtype={"observable_id": str})
    assert list(table["observable_id"]) == names
    np.testing.assert_array_equal(table["value"].to_numpy(), [1.0, np.nan, 3.0, 4.0, 5.0, 6.0])


def test_one_group_called_all_may_hold_every_observable(example_dir):
    edit_text(example_dir / "observables.csv",
              lambda lines: [lines[0]] + [ln.replace(",curve,", ",all,").replace(",scalar,", ",all,") for ln in lines[1:]])
    assert set(_load(example_dir).observables["group"]) == {"all"}


def test_thousands_separators_are_rejected(example_dir):
    edit_text(example_dir / "design.csv", lambda ls: [ls[0], "d000,0.5,1_000", *ls[2:]])
    with pytest.raises(InputError, match="finite numbers"):
        _load(example_dir)


def _covariance(example_dir, cov, digits=17):
    """Write ``cov`` as the measurement covariance of the full-covariance example."""
    ids = _load(example_dir).observable_ids
    rows = ["observable_id_i,observable_id_j,covariance"]
    rows += [f"{a},{b},{cov[i, j]:.{digits}g}" for i, a in enumerate(ids) for j, b in enumerate(ids)]
    (example_dir / "measurement_covariance.csv").write_text("\n".join(rows) + "\n")


def test_a_singular_covariance_is_refused_whatever_the_rounding(example_dir):
    """A normalized spectrum's covariance is singular; whether its Cholesky factorization fails is chance."""
    rng = np.random.default_rng(1)
    for _ in range(12):
        p = rng.dirichlet(np.full(9, 5.0))
        _covariance(example_dir, (np.diag(p) - np.outer(p, p)) / 1000)
        with pytest.raises(InputError, match="not positive definite.*leave it out"):
            _load(example_dir, "config_full_covariance.yaml")


def test_a_nearly_singular_covariance_warns(example_dir):
    p = np.random.default_rng(2).dirichlet(np.full(9, 5.0))
    cov = (np.diag(p) - np.outer(p, p)) / 1000
    _covariance(example_dir, cov + np.diag(np.diag(cov)) * 1e-8)  # as if written with 8 digits
    with pytest.warns(PocketknifeWarning, match="nearly singular"):
        _load(example_dir, "config_full_covariance.yaml")
    _covariance(example_dir, cov + np.diag(np.diag(cov)) * 1e-3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _load(example_dir, "config_full_covariance.yaml")


def test_a_padded_group_name_is_refused(example_dir):
    """"curve " would be a group of its own, which a scale parameter of the group "curve" would skip."""
    _replace("observables.csv", ",curve,", ",curve ,")(example_dir)
    with pytest.raises(InputError, match="column 'group' has value.*whitespace: 'curve '"):
        _load(example_dir)


def test_blank_lines_do_not_disturb_the_messages(example_dir):
    edit_text(example_dir / "simulations.csv", lambda lines: ["", lines[0], "", *lines[1:]])
    _load(example_dir)
    edit_text(example_dir / "simulations.csv", lambda lines: [*lines[:6], "," + lines[6].split(",", 1)[1], *lines[7:]])
    with pytest.raises(InputError, match=r"'design_id' is empty in data row\(s\) 4 "):
        _load(example_dir)


def _vanishing(example_dir, size, name="scalar_a"):
    """One observable simulated as rounding errors of ``size`` around zero."""
    rng = np.random.default_rng(3)

    def change(lines):
        return [lines[0], *(f"{ln.rsplit(',', 1)[0]},{size * rng.normal():.17g}" if f",{name}," in ln else ln for ln in lines[1:])]

    edit_text(example_dir / "simulations.csv", change)


def test_an_observable_of_rounding_errors_is_refused(example_dir):
    """Scaled up to unit variance, it took principal components from the others: a posterior sd 7 times too large."""
    _vanishing(example_dir, 1e-17)
    with pytest.raises(InputError, match="'scalar_a' vary over the design by less than 1e-10 of their measurement error"):
        _load(example_dir)
    _vanishing(example_dir, 1e-3)
    _load(example_dir)


def test_a_constant_with_rounding_errors_is_a_constant(example_dir):
    values = iter(5.0 * (1 + 2e-16 * np.random.default_rng(4).integers(-3, 4, 50)))
    edit_text(example_dir / "simulations.csv", lambda lines: [lines[0], *(
        f"{ln.rsplit(',', 1)[0]},{next(values):.17g}" if ",scalar_a," in ln else ln for ln in lines[1:])])
    with pytest.raises(InputError, match="'scalar_a' are constant across the design"):
        _load(example_dir)


@pytest.mark.parametrize("prior, power, warns", [
    ({"distribution": "lognormal", "median": 14.0, "sigma": 0.05}, 1.0, True),
    ({"distribution": "lognormal", "median": 1.1, "sigma": 0.02}, 1.0, False),  # 10 % off
    ({"distribution": "lognormal", "median": 1.1, "sigma": 0.02}, -5.0, True),  # to the fifth power: 60 % off
    ({"distribution": "uniform", "minimum": 0.5, "maximum": 20.0}, 1.0, False),  # wide: 1 is inside
    ({"distribution": "normal", "mean": 1e-3, "sd": 1e-4, "minimum": 0.0005}, 1.0, True),
])
def test_a_scale_parameter_far_from_one_warns(example_dir, prior, power, warns):
    """The checks of the emulator compare with the measurement at scale parameters of 1."""
    edit_yaml(example_dir / "parameters.yaml", lambda c: c["parameters"].append(
        {"name": "norm", "prior": prior, "scales": [{"group": "curve", "power": power}]}))
    edit_yaml(example_dir / "truth.yaml", lambda c: c["parameters"].update(norm=1.0))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _load(example_dir)
    assert any("scale parameter 'norm' is centred at" in str(w.message) for w in caught) == warns


def test_a_posterior_far_from_a_scale_of_one_warns(example_dir):
    """A wide prior passes: that the normalization is 5 shows after the sampling only."""
    prior = {"distribution": "uniform", "minimum": 0.1, "maximum": 20.0}
    edit_yaml(example_dir / "parameters.yaml", lambda c: c["parameters"].append(
        {"name": "norm", "prior": prior, "scales": [{"group": "curve"}]}))
    edit_yaml(example_dir / "truth.yaml", lambda c: c["parameters"].update(norm=5.0))
    edit_yaml(example_dir / "config.yaml", lambda c: (
        c["inference"]["settings"].update(nwalkers=16, nsteps=300, discard=150), c.update(sensitivity={"enabled": False})))
    curve = pd.read_csv(example_dir / "observables.csv").query("group == 'curve'")["observable_id"]
    measured = pd.read_csv(example_dir / "measurements.csv")
    measured.loc[measured["observable_id"].isin(curve), "value"] *= 5.0
    measured.to_csv(example_dir / "measurements.csv", index=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        record = run_analysis(example_dir / "config.yaml")
    assert not any("the prior of the scale parameter" in str(w.message) for w in caught)
    [found] = [w for w in record.warnings if "the posterior of the scale parameter 'norm' is centred at" in w["message"]]
    assert found["stage"] == "inference" and "run again" in found["message"]

    parameters = record.dataset.parameters

    def warned(norm, power=1.0):
        terms = (replace(parameters[-1].scales[0], power=power),)
        with warnings.catch_warnings(record=True) as raised:
            warnings.simplefilter("always")
            warn_posterior_scale_far_from_one([*parameters[:-1], replace(parameters[-1], scales=terms)],
                                              np.tile([1e3] * (len(parameters) - 1) + [norm], (9, 1)))
        return len(raised)

    assert [warned(x) for x in (0.4, 0.6, 1.0, 1.9, 2.1)] == [1, 0, 0, 0, 1] and warned(1.3, 3.0) == 1


def test_an_unreadable_input_file_is_named(example_dir):
    path = example_dir / "design.csv"
    path.chmod(0)
    if os.access(path, os.R_OK):
        pytest.skip("this user may read every file")
    with pytest.raises(InputError, match="cannot read an input file.*design.csv"):
        _load(example_dir)
