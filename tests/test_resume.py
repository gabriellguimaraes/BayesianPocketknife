"""Interrupting, resuming and extending runs (`bpk resume`)."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import emcee
import h5py
import numpy as np
import pandas as pd
import pytest

import bayesian_pocketknife._signals as _signals
import bayesian_pocketknife.closure as closure
import bayesian_pocketknife.comparison as comparison
import bayesian_pocketknife.inference as inference
import bayesian_pocketknife.report as report
import bayesian_pocketknife.runner as runner
import bayesian_pocketknife.sensitivity as sensitivity
from bayesian_pocketknife.cli import main
from bayesian_pocketknife.config import load_config
from bayesian_pocketknife.errors import ConfigError, InputError, PocketknifeError, RunInterrupted
from bayesian_pocketknife.inference import check_continuation, read_chain_file, run_emcee
from bayesian_pocketknife.likelihood import Problem, UniformPrior
from bayesian_pocketknife.runner import LOCK_FILE, resume_run, run_analysis, run_in_use
from bayesian_pocketknife.sensitivity import run_sensitivity

from .conftest import EXAMPLE, edit_yaml

NSTEPS = 120
#: Outputs that must be byte-identical between an uninterrupted and a resumed run.
COMPARED = ["inference/posterior_samples.csv", "inference/posterior_summary.csv", "inference/extrapolation.json",
            "inference/closure.json", "predictions/posterior_predictive.csv", "validation/predictions.csv"]


def _quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


def _write_config(path: Path, output_root: Path, **inference) -> Path:
    def change(config):
        config["run"]["output_root"] = str(output_root)
        config["emulator"]["settings"]["optimizer_restarts"] = 1
        config["inference"]["settings"].update(nwalkers=8, nsteps=NSTEPS, discard=40)
        config["inference"]["settings"].update(inference)
        config["predictions"] = {"posterior_draws": 50}
        config["sensitivity"] = {"enabled": False}

    edit_yaml(path, change)
    return path


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    work = tmp_path_factory.mktemp("resume")
    example = work / "example"
    shutil.copytree(EXAMPLE, example, ignore=shutil.ignore_patterns("results", "__pycache__"))
    results = work / "results"
    config = example / "config.yaml"
    shutil.copy(config, example / "config_optimized.yaml")
    shutil.copy(config, example / "config_long.yaml")
    # Prior starts, so that the number of posterior evaluations before each step is known (signal_at).
    _write_config(config, results, initialization="prior")
    _write_config(example / "config_optimized.yaml", results, optimization={"candidates": 256, "starts": 2})
    _write_config(example / "config_long.yaml", results, initialization="prior", nsteps=200)
    reference = _quiet(run_analysis, config)
    return SimpleNamespace(config=config, optimized=example / "config_optimized.yaml",
                           long=example / "config_long.yaml", reference=reference, runs=results / "synthetic_example")


@pytest.fixture
def signal_at(monkeypatch):
    """Make Problem.log_posterior send ``signals`` to this process on its ``call``-th call."""

    def install(call: int, *signals: int) -> None:
        original = Problem.log_posterior
        count = {"calls": 0}

        def patched(self, theta):
            count["calls"] += 1
            if count["calls"] == call:
                for sig in signals:
                    os.kill(os.getpid(), sig)
            return original(self, theta)

        monkeypatch.setattr(Problem, "log_posterior", patched)

    return install


def _new_run(runs: Path, before: set[Path]) -> Path:
    (new,) = set(runs.iterdir()) - before
    return new


def _status(run_dir: Path) -> dict:
    return json.loads((run_dir / "status.json").read_text())


def _assert_same_results(expected: Path, actual: Path) -> None:
    a = emcee.backends.HDFBackend(str(expected / "inference" / "chain.h5"), read_only=True)
    b = emcee.backends.HDFBackend(str(actual / "inference" / "chain.h5"), read_only=True)
    np.testing.assert_array_equal(a.get_chain(), b.get_chain())
    np.testing.assert_array_equal(a.get_log_prob(), b.get_log_prob())
    np.testing.assert_array_equal(a.accepted, b.accepted)
    for name in COMPARED:
        assert (expected / name).read_bytes() == (actual / name).read_bytes(), name


# --------------------------------------------------------------------------- interrupted runs


def test_sigterm_stops_after_the_step_and_resume_reproduces_the_run(setup, signal_at, monkeypatch, capsys):
    # Call 1 scores the starting walkers; step k makes calls 2k and 2k + 1 (one per half-ensemble).
    signal_at(101, signal.SIGTERM)
    before = set(setup.runs.iterdir())
    assert _quiet(main, ["run", str(setup.config)]) == 4
    run_dir = _new_run(setup.runs, before)
    assert "bpk resume" in capsys.readouterr().err
    status = _status(run_dir)
    assert status["status"] == "interrupted" and status["failed_stage"] == "inference"
    assert status["error_type"] == "RunInterrupted" and "SIGTERM" in status["error"]
    assert read_chain_file(run_dir / "inference" / "chain.h5")["steps"] == 50  # step 50 was completed
    summary = (run_dir / "summary.md").read_text()
    assert "**interrupted**" in summary and f"bpk resume {run_dir}" in summary
    assert not (run_dir / "inference" / "posterior_samples.csv").exists()

    monkeypatch.undo()
    assert _quiet(main, ["resume", str(run_dir)]) == 0
    _assert_same_results(setup.reference.run_dir, run_dir)
    status = _status(run_dir)
    assert status["status"] == "completed" and status["error"] is None
    assert [r["previous_status"] for r in status["resumed"]] == ["interrupted"]
    diagnostics = json.loads((run_dir / "inference" / "diagnostics.json").read_text())
    assert diagnostics["resumes"] == [{"from_step": 50, "to_step": NSTEPS, "log_posterior_max_abs_difference": 0.0}]
    provenance = json.loads((run_dir / "provenance.json").read_text())
    assert len(provenance["resumed"]) == 1 and provenance["resumed"][0]["packages"]["emcee"]
    summary = (run_dir / "summary.md").read_text()
    assert "- Status: completed" in summary and "Resumed" in summary
    assert "continued from step 50 to 120" in summary
    assert "walkers started from independent prior draws" in summary
    with pytest.raises(ConfigError, match="has completed"):
        resume_run(run_dir)


def test_a_run_stopped_in_its_cross_validation_says_to_run_it_again(setup, tmp_path, monkeypatch, capsys):
    """Nothing can be resumed before the emulator is saved, so the advice is `bpk run`, not `bpk resume`; the
    summary is written, without the inflation factor that the cross-validation did not get to."""
    config = setup.config.with_name("config_stopped.yaml")
    shutil.copy(setup.config, config)

    def change(data):
        data["likelihood"]["emulator_inflation"] = "cross_validated"
        data["run"]["output_root"] = str(tmp_path / "results")

    edit_yaml(config, change)

    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "cross_validate", stop)
    assert _quiet(main, ["run", str(config)]) == 4
    (run_dir,) = (tmp_path / "results" / "synthetic_example").iterdir()
    again = f"bpk run {run_dir / 'config' / 'resolved.yaml'}"
    summary = (run_dir / "summary.md").read_text()
    for text in (capsys.readouterr().err, summary, (run_dir / "run.log").read_text()):
        assert "bpk resume" not in text and again in text
    assert "## Emulator validation (holdout)" in summary and "a factor that this run did not get to" in summary
    with pytest.raises(ConfigError, match="nothing to resume"):
        resume_run(run_dir)


def test_a_second_signal_stops_at_once_and_a_killed_run_resumes(setup, signal_at, monkeypatch):
    signal_at(101, signal.SIGINT, signal.SIGINT)
    before = set(setup.runs.iterdir())
    with pytest.raises(RunInterrupted, match="bpk resume"):
        _quiet(run_analysis, setup.config)
    run_dir = _new_run(setup.runs, before)
    assert read_chain_file(run_dir / "inference" / "chain.h5")["steps"] == 49  # step 50 abandoned
    # As if the process had been killed: status.json still says "running", and no process holds the lock.
    status = _status(run_dir)
    status.update(status="running", failed_stage=None, error=None, error_type=None, finished=None)
    (run_dir / "status.json").write_text(json.dumps(status))
    assert run_in_use(run_dir) is None

    monkeypatch.undo()
    record = _quiet(resume_run, run_dir)
    assert record.status == "completed" and record.resumed[0]["previous_status"] == "running"
    _assert_same_results(setup.reference.run_dir, run_dir)


def test_interruption_during_the_optimized_start(setup, signal_at, monkeypatch):
    reference = _quiet(run_analysis, setup.optimized)
    signal_at(3, signal.SIGTERM)  # during the L-BFGS-B refinement, before the chain file exists
    before = set(setup.runs.iterdir())
    with pytest.raises(RunInterrupted):
        _quiet(run_analysis, setup.optimized)
    run_dir = _new_run(setup.runs, before)
    assert _status(run_dir)["failed_stage"] == "inference"
    assert not (run_dir / "inference" / "chain.h5").exists()

    monkeypatch.undo()
    _quiet(resume_run, run_dir)
    _assert_same_results(reference.run_dir, run_dir)
    expected = json.loads((reference.run_dir / "inference" / "diagnostics.json").read_text())
    actual = json.loads((run_dir / "inference" / "diagnostics.json").read_text())
    assert actual["initialization"] == expected["initialization"]
    assert actual["initialization"]["method"] == "optimized" and actual["resumes"] == []


def test_status_is_current_after_each_stage(setup, monkeypatch):
    """What a killed run leaves behind: status.json as of its last finished stage."""
    seen = {}

    def snapshot(problem, backend_path, **kwargs):
        seen.update(json.loads((Path(backend_path).parent.parent / "status.json").read_text()))
        raise RuntimeError("stop here")

    monkeypatch.setattr(runner, "run_emcee", snapshot)
    with pytest.raises(RuntimeError, match="stop here"):
        _quiet(run_analysis, setup.config)
    assert seen["status"] == "running"
    assert set(seen["timings_seconds"]) == {"archive", "coverage", "validation", "emulator"}
    assert seen["n_warnings"] == len(seen["warnings"])
    assert not list(setup.runs.glob("*/*.partial"))


def test_a_run_that_failed_after_inference_is_finished(setup, monkeypatch):
    def explode(*args, **kwargs):
        raise RuntimeError("predictive stage exploded")

    monkeypatch.setattr(runner, "posterior_predictive", explode)
    before = set(setup.runs.iterdir())
    with pytest.raises(RuntimeError, match="exploded"):
        _quiet(run_analysis, setup.config)
    run_dir = _new_run(setup.runs, before)
    status = _status(run_dir)
    assert status["status"] == "failed" and status["failed_stage"] == "predictive"
    first = status["warnings"]
    monkeypatch.undo()

    # A resume that stops in its inference stage first removes the earlier attempt's marker of a finished
    # inference, so that `bpk sensitivity --run` cannot take half-rewritten outputs for a valid posterior.
    assert (run_dir / "inference" / "extrapolation.json").is_file()
    monkeypatch.setattr(runner, "posterior_coverage", explode)
    with pytest.raises(RuntimeError, match="exploded"):
        _quiet(resume_run, run_dir)
    monkeypatch.undo()
    assert not (run_dir / "inference" / "extrapolation.json").exists()
    status = _status(run_dir)
    status.update(status="running", failed_stage=None, error=None, error_type=None)  # as if killed
    (run_dir / "status.json").write_text(json.dumps(status))
    with pytest.raises(ConfigError, match="inference stage did not finish"):
        run_sensitivity(run_dir=run_dir)

    record = _quiet(resume_run, run_dir)
    _assert_same_results(setup.reference.run_dir, run_dir)
    assert record.inference.diagnostics["resumes"] == []  # the chain was complete
    status = _status(run_dir)
    assert status["resumed"][0]["previous_failed_stage"] == "predictive"
    # Warnings of the first attempt are kept, and those of the repeated inference stage not recorded twice.
    assert status["warnings"][: len(first)] == first
    inference = [w["message"] for w in status["warnings"] if w["stage"] == "inference"]
    assert inference and len(inference) == len(set(inference))


# --------------------------------------------------------------------------- interrupted studies


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM], ids=["SIGINT", "SIGTERM"])
@pytest.mark.parametrize("command, module, function, stage", [
    ("closure", closure, "_run_mock", "mocks"),
    ("sensitivity", sensitivity, "analyse", "sensitivity"),
    ("compare-emulators", comparison, "compare", "comparison"),
], ids=["closure", "sensitivity", "compare-emulators"])
def test_an_interrupted_study_says_so(setup, monkeypatch, capsys, command, module, function, stage, sig):
    def stopped(*args, **kwargs):
        os.kill(os.getpid(), sig)
        raise AssertionError("the signal did not stop the study")

    monkeypatch.setattr(module, function, stopped)
    folder = setup.runs.with_name(f"{setup.runs.name}-{command.removeprefix('compare-')}")
    before = set(folder.iterdir()) if folder.is_dir() else set()
    previous = signal.getsignal(signal.SIGTERM)
    assert _quiet(main, [command, str(setup.config)]) == 4
    assert signal.getsignal(signal.SIGTERM) == previous
    assert "it cannot be resumed: start it again" in capsys.readouterr().err
    status = _status(_new_run(folder, before))
    assert (status["status"], status["failed_stage"]) == ("interrupted", stage) and status["finished"]
    assert ("SIGTERM received" in status["error"]) == (sig == signal.SIGTERM)


SIGNALS = pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM], ids=["SIGINT", "SIGTERM"])


def _stop(sig, *_, **__):
    """Send ``sig`` to this process, which must not die of it."""
    assert signal.getsignal(sig) not in (signal.SIG_DFL, signal.SIG_IGN)
    os.kill(os.getpid(), sig)
    raise AssertionError("the signal did not stop the command")


@SIGNALS
@pytest.mark.parametrize("command, module", [
    ("run", runner), ("validate", runner), ("closure", closure), ("sensitivity", sensitivity),
    ("compare-emulators", comparison), ("resume", runner),
], ids=["run", "validate", "closure", "sensitivity", "compare-emulators", "resume"])
def test_a_signal_while_the_inputs_are_read(setup, tmp_path, monkeypatch, capsys, command, module, sig):
    """SIGTERM killed the command there: no message, and not the exit code 4 that says it can be started again."""
    monkeypatch.setattr(module, "load_dataset", partial(_stop, sig))
    before = [signal.getsignal(s) for s in _signals.STOPPING]
    target = str(setup.config)
    if command == "resume":
        target = str(_copy_run(setup.reference.run_dir, tmp_path / "stopped", status="interrupted",
                               failed_stage="inference", error_type="RunInterrupted"))
        status = (Path(target) / "status.json").read_bytes()
    folders = set(setup.runs.parent.glob("*/*"))
    assert main([command, target]) == 4
    assert "interrupted before anything was written: start it again" in capsys.readouterr().err
    assert set(setup.runs.parent.glob("*/*")) == folders
    assert [signal.getsignal(s) for s in _signals.STOPPING] == before and not _signals._received
    if command == "resume":
        assert (Path(target) / "status.json").read_bytes() == status


@SIGNALS
def test_a_signal_while_a_run_is_copied_leaves_no_copy(setup, tmp_path, monkeypatch, capsys, sig):
    monkeypatch.setattr(runner, "_restore", partial(_stop, sig))
    command = ["resume", str(setup.reference.run_dir), "--nsteps", "200", "--output-root", str(tmp_path)]
    assert main(command) == 4
    assert "interrupted before anything was written" in capsys.readouterr().err
    assert not [path for path in tmp_path.rglob("*") if path.is_file()]


@pytest.mark.parametrize("where", ["write_summary", "write_status"])
def test_a_second_signal_does_not_keep_the_state_from_being_written(setup, signal_at, monkeypatch, capsys, where):
    """Whoever presses Ctrl-C twice: the run is marked, has its summary, and the message says how to go on."""
    signal_at(101, signal.SIGINT)
    holder = report if where == "write_summary" else runner.RunRecord
    original = getattr(holder, where)

    def twice(record, *args):
        if record.status == "interrupted":
            os.kill(os.getpid(), signal.SIGINT)
        return original(record, *args)

    monkeypatch.setattr(holder, where, twice)
    before = set(setup.runs.iterdir())
    assert _quiet(main, ["run", str(setup.config)]) == 4
    run_dir = _new_run(setup.runs, before)
    error = capsys.readouterr().err
    assert f"bpk resume {run_dir}" in error and "before anything was written" not in error
    assert _status(run_dir)["status"] == "interrupted"
    assert f"bpk resume {run_dir}" in (run_dir / "summary.md").read_text()


def test_a_signal_lost_before_a_run_begins_is_found_when_it_does():
    """The command's handler is the run's too; a run within a command must not forget what the command received."""
    entered = []
    with pytest.raises(RunInterrupted, match="SIGTERM received"):
        with _signals.raised():
            with contextlib.suppress(RunInterrupted):  # as Python does in a weakref callback
                os.kill(os.getpid(), signal.SIGTERM)
            with _signals.raised():
                entered.append(True)
    assert not entered and not _signals._received
    with _signals.raised():
        outer = [signal.getsignal(s) for s in _signals.STOPPING]
        with _signals.raised():
            assert [signal.getsignal(s) for s in _signals.STOPPING] == outer
        assert [signal.getsignal(s) for s in _signals.STOPPING] == outer


def _running(group: int) -> list[str]:
    """The processes of a process group that have not ended, as `ps` shows them."""
    table = subprocess.run(["ps", "-A", "-ww", "-o", "pgid=,stat=,args="], capture_output=True, text=True, check=True).stdout
    rows = [line.split(None, 2) for line in table.splitlines()]
    return [row[-1] for row in rows if row[0] == str(group) and not row[1].startswith("Z")]


@pytest.mark.skipif(shutil.which("ps") is None, reason="needs ps")
def test_a_closure_stopped_by_sigterm_ends_its_workers(setup, tmp_path):
    command = [sys.executable, "-m", "bayesian_pocketknife.cli", "closure", str(setup.long), "--jobs", "2",
               "--output-root", str(tmp_path)]
    study = subprocess.Popen(command, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True,
                             start_new_session=True, env={**os.environ, "OPENBLAS_NUM_THREADS": "1"})
    try:
        assert any(" done" in line for line in study.stderr)  # the first mocks: the workers exist and have more to do
        assert sum("popen_loky" in process for process in _running(study.pid)) == 2, _running(study.pid)
        os.kill(study.pid, signal.SIGTERM)  # to the study alone, as `kill` does
        assert study.wait(timeout=60) == 4
        deadline = time.monotonic() + 30
        while _running(study.pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert _running(study.pid) == []
    finally:
        study.stderr.close()
        if study.poll() is None or _running(study.pid):
            os.killpg(study.pid, signal.SIGKILL)
        study.wait()


def test_an_interrupted_mock_stops_after_its_step(setup, signal_at, capsys):
    """Within a step emcee would print a traceback of its own; and a mock has no chain file to tell about."""
    signal_at(150, signal.SIGINT)
    folder = setup.runs.with_name(f"{setup.runs.name}-closure")
    before = set(folder.iterdir()) if folder.is_dir() else set()
    assert _quiet(main, ["closure", str(setup.config), "--mocks", "2"]) == 4
    run_dir = _new_run(folder, before)
    status = _status(run_dir)
    assert (status["error"], status["failed_stage"]) == ("RunInterrupted: SIGINT received", "mocks")
    out = capsys.readouterr()
    assert "Exception while calling" not in out.out + out.err and "nothing is saved" not in out.err
    # Nothing of `bpk run` is in the directory of a study: neither command looks for it.
    for command in (["resume", str(run_dir)], ["resume", str(run_dir), "--nsteps", "200"],
                    ["sensitivity", "--run", str(run_dir)]):
        assert main(command) == 2
        assert "was written by `bpk closure`, not by `bpk run`" in capsys.readouterr().err


# --------------------------------------------------------------------------- signals between and within stages


def _in_a_callback(sig):
    """Send ``sig`` inside a weakref callback, where Python drops the exception that its handler raises."""

    class Thing:
        pass

    thing = Thing()
    keep = weakref.ref(thing, lambda _: os.kill(os.getpid(), sig))
    del thing
    return keep


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM], ids=["SIGINT", "SIGTERM"])
@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_a_signal_whose_exception_python_dropped_still_stops_the_run(setup, monkeypatch, sig):
    monkeypatch.setattr(report, "make_figures", lambda record: _in_a_callback(sig) and [])
    before = set(setup.runs.iterdir())
    assert _quiet(main, ["run", str(setup.config)]) == 4
    run_dir = _new_run(setup.runs, before)
    status = _status(run_dir)
    assert (status["status"], status["failed_stage"]) == ("interrupted", "report")
    monkeypatch.undo()
    assert _quiet(main, ["resume", str(run_dir)]) == 0
    _assert_same_results(setup.reference.run_dir, run_dir)


def test_an_interruption_between_two_stages_says_so(setup, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner, "_analyse", lambda *args, **kwargs: os.kill(os.getpid(), signal.SIGTERM))
    before = set(setup.runs.iterdir())
    assert _quiet(main, ["run", str(setup.config)]) == 4
    run_dir = _new_run(setup.runs, before)
    assert "run interrupted after stage emulator (RunInterrupted: SIGTERM received)" in capsys.readouterr().err
    assert "- Stopped after stage emulator (" in (run_dir / "summary.md").read_text()
    with pytest.raises(ConfigError, match="was interrupted before its inference had finished"):
        run_sensitivity(run_dir=run_dir)
    monkeypatch.undo()

    # After the inference the samples are complete, whether the run stopped in a later stage or between two.
    monkeypatch.setattr(sensitivity, "analyse", lambda *args, **kwargs: pytest.fail("reached"))
    stopped = _copy_run(setup.reference.run_dir, tmp_path / "stopped", **{**INTERRUPTED, "failed_stage": None})
    with pytest.raises(pytest.fail.Exception, match="reached"):
        _quiet(run_sensitivity, run_dir=stopped, output_root=tmp_path)


def test_a_summary_that_cannot_be_written_leaves_a_valid_posterior(setup, tmp_path, monkeypatch):
    def full(record):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(report, "write_summary", full)
    before = set(setup.runs.iterdir())
    with pytest.raises(OSError, match="No space left"):
        _quiet(run_analysis, setup.config)
    run_dir = _new_run(setup.runs, before)
    assert (_status(run_dir)["status"], _status(run_dir)["failed_stage"]) == ("failed", "report")
    monkeypatch.setattr(sensitivity, "analyse", lambda *args, **kwargs: pytest.fail("reached"))
    with pytest.raises(pytest.fail.Exception, match="reached"):
        _quiet(run_sensitivity, run_dir=run_dir, output_root=tmp_path)


# --------------------------------------------------------------------------- extending a run


def test_extending_a_run_equals_a_fresh_longer_run(setup):
    source = setup.reference.run_dir
    snapshot = {p: p.read_bytes() for p in source.rglob("*") if p.is_file() and p.name != LOCK_FILE}
    record = _quiet(resume_run, source, nsteps=200)
    assert record.run_dir.parent == source.parent and record.run_dir != source
    assert snapshot == {p: p.read_bytes() for p in source.rglob("*") if p.is_file() and p.name != LOCK_FILE}

    fresh = _quiet(run_analysis, setup.long)
    _assert_same_results(fresh.run_dir, record.run_dir)
    status = _status(record.run_dir)
    extended = status["extended_from"]
    assert extended["run"] == str(source) and extended["chain_steps_copied"] == NSTEPS
    assert extended["nsteps"] == [NSTEPS, 200] and extended["discard"] == [40, 40]
    assert set(status["timings_seconds"]) >= {"validation", "emulator", "inference", "report"}
    assert "Extends run" in (record.run_dir / "summary.md").read_text()
    resolved = (record.run_dir / "config" / "resolved.yaml").read_text()
    assert "nsteps: 200" in resolved
    assert record.inference.diagnostics["resumes"][0]["from_step"] == NSTEPS
    provenance = json.loads((record.run_dir / "provenance.json").read_text())
    assert provenance["extended_from"]["run"] == str(source)


def test_a_new_burn_in_needs_no_sampling(setup):
    source = setup.reference.run_dir
    record = _quiet(resume_run, source, discard=80)
    a = emcee.backends.HDFBackend(str(source / "inference" / "chain.h5"), read_only=True)
    np.testing.assert_array_equal(a.get_chain(), record.inference.chain)
    assert record.inference.diagnostics["resumes"] == []
    samples = pd.read_csv(record.run_dir / "inference" / "posterior_samples.csv")
    assert samples["step"].min() == 80


def _copy_run(source: Path, destination: Path, **status_changes) -> Path:
    shutil.copytree(source, destination)
    if status_changes:
        status = _status(destination)
        status.update(status_changes)
        (destination / "status.json").write_text(json.dumps(status))
    return destination


INTERRUPTED = {"status": "interrupted", "failed_stage": "inference", "error": "RunInterrupted: SIGTERM received",
               "error_type": "RunInterrupted"}


@pytest.mark.parametrize("closure, expected", [
    ({"nsteps": 60}, {"nsteps": 60, "discard": 40}),  # with the new burn-in of 80 nothing would be left of its chains
    ({"nsteps": 60, "thin": 2}, {"nsteps": 60, "discard": 40, "thin": 2}),
    ({"nsteps": 100, "thin": 30}, {"nsteps": 100, "discard": 40, "thin": 30}),  # 20 steps left would be too few to thin
    ({"nsteps": 100}, {"nsteps": 100}),
    ({"nsteps": 60, "discard": 10}, {"nsteps": 60, "discard": 10}),
])
def test_a_longer_burn_in_leaves_the_closure_studys_chains_alone(setup, tmp_path, closure, expected):
    source = _copy_run(setup.reference.run_dir, tmp_path / "source")
    edit_yaml(source / "config" / "resolved.yaml", lambda c: c["closure"].update(inference=closure))
    record = _quiet(resume_run, source, discard=80, output_root=tmp_path / "results")
    assert record.config.inference.settings.discard == 80
    assert load_config(record.run_dir / "config" / "resolved.yaml").closure.inference == expected


def test_an_extension_that_leaves_fewer_steps_than_thin_is_refused(setup, tmp_path, monkeypatch):
    """The messages name the run that was given, not its copy, which is deleted."""
    source = _copy_run(setup.reference.run_dir, tmp_path / "source")
    edit_yaml(source / "config" / "resolved.yaml", lambda c: c["inference"]["settings"].update(thin=50))
    with pytest.raises(ConfigError, match=r"leave 40 steps, fewer than the thin \(50\) of .*source"):
        _quiet(resume_run, source, discard=80, output_root=tmp_path / "results")

    def unreadable(config):
        raise InputError(f"{config.path.parent.parent / 'inputs' / 'design.csv'}: no longer accepted")

    monkeypatch.setattr(runner, "load_dataset", unreadable)
    with pytest.raises(InputError) as error:
        _quiet(resume_run, source, nsteps=200, output_root=tmp_path / "results")
    assert str(error.value) == f"{source / 'inputs' / 'design.csv'}: no longer accepted"
    assert not list((tmp_path / "results").glob("*/*"))


# --------------------------------------------------------------------------- refusals


def test_resume_refusals_leave_the_run_unchanged(setup, tmp_path):
    source = setup.reference.run_dir
    with pytest.raises(ConfigError, match="not a run directory"):
        resume_run(tmp_path)
    with pytest.raises(ConfigError, match="has completed"):
        resume_run(source)
    assert main(["resume", str(source)]) == 2
    with pytest.raises(ConfigError, match="those of .* already"):
        resume_run(source, nsteps=NSTEPS)
    with pytest.raises(ConfigError, match="already holds 120 steps"):
        resume_run(source, nsteps=60)
    with pytest.raises(ConfigError, match="discard"):
        resume_run(source, discard=NSTEPS)

    held = _copy_run(source, tmp_path / "held", **INTERRUPTED)
    with runner._run_lock(held):
        assert "pid" in run_in_use(held)
        with pytest.raises(ConfigError, match="in use by another process"):
            resume_run(held)
        with pytest.raises(ConfigError, match="in use by another process"):
            resume_run(held, nsteps=200)
        with pytest.raises(ConfigError, match="in use by another process"):
            run_sensitivity(run_dir=held)

    checks = tmp_path / "check"
    old = _copy_run(source, checks / "old", **INTERRUPTED)
    provenance = json.loads((old / "provenance.json").read_text())
    del provenance["run_format"]
    (old / "provenance.json").write_text(json.dumps(provenance))
    early = _copy_run(source, checks / "early", **INTERRUPTED)
    (early / "emulator" / "metadata.json").unlink()
    tampered = _copy_run(source, checks / "tampered", **INTERRUPTED)
    with open(tampered / "inputs" / "measurements.csv", "a") as handle:
        handle.write("\n")
    flagged = _copy_run(source, checks / "flagged", status="failed", failed_stage="inference",
                        error="SamplerCheckError: ...", error_type="SamplerCheckError")
    changed = _copy_run(source, checks / "changed", **INTERRUPTED)
    shutil.copy(changed / "emulator_validation" / "model.joblib", changed / "emulator" / "model.joblib")
    cases = [(old, "does not record what resuming needs"), (early, "before its emulator was saved"),
             (tampered, "differs from the file the run started with"), (flagged, "failed its sampler checks"),
             (changed, "log posterior at the last saved walker positions")]
    for run_dir, message in cases:
        before = (run_dir / "status.json").read_bytes()
        with pytest.raises(PocketknifeError, match=message):
            _quiet(resume_run, run_dir)
        assert (run_dir / "status.json").read_bytes() == before, run_dir.name
    # An extension of a changed run is refused too, and leaves no new run directory behind.
    before = set(checks.iterdir())
    with pytest.raises(PocketknifeError, match="log posterior at the last saved walker positions"):
        _quiet(resume_run, changed, nsteps=200)
    assert set(checks.iterdir()) == before


def test_an_emulator_that_cannot_be_used_is_refused_before_copying(setup, tmp_path, monkeypatch):
    """The refusal names the run given, not its deleted copy, and says what to do; no new folder stays behind."""
    source = setup.reference.run_dir

    def refuse(directory):
        raise PocketknifeError(f"{directory}: fit it again")

    monkeypatch.setattr(runner, "load_emulator", refuse)
    with pytest.raises(ConfigError) as error:
        _quiet(resume_run, source, nsteps=200, output_root=tmp_path / "elsewhere")
    assert str(source / "emulator_validation") in str(error.value) and "resolved.yaml" in str(error.value)
    assert not (tmp_path / "elsewhere").exists()


def test_chi2_saved_without_the_applied_factor_is_not_called_overconfident(setup, tmp_path):
    """Versions 0.6.0 to 0.9.0 computed the cross-validated chi2/m and its warning at factor 1 whatever was
    applied: a run of theirs, extended now, must not present them as those of its likelihood."""
    example = tmp_path / "example"
    shutil.copytree(setup.config.parent, example)
    edit_yaml(example / "config.yaml", lambda c: (c["likelihood"].update(emulator_inflation=3.0),
                                                  c["run"].update(output_root=str(tmp_path / "results"))))
    run = _quiet(run_analysis, example / "config.yaml").run_dir
    message = ("cross-validated emulator errors are larger than the likelihood assumes: expected likelihood chi2/m at "
               "the true parameters is 2.39 instead of 1")
    metrics = json.loads((run / "validation" / "metrics.json").read_text())
    cv = metrics["cross_validation"]
    del cv["without_inflation"]
    cv.update(likelihood_chi2_per_observable=2.39, excess_z=9.0, warning=message)
    metrics["warnings"].append(message)
    (run / "validation" / "metrics.json").write_text(json.dumps(metrics))
    status = _status(run)
    status["warnings"].append({"stage": "validation", "category": "PocketknifeWarning", "message": message})
    (run / "status.json").write_text(json.dumps(status))

    record = _quiet(resume_run, run, nsteps=140)
    assert not any("larger than the likelihood assumes" in w["message"] for w in record.warnings)
    assert message not in record.validation.metrics["warnings"]
    summary = (record.run_dir / "summary.md").read_text()
    line = next(line for line in summary.splitlines() if line.startswith("- Cross-validation ("))
    assert "= n/a" in line and "without it 2.39" in line and "without the factor only" in line
    assert "overconfident" not in line


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="file permissions do not bind root")
def test_a_read_only_run_can_be_extended_elsewhere(setup, tmp_path):
    source = _copy_run(setup.reference.run_dir, tmp_path / "archive" / "synthetic_example" / "run")
    interrupted = _copy_run(setup.reference.run_dir, tmp_path / "archive" / "synthetic_example" / "stopped",
                            **INTERRUPTED)
    snapshot = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    paths = [tmp_path / "archive", *sorted((tmp_path / "archive").rglob("*"))]
    for path in paths:
        path.chmod(path.stat().st_mode & ~0o222)
    try:
        with pytest.raises(ConfigError, match="cannot create a run directory .* --output-root"):
            _quiet(resume_run, source, nsteps=200)
        with pytest.raises(ConfigError, match="cannot write in"):
            _quiet(resume_run, interrupted)
        with pytest.raises(ConfigError, match="only applies when a run is extended"):
            resume_run(interrupted, output_root=tmp_path / "elsewhere")
        record = _quiet(resume_run, source, nsteps=200, output_root=tmp_path / "elsewhere")
    finally:
        for path in paths:
            path.chmod(path.stat().st_mode | 0o200)
    assert record.run_dir.parent == tmp_path / "elsewhere" / "synthetic_example"
    assert snapshot == {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    resolved = (record.run_dir / "config" / "resolved.yaml").read_text()
    assert f"output_root: {tmp_path / 'elsewhere'}" in resolved
    fresh = _quiet(run_analysis, setup.long)
    _assert_same_results(fresh.run_dir, record.run_dir)


def test_exact_constraints_asked_for_on_the_command_line_are_archived(setup, tmp_path, monkeypatch):
    def stop(*args, **kwargs):
        raise RuntimeError("not needed here")

    monkeypatch.setattr(sensitivity, "analyse", stop)
    with pytest.raises(RuntimeError, match="not needed here"):
        _quiet(sensitivity.run_sensitivity, run_dir=setup.reference.run_dir, output_root=tmp_path, exact=True)
    (run_dir,) = (tmp_path / "synthetic_example-sensitivity").iterdir()
    assert load_config(run_dir / "config" / "resolved.yaml").sensitivity.constraints == "both"


def test_sensitivity_refuses_a_run_interrupted_before_its_posterior(setup, tmp_path):
    interrupted = _copy_run(setup.reference.run_dir, tmp_path / "interrupted", **INTERRUPTED)
    with pytest.raises(ConfigError, match="bpk resume"):
        run_sensitivity(run_dir=interrupted)


def test_a_run_is_found_from_inside_its_own_directory(setup, tmp_path, monkeypatch):
    """`bpk resume ..` wrote the new run into the source run, or copied a folder into itself without end."""
    source = _copy_run(setup.reference.run_dir, tmp_path / "synthetic_example" / "run")
    snapshot = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    for folder in ("figures", "emulator"):
        monkeypatch.chdir(source / folder)
        record = _quiet(resume_run, "..", discard=80)
        assert record.run_dir.parent == tmp_path / "synthetic_example"
    assert snapshot == {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    record = _quiet(resume_run, source, discard=80, output_root="~/results")
    assert record.run_dir.parent == tmp_path / "home" / "results" / "synthetic_example"
    assert not (tmp_path / "~").exists()


def test_warnings_about_the_inputs_are_not_repeated(setup, tmp_path):
    """Those that name the file name the archived copy after a resume."""
    example = tmp_path / "example"
    shutil.copytree(setup.config.parent, example)
    lines = (example / "design.csv").read_text().splitlines()
    first = lines[1].split(",")
    lines[1] = ",".join([first[0], "1.7", *first[2:]])  # beyond the prior
    (example / "design.csv").write_text("\n".join(lines) + "\n")
    edit_yaml(example / "config.yaml", lambda c: c["run"].update(output_root=str(tmp_path / "results")))
    record = _quiet(run_analysis, example / "config.yaml")
    outside = [w["message"] for w in record.warnings if "prior" in w["message"] and "design.csv" in w["message"]]
    assert outside, [w["message"] for w in record.warnings]
    longer = _quiet(resume_run, record.run_dir, nsteps=140)
    assert [w["message"] for w in longer.warnings if "design.csv" in w["message"]] == outside


def test_warnings_of_the_stages_that_run_again_are_dropped(setup, tmp_path):
    """The complete sensitivity section stood beside "sensitivity analysis failed ... Retry with"."""
    stopped = _copy_run(setup.reference.run_dir, tmp_path / "stopped", status="failed", failed_stage="report",
                        error="OSError: ...", error_type="OSError")
    status = _status(stopped)
    old = {"category": "PocketknifeWarning"}
    status["warnings"] = [{"stage": "validation", "message": "kept", **old},
                          {"stage": "sensitivity", "message": "sensitivity analysis failed: retry", **old}]
    (stopped / "status.json").write_text(json.dumps(status))
    messages = [w["message"] for w in _quiet(resume_run, stopped).warnings]
    assert "kept" in messages and not any("analysis failed" in m for m in messages)


@pytest.mark.parametrize("missing", ["validation", "coverage.json", "emulator_validation", "provenance.json"])
def test_incomplete_copies_are_refused(setup, tmp_path, missing):
    copy = _copy_run(setup.reference.run_dir, tmp_path / "runs" / "copy", **INTERRUPTED)
    path = copy / missing
    shutil.rmtree(path) if path.is_dir() else path.unlink()
    for options in ({}, {"nsteps": 200}):
        with pytest.raises(ConfigError, match="rerun it with `bpk run"):
            _quiet(resume_run, copy, **options)
    assert list((tmp_path / "runs").iterdir()) == [copy]
    # Killed while its inputs were copied: not "written by an earlier version".
    shutil.rmtree(copy / "emulator")
    with pytest.raises(ConfigError, match="stopped before its emulator was saved"):
        resume_run(copy)


# --------------------------------------------------------------------------- run_emcee


class Gaussian:
    """A correlated 2-d Gaussian posterior on [-5, 5]^2; ``hook`` runs at each log-posterior call."""

    def __init__(self, hook=None):
        self.prior = UniformPrior(["a", "b"], [-5.0, -5.0], [5.0, 5.0])
        self.parameter_names, self.ndim = ("a", "b"), 2
        self.precision = np.linalg.inv([[1.0, 0.6], [0.6, 0.5]])
        self.hook, self.calls = hook, 0

    def log_posterior(self, theta):
        self.calls += 1
        if self.hook is not None:
            self.hook(self.calls)
        theta = np.atleast_2d(theta)
        return np.where(self.prior.in_support(theta), -0.5 * np.einsum("ni,ij,nj->n", theta, self.precision, theta),
                        -np.inf)


SAMPLING = {"nwalkers": 8, "nsteps": 300, "discard": 50, "init_seed": 3, "sampler_seed": 4,
            "moves": [("stretch", 0.7), ("de", 0.3)], "initialization": "prior"}  # known calls before each step


def _sigint_at(call):
    def hook(calls):
        if calls == call:
            os.kill(os.getpid(), signal.SIGINT)

    return hook


def test_run_emcee_resumes_bit_for_bit(tmp_path):
    reference = run_emcee(Gaussian(), **SAMPLING)
    path = tmp_path / "chain.h5"
    with pytest.raises(RunInterrupted, match="after step 70"):
        run_emcee(Gaussian(_sigint_at(141)), **SAMPLING, backend_path=path, interruptible=True)
    assert read_chain_file(path)["steps"] == 70
    assert check_continuation(Gaussian(), path, **SAMPLING)["steps"] == 70
    resumed = run_emcee(Gaussian(), **SAMPLING, backend_path=path, resume=True)
    np.testing.assert_array_equal(resumed.chain, reference.chain)
    np.testing.assert_array_equal(resumed.log_prob, reference.log_prob)
    np.testing.assert_array_equal(resumed.acceptance_fraction, reference.acceptance_fraction)
    assert resumed.diagnostics["resumes"][0]["from_step"] == 70
    # Resuming a complete chain samples nothing more.
    again = run_emcee(Gaussian(), **SAMPLING, backend_path=path, resume=True)
    np.testing.assert_array_equal(again.chain, reference.chain)
    assert len(again.diagnostics["resumes"]) == 1


def test_signals_are_restored_and_ignored_off_the_main_thread(tmp_path):
    before = (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM))
    run_emcee(Gaussian(), **SAMPLING, backend_path=tmp_path / "chain.h5", interruptible=True)
    assert (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)) == before
    # Signal handlers can only be set in the main thread; elsewhere the run is simply not interruptible.
    with ThreadPoolExecutor(1) as pool:
        result = pool.submit(run_emcee, Gaussian(), **SAMPLING, interruptible=True).result()
    np.testing.assert_array_equal(result.chain, run_emcee(Gaussian(), **SAMPLING).chain)


def test_run_emcee_resume_checks(tmp_path):
    path = tmp_path / "chain.h5"
    with pytest.raises(PocketknifeError, match="needs the chain file"):
        run_emcee(Gaussian(), **SAMPLING, resume=True)
    # No file yet: resume starts afresh.
    fresh = run_emcee(Gaussian(), **SAMPLING, backend_path=path, resume=True)
    np.testing.assert_array_equal(fresh.chain, run_emcee(Gaussian(), **SAMPLING).chain)
    with pytest.raises(PocketknifeError, match="refusing to overwrite"):
        run_emcee(Gaussian(), **SAMPLING, backend_path=path)
    with pytest.raises(PocketknifeError, match=r"different settings \(sampler_seed"):
        run_emcee(Gaussian(), **{**SAMPLING, "sampler_seed": 5}, backend_path=path, resume=True)
    with pytest.raises(PocketknifeError, match="already holds 300 steps"):
        run_emcee(Gaussian(), **{**SAMPLING, "nsteps": 200}, backend_path=path, resume=True)

    class Shifted(Gaussian):
        def log_posterior(self, theta):
            return super().log_posterior(theta) + 1e-3

    with pytest.raises(PocketknifeError, match="differs from the stored values"):
        run_emcee(Shifted(), **{**SAMPLING, "nsteps": 400}, backend_path=path, resume=True)
    # A chain file not written by run_emcee.
    foreign = tmp_path / "foreign.h5"
    backend = emcee.backends.HDFBackend(str(foreign))
    backend.reset(8, 2)
    with pytest.raises(PocketknifeError, match="no BayesianPocketknife sampling record"):
        run_emcee(Gaussian(), **SAMPLING, backend_path=foreign, resume=True)
    with h5py.File(path, "r") as handle:
        assert json.loads(handle.attrs["bpk_sampling"])["moves"] == [["stretch", 0.7], ["de", 0.3]]


def test_a_second_signal_during_a_step_write_waits_until_it_is_written(tmp_path, monkeypatch):
    reference = run_emcee(Gaussian(), **SAMPLING)
    original = emcee.backends.HDFBackend.save_step
    count = {"steps": 0}

    def save_step(self, state, accepted):
        count["steps"] += 1
        if count["steps"] == 70:  # both signals arrive while step 70 is being written
            os.kill(os.getpid(), signal.SIGINT)
            os.kill(os.getpid(), signal.SIGINT)
        original(self, state, accepted)

    monkeypatch.setattr(emcee.backends.HDFBackend, "save_step", save_step)
    path = tmp_path / "chain.h5"
    with pytest.raises(RunInterrupted, match="received twice: sampling stopped after step 70"):
        run_emcee(Gaussian(), **SAMPLING, backend_path=path, interruptible=True)
    monkeypatch.undo()
    assert read_chain_file(path)["steps"] == 70
    resumed = run_emcee(Gaussian(), **SAMPLING, backend_path=path, resume=True)
    np.testing.assert_array_equal(resumed.chain, reference.chain)
    np.testing.assert_array_equal(resumed.acceptance_fraction, reference.acceptance_fraction)


def test_the_chain_file_never_exists_without_its_records(tmp_path, monkeypatch):
    def stopped(*args, **kwargs):
        raise RunInterrupted("SIGTERM received")  # e.g. between creating the file and writing its records

    monkeypatch.setattr(inference, "_write_chain_attributes", stopped)
    path = tmp_path / "chain.h5"
    with pytest.raises(RunInterrupted):
        run_emcee(Gaussian(), **SAMPLING, backend_path=path)
    monkeypatch.undo()
    assert not path.exists() and (tmp_path / "chain.h5.partial").exists()
    resumed = run_emcee(Gaussian(), **SAMPLING, backend_path=path, resume=True)
    np.testing.assert_array_equal(resumed.chain, run_emcee(Gaussian(), **SAMPLING).chain)
    assert not (tmp_path / "chain.h5.partial").exists()


def test_ignored_signals_stay_ignored(tmp_path):
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)  # as for a background job started from a script
    try:
        result = run_emcee(Gaussian(_sigint_at(141)), **SAMPLING, backend_path=tmp_path / "chain.h5",
                           interruptible=True)
        assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
    except RunInterrupted:  # a KeyboardInterrupt: let it fail this test, not stop the session
        pytest.fail("an ignored SIGINT stopped the sampling")
    finally:
        signal.signal(signal.SIGINT, previous)
    np.testing.assert_array_equal(result.chain, run_emcee(Gaussian(), **SAMPLING).chain)
    previous = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        with _signals.raised():
            os.kill(os.getpid(), signal.SIGTERM)
            assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_unchanged_infinite_log_posteriors_count_as_unchanged():
    stored = np.array([-1.0, -np.inf, -3.0])
    assert np.max(inference._log_posterior_change(stored.copy(), stored)) == 0.0
    assert np.max(inference._log_posterior_change(np.array([-1.0, -2.0, -3.0]), stored)) == np.inf
    assert np.isnan(np.max(inference._log_posterior_change(np.array([np.nan, -np.inf, -3.0]), stored)))


def test_numpy_integer_seeds(tmp_path):
    path = tmp_path / "chain.h5"
    sampling = {**SAMPLING, "nwalkers": np.int64(8), "init_seed": np.int64(3), "sampler_seed": np.uint32(4)}
    result = run_emcee(Gaussian(), **sampling, backend_path=path)
    json.dumps(result.settings)  # plain values
    np.testing.assert_array_equal(result.chain, run_emcee(Gaussian(), **SAMPLING).chain)
    # The same seeds as Python integers continue the chain.
    longer = run_emcee(Gaussian(), **{**SAMPLING, "nsteps": 400}, backend_path=path, resume=True)
    np.testing.assert_array_equal(longer.chain, run_emcee(Gaussian(), **{**SAMPLING, "nsteps": 400}).chain)


class Offset(Gaussian):
    """A log posterior near -1e4, as early in a burn-in with many observables."""

    scale = 1.0

    def log_posterior(self, theta):
        return (super().log_posterior(theta) - 1.0e4) * self.scale


def test_the_tolerance_grows_with_the_size_of_the_log_posterior(tmp_path):
    path = tmp_path / "chain.h5"
    run_emcee(Offset(), **SAMPLING, backend_path=path)
    rounding = Offset()
    rounding.scale = 1.0 + 1.0e-9  # changes it by about 1e-5 nats: more than 1e-6, but only rounding-sized
    resumed = run_emcee(rounding, **{**SAMPLING, "nsteps": 320}, backend_path=path, resume=True)
    assert 1.0e-6 < resumed.diagnostics["resumes"][0]["log_posterior_max_abs_difference"] < 1.0e-4
    changed = Offset()
    changed.scale = 1.0 + 1.0e-6  # about 1e-2 nats
    with pytest.raises(PocketknifeError, match="differs from the stored values"):
        run_emcee(changed, **{**SAMPLING, "nsteps": 340}, backend_path=path, resume=True)


def test_an_interrupted_chain_without_a_file_says_so():
    with pytest.raises(RunInterrupted, match=r"after step \d+, and nothing is saved \(no backend_path\)"):
        run_emcee(Gaussian(_sigint_at(141)), **SAMPLING, interruptible=True)


def test_a_chain_whose_last_step_cannot_be_read_is_explained(tmp_path, monkeypatch):
    """After a full disk the file opens, but reading its last steps fails."""
    path = tmp_path / "chain.h5"
    run_emcee(Gaussian(), **SAMPLING, backend_path=path)

    def unreadable(self):
        raise OSError("Can't synchronously read data")

    monkeypatch.setattr(emcee.backends.HDFBackend, "get_last_sample", unreadable)
    with pytest.raises(PocketknifeError, match="cannot read the chain file.*Deleting it"):
        run_emcee(Gaussian(), **{**SAMPLING, "nsteps": 400}, backend_path=path, resume=True)
