"""Minimal command-line interface: ``bpk validate``, ``bpk run``, ``bpk resume``, ``bpk closure``,
``bpk sensitivity`` and ``bpk compare-emulators``."""

from __future__ import annotations

import argparse
import logging
import sys

from . import __version__, _signals
from .errors import CalibrationCheckError, PocketknifeError, RunInterrupted, SamplerCheckError


def _check_lines(result) -> list[str]:
    """What `bpk validate` prints."""
    s, settings = result.summary, result.config.emulator.settings
    lines = [f"configuration: {result.config.path}",
             f"  parameters ({s['n_parameter']}): {', '.join(result.dataset.parameter_names)}"]
    for name, terms in s["scale_parameters"].items():
        lines.append(f"  scale parameter {name} (not emulated): multiplies {'; '.join(terms)}")
    lines += [f"  observables: {s['n_observable']}",
              f"  design points: {s['n_design']} ({s['n_train']} training / {s['n_test']} held out)"]
    if "multifidelity" in s:
        mf = s["multifidelity"]
        lines.append(f"  source runs (multifidelity, {mf['model']} model, {mf['implementation']}): {mf['n_source']}; "
                     f"target points with a source run: {mf['nested_target_points']}; held-out points' source runs: "
                     f"{'dropped' if mf['source_counterparts'] == 'drop' else 'kept'}")
    prior = f" ({settings.averaging.prior if settings.averaging else 'saas'} prior)"
    lines += [f"  emulator: {s['backend']}, GP hyperparameters {s['hyperparameters']}"
              + (prior if s["hyperparameters"] == "averaged" else ""),
              f"  PCA components: {s['pca_components']}",
              f"  training noise: {s['training_noise']}"]
    if "runs_that_share_no_noise" in s:
        lines.append(f"    the {' and '.join(s['runs_that_share_no_noise'])} runs share no noise (no common column in "
                     "their factor): treated as independent runs, not as common random numbers")
    lines.append(f"  output scaling before PCA: {s['output_scaling']}")
    if "simulation_se_over_measurement_sd" in s:
        r = s["simulation_se_over_measurement_sd"]
        lines.append(f"  simulation standard error / measurement sd: median {r['median_over_observables']:.3g}, "
                     f"max {r['max']:.3g} ({r['max_observable']})")
    lines += [f"  measurement covariance: {s['measurement_covariance']}",
              f"  truth given: {'yes' if s['truth_given'] else 'no'}",
              f"  walker initialization: {s['walker_initialization']}; sampler flags: {s['on_diagnostic_flags']}",
              f"  emcee moves: {s['moves']}",
              f"  output root: {result.config.output_root}",
              f"  prior volume far from design points: {result.coverage['prior_fraction_far_from_design']:.1%}"]
    if result.warnings:
        lines += ["warnings:"] + [f"  - {message}" for message in result.warnings]
    return lines + ["inputs and configuration are valid"]


EXIT_STATUS = ("Exit status: 0 completed, 2 invalid configuration or inputs, 3 sampler checks failed (with "
               "inference.settings.on_diagnostic_flags: fail), 4 interrupted (resumable with `bpk resume` once the "
               "emulator is saved).")


def build_parser() -> argparse.ArgumentParser:
    """The `bpk` command with all its options."""
    parser = argparse.ArgumentParser(
        prog="bpk", description="BayesianPocketknife: emulator-based Bayesian inference",
        epilog="Documentation: https://github.com/gabriellguimaraes/BayesianPocketknife/tree/main/manual")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("validate", help="check the configuration and inputs; writes nothing")
    check.add_argument("config", help="path to config.yaml")
    run = commands.add_parser(
        "run",
        help="run the full analysis into a new run directory",
        description="Ctrl-C or SIGTERM stops the run (during sampling, after the current step) and marks it "
        "interrupted; `bpk resume` continues it if the emulator was already saved. " + EXIT_STATUS,
    )
    run.add_argument("config", help="path to config.yaml")
    run.add_argument("--output-root", help="override run.output_root (relative to the current directory)")
    run.add_argument("--progress", action="store_true", help="show the emcee progress bar (needs tqdm)")
    resume = commands.add_parser(
        "resume",
        help="finish an interrupted run, or extend a run's chain into a new run directory",
        description="Without options: finish an interrupted or failed run in its own directory, from its saved "
        "emulators and chain (the outputs equal those of an uninterrupted run). With --nsteps/--discard: copy "
        "the run (completed or not) into a new run directory with these values and continue its chain. "
        + EXIT_STATUS,
    )
    resume.add_argument("run_dir", help="a `bpk run` directory (only one you trust: its emulators are loaded with "
                                        "joblib, i.e. pickle, which can run code)")
    resume.add_argument("--nsteps", type=int, help="new total number of steps (writes a new run directory)")
    resume.add_argument("--discard", type=int, help="new burn-in (writes a new run directory)")
    resume.add_argument("--output-root", help="with --nsteps/--discard: put the new run in "
                                              "<output root>/<run name>/ instead of next to the source run")
    resume.add_argument("--progress", action="store_true", help="show the emcee progress bar (needs tqdm)")
    closure = commands.add_parser(
        "closure",
        help="closure study: analyse held-out design points (or validation points) as mock data and check "
             "calibration",
        description="Exit status: 0 completed, 2 invalid configuration or inputs, "
        "3 calibration flags raised (with closure.on_diagnostic_flags: fail), "
        "4 interrupted by Ctrl-C or SIGTERM (it cannot be resumed).",
    )
    closure.add_argument("config", help="path to config.yaml")
    closure.add_argument("--mocks", type=int, help="number of mocks (overrides closure.mocks)")
    closure.add_argument("--jobs", type=int, default=1, help="parallel processes (default 1)")
    closure.add_argument("--output-root", help="override run.output_root (relative to the current directory)")
    sens = commands.add_parser(
        "sensitivity",
        help="sensitivity analysis: Sobol indices and which observables constrain which parameters",
        description="From a configuration: the emulator is fitted on all design points and the constraints are "
        "evaluated at prior draws (no measured values used). With --run: that run's emulator and posterior.",
    )
    sens.add_argument("config", nargs="?", help="path to config.yaml (or use --run)")
    sens.add_argument("--run", dest="run_dir",
                      help="a completed `bpk run` directory (only one you trust: its emulator is loaded with "
                           "joblib, i.e. pickle, which can run code)")
    sens.add_argument("--exact", action="store_true",
                      help="also rerun the inference with each observable group left out (needs --run)")
    sens.add_argument("--output-root", help="override run.output_root (relative to the current directory)")
    comparison = commands.add_parser(
        "compare-emulators",
        help="fit several emulators to the same data and compare their errors, stated errors and times",
        description="Judged at the validation points if the configuration gives them, otherwise by the same "
        "cross-validation folds for every emulator. comparison.emulators lists the emulators; by default: the "
        "configured one, scikit-learn's best fit and averaged hyperparameters, GPy and surmise. One that fails or "
        "does not support the data is listed with the reason. No inference is run.",
    )
    comparison.add_argument("config", help="path to config.yaml")
    comparison.add_argument("--output-root", help="override run.output_root (relative to the current directory)")
    return parser


def _command(args: argparse.Namespace) -> list[str]:
    """Run the command; returns the lines to print when it is done."""
    if args.command == "sensitivity":
        from .sensitivity import run_sensitivity

        record = run_sensitivity(args.config, run_dir=args.run_dir, output_root=args.output_root,
                                 exact=True if args.exact else None)
        lines = [f"sensitivity analysis completed ({record.sensitivity.mode} points)"]
    elif args.command == "compare-emulators":
        from .comparison import error_text, run_comparison
        from .validation import inflation_text

        record = run_comparison(args.config, output_root=args.output_root)
        lines = [f"  {row['emulator']}: not compared: {row['failed']}" if isinstance(row["failed"], str) else
                 f"  {row['emulator']}: error {error_text(row)}, stated {row['stated_error']:.3g}, factor needed: "
                 f"{inflation_text(row['factor_needed'], '.2f')}, fit {row['fit_seconds']:.2g} s, prediction "
                 f"{row['predict_milliseconds']:.2g} ms" for _, row in record.comparison.table.iterrows()]
    elif args.command == "closure":
        from .closure import run_closure
        from .validation import inflation_text

        record = run_closure(args.config, output_root=args.output_root, mocks=args.mocks, jobs=args.jobs)
        lines = [f"closure study completed: {record.n_mocks} mocks"]
        if record.point_check is not None:
            joint = record.point_check["joint"]
            lines.append(f"  validation points: chi2 {joint['chi2_observed']:.1f} vs {joint['chi2_expected']:.1f} "
                         f"expected; factor needed: {inflation_text(joint['factor'], '.2f')}, applied: "
                         f"{record.point_check['applied_factor']:.3g}")
        lines += [f"  {name}: 68% coverage {info['coverage']['0.68']:.2f}, 95% coverage {info['coverage']['0.95']:.2f}; "
                  f"{info['verdict']}" for name, info in record.calibration["quantities"].items()]
    elif args.command == "validate":
        from .runner import check_inputs

        return _check_lines(check_inputs(args.config))
    elif args.command == "resume":
        from .runner import resume_run

        record = resume_run(args.run_dir, nsteps=args.nsteps, discard=args.discard, progress=args.progress,
                            output_root=args.output_root)
        lines = [f"run completed: {record.run_dir}"]
    else:
        from .runner import run_analysis

        record = run_analysis(args.config, output_root=args.output_root, progress=args.progress)
        lines = [f"run completed: {record.run_dir}"]
    return lines + [f"summary: {record.run_dir / 'summary.md'}"]


def _interruption(error: BaseException | None) -> str:
    """What to say of an interruption: the message of the run or study that it stopped (its cause is the signal), also
    if a second signal came after it.  Without one it came earlier, while the inputs were read."""
    while error is not None:
        if isinstance(error, RunInterrupted) and error.__cause__ is not None:
            return f"interrupted: {error}"
        error = error.__context__
    return "interrupted before anything was written: start it again"


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    # BPK's own progress messages; of other libraries (GPy logs every fit) only the warnings.
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    logging.getLogger("bayesian_pocketknife").setLevel(logging.INFO)
    if hasattr(sys.stdout, "reconfigure"):  # a name the terminal's encoding lacks must not stop a finished run
        sys.stdout.reconfigure(errors="backslashreplace")
    try:
        with _signals.raised():
            lines = _command(args)
    except KeyboardInterrupt as error:
        print(_interruption(error), file=sys.stderr)
        return 4
    except SamplerCheckError as error:
        print(f"sampler checks failed: {error}", file=sys.stderr)
        return 3
    except CalibrationCheckError as error:
        print(f"calibration checks failed: {error}", file=sys.stderr)
        return 3
    except PocketknifeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print("\n".join(lines))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
