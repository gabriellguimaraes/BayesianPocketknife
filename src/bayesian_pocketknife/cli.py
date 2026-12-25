"""Minimal command-line interface: ``bpk validate``, ``bpk run``, ``bpk resume``, ``bpk closure``,
``bpk sensitivity`` and ``bpk compare-emulators``."""

from __future__ import annotations

import argparse
import logging
import sys

from . import __version__
from .errors import CalibrationCheckError, PocketknifeError, RunInterrupted, SamplerCheckError


def _print_check(result) -> None:
    s = result.summary
    print(f"configuration: {result.config.path}")
    print(f"  parameters ({s['n_parameter']}): {', '.join(result.dataset.parameter_names)}")
    for name, terms in s["scale_parameters"].items():
        print(f"  scale parameter {name} (not emulated): multiplies {'; '.join(terms)}")
    print(f"  observables: {s['n_observable']}")
    print(f"  design points: {s['n_design']} ({s['n_train']} training / {s['n_test']} held out)")
    if "multifidelity" in s:
        mf = s["multifidelity"]
        print(f"  source runs (multifidelity, {mf['model']} model, {mf['implementation']}): {mf['n_source']}; "
              f"target points with a source run: {mf['nested_target_points']}; held-out points' source runs: "
              f"{'dropped' if mf['source_counterparts'] == 'drop' else 'kept'}")
    averaging = result.config.emulator.settings.averaging
    print(f"  emulator: {s['backend']}, GP hyperparameters {s['hyperparameters']}"
          + (f" ({averaging.prior if averaging else 'saas'} prior)" if s["hyperparameters"] == "averaged" else ""))
    print(f"  PCA components: {s['pca_components']}")
    print(f"  training noise: {s['training_noise']}")
    if "runs_that_share_no_noise" in s:
        print(f"    the {' and '.join(s['runs_that_share_no_noise'])} runs share no noise (no common column in their "
              "factor): treated as independent runs, not as common random numbers")
    print(f"  output scaling before PCA: {s['output_scaling']}")
    if "simulation_se_over_measurement_sd" in s:
        r = s["simulation_se_over_measurement_sd"]
        print(
            f"  simulation standard error / measurement sd: median {r['median_over_observables']:.3g}, "
            f"max {r['max']:.3g} ({r['max_observable']})"
        )
    print(f"  measurement covariance: {s['measurement_covariance']}")
    print(f"  truth given: {'yes' if s['truth_given'] else 'no'}")
    print(f"  walker initialization: {s['walker_initialization']}; sampler flags: {s['on_diagnostic_flags']}")
    print(f"  emcee moves: {s['moves']}")
    print(f"  output root: {result.config.output_root}")
    far = result.coverage["prior_fraction_far_from_design"]
    print(f"  prior volume far from design points: {far:.1%}")
    if result.warnings:
        print("warnings:")
        for message in result.warnings:
            print(f"  - {message}")
    print("inputs and configuration are valid")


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


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if args.command == "sensitivity":
            from .sensitivity import run_sensitivity

            record = run_sensitivity(args.config, run_dir=args.run_dir, output_root=args.output_root,
                                     exact=True if args.exact else None)
            print(f"sensitivity analysis completed ({record.sensitivity.mode} points)")
            print(f"summary: {record.run_dir / 'summary.md'}")
        elif args.command == "compare-emulators":
            from .comparison import run_comparison
            from .validation import inflation_text

            record = run_comparison(args.config, output_root=args.output_root)
            for _, row in record.comparison.table.iterrows():
                if isinstance(row["failed"], str):
                    print(f"  {row['emulator']}: not compared: {row['failed']}")
                    continue
                factor = None if row["factor_needed"] != row["factor_needed"] else row["factor_needed"]
                print(f"  {row['emulator']}: error {row['error']:.3g}, stated {row['stated_error']:.3g}, factor needed "
                      f"{inflation_text(factor, '.2f')}, fit {row['fit_seconds']:.2g} s, prediction "
                      f"{row['predict_milliseconds']:.2g} ms")
            print(f"summary: {record.run_dir / 'summary.md'}")
        elif args.command == "closure":
            from .closure import run_closure
            from .validation import inflation_text

            record = run_closure(args.config, output_root=args.output_root, mocks=args.mocks, jobs=args.jobs)
            calibration = record.calibration
            print(f"closure study completed: {record.n_mocks} mocks")
            if record.point_check is not None:
                joint = record.point_check["joint"]
                factor = inflation_text(joint["factor"], ".2f")
                print(f"  validation points: chi2 {joint['chi2_observed']:.1f} vs {joint['chi2_expected']:.1f} "
                      f"expected; factor needed {factor}, applied {record.point_check['applied_factor']:.3g}")
            for name, info in calibration["quantities"].items():
                print(f"  {name}: 68% coverage {info['coverage']['0.68']:.2f}, 95% coverage "
                      f"{info['coverage']['0.95']:.2f}; {info['verdict']}")
            print(f"summary: {record.run_dir / 'summary.md'}")
        elif args.command == "validate":
            from .runner import check_inputs

            _print_check(check_inputs(args.config))
        elif args.command == "resume":
            from .runner import resume_run

            record = resume_run(args.run_dir, nsteps=args.nsteps, discard=args.discard, progress=args.progress,
                                output_root=args.output_root)
            print(f"run completed: {record.run_dir}")
            print(f"summary: {record.run_dir / 'summary.md'}")
        else:
            from .runner import run_analysis

            record = run_analysis(args.config, output_root=args.output_root, progress=args.progress)
            print(f"run completed: {record.run_dir}")
            print(f"summary: {record.run_dir / 'summary.md'}")
    except RunInterrupted as error:
        print(f"interrupted: {error}", file=sys.stderr)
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
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
