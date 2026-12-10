"""Minimal command-line interface: ``bpk validate`` and ``bpk run``."""

from __future__ import annotations

import argparse
import logging
import sys

from . import __version__
from .errors import PocketknifeError, SamplerCheckError


def _print_check(result) -> None:
    s = result.summary
    print(f"configuration: {result.config.path}")
    print(f"  parameters ({s['n_parameter']}): {', '.join(result.dataset.parameter_names)}")
    for name, terms in s["scale_parameters"].items():
        print(f"  scale parameter {name} (not emulated): multiplies {'; '.join(terms)}")
    print(f"  observables: {s['n_observable']}")
    print(f"  design points: {s['n_design']} ({s['n_train']} training / {s['n_test']} held out)")
    print(f"  PCA components: {s['pca_components']}")
    print(f"  training noise: {s['training_noise']}")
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bpk", description="BayesianPocketknife: emulator-based Bayesian inference")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("validate", help="check the configuration and inputs; writes nothing")
    check.add_argument("config", help="path to config.yaml")
    run = commands.add_parser(
        "run",
        help="run the full analysis into a new run directory",
        description="Exit status: 0 completed, 2 invalid configuration or inputs, "
        "3 sampler checks failed (with inference.settings.on_diagnostic_flags: fail).",
    )
    run.add_argument("config", help="path to config.yaml")
    run.add_argument("--output-root", help="override run.output_root (relative to the current directory)")
    run.add_argument("--progress", action="store_true", help="show the emcee progress bar (needs tqdm)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if args.command == "validate":
            from .runner import check_inputs

            _print_check(check_inputs(args.config))
        else:
            from .runner import run_analysis

            record = run_analysis(args.config, output_root=args.output_root, progress=args.progress)
            print(f"run completed: {record.run_dir}")
            print(f"summary: {record.run_dir / 'summary.md'}")
    except SamplerCheckError as error:
        print(f"sampler checks failed: {error}", file=sys.stderr)
        return 3
    except PocketknifeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
