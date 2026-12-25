# Running BPK

## Commands

| Command | What it does | Options |
| --- | --- | --- |
| `bpk validate CONFIG` | Checks the configuration and all input files, and prints a summary. Writes nothing | |
| `bpk run CONFIG` | The whole analysis: validates the emulator, fits it, samples the posterior, reports | `--output-root DIR`, `--progress` (needs tqdm) |
| `bpk resume RUN` | [Finishes an interrupted run, or extends one](#interrupting-resuming-and-extending-runs) | `--nsteps N`, `--discard N`, `--output-root DIR`, `--progress` |
| `bpk closure CONFIG` | [Closure study](closure.md): are the posteriors calibrated? | `--mocks N`, `--jobs N`, `--output-root DIR` |
| `bpk sensitivity CONFIG` | [Sensitivity analysis](sensitivity.md) before any data | `--output-root DIR` |
| `bpk sensitivity --run RUN` | The same, with the emulator and posterior of a completed run | `--exact` |
| `bpk compare-emulators CONFIG` | [Compares several emulators](emulator_libraries.md#comparing-emulators) on the same runs, without inference | `--output-root DIR` |

`CONFIG` is the path of a configuration file, `RUN` that of a run directory. `--output-root` overrides
`run.output_root` and is relative to the current directory. `bpk COMMAND --help` explains the options.

Each command except `validate` creates a new directory `<output_root>/<run.name>/<UTC time>/`
(`<run.name>-closure`, `-sensitivity` and `-emulators` for the other commands). [Outputs](outputs.md) lists
the files.

## Exit status

| Code | Meaning |
| --- | --- |
| 0 | Completed. There may have been warnings: they are in `summary.md` and `status.json` |
| 1 | An unexpected error, with a Python traceback |
| 2 | Invalid configuration or inputs, or another problem that BPK recognizes; the message names the file, key or identifier at fault |
| 3 | The [sampler checks](sampling.md#checks) failed, with `inference.settings.on_diagnostic_flags: fail`. For `bpk closure`: calibration flags, with `closure.on_diagnostic_flags: fail` |
| 4 | Interrupted (Ctrl-C or SIGTERM). For `bpk run` and `bpk resume` the message gives the command that continues the run. The other commands have to be started again |

For unattended runs, set `on_diagnostic_flags: fail`.

## Threads

The matrices of most analyses are small, and multithreaded linear algebra wastes CPU time on them. One
thread takes about the same time and roughly a tenth of the CPU:

```bash
OPENBLAS_NUM_THREADS=1 bpk run config.yaml          # MKL_NUM_THREADS=1 with Intel MKL
```

`bpk closure --jobs N` runs N processes. With this setting they use N cores, without it all of them.

## Repeating a run

Every run keeps copies of its inputs with their hashes, all settings with their defaults, the seeds and the
versions of the libraries. This repeats it from those copies, in a new directory:

```bash
bpk run <run directory>/config/resolved.yaml
```

With the same library versions, processor and number of threads the result is identical, bit for bit.
Otherwise rounding differs in the last digits, the chain takes another path, and the results agree within the
sampling error.

## Interrupting, resuming and extending runs

Long runs can be stopped and continued. emcee saves the walker positions, log posteriors and
its random state after every step in `inference/chain.h5`, so a continued chain is identical
to an uninterrupted one.

- **Stopping.** Ctrl-C, or SIGTERM (sent by batch systems such as SLURM at the time limit and
  by `scancel`), stops the run.
  - During sampling, the current step is finished first; a second signal stops at once, but
    never in the middle of writing a step to the chain file.
  - A signal the process ignores stays ignored (for example Ctrl-C for `bpk run ... &`
    started from a script).
  - The run is marked `interrupted` in `status.json` and in its summary, and `bpk` exits
    with code 4. While the inputs are read, nothing is written yet: start the command again.
  - A run killed outright (SIGKILL, a node failure) keeps the status `running`. It can be
    resumed too: `status.json` is updated after every stage.
  - `bpk closure`, `bpk sensitivity` and `bpk compare-emulators` are marked and exit in the same
    way, but cannot be resumed. The mocks that a closure study had finished are in
    `closure/mocks.csv`. A `bpk closure --jobs N` ends its worker processes too, unless it is
    killed outright: then stop those that are left yourself.
- **Resuming** finishes the run in its own directory:

  ```bash
  bpk resume <run directory>
  ```

  It reuses the archived configuration and inputs and the saved emulators and validation
  results, so nothing is refitted. It continues the chain from its last saved step, then runs
  the stages after inference. The outputs are those of an uninterrupted run. This works for
  runs that stopped in the inference stage or later; a run that stopped before its emulator
  was saved is rerun from its `config/resolved.yaml`. The message and the summary of an
  interrupted run give the command that applies.
- **Extending** a run, completed or not, writes a new run directory next to it, or under
  `--output-root` (for example when the run sits in a read-only archive):

  ```bash
  bpk resume <run directory> --nsteps 20000   # sample longer
  bpk resume <run directory> --discard 4000   # another burn-in, no sampling
  ```

  The new directory gets a copy of the run, with the new values in its
  `config/resolved.yaml`, and a copy of its chain, which is continued to `--nsteps`. The
  result equals a fresh run with these values, so rerunning its `resolved.yaml` reproduces
  it. The source run is only read. Use this when the sampler checks find too few
  autocorrelation times, also for runs that failed them with `on_diagnostic_flags: fail`.

Before anything is written, `bpk resume` checks that:
- no other process works in the run directory (each run holds a lock on `.bpk.lock` while it
  works);
- the archived inputs match their sha256 in `provenance.json`;
- the chain was sampled with the same walkers, seeds, start and moves;
- the log posterior recomputed at the last saved walker positions matches the values stored
  in the chain, within 10⁻⁶ nats + 10⁻⁷ × its size (rounding differs with the batch size and
  the CPU). Otherwise the emulator, the data or the code changed, and continuing would mix
  two posteriors in one chain.

`status.json` and `provenance.json` record each resumption (time, command, package
versions), and the summary says where the chain was continued. Runs written before version 0.3,
which do not store what resuming needs, are refused. The emulators are loaded with
joblib (pickle): resume only runs you trust. Where file locks are unsupported (some network
file systems), runs go ahead unlocked and `bpk resume` warns; make sure the run has really
stopped.
