# Sampling the posterior

BPK samples the posterior with [emcee](https://emcee.readthedocs.io), an ensemble of walkers. You choose
their number and the number of steps (`nwalkers`, `nsteps`, `discard`); the defaults of the rest suit most
analyses. After every run, BPK checks whether the samples can be trusted, and raises a flag if not.

## Where the walkers start

`inference.settings.initialization` is one of:
- **`optimized`** (default). The walkers start around the best point of the posterior:
  1. 4096 prior draws (`candidates`) are scored by the log posterior.
  2. An optimizer (bounded L-BFGS-B) improves 16 of them (`starts`): the best of those that are better than
     their nearest neighbours. The best draws alone would often all lie in one mode.
  3. Every walker starts in a small ball around the best optimum, within 20 nats of it (`window`). The ball
     is halved until the walkers fit.

  Optima more than `window` nats lower get no walkers, and their number is reported. The numbers in
  parentheses are options of `inference.settings.optimization`.
- **`prior`**. The walkers start from independent prior draws. That fails when the posterior has local
  optima far below its main mode, as often happens when the data are informative and the emulator
  extrapolates into a corner of the prior. A walker that starts there cannot leave, because every move
  towards the other walkers lowers its log posterior. The posterior then comes out much too wide.

## How the walkers move

`inference.settings.moves` is a list. Each step uses one of its moves, chosen at random in proportion to its
`weight`. Both kinds sample the same posterior:
- **`de`** (default). Differential evolution: a walker jumps by a scaled difference between two walkers
  of the other half of the ensemble.
  - It needed 1.4 to 5 times fewer steps than `stretch` in 40 test cases (2 to 18 parameters, Gaussian and
    other shapes), and about 3 times fewer in two heavy-ion analyses with 6 and 7 parameters.
  - It needs nwalkers ≥ 2 (n_parameter + 1), so that the differences span every direction.
- **`stretch`**. emcee's stretch move, its own default. It needs nwalkers ≥ 2 n_parameter.

A mixture helps if walkers get stuck. That happened in tests with about 20 parameters or more that all had
their posterior at a prior bound. With 24 of them, `de` alone left a stuck walker in 7 of 12 chains, and this
mixture in none:

```yaml
inference:
  settings:
    moves:
      - {type: de, weight: 0.8}
      - {type: stretch, weight: 0.2}
```

emcee's snooker move is deliberately not offered: in emcee 3.1.6 it samples a measurably wrong posterior
(widths about 0.67× the truth on a test problem).

## Checks

The flags are in the summary and in `inference/diagnostics.json`:

| Flag | What it means | What to do |
| --- | --- | --- |
| Fewer than 50 autocorrelation times after the burn-in | Too few independent samples | More steps: [`bpk resume RUN --nsteps N`](running.md#interrupting-resuming-and-extending-runs) |
| Burn-in shorter than 3 autocorrelation times | The start may still show | A longer one: `bpk resume RUN --discard N` |
| [The walkers missed a mode](#missed-modes) | A part of the posterior has too few samples or none | Sample each mode with its own prior range |
| The check for missed modes could not be computed | The log posterior is not finite around the other optima | Look at the corner plot, or narrow the priors |
| [Stranded walkers](#stranded-walkers) | Some walkers sat in a region of negligible probability | `initialization: optimized`; if it was used, a longer burn-in, or more `candidates` and `starts` |
| Stuck walkers: acceptance below a quarter of the median | Some walkers hardly moved | More steps, or mix in `stretch` as above |
| Mean acceptance outside 0.02 to 0.9 | The moves do not suit the posterior | Look at the trace and corner plots |
| The autocorrelation time cannot be estimated | A walker never moved | As for stuck walkers |
| `thin` keeps few draws | Fewer than 400, of a chain that is worth more | A smaller `thin` |

With `inference.settings.on_diagnostic_flags: warn` (default) the flags are warnings, and the run completes.
With `fail` the run stops, and `bpk` exits with code 3; use it for unattended runs. The chain, the
diagnostics, the posterior table and a trace plot are kept, and the summary says that the posterior is for
diagnosis only.

### Missed modes

An optimum within the window can lie behind a dip of the log posterior (more than 3 nats deep on the straight
line to the best one), and no walker starts there. After the sampling, BPK compares the share of the samples
near each such optimum with the posterior probability there, which it computes from the log posterior itself. It
raises the flag if at least 1 % of the probability lies near an optimum, but less than a third of that share of
the samples. The samples are then not valid, because emcee does not weight separated modes reliably. There is one
flag per mode, also if the optimizer ended at several places of it.

- **Tested** on 224 artificial posteriors with two modes of known weight (1 to 8 parameters): it reported 122
  of the 128 chains that had missed a mode, and none of the other 96. In 36 mock analyses of heavy-ion closure
  studies, 30 of them with optima behind a dip, the walkers had reached every one that mattered, and no flag
  was raised.
- **Its limit:** a mode that no optimizer run finds cannot be reported. The 6 chains above missed a mode with
  1/256 of the other's volume, in 8 dimensions.
- **Small regions:** the share of the samples in a distant region with 1 or 2 % of the probability varies from chain
  to chain. In one mock analysis with 1.8 % there, 24 chains of 4000 steps gave it 0.3 to 3.5 % (1.8 % on average),
  and 4 of them gave it less than a third of its share without any flag. The means were right within about 0.1
  standard deviations, but the widths were 0.7 to 1.2 times the true one. If the tails matter, run longer chains, or
  compare runs with different seeds.
- With `initialization: prior` there is no such check.

### Stranded walkers

A walker is flagged if its log posterior is ever too far below that of the other walkers at the same step, even if it
escapes later. The others are represented by their median or, if the median itself lies far below the best walker, by
the best one, so the check also works if most of the walkers are stranded. The limit is the drop that a Gaussian
posterior exceeds with a probability of 10⁻¹², which grows with the number of parameters: 27.6 nats for 2, 35.4 for 7,
50 for 20. In closure studies, healthy chains stayed within 18 nats, while stranded walkers sat 51 nats or more below.
