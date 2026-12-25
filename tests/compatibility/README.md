# What each version promised

From version 1.0 on, configurations, defaults, commands, documented outputs and Python names keep working in every
1.x version (`README.md`, "Compatibility"). A folder here holds what a version promised, and
`tests/test_compatibility.py` tests every later version against it.

**The folder of a released version is never changed.** If its test fails, the new code breaks a promise: change the
code. The exception is a corrected mistake that changes results. The changelog then says so, and only
`results.json` is written again.

| File in `v1.0/` | Content |
| --- | --- |
| `promises.json` | Every option with its default, choices and limits; every command with its options; the output files with their columns and keys; the arguments of the Python functions |
| `*.yaml`, `inputs/` | Small configurations that together use every option and nearly every choice, with their input files |
| `commands.yaml` | The commands that are run on each configuration |
| `results.json` | What they gave: exit status, the results that show whether an option was obeyed (posterior, largest log density, predictions at the held-out points, inflation factors, and others), and the promised outputs that are absent because an option is off |
| `python_api.py` | A script that uses every documented Python name |

The input files come from the toy simulators in `examples/synthetic_multifidelity/generate.py`, with five of the nine
observables. Six of the source runs are at design points.

## A new version

A version that adds an option, a choice, a command, an output or a Python function gets a folder of its own (a test
fails until it has one). It needs only what is new:

1. Create `v1.1/` with configurations that use the new options, their `inputs/`, a `commands.yaml`, and a
   `python_api.py` with the new names.
2. Choose settings with which the new option changes a result by more than the limits at the top of
   `tests/test_compatibility.py`: otherwise nothing shows that a later version ignores it.
3. Install the optional libraries (`pip install -e '.[dev,emukit,gpy,surmise]'`) and run
   `python -m tests.test_compatibility v1.1`. It writes `promises.json` and `results.json`.
