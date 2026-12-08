# Contributing

The most useful contribution is a measurement from hardware or a model the bundled data does not cover: one measured step turned into a validation case, or a device profile from `servedfloor-collect`. Code changes are welcome too; open an issue first for anything larger than a fix.

## Setup

```bash
git clone https://github.com/yuzhouo7/servedfloor && cd servedfloor
pip install -e .
python -B -m unittest discover -s tests     # no network, no GPU
ruff check servedfloor tests                 # the lint CI runs
```

servedfloor has no runtime dependencies; please keep it that way. Only the collector imports PyTorch.

## A validation case

One JSON file per measured step, format in [docs/validation-case.md](docs/validation-case.md). It is accepted when:

- `measured_basis` says how the step was timed (unprofiled engine steps/s, client benchmark, profiled kernel durations, ...) and the engine version;
- the layout (TP/EP, batch, rows, context, yield) matches what the engine actually ran;
- anything calibrated from the same measurement is named, so `validate` does not count it as independent;
- it contains no host names, internal paths or private model names.

Add it under `examples/validation/`, run `servedfloor validate`, and paste the output in the pull request.

## A device profile

Run `servedfloor-collect` ([docs/collect.md](docs/collect.md)) on an idle node inside the container you serve from, then `servedfloor selfcheck --device <profile>`. Attach the profile and the selfcheck output to an issue; say which driver, ROCm/CUDA and kernel-library versions it was measured with.

## Changes to the method

A change that moves an estimate must say which bundled cases move and by how much (`servedfloor validate` before and after). Keep claims tied to a measurement; the docs say what is not modelled rather than leaving it out.

## Pull requests

One topic per pull request, tests for new behaviour, a line under `## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md). By contributing you agree your work is licensed under Apache-2.0.
