# Verification

## Published baseline (0.2.0)

Commit `90eaef7c89d719ebf1c3138e1e400c1514d05d3a`:
[GitHub Actions run 51590170554](https://github.com/carrotreef/ml-eval-audit/actions/runs/51590170554)
passes all four jobs (Ubuntu and Windows, Python 3.10 and 3.12).
Each job installed the package, ran its test suite and executed the seal,
OOF check and submission CLI examples.

Independent local Windows 11 / Python 3.12.10 workstation acceptance:
installed wheel, pip check passed, 40/40 tests passed, seven CLI cases from
an external working directory returned expected codes (seal 0, OOF good 0,
OOF bad 1, submission good 0, strict reordered 1, allow-reorder 0, bad 1).

## Candidate 0.3.0

Built a local wheel and installed it in a separate Linux / Python 3.12
virtual environment, without fetching packages. Tests ran from an external
working directory against the installed wheel.

- 54/54 unit and subprocess CLI tests passed (40 baseline cases with revised
  column-order expectations, plus 14 new regression cases).
- Red/green: new and updated tests initially failed on 0.2.0; after the
  changes all 54 passed, including a finite out-of-range/overflow regression.
- All seven baseline CLI cases and the version command passed.
- Combined OOF errors: a column-order error, group leakage, duplicate and
  missing predictions, fold mismatch, probability findings; exit 1 retains
  independent findings. Missing header: exit 2 retains prior group
  leakage in the partial diagnostic and declares skipped checks.
- Rounding fixture: probability sum error 0.0002 fails the default tolerance
  and passes 0.001; NaN, Inf, and out-of-range values remain rejected.
- Distinct group counts reflect every occupied fold, including leaking groups.
- Exact MIT license preserved in the installed wheel.

The same four-job GitHub Actions matrix remains configured for this
candidate, with version and explicit tolerance CLI checks added. New
remote CI and Windows workstation runs have not yet been executed.
