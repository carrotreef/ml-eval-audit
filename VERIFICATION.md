# Local verification

Version 0.2.0, Python 3.12 on Linux. Built a wheel using local setuptools
without fetching packages, installed that wheel in a separate virtual
environment and ran the tests against the installed package.

- Unit and subprocess CLI tests: **40/40 passed** (23 original, 17 submission).
- Grouped protocol seal and shuffled OOF check: exit 0.
- Negative OOF check: exit 1; missing prediction, bad probability sum,
  duplicate prediction and fold mismatch.
- Submission with exact ID order: exit 0.
- Submission with permuted IDs: strict policy exit 1; allow-reorder policy
  exit 0. No files are rewritten.
- Invalid submission: exit 1; missing and additional IDs, duplicate ID,
  non-finite probability and bad sum.
- Submission tests also exercise ID-only and full templates, exact ordered
  columns, invalid values and empty inventories, NaN/Inf/range, Unicode/BOM,
  custom ID columns, and privacy-safe diagnostics.
- The wheel includes the original verified MIT license unchanged.

The Windows/Python 3.10 matrix is configured in the workflow, not yet run
locally. Remote CI has not been run.
