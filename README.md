# ML Eval Audit

**Freeze a group-aware validation protocol before fitting a model, and gate
out-of-fold (OOF) scoring on the same source dataset, fold assignments and class order.**

A separate submission contract gate checks final probability files against a reference inventory, without a training manifest or model.

[中文使用说明](#中文使用说明)

ML Eval Audit is a dependency-free Python CLI and library for classification
pipelines where samples from one patient, device, object or source image must
stay in the same validation fold. It works alongside any training framework
that exports CSV files.

| Stage | Check |
|---|---|
| Before training | Exact source-inventory coverage, unique IDs, group consistency, fold range and group leakage |
| Protocol lock | Canonical SHA-256 fingerprints of the source table and fold map, expected fold count and ordered class labels |
| Before scoring or blending | Reverify the lock; require exactly one OOF row per source sample from its assigned fold; validate finite probabilities and ordered class columns |
| Before exporting | Validate final prediction IDs, ordering, output schema and probabilities against a reference CSV |

A source sample removed from **both** the fold manifest and the prediction file
still fails the independent source inventory check.

## Quickstart

Python 3.10+; Linux or Windows. Clone the project, then from its root:

```sh
python -m pip install .
ml-eval-audit --version
ml-eval-audit seal --data examples/data.csv --manifest examples/folds.csv --folds 2 --classes normal defect --lock protocol.lock.json
ml-eval-audit check --data examples/data.csv --manifest examples/folds.csv --lock protocol.lock.json
ml-eval-audit check --data examples/data.csv --manifest examples/folds.csv --lock protocol.lock.json --oof examples/oof.csv
```

The four synthetic samples represent three objects and two validation folds.
The last check returns a JSON report with `status: "pass"`, `scope: "oof"`,
four source samples and four OOF samples. To test the gate:

```sh
ml-eval-audit check --data examples/data.csv --manifest examples/folds.csv --lock protocol.lock.json --oof examples/oof_bad.csv
```

This exits **1** and reports duplicate and missing OOF samples, a mismatched
fold and a bad probability sum. Correct the artifact before scoring.

## Input contract

All files use UTF-8 CSV (optional BOM). IDs and group names are exact, nonblank
printable strings, without surrounding whitespace: `001` differs from `1`.

- **Data**: columns `sample_id,group_id` plus optional labels/features or
  other source fields. Every field participates in the source fingerprint.
- **Manifest**: exactly `sample_id,group_id,fold`, arbitrary column/row order.
  Fold numbers are canonical integers in `[0, K-1]`, with all folds occupied
  and one fold per group (2 ≤ K ≤ 1000).
- **OOF**: exact header `sample_id,fold,p_normal,p_defect` for the sample
  class order, or `p_<class>` columns for your model. Rows can be reordered.
  Every probability must parse as a finite float in [0,1], summing to 1
  within the configured absolute tolerance (default 1e-6).
- **Lock**: generated once via `seal`. It binds the class order, K, both
  table fingerprints and a versioned protocol. `seal` never overwrites an
  existing file: use a new lock for a reviewed change.

The hash is invariant to source and manifest row ordering, CSV quoting,
column order, BOM and line endings between records. Exact field values,
including text whitespace and embedded newlines, participate in the hash.
Changing any source label or feature changes the source fingerprint.

## Final prediction contract

Use the independent submission gate when the evaluation system expects a
file with a fixed ID inventory and ordered probability columns. No fold
manifest, labels, data lock or model is required.

```sh
ml-eval-audit submission --reference examples/submission_reference.csv --predictions examples/submission.csv --probability-columns p_normal p_defect
```

- Reference: ID-only CSV or template with the full, exact declared schema.
  The template's placeholder probabilities are ignored.
- Predictions: exact header (ID first, then the explicitly declared
  probability columns in order), one row for each reference ID, no duplicates,
  missing or extra IDs. Both inventories must be nonempty.
- Declare at least two ordered probability columns; use `--id-column` if the
  identifier is not named `sample_id`. Finite values must lie in [0,1] and
  sum to 1 within the configured tolerance.
- `--order strict` is the default and requires identical ID sequence.
  `--order allow-reorder` permits any row order with identical ID coverage.
  It verifies the artifact without rearranging either file. Select this mode
  only when the downstream consumer aligns rows by ID.

Try a permuted but valid prediction file:

```sh
ml-eval-audit submission --reference examples/submission_reference.csv --predictions examples/submission_reordered.csv --probability-columns p_normal p_defect --order allow-reorder
```

It exits 0 with the permissive policy and 1 with strict ordering. The file
`examples/submission_bad.csv` fails under either policy. The JSON report includes
`scope: "submission"`, order policy/status, row counts and finding codes,
plus up to three source-labelled record line numbers. The order comparison
is marked `not_checked` when ID inventory checks fail; those failures block
delivery regardless of the ordering policy.

The same gate is available through the Python API:

```python
from ml_eval_audit import audit_submission

report = audit_submission("examples/submission_reference.csv",
                          "examples/submission.csv",
                          ["p_normal", "p_defect"])
assert report["status"] == "pass"
```

## CI gate

Run `check` without predictions before model fitting and with `--oof`
before scoring each run. The final argument is optional only because the
preflight is also useful; pass it for every OOF gate.

| Exit | Result |
|---:|---|
| 0 | All requested checks passed |
| 1 | Data/protocol findings; JSON report on stdout |
| 2 | Malformed/unreadable files, missing/duplicate required headers or invalid CLI; error on stderr |

For readable OOF/submission CSVs with all required columns uniquely present,
unexpected column order or extra columns fail with exit 1. The checker
continues by column name and reports all remaining findings. For example,
`header_mismatch_positions: {"oof": [3, 4]}` identifies one-based column
positions without reporting the names or sample values. Missing or duplicate
headers and unreadable files remain exit 2; when a later file is unusable,
the JSON diagnostic on stderr includes a `partial_report` with already
completed checks and `checks_not_run`. API callers can read
`InputError.partial_report`.

### Probability diagnostics

Both `check --oof` and `submission` accept
`--prob-sum-tol 0.0001` (or Python API `prob_sum_tol=0.0001`).
The default remains 1e-6; the finite allowed range is 0 through 0.01.
NaN, infinity and values outside [0,1] always fail independently of tolerance.
`max_abs_sum_error` records the maximum |sum(p) − 1| over finite, computable
rows, including finite out-of-range rows. `sum_checked_rows` counts
those rows; nonnumeric, nonfinite and overflowing sums are excluded.
If none are computable, the maximum is null. A large error in an out-of-range
row is already a probability-range failure.
For grouped validation, `fold_groups` counts distinct groups in each fold,
including a leaking group in every fold where it occurs, and
`groups_in_multiple_folds` counts distinct leaking groups.

Example for POSIX shells (use an equivalent failure gate in other shells):

```sh
ml-eval-audit check --data source.csv --manifest folds.csv --lock protocol.lock.json --oof predictions.csv > audit.json &&
python score.py --predictions predictions.csv
```

The report uses aggregate counts, fingerprints and up to three record-ending
physical line numbers per finding. Line positions refer to their named file.
It does not include raw sample identities, group labels, feature values or
file paths. Reports and locks can contain sensitive metadata; store them in
the same access-controlled workspace as the experiment. In particular,
hashes are integrity fingerprints, not anonymization or signatures.

## Python API

```python
from ml_eval_audit import make_lock, verify

report, lock = make_lock("examples/data.csv", "examples/folds.csv", 2,
                         ["normal", "defect"])
assert report["status"] == "pass"
result = verify("examples/data.csv", "examples/folds.csv", lock,
                oof="examples/oof.csv")
assert result["status"] == "pass"
```

The API accepts a lock mapping or a path to a JSON lock. Invalid input
contracts raise `InputError`; semantic findings return a report with
`status: "fail"`. Keep the source table and lock fixed while comparing
models.

## Tests

```sh
python -m unittest discover -s tests -v
```

Tests exercise the real CLI in subprocesses as well as the Python API.
GitHub Actions specifies Linux/Windows and Python 3.10/3.12 checks.
See [verification record](VERIFICATION.md) for actual version-specific runs.

Scope: grouped, single-label classification with one validation assignment
per sample; use separate locks per repeated validation run. CSV tables are
loaded in memory. The tool validates supplied artifacts, not which records
were actually used for fitting, probability calibration, semantic duplicates
or time-based/feature leakage. Declared headers alone cannot establish a
model's native class order (e.g., `model.classes_`); export probabilities
with the correct class mapping from the model itself.

## 中文使用说明

ML Eval Audit 是一个面向机器学习工程的分组验证与 OOF 数据门禁。
先独立保存原始样本清单及分折表，训练前锁定源数据、分折和分类列顺序；
每次训练前复核，评估与模型融合前再传入 OOF 概率 CSV 校验。三条命令见上方快速开始。

- 原始数据和分折表的样本 ID 必须覆盖一致，组不能跨验证折；
- 任何源数据字段或 ID/组/折映射变动都会被锁检测；
- 即使 OOF 和分折表同时漏掉一个样本，仍能通过源数据清单发现缺失；
- OOF 每样本仅一行、来自对应验证折、类列顺序与概率值均需符合锁；仅凭 CSV 表头不能证明模型原生类别顺序；
- 必需列均存在且唯一时，列序错误或多列以 exit 1 汇总其他 findings；索引从 1 开始。缺列、重复表头、不可解析仍 exit 2；后续文件不可用时在 stderr 保留已完成检查的 partial_report 和未执行项；
- `--prob-sum-tol` 默认 1e-6，可设 0 到 0.01；NaN/Inf/越界始终拒绝，报告可计算行的最大绝对和误差与行数。跨折组在各折独立计数；
- 最终预测文件可独立使用 `submission` 命令检查参考 ID 集、重复/缺失/多余、列名顺序和概率。默认为严格 ID 顺序，只有下游按 ID 对齐时才使用 `--order allow-reorder`。
- 非零退出阻断 CI，JSON 报告给出问题计数和定位行号。

仅使用本地 CSV，无 GPU、模型或第三方运行依赖。只在获准范围内共享
数据、报告及锁；指纹不是脱敏手段。

MIT · [Source and attribution](PROVENANCE.md)
