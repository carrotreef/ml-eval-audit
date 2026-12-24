"""Verify a final multiclass probability CSV against a reference inventory."""
from .core import (DEFAULT_PROB_SUM_TOL, Findings, InputError, ProbabilityAudit,
                   VERSION, fail_if, read_csv, valid_id)


def audit_submission(reference, predictions, probability_columns, *,
                     id_column="sample_id", order="strict",
                     prob_sum_tol=DEFAULT_PROB_SUM_TOL):
    """Return a JSON-compatible contract report without reading model labels.

    The reference is an ID-only CSV or a full explicitly configured template.
    Probability columns in a reference template are placeholders and ignored.
    Strict order checks the exact sample ID sequence; allow-reorder checks
    identical ID coverage without changing either file.
    """
    fail_if(not isinstance(id_column, str) or not valid_id(id_column),
            "expected a printable ID column")
    fail_if(not isinstance(probability_columns, (list, tuple)) or
            len(probability_columns) < 2 or
            any(not isinstance(p, str) or not valid_id(p) for p in probability_columns)
            or len(set(probability_columns)) != len(probability_columns)
            or id_column in probability_columns,
            "expected at least two distinct ordered probability columns, excluding the ID")
    fail_if(order not in ("strict", "allow-reorder"), "unsupported ID order policy")
    header = [id_column, *probability_columns]
    probability = ProbabilityAudit(prob_sum_tol)
    findings = Findings()
    reference_header, reference_rows = read_csv(reference, "reference", [id_column])
    if reference_header != [id_column]:
        fail_if(not set(header) <= set(reference_header),
                "reference: required columns missing from full template")
        findings.header("reference", reference_header, header)

    def inventory(rows, name):
        ids = {}
        for line, row in rows:
            key = row[id_column]
            if not valid_id(key):
                findings.add(name + "_invalid_identity", name, line)
                continue
            if key in ids:
                findings.add(name + "_duplicate_sample", name, line)
            else:
                ids[key] = line
        if not rows:
            findings.add(name + "_empty")
        return ids

    expected = inventory(reference_rows, "reference")
    prediction_rows = None
    actual = None
    order_status = "not_checked"

    def report(*, incomplete=False):
        result = {
            "status": "incomplete" if incomplete else ("fail" if findings.counts else "pass"),
            "schema_version": VERSION,
            "scope": "submission",
            "order_policy": order,
            "order_status": order_status,
            "reference_samples": len(expected),
            "reference_rows": len(reference_rows),
            "prediction_samples": len(actual) if actual is not None else None,
            "prediction_rows": len(prediction_rows) if prediction_rows is not None else None,
            "probability_columns": len(probability_columns),
            "issues": dict(sorted(findings.counts.items())),
            "example_lines": dict(sorted(findings.examples.items())),
            "header_mismatch_positions": findings.header_mismatch_positions,
            **probability.report(),
        }
        if incomplete:
            result["checks_not_run"] = ["predictions_schema_order", "predictions_inventory",
                                        "predictions_id_coverage", "predictions_id_order",
                                        "predictions_probabilities"]
        return result

    try:
        prediction_header, prediction_rows = read_csv(predictions, "predictions", header)
    except InputError as exc:
        raise InputError(str(exc), partial_report=report(incomplete=True)) from exc
    findings.header("predictions", prediction_header, header)
    actual = inventory(prediction_rows, "predictions")
    for key in sorted(expected.keys() - actual.keys(), key=lambda k: expected[k]):
        findings.add("missing_from_predictions", "reference", expected[key])
    for key in sorted(actual.keys() - expected.keys(), key=lambda k: actual[k]):
        findings.add("predictions_unknown_sample", "predictions", actual[key])

    # Dicts preserve CSV order. If inventory is invalid, report membership/
    # identity failures first; order comparison is not meaningful until fixed.
    if all(code.endswith("_header_mismatch") for code in findings.counts):
        if order == "allow-reorder":
            order_status = "not_required"
        else:
            order_status = "match"
            for expected_id, actual_id in zip(expected, actual):
                if expected_id != actual_id:
                    order_status = "mismatch"
                    findings.add("predictions_order_mismatch", "predictions", actual[actual_id])

    for line, row in prediction_rows:
        probability.check(findings, "predictions", line, row, probability_columns)

    return report()
