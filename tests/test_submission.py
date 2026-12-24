"""Regression tests exercise the installed CLI and library."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ml_eval_audit import InputError, audit_submission


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.reference = self.root / "reference.csv"
        self.predictions = self.root / "predictions.csv"
        self.columns = ["p_normal", "p_defect"]
        self.header = ["sample_id", *self.columns]
        self.ids = ["001", "002", "003", "004"]
        self.set_reference()
        self.set_predictions()

    def write(self, path, records, encoding="utf-8"):
        with path.open("w", encoding=encoding, newline="") as f:
            csv.writer(f).writerows(records)

    def set_reference(self, ids=None, id_only=False):
        ids = self.ids if ids is None else ids
        if id_only:
            self.write(self.reference, [["sample_id"], *[[n] for n in ids]])
        else:
            self.write(self.reference, [self.header, *[[n, "", ""] for n in ids]])

    def set_predictions(self, ids=None, rows=None, header=None):
        ids = self.ids if ids is None else ids
        self.write(self.predictions, [self.header if header is None else header,
                                      *(rows if rows is not None else [[n, "0.8", "0.2"] for n in ids])])

    def cli(self, *args):
        return subprocess.run([sys.executable, "-m", "ml_eval_audit", "submission",
                               "--reference", str(self.reference),
                               "--predictions", str(self.predictions),
                               "--probability-columns", *self.columns, *args],
                              capture_output=True, text=True, encoding="utf-8", timeout=15)

    def report(self, *args):
        r = self.cli(*args)
        self.assertNotEqual(r.returncode, 2, r.stderr)
        return r.returncode, json.loads(r.stdout)

    def test_valid_strict_template(self):
        code, report = self.report()
        self.assertEqual(code, 0)
        self.assertEqual(report["order_status"], "match")
        self.assertEqual(report["reference_samples"], 4)
        self.assertEqual(report["prediction_samples"], 4)

    def test_valid_id_only(self):
        self.set_reference(id_only=True)
        self.assertEqual(self.report()[0], 0)

    def test_reference_placeholder_values_ignored(self):
        self.write(self.reference, [self.header, *[[n, "placeholder", "nan"] for n in self.ids]])
        self.assertEqual(self.report()[0], 0)

    def test_strict_order_fails_and_allow_reorder_passes(self):
        self.set_predictions(["003", "002", "001", "004"])
        code, r = self.report()
        self.assertEqual(code, 1)
        self.assertEqual(r["order_status"], "mismatch")
        self.assertEqual(r["issues"]["predictions_order_mismatch"], 2)
        before = self.predictions.read_bytes()
        code, r = self.report("--order", "allow-reorder")
        self.assertEqual(code, 0)
        self.assertEqual(r["order_status"], "not_required")
        self.assertEqual(self.predictions.read_bytes(), before)

    def test_missing_and_extra_ids_even_equal_rows(self):
        self.set_predictions(["001", "002", "003", "099"])
        code, r = self.report()
        self.assertEqual(code, 1)
        self.assertEqual(r["issues"]["missing_from_predictions"], 1)
        self.assertEqual(r["issues"]["predictions_unknown_sample"], 1)
        self.assertEqual(r["order_status"], "not_checked")
        self.assertEqual(self.report("--order", "allow-reorder")[0], 1)

    def test_distinct_leading_zero_id(self):
        self.set_predictions(["1", "002", "003", "004"])
        _, r = self.report()
        self.assertEqual(r["issues"]["missing_from_predictions"], 1)
        self.assertEqual(r["issues"]["predictions_unknown_sample"], 1)

    def test_duplicate_predictions(self):
        self.set_predictions(["001", "002", "003", "001"])
        code, r = self.report()
        self.assertEqual(code, 1)
        self.assertEqual(r["issues"]["predictions_duplicate_sample"], 1)
        self.assertEqual(r["issues"]["missing_from_predictions"], 1)

    def test_duplicate_reference(self):
        self.set_reference(["001", "002", "003", "001"])
        _, r = self.report()
        self.assertEqual(r["issues"]["reference_duplicate_sample"], 1)
        self.assertEqual(r["issues"]["predictions_unknown_sample"], 1)

    def test_invalid_identity(self):
        self.set_reference(["001", "002", "003", " 004"])
        self.set_predictions(["001", "002", "003", ""])
        _, r = self.report()
        self.assertEqual(r["issues"]["reference_invalid_identity"], 1)
        self.assertEqual(r["issues"]["predictions_invalid_identity"], 1)

    def test_neither_empty_file_passes(self):
        self.set_reference([])
        self.set_predictions([])
        code, r = self.report()
        self.assertEqual(code, 1)
        self.assertEqual(r["issues"]["reference_empty"], 1)
        self.assertEqual(r["issues"]["predictions_empty"], 1)

    def test_reordered_or_extra_or_missing_output_columns(self):
        for header, rows in [
            (["sample_id", "p_defect", "p_normal"], [["001", ".2", ".8"]]),
            (["p_normal", "sample_id", "p_defect"], [[".8", "001", ".2"]]),
            ([*self.header, "extra"], [["001", ".8", ".2", ""]]),
            (["sample_id", "p_normal"], [["001", ".8"]]),
        ]:
            with self.subTest(header=header):
                self.set_predictions(rows=rows, header=header)
                r = self.cli()
                self.assertEqual(r.returncode, 2)
                self.assertIn("schema or class order", r.stderr)
                self.assertEqual(r.stdout, "")

    def test_reference_schema_conflicts_with_contract(self):
        self.write(self.reference, [["sample_id", "p_defect", "p_normal"], ["001", "", ""]])
        r = self.cli()
        self.assertEqual(r.returncode, 2)
        self.assertIn("exact configured output schema", r.stderr)

    def test_non_finite_range_and_bad_sum(self):
        rows = [["001", "nan", "1"], ["002", "inf", "0"],
                ["003", "1.01", "-.01"], ["004", ".9", ".3"]]
        self.set_predictions(rows=rows)
        _, r = self.report()
        self.assertEqual(r["issues"]["predictions_invalid_probability"], 3)
        self.assertEqual(r["issues"]["predictions_bad_sum"], 1)

    def test_probability_non_numeric(self):
        self.set_predictions(rows=[["001", "invalid-token", ".2"], ["002", ".7", ".3"],
                                   ["003", "", "1"], ["004", "1", "0"]])
        _, r = self.report()
        self.assertEqual(r["issues"]["predictions_non_numeric"], 2)

    def test_api_custom_id_and_bom(self):
        ref = [["record_id"], ["α"], ["β"]]
        pred = [["record_id", "class_a", "class_b"], ["α", "0", "1"], ["β", ".4", ".6"]]
        self.write(self.reference, ref, encoding="utf-8-sig")
        self.write(self.predictions, pred, encoding="utf-8-sig")
        self.assertEqual(audit_submission(self.reference, self.predictions, ["class_a", "class_b"],
                                          id_column="record_id")["status"], "pass")

    def test_invalid_config(self):
        for args in (["p"], ["p", "p"], ["sample_id", "p"], ["p", None]):
            with self.subTest(args=args), self.assertRaises(InputError):
                audit_submission(self.reference, self.predictions, args)

    def test_privacy_report_omits_raw_values_and_paths(self):
        self.set_predictions(["001", "002", "003", "SYNTHETIC_SECRET_MARKER"])
        result = self.cli()
        self.assertEqual(result.returncode, 1)
        self.assertNotIn("SYNTHETIC_SECRET_MARKER", result.stdout + result.stderr)
        self.assertNotIn(str(self.root), result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
