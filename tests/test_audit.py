import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from ml_eval_audit import InputError, audit, make_lock, read_lock, verify


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = self.root / "data.csv"
        self.manifest = self.root / "folds.csv"
        self.oof = self.root / "oof.csv"
        self.lockfile = self.root / "folds.lock.json"
        self.classes = ["normal", "defect"]
        self.write(self.data, [
            ["sample_id", "group_id", "label", "description"],
            ["001", "a", "normal", "synthetic α"],
            ["002", "a", "normal", "two"],
            ["003", "b", "defect", "three"],
            ["004", "c", "normal", "four"],
        ])
        self.write(self.manifest, [
            ["sample_id", "group_id", "fold"],
            ["001", "a", "0"], ["002", "a", "0"], ["003", "b", "1"], ["004", "c", "1"],
        ])
        self.write(self.oof, [
            ["sample_id", "fold", "p_normal", "p_defect"],
            ["004", "1", ".9", ".1"], ["003", "1", ".2", ".8"],
            ["001", "0", ".8", ".2"], ["002", "0", ".8", ".2"],
        ])
        r, self.lock = make_lock(self.data, self.manifest, 2, self.classes)
        self.assertEqual(r["status"], "pass")
        self.lockfile.write_text(json.dumps(self.lock), encoding="utf-8")

    def write(self, path, rows, encoding="utf-8"):
        with path.open("w", encoding=encoding, newline="") as f:
            csv.writer(f).writerows(rows)

    def replace(self, file, a, b):
        s = file.read_text(encoding="utf-8")
        self.assertIn(a, s)
        file.write_text(s.replace(a, b), encoding="utf-8")

    def run_cli(self, cmd, *args):
        return subprocess.run([sys.executable, "-m", "ml_eval_audit", cmd,
                               "--data", str(self.data), "--manifest", str(self.manifest),
                               "--lock", str(self.lockfile), *args],
                              capture_output=True, text=True, encoding="utf-8", timeout=15)

    def checked(self, *args):
        result = self.run_cli("check", *args)
        self.assertNotEqual(result.returncode, 2, result.stderr)
        return result.returncode, json.loads(result.stdout)

    def test_preflight_and_full(self):
        self.assertEqual(self.checked()[0], 0)
        code, r = self.checked("--oof", str(self.oof))
        self.assertEqual(code, 0)
        self.assertEqual(r["oof_samples"], 4)
        self.assertEqual(r["scope"], "oof")

    def test_api(self):
        self.assertEqual(audit(self.data, self.manifest, 2, self.classes)["status"], "pass")
        self.assertEqual(verify(self.data, self.manifest, self.lock)["status"], "pass")
        self.assertEqual(verify(self.data, self.manifest, self.lockfile)["scope"], "preflight")
        self.assertEqual(read_lock(self.lockfile), self.lock)

    def test_seal_refuses_overwrite(self):
        before = self.lockfile.read_bytes()
        r = self.run_cli("seal", "--folds", "2", "--classes", *self.classes)
        self.assertEqual(r.returncode, 2)
        self.assertEqual(self.lockfile.read_bytes(), before)

    def test_seal_new_lock(self):
        self.lockfile = self.root / "new.lock"
        r = self.run_cli("seal", "--folds", "2", "--classes", *self.classes)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(read_lock(self.lockfile), self.lock)

    def test_seal_failure_writes_no_lock(self):
        self.lockfile = self.root / "new.lock"
        self.replace(self.manifest, "002,a,0", "002,a,1")
        r = self.run_cli("seal", "--folds", "2", "--classes", *self.classes)
        self.assertEqual(r.returncode, 1)
        self.assertFalse(self.lockfile.exists())

    def test_group_leak(self):
        self.replace(self.manifest, "002,a,0", "002,a,1")
        code, r = self.checked()
        self.assertEqual(code, 1)
        self.assertEqual(r["issues"]["manifest_group_leakage"], 1)

    def test_fold_group_counts_cover_leaking_group(self):
        self.replace(self.manifest, "002,a,0", "002,a,1")
        _, r = self.checked()
        self.assertEqual(r["fold_groups"], [1, 3])
        self.assertEqual(r["groups_in_multiple_folds"], 1)

    def test_oof_reorder_accumulates_findings(self):
        self.replace(self.manifest, "002,a,0", "002,a,1")
        self.write(self.oof, [
            ["fold", "p_defect", "sample_id", "p_normal", "UNEXPECTED_PRIVATE_COLUMN"],
            ["1", ".1", "009", ".8", "SYNTHETIC_PRIVATE_CELL"],
            ["1", ".8", "003", ".2", ""],
            ["0", ".2", "001", ".8", ""],
            ["1", ".2", "001", "nan", ""],
        ])
        result = self.run_cli("check", "--oof", str(self.oof))
        self.assertEqual(result.returncode, 1)
        self.assertNotIn("UNEXPECTED_PRIVATE_COLUMN", result.stdout + result.stderr)
        self.assertNotIn("SYNTHETIC_PRIVATE_CELL", result.stdout + result.stderr)
        r = json.loads(result.stdout)
        self.assertEqual(r["header_mismatch_positions"], {"oof": [1, 2, 3, 4, 5]})
        self.assertEqual(r["issues"], {
            "manifest_group_leakage": 1, "oof_header_mismatch": 1,
            "oof_unknown_sample": 1, "oof_bad_sum": 1,
            "oof_duplicate_sample": 1, "oof_fold_mismatch": 1,
            "oof_invalid_probability": 1, "missing_from_oof": 2})
        self.assertAlmostEqual(r["max_abs_sum_error"], .1)

    def test_oof_unparseable_keeps_previous_findings(self):
        self.replace(self.manifest, "002,a,0", "002,a,1")
        for body in ("sample_id,fold,p_normal\n001,0,1\n",
                     "sample_id,fold,p_normal,p_normal,p_defect\n001,0,.8,.8,.2\n",
                     'sample_id,fold,p_normal,p_defect\n"PRIVATE_INVALID,0,.8,.2\n'):
            with self.subTest(body=body):
                self.oof.write_text(body, encoding="utf-8")
                result = self.run_cli("check", "--oof", str(self.oof))
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                r = json.loads(result.stderr)["partial_report"]
                self.assertEqual(r["status"], "incomplete")
                self.assertIn("manifest_group_leakage", r["issues"])
                self.assertIn("oof_probabilities", r["checks_not_run"])
                self.assertIsNone(r["max_abs_sum_error"])
                self.assertNotIn("PRIVATE_INVALID", result.stderr)

    def test_oof_sum_tolerance_and_max(self):
        self.replace(self.oof, "001,0,.8,.2", "001,0,.8,.2002")
        code, r = self.checked("--oof", str(self.oof))
        self.assertEqual(code, 1)
        self.assertEqual(r["issues"], {"oof_bad_sum": 1})
        self.assertEqual(r["prob_sum_tol"], 1e-6)
        self.assertAlmostEqual(r["max_abs_sum_error"], .0002)
        code, r = self.checked("--oof", str(self.oof), "--prob-sum-tol", ".001")
        self.assertEqual(code, 0)
        self.assertEqual(r["prob_sum_tol"], .001)
        self.assertAlmostEqual(r["max_abs_sum_error"], .0002)

    def test_oof_tol_cannot_accept_nonfinite_or_outside_range(self):
        self.replace(self.oof, "001,0,.8,.2", "001,0,NaN,.2")
        self.replace(self.oof, "004,1,.9,.1", "004,1,1.01,-.01")
        code, r = self.checked("--oof", str(self.oof), "--prob-sum-tol", ".01")
        self.assertEqual(code, 1)
        self.assertEqual(r["issues"], {"oof_invalid_probability": 2})
        self.assertEqual(r["sum_checked_rows"], 3)

    def test_oof_sum_diagnostic_covers_finite_out_of_range_rows(self):
        self.replace(self.oof, "004,1,.9,.1", "004,1,1.4,.1")
        self.replace(self.oof, "003,1,.2,.8", "003,1,1e308,1e308")
        self.replace(self.oof, "001,0,.8,.2", "001,0,NaN,.2")
        _, r = self.checked("--oof", str(self.oof))
        self.assertEqual(r["issues"], {"oof_invalid_probability": 3})
        self.assertEqual(r["sum_checked_rows"], 2)
        self.assertAlmostEqual(r["max_abs_sum_error"], .5)

    def test_oof_invalid_tolerances(self):
        for value in ("nan", "inf", "-.001", ".02"):
            with self.subTest(value=value):
                r = self.run_cli("check", "--oof", str(self.oof), "--prob-sum-tol", value)
                self.assertEqual(r.returncode, 2)
                self.assertIn("prob-sum-tol", r.stderr)

    def test_cli_version(self):
        p = subprocess.run([sys.executable, "-m", "ml_eval_audit", "--version"],
                           capture_output=True, text=True, timeout=15)
        self.assertEqual(p.returncode, 0)
        self.assertIn("0.3.0", p.stdout)

    def test_independent_inventory_detects_same_omission_in_both(self):
        self.replace(self.manifest, "004,c,1\n", "")
        self.replace(self.oof, "004,1,.9,.1\n", "")
        code, r = self.checked("--oof", str(self.oof))
        self.assertEqual(code, 1)
        self.assertEqual(r["issues"]["missing_from_manifest"], 1)
        self.assertEqual(r["issues"]["missing_from_oof"], 1)

    def test_changed_source_and_manifest(self):
        self.replace(self.data, "synthetic α", "synthetic β")
        self.replace(self.manifest, "001,a,0\n002,a,0\n003,b,1\n004,c,1",
                     "001,a,1\n002,a,1\n003,b,0\n004,c,0")
        _, r = self.checked()
        self.assertIn("lock_data_sha256_changed", r["issues"])
        self.assertIn("lock_manifest_sha256_changed", r["issues"])

    def test_order_and_bom_invariance(self):
        self.write(self.data, [
            ["description", "label", "group_id", "sample_id"],
            ["four", "normal", "c", "004"], ["three", "defect", "b", "003"],
            ["two", "normal", "a", "002"], ["synthetic α", "normal", "a", "001"],
        ], encoding="utf-8-sig")
        self.write(self.manifest, [
            ["fold", "group_id", "sample_id"], ["1", "c", "004"],
            ["1", "b", "003"], ["0", "a", "002"], ["0", "a", "001"],
        ])
        self.assertEqual(self.checked("--oof", str(self.oof))[0], 0)

    def test_manifest_group_mismatch(self):
        self.replace(self.manifest, "002,a,0", "002,z,0")
        _, r = self.checked()
        self.assertEqual(r["issues"]["manifest_group_mismatch"], 1)

    def test_source_duplicate(self):
        self.replace(self.data, "002,a,normal", "001,a,normal")
        _, r = self.checked()
        self.assertIn("data_duplicate_sample", r["issues"])

    def test_manifest_duplicate(self):
        self.replace(self.manifest, "002,a,0", "001,a,0")
        _, r = self.checked()
        self.assertIn("manifest_duplicate_sample", r["issues"])

    def test_invalid_fold_and_empty_fold(self):
        self.replace(self.manifest, "003,b,1", "003,b,01")
        self.replace(self.manifest, "004,c,1", "004,c,2")
        _, r = self.checked()
        self.assertEqual(r["issues"]["manifest_invalid_fold"], 2)
        self.assertEqual(r["issues"]["manifest_empty_fold"], 1)

    def test_oof_duplicate_wrong_fold_missing_unknown(self):
        self.replace(self.oof, "004,1,.9,.1", "999,1,.9,.1")
        self.replace(self.oof, "002,0,.8,.2", "001,1,.8,.2")
        code, r = self.checked("--oof", str(self.oof))
        self.assertEqual(code, 1)
        self.assertEqual(r["issues"]["oof_duplicate_sample"], 1)
        self.assertEqual(r["issues"]["oof_unknown_sample"], 1)
        self.assertEqual(r["issues"]["missing_from_oof"], 2)
        self.assertEqual(r["issues"]["oof_fold_mismatch"], 1)

    def test_oof_class_order_rejected(self):
        self.replace(self.oof, "p_normal,p_defect", "p_defect,p_normal")
        code, r = self.checked("--oof", str(self.oof))
        self.assertEqual(code, 1)
        self.assertEqual(r["issues"], {"oof_header_mismatch": 1})
        self.assertEqual(r["header_mismatch_positions"], {"oof": [3, 4]})

    def test_oof_probability_findings(self):
        self.replace(self.oof, "004,1,.9,.1", "004,1,nan,.1")
        self.replace(self.oof, "003,1,.2,.8", "003,1,2,-1")
        self.replace(self.oof, "001,0,.8,.2", "001,0,.7,.2")
        self.replace(self.oof, "002,0,.8,.2", "002,0,invalid,.2")
        _, r = self.checked("--oof", str(self.oof))
        self.assertEqual(r["issues"], {"oof_bad_sum": 1, "oof_invalid_probability": 2,
                                       "oof_non_numeric": 1})

    def test_exact_id_identity(self):
        self.replace(self.oof, "001,0,.8,.2", "1,0,.8,.2")
        _, r = self.checked("--oof", str(self.oof))
        self.assertEqual(r["issues"]["oof_unknown_sample"], 1)
        self.assertEqual(r["issues"]["missing_from_oof"], 1)

    def test_malformed_csv_errors_hide_paths_and_values(self):
        self.data.write_text('sample_id,group_id,label\n"PRIVATE_MARKER,a,1\n', encoding="utf-8")
        r = self.run_cli("check")
        self.assertEqual(r.returncode, 2)
        self.assertNotIn("PRIVATE_MARKER", r.stderr)
        self.assertNotIn(str(self.root), r.stderr)
        self.assertIn("malformed", r.stderr)

    def test_missing_columns_error(self):
        self.replace(self.manifest, "group_id", "unexpected")
        r = self.run_cli("check")
        self.assertEqual(r.returncode, 2)
        self.assertIn("manifest", r.stderr)

    def test_duplicate_lock_keys(self):
        self.lockfile.write_text(json.dumps(self.lock)[:-1] + ', "folds": 2}', encoding="utf-8")
        r = self.run_cli("check")
        self.assertEqual(r.returncode, 2)
        self.assertIn("duplicate field", r.stderr)

    def test_invalid_class_types(self):
        with self.assertRaises(InputError):
            make_lock(self.data, self.manifest, 2, ["normal", {}])

    def test_bad_lock_version(self):
        self.lock["schema_version"] = True
        self.lockfile.write_text(json.dumps(self.lock), encoding="utf-8")
        r = self.run_cli("check")
        self.assertEqual(r.returncode, 2)

    def test_privacy_of_report(self):
        self.replace(self.oof, "004,1,.9,.1", "SENSITIVE_SAMPLE_MARKER,1,.9,.1")
        r = self.run_cli("check", "--oof", str(self.oof))
        self.assertEqual(r.returncode, 1)
        self.assertNotIn("SENSITIVE_SAMPLE_MARKER", r.stdout + r.stderr)
        self.assertNotIn("synthetic α", r.stdout + r.stderr)
        self.assertNotIn(str(self.root), r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
