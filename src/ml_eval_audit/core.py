"""Grouped-validation and out-of-fold artifact checks."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

VERSION = 1
PROTOCOL = "ml-eval-audit/grouped-classification-v1"


class InputError(ValueError):
    """Invalid input contract (a message safe for local diagnostic reports)."""


def fail_if(condition, message):
    if condition:
        raise InputError(message)


def valid_id(value):
    return bool(value) and value.strip() == value and value.isprintable()


def validate_config(folds, classes):
    fail_if(type(folds) is not int or not 2 <= folds <= 1000,
            "expected 2..1000 validation folds")
    fail_if(not isinstance(classes, (list, tuple)) or len(classes) < 2 or
            any(not isinstance(c, str) or not valid_id(c) for c in classes) or
            len(set(classes)) != len(classes), "expected at least two distinct printable class labels")


def read_csv(path, source, required, exact=None):
    """Read CSV preserving exact strings and physical record end line numbers."""
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f, strict=True)
            header = next(reader, None)
            fail_if(not header or len(set(header)) != len(header) or
                    any(not valid_id(h) for h in header), f"{source}: invalid CSV header")
            fail_if(not set(required) <= set(header), f"{source}: required columns missing")
            if exact is not None and header != exact:
                raise InputError(f"{source}: unexpected schema or class order")
            result = []
            for row in reader:
                fail_if(len(row) != len(header),
                        f"{source} line {reader.line_num}: wrong number of fields")
                result.append((reader.line_num, dict(zip(header, row))))
            return header, result
    except (OSError, UnicodeError, csv.Error) as exc:
        raise InputError(f"{source}: unreadable or malformed UTF-8 CSV") from exc


def fingerprint(records):
    """Hash canonical JSON lines, preserving strings and field boundaries."""
    h = hashlib.sha256()
    for record in records:
        h.update(json.dumps(record, ensure_ascii=False, separators=(",", ":"),
                            allow_nan=False).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


class Findings:
    def __init__(self):
        self.counts = Counter()
        self.examples = {}

    def add(self, code, source=None, line=None):
        self.counts[code] += 1
        if line is not None and len(self.examples.setdefault(code, [])) < 3:
            self.examples[code].append({"source": source, "line": line})


def audit(data, manifest, folds, classes, *, oof=None, lock=None):
    """Return a serializable report; raise InputError for invalid file contracts.

    `lock` is an optional protocol produced by :func:`make_lock`. A report with
    status='pass' attests only to the supplied inputs, not to model training.
    """
    validate_config(folds, classes)
    classes = list(classes)
    if lock is not None:
        validate_lock(lock)
        fail_if(lock["folds"] != folds or lock["classes"] != classes,
                "lock: configuration differs from requested protocol")

    f = Findings()
    headers, drows = read_csv(data, "data", ["sample_id", "group_id"])
    mh, mrows = read_csv(manifest, "manifest", ["sample_id", "group_id", "fold"])
    fail_if(set(mh) != {"sample_id", "group_id", "fold"},
            "manifest: use exactly sample_id,group_id,fold")

    def index(rows, source):
        indexed = {}
        for line, row in rows:
            key, g = row["sample_id"], row["group_id"]
            if not valid_id(key) or not valid_id(g):
                f.add(source + "_invalid_identity", source, line)
                continue
            if key in indexed:
                f.add(source + "_duplicate_sample", source, line)
                continue
            indexed[key] = (line, row)
        if not rows:
            f.add(source + "_empty")
        return indexed

    def parse_fold(value):
        if len(value) > len(str(folds)) or not re.fullmatch(r"0|[1-9][0-9]*", value):
            return None
        n = int(value)
        return n if n < folds else None

    data_by = index(drows, "data")
    manifest_by = index(mrows, "manifest")
    for sample in sorted(data_by.keys() - manifest_by.keys(), key=lambda k: data_by[k][0]):
        f.add("missing_from_manifest", "data", data_by[sample][0])
    group_to_fold = {}
    sizes, group_sizes = [0] * folds, [0] * folds
    assigned = {}
    for sample, (line, row) in manifest_by.items():
        group = row["group_id"]
        if sample not in data_by:
            f.add("manifest_unknown_sample", "manifest", line)
        elif group != data_by[sample][1]["group_id"]:
            f.add("manifest_group_mismatch", "manifest", line)
        fold = parse_fold(row["fold"])
        if fold is None:
            f.add("manifest_invalid_fold", "manifest", line)
            continue
        assigned[sample] = fold
        sizes[fold] += 1
        if group not in group_to_fold:
            group_to_fold[group] = fold
            group_sizes[fold] += 1
        elif group_to_fold[group] != fold:
            f.add("manifest_group_leakage", "manifest", line)
    if not all(sizes):
        f.counts["manifest_empty_fold"] += sum(n == 0 for n in sizes)

    fingerprints = None
    if not f.counts:
        ordered = sorted(headers)
        def source_records():
            yield ordered
            for key in sorted(data_by):
                yield [data_by[key][1][h] for h in ordered]
        fingerprints = {
            "data_sha256": fingerprint(source_records()),
            "manifest_sha256": fingerprint(
                [key, manifest_by[key][1]["group_id"], assigned[key]]
                for key in sorted(manifest_by)),
        }
        if lock is not None:
            for key, value in fingerprints.items():
                if lock[key] != value:
                    f.add("lock_" + key + "_changed")

    n_predictions = None
    if oof is not None:
        oof_headers = ["sample_id", "fold"] + ["p_" + c for c in classes]
        _, orows = read_csv(oof, "oof", oof_headers, exact=oof_headers)
        seen = set()
        for line, row in orows:
            key = row["sample_id"]
            if not valid_id(key):
                f.add("oof_invalid_identity", "oof", line)
                continue
            if key in seen:
                f.add("oof_duplicate_sample", "oof", line)
            seen.add(key)
            if key not in data_by:
                f.add("oof_unknown_sample", "oof", line)
            fold = parse_fold(row["fold"])
            if fold is None:
                f.add("oof_invalid_fold", "oof", line)
            elif key in assigned and assigned[key] != fold:
                f.add("oof_fold_mismatch", "oof", line)
            try:
                probs = [float(row[column]) for column in oof_headers[2:]]
            except ValueError:
                f.add("oof_non_numeric", "oof", line)
                continue
            if not all(math.isfinite(p) and 0 <= p <= 1 for p in probs):
                f.add("oof_invalid_probability", "oof", line)
            elif abs(math.fsum(probs) - 1) > 1e-6:
                f.add("oof_bad_sum", "oof", line)
        for key in sorted(data_by.keys() - seen, key=lambda k: data_by[k][0]):
            f.add("missing_from_oof", "data", data_by[key][0])
        n_predictions = len(seen)

    # Reordering input rows may move example line numbers. Keep each sample's
    # payload out of the report and sort example positions for reproducibility.
    for entries in f.examples.values():
        entries.sort(key=lambda x: (x["source"], x["line"]))
    return {
        "status": "fail" if f.counts else "pass",
        "schema_version": VERSION,
        "scope": "oof" if oof is not None else "preflight",
        "source_samples": len(data_by), "manifest_samples": len(manifest_by),
        "groups": len({r["group_id"] for _, r in data_by.values()}),
        "fold_rows": sizes, "fold_groups": group_sizes, "oof_samples": n_predictions,
        "fingerprints": fingerprints, "issues": dict(sorted(f.counts.items())),
        "example_lines": dict(sorted(f.examples.items())),
    }


def validate_lock(lock):
    keys = {"schema_version", "protocol", "folds", "classes", "data_sha256", "manifest_sha256"}
    fail_if(type(lock) is not dict or set(lock) != keys, "lock: invalid schema")
    fail_if(type(lock["schema_version"]) is not int or lock["schema_version"] != VERSION or
            lock["protocol"] != PROTOCOL, "lock: unsupported version")
    validate_config(lock["folds"], lock["classes"])
    fail_if(type(lock["classes"]) is not list, "lock: classes must be a JSON array")
    for name in ("data_sha256", "manifest_sha256"):
        fail_if(not isinstance(lock[name], str) or not re.fullmatch(r"[a-f0-9]{64}", lock[name]),
                "lock: invalid fingerprint")


def read_lock(path):
    def reject_duplicate(items):
        result = {}
        for key, val in items:
            fail_if(key in result, "lock: duplicate field")
            result[key] = val
        return result

    try:
        with Path(path).open(encoding="utf-8") as f:
            lock = json.load(f, object_pairs_hook=reject_duplicate)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise InputError("lock: unreadable or malformed JSON") from exc
    validate_lock(lock)
    return lock


def make_lock(data, manifest, folds, classes):
    """Return (report, protocol). Protocol is None when validation fails."""
    report = audit(data, manifest, folds, classes)
    if report["status"] != "pass":
        return report, None
    protocol = {"schema_version": VERSION, "protocol": PROTOCOL,
                "folds": folds, "classes": list(classes), **report["fingerprints"]}
    return report, protocol


def verify(data, manifest, lock, *, oof=None):
    """Verify a JSON lock object or a path to a lock against current artifacts."""
    if isinstance(lock, (str, Path)):
        lock = read_lock(lock)
    else:
        validate_lock(lock)
    return audit(data, manifest, lock["folds"], lock["classes"], oof=oof, lock=lock)
