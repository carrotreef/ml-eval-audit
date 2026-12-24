"""Command-line entry point."""
import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .core import DEFAULT_PROB_SUM_TOL, InputError, make_lock, verify
from .submission import audit_submission


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Lock grouped validation inputs and audit OOF or submission artifacts.",
        allow_abbrev=False)
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("seal", "check"):
        p = sub.add_parser(command, allow_abbrev=False)
        p.add_argument("--data", type=Path, required=True, help="independent source CSV")
        p.add_argument("--manifest", type=Path, required=True, help="fold manifest CSV")
        p.add_argument("--lock", type=Path, required=True, help="protocol JSON")
    seal = sub.choices["seal"]
    seal.add_argument("--folds", type=int, required=True)
    seal.add_argument("--classes", nargs="+", required=True, help="ordered class names")
    sub.choices["check"].add_argument("--oof", type=Path, help="optional predictions CSV")
    submit = sub.add_parser("submission", allow_abbrev=False,
                            help="validate final predictions against a reference CSV")
    submit.add_argument("--reference", type=Path, required=True)
    submit.add_argument("--predictions", type=Path, required=True)
    submit.add_argument("--id-column", default="sample_id")
    submit.add_argument("--probability-columns", nargs="+", required=True,
                        help="explicit ordered probability column names")
    submit.add_argument("--order", choices=("strict", "allow-reorder"),
                        default="strict", help="ID sequence policy")
    for command in (sub.choices["check"], submit):
        command.add_argument("--prob-sum-tol", type=float, default=DEFAULT_PROB_SUM_TOL,
                             help="absolute sum-to-one tolerance (0..0.01; default 1e-6)")
    try:
        args = parser.parse_args(argv)
        if args.command == "seal":
            report, protocol = make_lock(args.data, args.manifest, args.folds, args.classes)
            if protocol is not None:
                try:
                    with args.lock.open("x", encoding="utf-8", newline="\n") as f:
                        json.dump(protocol, f, sort_keys=True, indent=2)
                        f.write("\n")
                except OSError as exc:
                    raise InputError("lock: cannot create a new file (exists or inaccessible)") from exc
        elif args.command == "check":
            report = verify(args.data, args.manifest, args.lock, oof=args.oof,
                            prob_sum_tol=args.prob_sum_tol)
        else:
            report = audit_submission(args.reference, args.predictions,
                                      args.probability_columns, id_column=args.id_column,
                                      order=args.order, prob_sum_tol=args.prob_sum_tol)
        print(json.dumps(report, sort_keys=True, indent=2))
        return 0 if report["status"] == "pass" else 1
    except InputError as exc:
        error = {"status": "error", "message": str(exc)}
        if exc.partial_report is not None:
            error["partial_report"] = exc.partial_report
        print(json.dumps(error, sort_keys=True), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
