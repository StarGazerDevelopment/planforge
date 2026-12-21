"""CLI for planforge (stdlib only)."""
from __future__ import annotations

import argparse
import json
import sys

from planforge.plan import PlanError, build_plan, parse_spec_text, verify_plan


def _load_spec(path):
    try:
        with open(path, "r", encoding="utf-8-sig") as fh:
            text = fh.read()
    except OSError as exc:
        raise PlanError(str(exc))
    return parse_spec_text(text)


def build_parser():
    parser = argparse.ArgumentParser(prog="planforge", description="Expand an experiment spec into a reproducible run plan.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("plan")
    p.add_argument("--spec", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("verify")
    p.add_argument("--plan", required=True)

    p = sub.add_parser("show")
    p.add_argument("--plan", required=True)
    p.add_argument("--run", type=int, required=True)
    return parser


def _summary(plan):
    lines = [
        f"experiment: {plan['experiment']}",
        f"runs: {plan['run_count']}",
        f"manifest_hash: {plan['manifest_hash']}",
    ]
    est = plan.get("estimate")
    if est:
        lines.append(f"estimate: {est['total_hours']}h of {est['max_hours']}h budget "
                     f"({'fits' if est['fits_budget'] else 'EXCEEDS'})")
    for run in plan["runs"]:
        cfg = " ".join(f"{k}={v}" for k, v in sorted(run["config"].items()))
        lines.append(f"  [{run['index']}] seed={run['seed']} {cfg} hash={run['config_hash'][:12]}")
    return "\n".join(lines)


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "plan":
            spec = _load_spec(args.spec)
            plan = build_plan(spec)
            if args.out:
                with open(args.out, "w", encoding="utf-8") as fh:
                    json.dump(plan, fh, indent=1)
            if args.json:
                print(json.dumps(plan, indent=1))
            else:
                print(_summary(plan))
            return 0
        if args.command == "verify":
            with open(args.plan, "r", encoding="utf-8-sig") as fh:
                plan = json.load(fh)
            problems = verify_plan(plan)
            if problems:
                print(f"INVALID plan: {len(problems)} problem(s)")
                for problem in problems:
                    print(f"  {problem}")
                return 1
            print(f"plan OK: {plan.get('run_count')} runs, manifest {plan.get('manifest_hash', '')[:12]}")
            return 0
        if args.command == "show":
            with open(args.plan, "r", encoding="utf-8-sig") as fh:
                plan = json.load(fh)
            runs = plan.get("runs", [])
            if not 0 <= args.run < len(runs):
                raise PlanError(f"run index {args.run} out of range (0..{len(runs) - 1})")
            print(json.dumps(runs[args.run], indent=2))
            return 0
    except (OSError, json.JSONDecodeError, PlanError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    sys.exit(main())
