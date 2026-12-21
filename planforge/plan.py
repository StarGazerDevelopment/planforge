"""Experiment spec parsing, run expansion and hashing (stdlib only)."""
from __future__ import annotations

import hashlib
import itertools
import json


class PlanError(ValueError):
    pass


def canonical_hash(obj):
    """SHA-256 over canonical JSON (sorted keys, no spaces)."""
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _parse_scalar(text):
    text = text.strip()
    if text == "" or text.lower() in ("null", "none", "~"):
        return None
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        return text[1:-1]
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in _split_commas(inner)]
    try:
        if "." in text or "e" in text.lower():
            return float(text)
        return int(text)
    except ValueError:
        return text


def _split_commas(text):
    parts = []
    buf = []
    depth = 0
    quote = None
    for ch in text:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "\"'":
            quote = ch
            buf.append(ch)
        elif ch in "[{":
            depth += 1
            buf.append(ch)
        elif ch in "]}":
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf))
    return parts


def _parse_yaml_subset(text):
    """Parse a small YAML subset: nested maps, scalar lists, inline lists."""
    root = {}
    stack = [(-1, root)]
    for line_no, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        if "\t" in raw[: len(raw) - len(raw.lstrip())]:
            raise PlanError(f"line {line_no}: tabs are not allowed in YAML indentation")
        indent = len(raw) - len(raw.lstrip(" "))
        stripped = raw.strip()
        if stripped.startswith("- "):
            # list item: attach to the nearest list container on the stack
            while stack and not isinstance(stack[-1][1], list):
                stack.pop()
            if not stack or stack[-1][0] < indent and not isinstance(stack[-1][1], list):
                raise PlanError(f"line {line_no}: unexpected list item")
            if not isinstance(stack[-1][1], list):
                raise PlanError(f"line {line_no}: list item without list parent")
            stack[-1][1].append(_parse_scalar(stripped[2:]))
            continue
        if ":" not in stripped:
            raise PlanError(f"line {line_no}: expected 'key: value'")
        key, _, rest = stripped.partition(":")
        key = key.strip()
        value_text = rest.strip()
        while stack and stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]
        if not isinstance(parent, dict):
            raise PlanError(f"line {line_no}: mapping key under a list")
        if value_text == "":
            child = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            if value_text in ("|", ">"):
                raise PlanError(f"line {line_no}: block strings are not supported")
            parent[key] = _parse_scalar(value_text)
    return root


def parse_spec_text(text):
    """Parse a JSON spec, or the supported YAML subset if it doesn't look like JSON."""
    stripped = (text or "").strip()
    if not stripped:
        raise PlanError("empty spec")
    if stripped.startswith("{"):
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise PlanError(f"invalid JSON spec: {exc}")
        if not isinstance(data, dict):
            raise PlanError("spec must be a JSON object")
        return data
    return _parse_yaml_subset(text)


def _validate_spec(spec):
    if not isinstance(spec, dict):
        raise PlanError("spec must be an object")
    if "grid" not in spec or not isinstance(spec["grid"], dict) or not spec["grid"]:
        raise PlanError("spec needs a non-empty 'grid' object")
    for key, values in spec["grid"].items():
        if not isinstance(values, list) or not values:
            raise PlanError(f"grid.{key} must be a non-empty list")
    seeds = spec.get("seeds")
    if seeds is not None and (not isinstance(seeds, list) or not seeds):
        raise PlanError("'seeds' must be a non-empty list when present")
    fixed = spec.get("fixed", {})
    if not isinstance(fixed, dict):
        raise PlanError("'fixed' must be an object")
    return spec


def expand_runs(spec):
    """Expand spec into an ordered list of run dicts (without hashes)."""
    _validate_spec(spec)
    grid = spec["grid"]
    keys = sorted(grid)
    seeds = spec.get("seeds")
    fixed = dict(spec.get("fixed", {}))
    runs = []
    index = 0
    combos = list(itertools.product(*(grid[k] for k in keys)))
    if seeds is None:
        for combo in combos:
            config = dict(fixed)
            config.update(zip(keys, combo))
            runs.append({"index": index, "seed": index, "config": config})
            index += 1
    else:
        for seed in seeds:
            for combo in combos:
                config = dict(fixed)
                config.update(zip(keys, combo))
                runs.append({"index": index, "seed": seed, "config": config})
                index += 1
    return runs


def build_plan(spec):
    _validate_spec(spec)
    runs = expand_runs(spec)
    for run in runs:
        run["config_hash"] = canonical_hash({"seed": run["seed"], "config": run["config"]})
    total_runs = len(runs)
    resources = spec.get("resources", {}) or {}
    max_hours = resources.get("max_hours")
    hours_per_run = resources.get("hours_per_run")
    estimate = None
    if max_hours is not None and hours_per_run:
        estimate = {
            "total_hours": round(float(hours_per_run) * total_runs, 4),
            "fits_budget": float(hours_per_run) * total_runs <= float(max_hours),
            "max_hours": float(max_hours),
        }
    plan = {
        "experiment": spec.get("experiment", "unnamed"),
        "spec": spec,
        "runs": runs,
        "run_count": total_runs,
        "estimate": estimate,
    }
    plan["manifest_hash"] = manifest_hash(plan)
    return plan


def manifest_hash(plan):
    payload = {
        "experiment": plan.get("experiment"),
        "spec": plan.get("spec"),
        "run_count": plan.get("run_count"),
        "runs": [{"index": r["index"], "seed": r["seed"], "config": r["config"],
                  "config_hash": r["config_hash"]} for r in plan.get("runs", [])],
    }
    return canonical_hash(payload)


def verify_plan(plan):
    """Return list of problems with a plan (empty if valid)."""
    problems = []
    if not isinstance(plan, dict):
        return ["plan must be an object"]
    runs = plan.get("runs")
    if not isinstance(runs, list):
        return ["plan has no runs list"]
    if plan.get("run_count") != len(runs):
        problems.append(f"run_count {plan.get('run_count')} != number of runs {len(runs)}")
    for i, run in enumerate(runs):
        expected = canonical_hash({"seed": run.get("seed"), "config": run.get("config")})
        if run.get("config_hash") != expected:
            problems.append(f"run {i}: config_hash mismatch")
        if run.get("index") != i:
            problems.append(f"run {i}: index field is {run.get('index')}")
    expected_manifest = manifest_hash(plan)
    if plan.get("manifest_hash") != expected_manifest:
        problems.append("manifest_hash mismatch (plan was edited or corrupted)")
    return problems
