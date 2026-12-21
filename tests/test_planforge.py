import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout

from planforge.cli import main
from planforge.plan import (
    PlanError,
    build_plan,
    canonical_hash,
    expand_runs,
    parse_spec_text,
    verify_plan,
)

SPEC = {
    "experiment": "bf16-vs-fp32",
    "seeds": [0, 1],
    "grid": {"lr": [1e-4, 3e-4], "precision": ["bf16", "fp32"]},
    "fixed": {"model": "m", "batch_size": 8},
    "resources": {"max_hours": 4, "hours_per_run": 0.5},
}

YAML_SPEC = """
experiment: yaml-run
seeds: [7, 8]
grid:
  lr: [0.001, 0.01]
  opt: [sgd, adam]
fixed:
  model: tiny
resources:
  max_hours: 2
  hours_per_run: 0.25
"""


class TestSpecParsing(unittest.TestCase):
    def test_json_and_yaml_subset(self):
        self.assertEqual(parse_spec_text(json.dumps(SPEC))["experiment"], "bf16-vs-fp32")
        spec = parse_spec_text(YAML_SPEC)
        self.assertEqual(spec["experiment"], "yaml-run")
        self.assertEqual(spec["seeds"], [7, 8])
        self.assertEqual(spec["grid"]["lr"], [0.001, 0.01])
        self.assertEqual(spec["grid"]["opt"], ["sgd", "adam"])
        self.assertEqual(spec["fixed"]["model"], "tiny")
        self.assertEqual(spec["resources"]["max_hours"], 2)
        with self.assertRaises(PlanError):
            parse_spec_text("")
        with self.assertRaises(PlanError):
            parse_spec_text("{not json")
        with self.assertRaises(PlanError):
            parse_spec_text("just a line without colon")
        with self.assertRaises(PlanError):
            parse_spec_text("a:\n\tb: 1")

    def test_invalid_specs(self):
        with self.assertRaises(PlanError):
            build_plan({})
        with self.assertRaises(PlanError):
            build_plan({"grid": {}})
        with self.assertRaises(PlanError):
            build_plan({"grid": {"a": []}})
        with self.assertRaises(PlanError):
            build_plan({"grid": {"a": [1]}, "seeds": []})
        with self.assertRaises(PlanError):
            build_plan({"grid": {"a": [1]}, "fixed": [1]})


class TestPlan(unittest.TestCase):
    def test_expansion_order_and_count(self):
        runs = expand_runs(SPEC)
        self.assertEqual(len(runs), 2 * 2 * 2)
        # seeds outer loop, grid sorted keys (lr then precision)
        self.assertEqual(runs[0]["seed"], 0)
        self.assertEqual(runs[0]["config"]["lr"], 1e-4)
        self.assertEqual(runs[0]["config"]["precision"], "bf16")
        self.assertEqual(runs[1]["config"]["precision"], "fp32")
        self.assertEqual(runs[2]["config"]["lr"], 3e-4)
        self.assertEqual(runs[4]["seed"], 1)
        self.assertEqual([r["index"] for r in runs], list(range(8)))
        self.assertTrue(all(r["config"]["model"] == "m" for r in runs))
        # without explicit seeds, seed == index
        runs2 = expand_runs({"grid": {"a": [1, 2]}})
        self.assertEqual([r["seed"] for r in runs2], [0, 1])

    def test_plan_hashes_and_estimate(self):
        plan = build_plan(SPEC)
        self.assertEqual(plan["run_count"], 8)
        self.assertEqual(plan["manifest_hash"], build_plan(SPEC)["manifest_hash"])
        self.assertEqual(plan["estimate"]["total_hours"], 4.0)
        self.assertTrue(plan["estimate"]["fits_budget"])
        tiny = build_plan(dict(SPEC, resources={"max_hours": 1, "hours_per_run": 0.5}))
        self.assertFalse(tiny["estimate"]["fits_budget"])
        no_res = build_plan({"grid": {"a": [1]}})
        self.assertIsNone(no_res["estimate"])

    def test_verify_detects_tampering(self):
        plan = build_plan(SPEC)
        self.assertEqual(verify_plan(plan), [])
        tampered = json.loads(json.dumps(plan))
        tampered["runs"][0]["config"]["lr"] = 9.0
        problems = verify_plan(tampered)
        self.assertTrue(any("config_hash" in p for p in problems))
        self.assertTrue(any("manifest_hash" in p for p in problems))
        dropped = json.loads(json.dumps(plan))
        dropped["runs"].pop()
        problems = verify_plan(dropped)
        self.assertTrue(any("run_count" in p for p in problems))
        self.assertEqual(verify_plan("nope"), ["plan must be an object"])
        self.assertEqual(verify_plan({}), ["plan has no runs list"])

    def test_hash_sensitivity(self):
        a = canonical_hash({"a": 1, "b": 2})
        b = canonical_hash({"b": 2, "a": 1})
        c = canonical_hash({"a": 1, "b": 3})
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)


class TestCli(unittest.TestCase):
    def test_plan_verify_show(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = os.path.join(tmp, "spec.json")
            out_path = os.path.join(tmp, "plan.json")
            with open(spec_path, "w", encoding="utf-8") as fh:
                json.dump(SPEC, fh)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["plan", "--spec", spec_path, "--out", out_path, "--json"])
            self.assertEqual(rc, 0)
            plan = json.loads(buf.getvalue())
            self.assertEqual(plan["run_count"], 8)
            self.assertTrue(os.path.isfile(out_path))

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["verify", "--plan", out_path])
            self.assertEqual(rc, 0)
            self.assertIn("plan OK", buf.getvalue())

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["show", "--plan", out_path, "--run", "3"])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(buf.getvalue())["index"], 3)

            with open(out_path, "r", encoding="utf-8") as fh:
                plan = json.load(fh)
            plan["runs"][0]["seed"] = 99
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump(plan, fh)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["verify", "--plan", out_path])
            self.assertEqual(rc, 1)
            self.assertIn("INVALID", buf.getvalue())

            self.assertEqual(main(["show", "--plan", out_path, "--run", "999"]), 2)
            self.assertEqual(main(["plan", "--spec", os.path.join(tmp, "missing.json")]), 2)

    def test_yaml_spec_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "spec.yaml")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(YAML_SPEC)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["plan", "--spec", path, "--json"])
            self.assertEqual(rc, 0)
            plan = json.loads(buf.getvalue())
            self.assertEqual(plan["run_count"], 8)
            self.assertEqual(plan["runs"][0]["seed"], 7)


if __name__ == "__main__":
    unittest.main()
