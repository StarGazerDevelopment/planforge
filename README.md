# planforge

Dependency-free **ML experiment planner** (Python 3.8+ stdlib only): takes a
declarative experiment spec (JSON, or the small YAML subset `planforge`
supports), expands an ordered list of runs (seed × config matrix), and writes
a reproducible run plan with per-run seed, config hash, and a manifest hash —
so two people can confirm they will run exactly the same experiments.

## Spec format

```json
{
  "experiment": "bf16-vs-fp32",
  "seeds": [0, 1, 2],
  "grid": {
    "lr": [1e-4, 3e-4],
    "precision": ["bf16", "fp32"]
  },
  "fixed": {"model": "llama3.2:3b", "batch_size": 8},
  "resources": {"gpu_mem_gb": 8, "max_hours": 4}
}
```

`planforge plan` expands `seeds × grid` in a deterministic order, computes a
SHA-256 `config_hash` per run (all fields + seed) and a `manifest_hash` over
the whole ordered plan, and estimates total run count and hours from
`resources`.

## Usage

```bash
python -m planforge plan --spec spec.json --out plan.json
python -m planforge plan --spec spec.json --json
python -m planforge verify --plan plan.json
python -m planforge show --plan plan.json --run 3
```

- `plan` — writes/prints the plan. Exit 0.
- `verify` — recomputes every `config_hash` and the `manifest_hash`; exit 1 if
  the plan was edited or corrupted.
- `show` — prints one run by index.

## Honest scope

- Resource estimates are simple arithmetic on user-supplied numbers — no
  profiling, no scheduler, no benchmarking.
- Seeds are generated deterministically from the spec (`seed_base + index`
  unless seeds are explicit).
- JSON specs are recommended; the YAML reader supports only the subset used
  in the example (nested maps/lists of scalars, `#` comments) — it is not a
  full YAML parser.
- Hashes use `json.dumps(..., sort_keys=True)` canonical form, so key order in
  descriptions doesn't matter, but float formatting does.

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests cover grid expansion counts/order, seed assignment, hash determinism and
sensitivity to changes, verify detecting tampering, the YAML-subset parser,
resource arithmetic, and CLI exit codes.

## License

MIT
