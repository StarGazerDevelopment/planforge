"""Dependency-free ML experiment planner with reproducible hashes (stdlib only)."""
from .plan import (  # noqa: F401
    PlanError,
    build_plan,
    canonical_hash,
    expand_runs,
    parse_spec_text,
    verify_plan,
)

__version__ = "1.0.0"
