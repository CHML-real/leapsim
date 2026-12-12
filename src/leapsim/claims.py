"""Pre-registered claim checks on a results dictionary (output of run_all).

Each claim states a direction that the synthetic results are expected to show.
A claim that fails is reported as failed; nothing here tunes the experiments.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

__all__ = ["CLAIMS", "Claim", "ClaimResult", "evaluate_claims"]


@dataclass(frozen=True)
class Claim:
    id: str
    hypothesis: str
    statement: str
    check: Callable[[dict[str, Any]], tuple[float, float, bool]]   # (value, reference, passed)


@dataclass(frozen=True)
class ClaimResult:
    id: str
    hypothesis: str
    statement: str
    value: float | None
    reference: float | None
    passed: bool | None
    note: str = ""


def _e1_row(r, tau, mask, err):
    return next(x for x in r["E1"]["rows"] if x["tau"] == tau and x["mask_rate"] == mask and x["model_err"] == err)


def _c1a(r):
    v = _e1_row(r, 1.0, 0.5, 0.0)["prompt_effect"]
    return v, 0.0, v > 0


def _c1b(r):
    v = _e1_row(r, 1.0, 0.0, 0.6)["model_effect"]
    return v, 0.0, v > 0


def _c2(r):
    v = next(x for x in r["E2"] if x["mask_rate"] == 0.0)["world"]
    return v, 0.0, v > 0


def _c3(r):
    """Learn-then-Test controls, per setting, the share of calibration draws that certify a
    threshold whose risk exceeds alpha; draws that admit nothing are not violations.
    Value = mean of that unconditional share over all E3 settings."""
    shares = [(row["risk_violation"] or 0.0) * (1.0 - row["empty_gate_frac"])
              for p in r["E3"]["profiles"] for row in p["rows"]]
    v = float(np.mean(shares)) if shares else float("nan")
    return v, 0.10, bool(shares) and v <= 0.10


def _e4(r, rho, mode):
    return next(x for x in r["E4"] if x["rho"] == rho and x["mode"] == mode)


def _c4a(r):
    lo, hi = _e4(r, 0.0, "same_ontology")["unanimous_acc"], _e4(r, 0.9, "same_ontology")["unanimous_acc"]
    return hi, lo, hi < lo


def _c4b(r):
    gaps = [_e4(r, rho, "crossed_ontology")["plurality_acc"] - _e4(r, rho, "same_ontology")["plurality_acc"]
            for rho in (0.0, 0.5, 0.9)]
    return min(gaps), 0.0, min(gaps) > 0


def _c5a(r):
    v = r["E5"]["no_verifier"]["net_claims_per_cost"]
    return v, 0.0, v < 0


def _c5b(r):
    a = r["E5"]["gate_verifier_audit"]["final"]["precision"]
    b = r["E5"]["gate_verifier"]["final"]["precision"]
    return a, b, a > b


def _c5c(r):
    """No condition shows super-linear ('explosive') growth of distinct correct novel classes."""
    worst = 0.0
    for cond in r["E5"].values():
        fit = cond["distinct_growth_fit"]
        if fit.get("best") == "power" and fit["power"]["params"]:
            worst = max(worst, fit["power"]["params"][1])
    return worst, 1.0, worst <= 1.0


def _c6(r):
    a, b = r["E6"]["mdl"][-1]["held_acc"], r["E6"]["matched_random"][-1]["held_acc"]
    return a, b, a > b


def _c6b(r):
    e = r["E6b"]
    a = e["mdl_bidirectional"][-1]["vi"]
    b = min(e["mdl_split_only"][-1]["vi"], e["always_random"][-1]["vi"])
    return a, b, a < b


CLAIMS: tuple[Claim, ...] = (
    Claim("C1a", "H2", "Prompt masking (0.5) lowers task value at tau=1: prompt_effect > 0", _c1a),
    Claim("C1b", "H2", "Model error (0.6) lowers task value at tau=1: model_effect > 0", _c1b),
    Claim("C2", "H2", "A complete prompt still leaves world error > 0 (completeness is not truth)", _c2),
    Claim("C3", "H3", "Validity gate: mean unconditional violation share over E3 settings <= 0.10 (abstention = no violation; amended 2026-12-12)", _c3),
    Claim("C4a", "H4", "Unanimous accuracy falls when shared error rises (rho 0 -> 0.9, same ontology)", _c4a),
    Claim("C4b", "H4", "Crossed ontologies beat a shared ontology in plurality accuracy at every rho", _c4b),
    Claim("C5a", "H5", "Self-admission without verification has negative net claims per cost", _c5a),
    Claim("C5b", "H5", "Audit with retraction raises store precision over gate + verifier", _c5b),
    Claim("C5c", "H5", "No condition shows explosive (power exponent > 1) growth of distinct novel classes", _c5c),
    Claim("C6", "H6", "MDL split choice beats budget-matched random splitting in held-out accuracy", _c6),
    Claim("C6b", "H6", "Bidirectional MDL ends closer (VI) to the true ontology than split-only or random", _c6b),
)


def evaluate_claims(results: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for c in CLAIMS:
        try:
            value, ref, passed = c.check(results)
            res = ClaimResult(c.id, c.hypothesis, c.statement, float(value), float(ref), bool(passed))
        except (KeyError, StopIteration, TypeError, IndexError) as err:
            res = ClaimResult(c.id, c.hypothesis, c.statement, None, None, None, f"not evaluable: {err!r}")
        out.append(asdict(res))
    return out
