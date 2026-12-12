import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from leapsim.experiments import (
    _auroc,
    e1_leap,
    e2_error_sources,
    e3_boundaries,
    e4_dual_ensemble,
    e5_growth,
    e6_ontology,
)


def test_e1_uses_common_boundary_and_paired_controls():
    assert _auroc(np.ones(4), np.array([1, 1, 0, 0])) == pytest.approx(0.5)
    result = e1_leap(seeds=[0], taus=[1.0], n=400, masks=[0.0, 0.5])
    base, model_only, prompt_only, combined = result["rows"]
    assert result["probability_threshold"] == {"known": 0.5, "novel": 1 / 3}
    assert base["prompt_loss_crossing_rate"] == base["model_loss_crossing_rate"] == 0
    assert model_only["model_loss_crossing_rate"] > 0
    assert prompt_only["prompt_loss_crossing_rate"] > 0
    assert combined["prompt_effect"] == pytest.approx(
        combined["prompt_loss_crossing_rate"] - combined["prompt_gain_crossing_rate"]
    )


def test_e2_attributions_add_up():
    for row in e2_error_sources(seeds=[0], masks=[0.0, 0.5], n=80):
        assert sum(row[k] for k in ("world", "incompleteness", "model", "ontology")) == pytest.approx(row["total"])
        if row["mask_rate"] == 0:
            assert row["incompleteness"] == pytest.approx(0)


def test_e3_empty_gate_has_undefined_risk():
    row = e3_boundaries(seeds=[0], taus=[5.0], n=25, alpha=0.001)["rows"][0]
    assert row["admitted_count"] == 0
    assert row["empty_gate_frac"] == 1
    assert np.isnan(row["admitted_risk"])
    assert np.isnan(row["admitted_risk_pooled"])
    assert np.isnan(row["risk_violation"])


def test_e4_reports_abstaining_majorities_separately():
    row, _ = e4_dual_ensemble(seeds=[0], rhos=[0.0], n=100)
    assert 0 < row["majority_coverage"] < 1
    assert row["unanimous_rate"] <= row["majority_coverage"]
    assert row["tied_top_truth"] <= row["tie_rate"]
    assert row["minority_only_truth"] <= row["coverage"]


def test_e5_caps_distinct_novel_classes_without_capping_claims():
    result = e5_growth(seeds=[0], T=2, per_round=100, conditions=["no_verifier"])
    final = result["no_verifier"]["final"]
    assert 0 < final["distinct_true_novel_classes"] <= 12
    assert final["true_novel_claims"] > final["distinct_true_novel_classes"]


def test_e6_random_control_matches_mdl_split_budget():
    out = e6_ontology(seeds=[0], T=4, per_round=50)
    assert [r["groups"] for r in out["matched_random"]] == [r["groups"] for r in out["mdl"]]
    assert out["no_split"][-1]["groups"] == 12
    assert out["always_random"][-1]["groups"] == 16


def test_cli_writes_standard_json_to_nested_directory(tmp_path):
    path = tmp_path / "nested" / "run"
    script = Path(__file__).resolve().parents[1] / "run_all.py"
    subprocess.run([sys.executable, str(script), str(path), "--seeds", "1"], check=True)

    def reject_constant(value):
        pytest.fail(f"Non-JSON number: {value}")

    data = json.loads((path / "results.json").read_text(), parse_constant=reject_constant)
    assert set(data) == {"E1", "E2", "E3", "E4", "E5", "E6", "E6b", "claims", "config"}
    assert {c["id"] for c in data["claims"]} >= {"C1a", "C3", "C6b"}
    assert data["config"]["schema_version"] == 2
    assert data["config"]["seeds"] == [0]


def test_e6b_twin_world_and_policies():
    from leapsim.experiments import _twin_world, e6b_twins
    w, pairs, true = _twin_world(0, 6)
    assert true.n_blocks == w.k - 6
    assert all(np.allclose(w.W[a], w.W[b]) for a, b in pairs)
    out = e6b_twins(seeds=[0], T=6, per_round=120)
    assert set(out) >= {"mdl_bidirectional", "mdl_split_only", "no_change", "always_random"}
    assert out["no_change"][-1]["groups"] == 12
    assert out["always_random"][-1]["groups"] == 18
    assert out["mdl_split_only"][-1]["twins_merged"] <= out["mdl_split_only"][0]["twins_merged"] + 0


def test_world_kw_is_passed_to_every_experiment():
    from leapsim.experiments import e2_error_sources
    rows = e2_error_sources(seeds=[0], masks=[0.0], n=60, world_kw={"signal": 6.0})
    base = e2_error_sources(seeds=[0], masks=[0.0], n=60)
    assert rows[0]["world"] < base[0]["world"]          # stronger signal -> less world error


def test_claims_are_evaluated_and_unevaluable_ones_flagged():
    from leapsim.claims import evaluate_claims
    out = evaluate_claims({})
    assert all(c["passed"] is None and c["note"].startswith("not evaluable") for c in out)


def test_c3_counts_abstentions_as_no_violation():
    from leapsim.claims import _c3
    rows = [{"risk_violation": 1 / 3, "empty_gate_frac": 0.7}, {"risk_violation": None, "empty_gate_frac": 1.0}]
    value, ref, passed = _c3({"E3": {"profiles": [{"rows": rows}]}})
    assert value == pytest.approx(0.05) and ref == 0.10 and passed
