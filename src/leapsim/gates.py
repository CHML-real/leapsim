"""Boundaries come from `epistemic-gate` (import `epigate`).

Only the experiment-specific cost formula stays here.
"""
from epigate import EfficiencyFrontier, EpistemicGate, OntologyGate, ScoreCalibrator

__all__ = ["EfficiencyFrontier", "EpistemicGate", "OntologyGate", "ScoreCalibrator", "efficiency"]


def efficiency(validated_novel: float, n_generated: float, n_verified: float,
               gen_cost: float = 0.2, ver_cost: float = 1.0) -> float:
    """Validated novelty per total cost with the simulator's unit costs."""
    total = gen_cost * n_generated + ver_cost * n_verified
    return validated_novel / total if total > 0 else 0.0
