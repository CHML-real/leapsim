"""The three boundaries, kept separate.

1. EpistemicGate   : admit candidates for verification only if a finite-sample
                     risk bound holds (conformal risk control, Angelopoulos et
                     al. 2022/2024) -- a validity boundary.
2. efficiency()    : validated novelty per total resource cost -- an
                     efficiency boundary.
3. OntologyGate    : refine the ontology only when the description-length gain
                     beats a complexity penalty (BIC/MDL) -- a restructuring
                     boundary.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EpistemicGate:
    alpha: float = 0.3   # tolerated false-admission risk
    lam: float = 0.0

    def calibrate(self, score: np.ndarray, loss: np.ndarray) -> float:
        """Fixed-sequence scan from strict to loose thresholds; keep lowering
        lam while the (n/(n+1)) R + 1/(n+1) adjusted *selective* risk stays
        <= alpha. Selective risk is not monotone in lam, so this is a
        Learn-then-Test style heuristic, not the exact CRC guarantee; the
        guarantee must be checked empirically on held-out data (E3)."""
        n = len(score)
        best = np.inf
        for lam in np.unique(score)[::-1]:
            adm = score >= lam
            risk = (loss * adm).sum() / max(adm.sum(), 1)
            r_hat = (n / (n + 1)) * risk + 1.0 / (n + 1)
            if r_hat <= self.alpha:
                best = lam
            else:
                break
        self.lam = float(best)
        return self.lam

    def admit(self, score: np.ndarray) -> np.ndarray:
        return score >= self.lam


def efficiency(validated_novel: float, n_generated: float, n_verified: float,
               gen_cost: float = 0.2, ver_cost: float = 1.0) -> float:
    total = gen_cost * n_generated + ver_cost * n_verified
    return validated_novel / total if total > 0 else 0.0


@dataclass
class OntologyGate:
    penalty: float = 1.0   # multiplier on (1/2) log n per added parameter
    min_n: int = 8

    def gain(self, logp_refined: np.ndarray, logp_coarse: np.ndarray) -> float:
        """Log-likelihood gain of the refined ontology over the coarse one on
        verified examples, minus a BIC complexity penalty."""
        n = len(logp_refined)
        if n < self.min_n:
            return -np.inf
        return float(np.sum(logp_refined - logp_coarse) - self.penalty * 0.5 * np.log(n))


@dataclass
class MapieGate:
    """Epistemic gate backed by MAPIE risk control (Learn-then-Test, FWER
    Bonferroni-Holm): with probability >= confidence, the precision of the
    admitted set is >= 1 - alpha. Replaces the heuristic scan when MAPIE is
    installed. Score must lie in [0, 1]."""

    alpha: float = 0.5
    confidence: float = 0.9
    lam: float = float("inf")

    def calibrate(self, score: np.ndarray, loss: np.ndarray) -> float:
        from mapie.risk_control import BinaryClassificationController

        ctrl = BinaryClassificationController(
            predict_function=lambda X: np.column_stack([1 - X[:, 0], X[:, 0]]),
            risk="precision", target_level=1.0 - self.alpha,
            confidence_level=self.confidence)
        try:
            ctrl.calibrate(np.asarray(score, float).reshape(-1, 1), (1 - np.asarray(loss)).astype(int))
            best = getattr(ctrl, "best_predict_param", None)
            self.lam = float(np.atleast_1d(best)[0]) if best is not None else float("inf")
        except Exception:  # noqa: BLE001  no valid threshold
            self.lam = float("inf")
        return self.lam

    def admit(self, score: np.ndarray) -> np.ndarray:
        return score >= self.lam
