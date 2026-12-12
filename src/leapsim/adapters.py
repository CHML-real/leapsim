"""Bridges to the existing CHML packages (optional imports).

tbg : claim-vs-claim relations as log-odds belief edges; ensemble claims.
ecp : evidence-weighted confidence along a derivation DAG (heuristic score,
      NOT a calibrated probability -- calibrate before using as a gate).
sna : spectral stability of the class-confusion graph as an ontology-stress
      signal (candidate trigger for the OntologyGate).
lrw / flowdiv : torch-based; used only in the latent-manifold track
      (Riemannian distance of leaps; generative uncertainty of flow models).
"""
from __future__ import annotations

import numpy as np

from .ledger import Ledger


def ledger_to_tbg(ledger: Ledger, claims: dict[tuple[int, int], list[tuple[float, float]]]):
    """Build a tbg.BeliefGraph whose edges hold P(claim a is preferred over b).

    tbg's edge semantics are temporal (p_forward = P(source before target));
    we reuse it with relation_type="preference" -- a generalisation that the
    planned `kledger` package should formalise rather than borrow."""
    from tbg import BayesianUpdater, BeliefEdge, BeliefGraph, EventNode

    g = BeliefGraph()
    for e in ledger.entries.values():
        g.add_node(EventNode(id=f"c{e.key}", label=f"{e.query}={e.answer}"))
    up = BayesianUpdater(g)
    for (a, b), cl in claims.items():
        g.add_edge(BeliefEdge(source_id=f"c{a}", target_id=f"c{b}", relation_type="preference"))
        up.ensemble_update(f"c{a}", f"c{b}", cl)
    return g


def derivation_confidence(chain: list[tuple[str, int]]):
    """chain = [(node_id, n_supporting_evidence), ...] in causal order."""
    from ecp import ConfidenceNode, ConfidencePropagator, EvidenceItem, PropagationEdge

    nodes = [ConfidenceNode(id=nid, label=nid, causal_position=i + 1,
                            evidence=[EvidenceItem(key=f"{nid}-{j}", source_type="primary", strength=0.8)
                                      for j in range(n)])
             for i, (nid, n) in enumerate(chain)]
    edges = [PropagationEdge(chain[i][0], chain[i + 1][0]) for i in range(len(chain) - 1)]
    return ConfidencePropagator().propagate(nodes, edges)


def confusion_stability(conf: np.ndarray, labels: list[str] | None = None) -> float:
    """sna stability score of a (K x K) confusion-count matrix."""
    from sna import NarrativeEdge, NarrativeNode, NarrativeStabilityAnalyzer

    k = conf.shape[0]
    labels = labels or [f"y{i}" for i in range(k)]
    nodes = [NarrativeNode(id=l, label=l) for l in labels]
    tot = conf.sum() or 1.0
    edges = [NarrativeEdge(labels[i], labels[j], p_forward=0.5,
                           confidence=float(min(1.0, conf[i, j] / tot * k)))
             for i in range(k) for j in range(k) if i != j and conf[i, j] > 0]
    return float(NarrativeStabilityAnalyzer().analyze(nodes, edges).stability_score)
