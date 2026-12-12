import numpy as np
import pytest

from leapsim.agents import Generator, Verifier
from leapsim.gates import EpistemicGate, OntologyGate
from leapsim.ledger import Ledger
from leapsim.spaces import Partition, fisher_rao, sqrt_embed, temper, variation_of_information
from leapsim.world import World


def test_fisher_rao_metric_and_sphere_embedding():
    rng = np.random.default_rng(0)
    p, q, r = rng.dirichlet(np.ones(6), 3)
    assert fisher_rao(p, p) == pytest.approx(0.0, abs=1e-6)
    assert fisher_rao(p, q) == pytest.approx(fisher_rao(q, p))
    assert fisher_rao(p, r) <= fisher_rao(p, q) + fisher_rao(q, r) + 1e-9
    assert np.linalg.norm(sqrt_embed(p)) == pytest.approx(1.0)   # lies on unit sphere
    assert fisher_rao(np.eye(6)[0], np.eye(6)[1]) == pytest.approx(np.pi)


def test_vi_matches_clusim():
    clusim = pytest.importorskip("clusim.clustering")
    from clusim import sim
    rng = np.random.default_rng(5)
    a, b = Partition.random_pairs(10, rng, 0.8), Partition.random_pairs(10, rng, 0.6)
    ca = clusim.Clustering(elm2clu_dict={i: [g] for i, g in enumerate(a.labels)})
    cb = clusim.Clustering(elm2clu_dict={i: [g] for i, g in enumerate(b.labels)})
    # clusim uses log base 2 by default
    assert sim.vi(ca, cb) == pytest.approx(variation_of_information(a, b) / np.log(2), rel=1e-6)


def test_mapie_gate_controls_precision():
    pytest.importorskip("mapie")
    from leapsim.gates import MapieGate
    w = World(seed=0); rng = np.random.default_rng(3); g = Generator(w, seed=7)
    cal, test = w.sample(2000, 0.25, rng), w.sample(2000, 0.25, rng)
    gate = MapieGate(alpha=0.5)
    oc = g.generate(cal, 1.0, rng); gate.calibrate(oc.confidence, 1 - oc.truth)
    ot = g.generate(test, 1.0, rng); adm = gate.admit(ot.confidence)
    assert adm.any() and ot.truth[adm].mean() >= 0.5


def test_vi_is_metric_on_partitions():
    rng = np.random.default_rng(1)
    a, b, c = (Partition.random_pairs(12, rng, 0.6) for _ in range(3))
    assert variation_of_information(a, a) == pytest.approx(0.0, abs=1e-12)
    assert variation_of_information(a, b) == pytest.approx(variation_of_information(b, a))
    assert variation_of_information(a, c) <= variation_of_information(a, b) + variation_of_information(b, c) + 1e-9
    fine = Partition.identity(12)
    assert variation_of_information(a.split(0), fine) <= variation_of_information(a, fine) + 1e-12


def test_temper_monotone_entropy():
    p = np.array([0.7, 0.2, 0.1])
    from leapsim.spaces import entropy
    assert entropy(temper(p, 0.5)) < entropy(p) < entropy(temper(p, 3.0))


def test_projection_preserves_mass_and_blurs_groups():
    onto = Partition((0, 0, 1))
    out = onto.project(np.array([[0.9, 0.0, 0.1]]))
    assert out.sum() == pytest.approx(1.0)
    assert out[0, 0] == pytest.approx(out[0, 1])


def test_complete_prompt_still_errs():
    w = World(seed=0)
    b = w.sample(500, mask_rate=0.0, rng=np.random.default_rng(0))
    assert 1 - b.p_full.max(1).mean() > 0.05      # completeness != truth


def test_gate_controls_heldout_risk():
    w = World(seed=0)
    rng = np.random.default_rng(3)
    g = Generator(w, seed=7)
    cal, test = w.sample(2000, 0.25, rng), w.sample(2000, 0.25, rng)
    gate = EpistemicGate(alpha=0.4)
    oc = g.generate(cal, 1.0, rng)
    gate.calibrate(oc.confidence, 1 - oc.truth)
    ot = g.generate(test, 1.0, rng)
    adm = gate.admit(ot.confidence)
    assert adm.any()
    assert (1 - ot.truth[adm]).mean() <= 0.4 + 0.05


def test_ledger_rollback_restores_model():
    w = World(seed=0)
    g = Generator(w, seed=7)
    W0 = g.W_hat.copy()
    led = Ledger()
    b = w.sample(50, 0.0, np.random.default_rng(0))
    dW = g.learn(b, (b.y + 1) % w.k)     # wrong labels
    e = led.propose(0, 3, "g", 0.0)
    led.admit(e.key, 3, dW)
    for u in led.rollback(to_round=2):
        g.W_hat -= u
    assert np.allclose(g.W_hat, W0)
    assert not led.verified()


def test_verifier_rates():
    v = Verifier(fp=0.1, fn=0.2)
    rng = np.random.default_rng(0)
    assert abs(v.check(np.zeros(20000), rng).mean() - 0.1) < 0.01
    assert abs(1 - v.check(np.ones(20000), rng).mean() - 0.2) < 0.01


def test_ontology_gate_penalises_small_gain():
    gate = OntologyGate(penalty=1.0, min_n=5)
    n = 50
    assert gate.gain(np.full(n, -0.69), np.full(n, -0.69)) < 0
    assert gate.gain(np.full(n, -0.1), np.full(n, -0.69)) > 0


def test_adapters_if_installed():
    pytest.importorskip("tbg"); pytest.importorskip("ecp"); pytest.importorskip("sna")
    from leapsim.adapters import confusion_stability, derivation_confidence, ledger_to_tbg
    led = Ledger()
    a = led.propose(1, 0, "g1", 1.0); b = led.propose(2, 0, "g2", 0.0)
    g = ledger_to_tbg(led, {(a.key, b.key): [(0.8, 1.0), (0.7, 1.0)]})
    assert g.get_edge(f"c{a.key}", f"c{b.key}").p_forward > 0.5
    r = derivation_confidence([("h", 2), ("d1", 1), ("d2", 0)])
    assert "d2" in r.singular_nodes()
    s = confusion_stability(np.array([[0, 3, 1], [2, 0, 0], [1, 1, 0]], float))
    assert np.isfinite(s)
