import numpy as np
from epispace import Outcome5

from leapsim.experiments import _outcome_label_rates, e1_leap


def test_label_rates_follow_shared_outcome5_rule():
    rng = np.random.default_rng(0)
    correct = rng.random(500) < 0.4
    novel = rng.random(500) < 0.5
    conf, ground = rng.random(500), rng.random(500)
    labels = Outcome5.build(correct.astype(float), ground, novel.astype(float), conf).labels()
    rates = _outcome_label_rates(correct, ground, novel, conf)
    assert rates["intuition_rate"] == np.mean(labels == "intuition") == np.mean(correct & novel)
    assert rates["hallucination_rate"] == np.mean(labels == "hallucination") == np.mean(~correct & (conf >= 0.5))


def test_e1_reports_shared_labels_within_bounds():
    rows = e1_leap(seeds=[0], taus=[1.0], n=300, masks=[0.0, 0.5])["rows"]
    for row in rows:
        assert 0 <= row["hallucination_rate"] <= row["realised_error_rate"] + 1e-12
        assert 0 <= row["intuition_rate"] <= 1 - row["realised_error_rate"] + 1e-12
