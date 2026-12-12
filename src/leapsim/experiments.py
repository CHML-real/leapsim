"""Experiments E1-E6. Each returns a JSON-serialisable dict.

E1 leap decomposition   : intuition and hallucination from one leap process
E2 error sources        : incompleteness vs world vs model vs ontology
E3 boundaries           : validity / efficiency curves over leap size
E4 dual ensemble        : correlated agreement vs crossed ontologies, minorities
E5 knowledge growth     : gated self-regulated growth vs contamination
E6 ontology restructure : MDL-gated refinement of a coarse ontology
"""
from __future__ import annotations

from itertools import combinations
from math import factorial

import numpy as np
from duens import EnsembleMatrix, MinorityRegistry, estimate_correlation
from epigate import EpistemicGate, OntologyGate
from epispace import Outcome5
from kledger import Ledger
from scipy.special import expit
from scipy.stats import rankdata

from .agents import Generator, Verifier
from .gates import efficiency
from .spaces import Partition, completeness, entropy, softmax, temper, variation_of_information
from .world import World


def _auroc(s: np.ndarray, y: np.ndarray) -> float:
    pos, neg = s[y > 0], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


# ------------------------------------------------------------------ E1
def e1_leap(seeds=range(5), taus=(0.5, 0.75, 1.0, 1.5, 2.0, 3.0), n=3000,
            masks=(0.0, 0.25, 0.5, 0.75), model_errors=(0.0, 0.6), false_cost=1.0,
            novelty_bonus=1.0):
    """Measure the same expected-utility boundary across paired interventions."""
    taus = tuple(taus)
    model_errors = tuple(model_errors)
    masks = tuple(masks)
    if 0.0 not in masks or 0.0 not in model_errors:
        raise ValueError("A complete prompt and a zero-error model are required as controls")
    if false_cost <= 0 or novelty_bonus < 0:
        raise ValueError("False answers must have positive cost and novelty bonus must be nonnegative")
    cells = {(tau, mask, error): [] for tau in taus for mask in masks for error in model_errors}
    crossings = {key: [] for key in cells}
    for seed in seeds:
        w = World(seed=seed)
        uniforms = np.random.default_rng(175 + seed).random(n)
        for mask in masks:
            b = w.sample(n, mask, np.random.default_rng(100 + seed))
            for error in model_errors:
                g = Generator(w, model_err=error, seed=seed + 7, familiarity=0.0)
                p = g.predict(b)
                for tau in taus:
                    cdf = np.cumsum(temper(p, tau), axis=1)
                    y = np.minimum((uniforms[:, None] >= cdf).sum(axis=1), w.k - 1)
                    i = np.arange(n)
                    novel = ~w.known[y]
                    correct = b.y == y
                    p_true = b.p_full[i, y]  # Evaluation only. Sampling uses p above.
                    net = p_true * (1 + novelty_bonus * novel) - false_cost * (1 - p_true)
                    useful = net > 0
                    crossings[tau, mask, error].append(useful)
                    cells[tau, mask, error].append(dict(
                        mean_expected_utility=float(net.mean()),
                        useful_novel_rate=float((novel & useful).mean()),
                        below_boundary_rate=float((~useful).mean()),
                        below_boundary_novel_rate=float((novel & ~useful).mean()),
                        realised_error_rate=float((~correct).mean()),
                        auroc_conf_novel=_auroc(p[i, y][novel], correct[novel]),
                        auroc_ground_novel=_auroc(b.p_obs[i, y][novel], correct[novel]),
                        **_outcome_label_rates(correct, b.p_obs[i, y], novel, p[i, y]),
                    ))
    rows = []
    for (tau, mask, error), values in cells.items():
        rates = np.array([v["below_boundary_rate"] for v in values])
        baseline = np.array([v["below_boundary_rate"] for v in cells[tau, 0.0, 0.0]])
        prompt_only = np.array([v["below_boundary_rate"] for v in cells[tau, mask, 0.0]])
        model_only = np.array([v["below_boundary_rate"] for v in cells[tau, 0.0, error]])
        current = np.asarray(crossings[tau, mask, error])
        complete = np.asarray(crossings[tau, 0.0, error])
        clean = np.asarray(crossings[tau, mask, 0.0])
        rows.append(dict(tau=tau, mask_rate=mask, model_err=error,
                         prompt_loss_crossing_rate=float((complete & ~current).mean()),
                         prompt_gain_crossing_rate=float((~complete & current).mean()),
                         model_loss_crossing_rate=float((clean & ~current).mean()),
                         model_gain_crossing_rate=float((~clean & current).mean()),
                         **_mean_rows(values),
                         prompt_effect=float((rates - model_only).mean()),
                         model_effect=float((rates - prompt_only).mean()),
                         interaction=float((rates - prompt_only - model_only + baseline).mean())))
    return dict(boundary="expected utility <= abstention value (0)", false_cost=false_cost,
                novelty_bonus=novelty_bonus,
                probability_threshold={"known": false_cost / (1 + false_cost),
                                       "novel": false_cost / (1 + novelty_bonus + false_cost)},
                rows=rows)


def _outcome_label_rates(correct, grounding, novel, confidence):
    """Post-verification label rates from the shared epistemic-space Outcome5 rule
    (intuition = true and novel; hallucination = false with confidence >= 0.5)."""
    labels = Outcome5.build(correct.astype(float), np.clip(grounding, 0.0, 1.0), novel.astype(float),
                            np.clip(confidence, 0.0, 1.0)).labels()
    return {f"{name}_rate": float(np.mean(labels == name)) for name in ("intuition", "hallucination")}


def _mean_rows(rows):
    return {k: _finite_mean([row[k] for row in rows]) for k in rows[0]}


def _finite_mean(values):
    values = np.asarray(values, dtype=float)
    valid = values[np.isfinite(values)]
    return float(valid.mean()) if valid.size else float("nan")


def _shapley_error(errors):
    """Average the marginal contribution of each factor across all orders."""
    factors = ("incompleteness", "model", "ontology")
    result = {}
    for factor in factors:
        others = [name for name in factors if name != factor]
        result[factor] = sum(
            factorial(size) * factorial(len(others) - size) / factorial(len(factors))
            * (errors[frozenset(subset) | {factor}] - errors[frozenset(subset)])
            for size in range(len(others) + 1) for subset in combinations(others, size)
        )
    return result


def _paired_prompt_laws(world, model, batch, rng, mc=48):
    """Marginalize both laws over identical completions; only weights differ."""
    exact = batch.p_full
    model_full = softmax(world.signal * (batch.c - 0.5) @ model.W_hat.T)
    if batch.mask.all():
        return (exact, model_full), (exact, model_full)
    oracle_obs, model_obs = np.zeros_like(exact), np.zeros_like(model_full)
    for _ in range(mc):
        fill = rng.random(batch.c.shape) < 0.5
        context = np.where(batch.mask, batch.c, fill)
        oracle_obs += world.law(context)
        model_obs += softmax(world.signal * (context - 0.5) @ model.W_hat.T)
    return (exact, model_full), (oracle_obs / mc, model_obs / mc)


# ------------------------------------------------------------------ E2
def e2_error_sources(seeds=range(5), masks=(0.0, 0.25, 0.5, 0.75), n=3000):
    rows = []
    factors = ("incompleteness", "model", "ontology")
    for mask in masks:
        acc = []
        for seed in seeds:
            w = World(seed=seed)
            b = w.sample(n, mask, np.random.default_rng(200 + seed))
            g = Generator(w, seed=seed + 7, familiarity=0.0)
            full, observed = _paired_prompt_laws(w, g, b, np.random.default_rng(250 + seed))
            ontology = Partition.random_pairs(w.k, np.random.default_rng(seed), 0.5)
            errors = {}
            for prompt, (oracle_p, model_p) in ((frozenset(), full), (frozenset({"incompleteness"}), observed)):
                probabilities = {prompt: oracle_p, prompt | {"model"}: model_p}
                for enabled, p in probabilities.items():
                    errors[enabled] = float(1 - b.p_full[np.arange(n), p.argmax(1)].mean())
                    q = ontology.project(p)
                    errors[enabled | {"ontology"}] = float(1 - b.p_full[np.arange(n), q.argmax(1)].mean())
            h_obs, h_full = entropy(observed[0]), entropy(full[0])
            acc.append(dict(world=errors[frozenset()], **_shapley_error(errors),
                            total=errors[frozenset(factors)],
                            completeness=float(completeness(w.h_prior, h_obs, h_full).mean())))
        rows.append({"mask_rate": mask, **_mean_rows(acc)})
    return rows


# ------------------------------------------------------------------ E3
def _select_candidate(generator, batch, tau, count, rng):
    """Select one lead per prompt after count proposals, including repeats."""
    scores = []
    outcomes = []
    for _ in range(count):
        outcome = generator.generate(batch, tau, rng)
        outcomes.append(outcome)
        scores.append(outcome.confidence)
    scores = np.stack(scores)
    idx = np.arange(batch.n)
    best = scores.argmax(axis=0)
    truth = np.stack([o.truth for o in outcomes])[best, idx]
    novelty = np.stack([o.novelty for o in outcomes])[best, idx]
    return scores[best, idx], truth, novelty


def _efficiency_peak(rows, own_efficiencies):
    """Require the sample winner to beat every alternative in paired intervals."""
    from scipy.stats import t as student_t

    values = np.asarray(own_efficiencies)
    peak = int(np.argmax(values.mean(axis=1)))
    lower_bounds = []
    if len(rows) > 1 and values.shape[1] > 1:
        comparisons = len(rows) * (len(rows) - 1)  # all ordered pairs, including data-selected winners
        critical = student_t.ppf(1 - 0.05 / comparisons, values.shape[1] - 1)
        for j in range(len(rows)):
            if j != peak:
                delta = values[peak] - values[j]
                lower_bounds.append(float(delta.mean() - critical * delta.std(ddof=1) / np.sqrt(delta.size)))
    return dict(efficiency_peak_tau=rows[peak]["tau"], interior_peak=0 < peak < len(rows) - 1,
                interior_peak_supported=bool(0 < peak < len(rows) - 1 and lower_bounds
                                             and min(lower_bounds) > 0),
                paired_lower_bound_min=min(lower_bounds, default=None))


def e3_boundaries(seeds=range(5), taus=(0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0),
                  n=2000, k_samples=4, alpha=0.5, alphas=None):
    if k_samples < 1:
        raise ValueError("At least one proposal per prompt is required")
    levels = tuple(alphas) if alphas is not None else (alpha,)
    by_alpha = {level: [] for level in levels}
    for tau in taus:
        acc = {level: [] for level in levels}
        for seed in seeds:
            w = World(seed=seed)
            rng = np.random.default_rng(300 + seed)
            g = Generator(w, seed=seed + 7)
            cal, test = w.sample(n, 0.25, rng), w.sample(n, 0.25, rng)
            cal_score, cal_truth, _ = _select_candidate(g, cal, tau, k_samples, rng)
            test_score, truth, novelty = _select_candidate(g, test, tau, k_samples, rng)
            ver = Verifier()
            cal_verdict = ver.check(cal_truth, rng)
            verdict = ver.check(truth, rng)
            for level in levels:
                # Under the simulator's independent label flips, verifier risk =
                # fn + (1 - fp - fn) * true risk. Use the corresponding target.
                gate = EpistemicGate(alpha=ver.fn + (1 - ver.fp - ver.fn) * level, confidence=0.9)
                gate.calibrate(cal_score, cal_verdict)
                admitted = gate.admit(test_score)
                count = int(admitted.sum())
                risk = float(1 - truth[admitted].mean()) if count else float("nan")
                verified = admitted & verdict
                true_novel = float(np.sum(truth[verified] * novelty[verified]))
                acc[level].append(dict(
                    admitted_risk=risk, threshold=gate.threshold, admitted_count=count,
                    coverage=float(admitted.mean()), empty_gate_frac=float(not count),
                    risk_violation=float(risk > level) if count else float("nan"),
                    verified_precision=_finite_mean(truth[verified]),
                    verified_true_novel=true_novel,
                    efficiency=efficiency(true_novel, (cal.n + test.n) * k_samples, cal.n + count),
                ))
        for level, records in acc.items():
            by_alpha[level].append((tau, records))
    profiles = []
    for level, settings in by_alpha.items():
        rows, own_efficiencies = [], []
        for tau, records in settings:
            stats = _mean_rows(records)
            stats.pop("threshold")
            stats.update(tau=tau, threshold_median=_finite_median([r["threshold"] for r in records]),
                         admitted_risk_pooled=_pooled_risk(records),
                         efficiency_sd=float(np.std([r["efficiency"] for r in records])))
            rows.append(stats)
            own_efficiencies.append([r["efficiency"] for r in records])
        profiles.append(dict(alpha=level, rows=rows, **_efficiency_peak(rows, own_efficiencies)))
    return dict(profiles=profiles) if alphas is not None else profiles[0]


def _finite_median(values):
    finite = [v for v in values if np.isfinite(v)]
    return float(np.median(finite)) if finite else float("nan")


def _pooled_risk(records):
    active = [r for r in records if r["admitted_count"]]
    return sum(r["admitted_risk"] * r["admitted_count"] for r in active) / sum(
        r["admitted_count"] for r in active
    ) if active else float("nan")


# ------------------------------------------------------------------ E4
def e4_dual_ensemble(seeds=range(5), rhos=(0.0, 0.5, 0.9), M=5, n=2000, tau=0.7):
    rows = []
    for rho in rhos:
        for mode in ("same_ontology", "crossed_ontology"):
            acc = []
            for s in seeds:
                w = World(seed=s)
                rng = np.random.default_rng(400 + s)
                shared = np.random.default_rng(900 + s).normal(size=w.W.shape)
                base = Partition.random_pairs(w.k, np.random.default_rng(s), 0.5)
                gens = []
                for j in range(M):
                    onto = base if mode == "same_ontology" else \
                        Partition.random_pairs(w.k, np.random.default_rng(1000 * s + j), 0.5)
                    gens.append(Generator(w, seed=50 * s + j, shared=shared, rho=rho,
                                          ontology=onto, familiarity=0.5))
                b = w.sample(n, 0.25, rng)
                Y = np.stack([g.generate(b, tau, rng).y_hat for g in gens], 1)   # (n, M)
                ens = EnsembleMatrix(Y, tuple(range(M)), tuple(range(M)) if mode == "crossed_ontology"
                                     else (0,) * M, n_classes=w.k)
                votes = ens.votes()
                best = votes.max(axis=1)
                winners = votes == best[:, None]
                tie_count = winners.sum(axis=1)
                true_votes = votes[np.arange(n), b.y]
                majority = best > M / 2
                unanimous = best == M
                agree = best / M
                plurality_correct = (true_votes == best) / tie_count
                # No tied winner is discarded by the registry.
                reg = MinorityRegistry()
                reg.collect(ens, np.where(tie_count == 1, votes.argmax(1), -1))
                corr = estimate_correlation(ens, b.y)
                acc.append(dict(
                    single_acc=float(np.mean(Y[:, 0] == b.y)),
                    plurality_acc=float(plurality_correct.mean()),
                    tie_rate=float(np.mean(tie_count > 1)),
                    majority_coverage=float(majority.mean()),
                    majority_acc=_finite_mean(plurality_correct[majority]),
                    coverage=float(np.mean(true_votes > 0)),
                    minority_only_truth=float(np.mean((true_votes > 0) & (true_votes < best))),
                    tied_top_truth=float(np.mean((true_votes == best) & (tie_count > 1))),
                    registered_alternatives_per_prompt=len(reg.hypotheses) / n,
                    unanimous_rate=float(unanimous.mean()),
                    unanimous_acc=_finite_mean(plurality_correct[unanimous]),
                    agree_acc_corr=float(np.corrcoef(agree, plurality_correct)[0, 1])
                    if np.ptp(agree) and np.ptp(plurality_correct) else float("nan"),
                    mean_candidates=float((votes > 0).sum(1).mean()),
                    error_rho_bar=corr.rho_bar,
                    n_eff=corr.n_eff,
                ))
            rows.append({"rho": rho, "mode": mode,
                         **_mean_rows(acc)})
    return rows


# ------------------------------------------------------------------ E5
def _fit_growth(y: np.ndarray) -> dict:
    from scipy.optimize import curve_fit
    t = np.arange(1, len(y) + 1, dtype=float)
    models = {
        "linear": (lambda t, a, b: a * t + b, [1, 0]),
        "power": (lambda t, a, b: a * t ** b, [1, 1]),
        "logistic": (lambda t, L, k, t0: L * expit(k * (t - t0)), [max(y.max(), 1) * 1.5, 0.2, len(y) / 2]),
    }
    out = {}
    for name, (f, p0) in models.items():
        if len(y) <= len(p0):
            out[name] = {"aic": float("nan"), "params": []}
            continue
        try:
            p, _ = curve_fit(f, t, y, p0=p0, maxfev=20000)
            rss = float(np.sum((y - f(t, *p)) ** 2))
            out[name] = {"aic": len(y) * np.log(rss / len(y) + 1e-12) + 2 * len(p),
                         "params": [float(v) for v in p]}
        except (RuntimeError, ValueError, FloatingPointError):
            out[name] = {"aic": float("nan"), "params": []}
    fit_names = [name for name, fit in out.items() if np.isfinite(fit["aic"])]
    out["best"] = min(fit_names, key=lambda name: out[name]["aic"], default=None)
    return out


def e5_growth(seeds=range(5), T=30, per_round=150, tau=1.5,
              conditions=("no_verifier", "verifier", "gate_verifier", "gate_verifier_audit")):
    res = {}
    for cond in conditions:
        traj = []
        for s in seeds:
            w = World(seed=s)
            query_rng, generation_rng, verifier_rng, explore_rng, audit_rng = (
                np.random.default_rng(child) for child in np.random.SeedSequence([500, s]).spawn(5)
            )
            g = Generator(w, seed=s + 7)
            initially_known = w.known.copy()
            ledger, ver, audit = Ledger(), Verifier(), Verifier(fp=0.01, fn=0.01, cost=3.0)
            gate = EpistemicGate(alpha=0.4, confidence=0.9)
            held = w.sample(1500, 0.25, np.random.default_rng(77 + s))
            cost, series, calib = 0.0, [], []
            for t in range(T):
                b = w.sample(per_round, 0.25, query_rng)
                o = g.generate(b, tau, generation_rng)
                cost += 0.2 * b.n
                send = np.ones(b.n, bool)
                if cond.startswith("gate"):
                    explore = explore_rng.random(b.n) < 0.1
                    if calib:
                        cs, labels = map(np.concatenate, zip(*calib[-3:]))
                        if cs.size:
                            gate.calibrate(cs, labels)
                        send = (gate.admit(o.confidence) if cs.size else np.zeros(b.n, bool)) | explore
                if cond == "no_verifier":
                    ok = send
                else:
                    # Draw on all slots to match the random stream across conditions.
                    # Only sent answers are observed and charged.
                    verdict = ver.check(o.truth, verifier_rng)
                    ok = send & verdict
                    cost += ver.cost * send.sum()
                    if cond.startswith("gate"):
                        # Only the policy-independent exploration stream calibrates.
                        calib.append((o.confidence[explore], verdict[explore]))
                idx = np.flatnonzero(ok)
                if len(idx):
                    sub = type(b)(b.c[idx], b.mask[idx], b.y[idx], b.p_full[idx], b.p_obs[idx])
                    updates = g.learn_contributions(sub, o.y_hat[idx])
                    for i, update in zip(idx, updates):
                        entry = ledger.propose(f"r{t}q{i}", int(o.y_hat[i]), "gen0", t,
                                               oracle_truth=float(o.truth[i]), conf=float(o.confidence[i]))
                        ledger.admit(entry.key, "self" if cond == "no_verifier" else "verifier", t, update)
                verified = ledger.verified()
                if cond.endswith("audit") and t % 5 == 4 and verified:
                    pick = audit_rng.choice(len(verified), size=min(40, len(verified)), replace=False)
                    updates = []
                    for j in pick:
                        entry = verified[j]
                        cost += audit.cost
                        if not audit.check(np.array([entry.oracle_truth]), audit_rng)[0]:
                            updates.extend(ledger.retract(entry.key, t, "audit"))
                    verified = ledger.verified()
                    g.undo_learning(updates, (entry.answer for entry in verified))
                correct_novel = [e.answer for e in verified if e.oracle_truth and not initially_known[e.answer]]
                held_acc = float(np.mean(g.predict(held).argmax(1) == held.y))
                n_false = sum(1 - e.oracle_truth for e in verified)
                series.append(dict(verified=len(verified), precision=ledger.precision(),
                                   false_in_store=float(n_false), true_novel_claims=len(correct_novel),
                                   distinct_true_novel_classes=len(set(correct_novel)),
                                   cost=cost, held_acc=held_acc))
            traj.append(series)
        mean = [_mean_rows([tr[t] for tr in traj]) for t in range(T)]
        final = mean[-1]
        res[cond] = {"final": final, "series": mean,
                     "distinct_growth_fit": _fit_growth(np.array([m["distinct_true_novel_classes"] for m in mean])),
                     "true_novel_claims_per_cost": final["true_novel_claims"] / final["cost"],
                     "net_claims_per_cost": (final["true_novel_claims"] - final["false_in_store"]) / final["cost"]}
    return res


# ------------------------------------------------------------------ E6
def e6_ontology(seeds=range(5), T=25, per_round=120, penalty=1.0):
    """Compare MDL with no split, random budget-matched, and unconditional splitting."""
    modes = ("mdl", "no_split", "matched_random", "always_random")
    out = {mode: [] for mode in modes}
    for seed in seeds:
        w = World(seed=seed)
        rng = np.random.default_rng(600 + seed)
        control = np.random.default_rng(625 + seed)
        true = Partition.identity(w.k)
        start = Partition.random_pairs(w.k, np.random.default_rng(seed), 1.0)
        g = Generator(w, seed=seed + 7, model_err=0.4, ontology=start, familiarity=0.0)
        partitions = dict.fromkeys(modes, start)
        gate = OntologyGate(penalty=penalty)
        store_p, store_y = [], []
        hist = {mode: [] for mode in modes}
        held = w.sample(1500, 0.25, np.random.default_rng(88 + seed))
        for t in range(T):
            b = w.sample(per_round, 0.25, rng)
            noisy = np.where(rng.random(b.n) < 0.08, rng.integers(0, w.k, b.n), b.y)
            store_y.append(noisy)
            store_p.append(softmax(w.signal * g.features(b) @ g.W_hat.T))
            p, y = np.concatenate(store_p), np.concatenate(store_y)
            mdl = partitions["mdl"]
            gains = {}
            for grp in np.unique(mdl.arr()):
                mem = mdl.members(grp)
                if len(mem) < 2:
                    continue
                sel = np.isin(y, mem)
                if not sel.any():
                    continue
                pin = p[sel][:, mem]
                pin = pin / pin.sum(1, keepdims=True)
                pos = np.searchsorted(mem, y[sel])
                log_refined = np.log(np.clip(pin[np.arange(sel.sum()), pos], 1e-12, 1))
                gains[grp] = gate.gain(log_refined, np.full(sel.sum(), -np.log(len(mem))))
            split = bool(gains and max(gains.values()) > 0)
            if split:
                partitions["mdl"] = mdl.split(max(gains, key=gains.get))
            for mode in ("matched_random", "always_random"):
                if mode == "always_random" or split:
                    onto = partitions[mode]
                    eligible = [grp for grp in np.unique(onto.arr()) if len(onto.members(grp)) > 1]
                    if eligible:
                        partitions[mode] = onto.split(control.choice(eligible))
            for mode, onto in partitions.items():
                g.ontology = onto
                hist[mode].append(dict(vi=variation_of_information(onto, true),
                                       groups=onto.n_groups,
                                       held_acc=float(np.mean(g.predict(held).argmax(1) == held.y))))
        for mode in modes:
            out[mode].append(hist[mode])
    return {
        mode: [dict(round=t, **_mean_rows([hist[t] for hist in out[mode]])) for t in range(T)]
        for mode in modes
    }
