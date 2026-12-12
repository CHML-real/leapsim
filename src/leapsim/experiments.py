"""Experiments E1-E6. Each returns a JSON-serialisable dict.

E1 leap decomposition   : intuition and hallucination from one leap process
E2 error sources        : incompleteness vs world vs model vs ontology
E3 boundaries           : validity / efficiency curves over leap size
E4 dual ensemble        : correlated agreement vs crossed ontologies, minorities
E5 knowledge growth     : gated self-regulated growth vs contamination
E6 ontology restructure : MDL-gated refinement of a coarse ontology
"""
from __future__ import annotations

import numpy as np
from duens import Aggregator, EnsembleMatrix, MinorityRegistry, estimate_correlation
from epigate import EpistemicGate, OntologyGate
from kledger import Ledger

from .agents import Generator, Verifier
from .gates import efficiency
from .spaces import Partition, completeness, softmax, variation_of_information
from .world import World


def _auroc(s: np.ndarray, y: np.ndarray) -> float:
    pos, neg = s[y > 0], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


# ------------------------------------------------------------------ E1
def e1_leap(seeds=range(5), taus=(0.5, 0.75, 1.0, 1.5, 2.0, 3.0), n=3000):
    rows = []
    for tau in taus:
        acc = []
        for s in seeds:
            w = World(seed=s)
            rng = np.random.default_rng(100 + s)
            b = w.sample(n, mask_rate=0.25, rng=rng)
            o = Generator(w, seed=s + 7).generate(b, tau, rng)
            nov = o.novelty > 0
            acc.append(dict(
                error_rate=1 - o.truth.mean(),
                novel_rate=nov.mean(),
                intuition=np.mean(o.truth * o.novelty),               # true & novel
                hallucination=np.mean((1 - o.truth) * (o.confidence > 0.3)),
                novel_precision=o.truth[nov].mean() if nov.any() else np.nan,
                auroc_conf_novel=_auroc(o.confidence[nov], o.truth[nov]),
                auroc_ground_novel=_auroc(o.grounding[nov], o.truth[nov]),
                corr_truth_novelty=np.corrcoef(o.truth, o.novelty)[0, 1],
            ))
        rows.append({"tau": tau, **{k: float(np.nanmean([a[k] for a in acc])) for k in acc[0]}})
    return rows


# ------------------------------------------------------------------ E2
def e2_error_sources(seeds=range(5), masks=(0.0, 0.25, 0.5, 0.75), n=3000):
    rows = []
    for mr in masks:
        acc = []
        for s in seeds:
            w = World(seed=s)
            rng = np.random.default_rng(200 + s)
            b = w.sample(n, mask_rate=mr, rng=rng)
            idx = np.arange(n)
            err_world = 1 - b.p_full.max(1).mean()                         # Bayes, full context
            err_prompt = 1 - b.p_full[idx, b.p_obs.argmax(1)].mean()       # Bayes, prompt only
            g = Generator(w, seed=s + 7, familiarity=0.0)
            err_model = 1 - b.p_full[idx, g.predict(b).argmax(1)].mean()
            g2 = Generator(w, seed=s + 7, familiarity=0.0,
                           ontology=Partition.random_pairs(w.k, np.random.default_rng(s), 0.5))
            err_onto = 1 - b.p_full[idx, g2.predict(b).argmax(1)].mean()
            h_obs, h_full = w.entropies(b)
            acc.append(dict(
                world=err_world, incompleteness=err_prompt - err_world,
                model=err_model - err_prompt, ontology=err_onto - err_model,
                total=err_onto, completeness=completeness(w.h_prior, h_obs, h_full).mean(),
            ))
        rows.append({"mask_rate": mr, **{k: float(np.mean([a[k] for a in acc])) for k in acc[0]}})
    return rows


# ------------------------------------------------------------------ E3
def e3_boundaries(seeds=range(5), taus=(0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0),
                  n=2000, k_samples=4, alpha=0.5):
    rows = []
    for tau in taus:
        acc = []
        for s in seeds:
            w = World(seed=s)
            rng = np.random.default_rng(300 + s)
            g = Generator(w, seed=s + 7)
            cal, test = w.sample(n, 0.25, rng), w.sample(n, 0.25, rng)
            gate = EpistemicGate(alpha=alpha, confidence=0.9)
            oc = g.generate(cal, tau, rng)
            gate.calibrate(oc.confidence, oc.truth)
            ver = Verifier()
            seen, gen_n, ver_n, val_nov, adm_loss, adm_n, ver_true = set(), 0, 0, 0, 0.0, 0, []
            for _ in range(k_samples):
                o = g.generate(test, tau, rng)
                gen_n += test.n
                for i in range(test.n):
                    if (i, o.y_hat[i]) in seen:
                        continue
                    seen.add((i, o.y_hat[i]))
                    if o.confidence[i] >= gate.threshold:
                        adm_n += 1
                        adm_loss += 1 - o.truth[i]
                        ver_n += 1
                        ok = ver.check(o.truth[i:i + 1], rng)[0]
                        if ok:
                            ver_true.append(o.truth[i])
                            val_nov += o.truth[i] * o.novelty[i]
            acc.append(dict(
                admitted_risk=adm_loss / max(adm_n, 1), lam=gate.threshold,
                risk_violation=float(adm_n > 0 and adm_loss / adm_n > alpha),
                verified_precision=float(np.mean(ver_true)) if ver_true else np.nan,
                validated_novel=val_nov,
                efficiency=efficiency(val_nov, gen_n, ver_n),
                unique_candidates=len(seen),
            ))
        lams = np.array([a.pop("lam") for a in acc])
        row = {"tau": tau, **{k: float(np.nanmean([a[k] for a in acc])) for k in acc[0]}}
        row["lam_median"] = float(np.median(lams)); row["empty_gate_frac"] = float(np.mean(~np.isfinite(lams)))
        row["efficiency_sd"] = float(np.std([a["efficiency"] for a in acc]))
        rows.append(row)
    eff = [r["efficiency"] for r in rows]
    peak = int(np.argmax(eff))
    return {"rows": rows, "alpha": alpha,
            "efficiency_peak_tau": rows[peak]["tau"],
            "interior_peak": 0 < peak < len(rows) - 1}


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
                maj, support = Aggregator().majority(ens)
                agree = support
                maj_true = maj == b.y
                reg = MinorityRegistry()
                reg.collect(ens, maj)
                cov = reg.coverage(b.y, maj)
                in_set = ens.votes()[np.arange(n), b.y] > 0     # truth survives somewhere
                unanimous = agree == 1.0
                corr = estimate_correlation(ens, b.y)
                acc.append(dict(
                    single_acc=float(np.mean(Y[:, 0] == b.y)),
                    majority_acc=float(maj_true.mean()),
                    coverage=float(in_set.mean()),
                    minority_only_truth=cov["minority_only"],
                    unanimous_rate=float(unanimous.mean()),
                    unanimous_acc=float(maj_true[unanimous].mean()) if unanimous.any() else np.nan,
                    agree_acc_corr=float(np.corrcoef(agree, maj_true)[0, 1]),
                    mean_candidates=float((ens.votes() > 0).sum(1).mean()),
                    error_rho_bar=corr.rho_bar,
                    n_eff=corr.n_eff,
                ))
            rows.append({"rho": rho, "mode": mode,
                         **{k: float(np.nanmean([a[k] for a in acc])) for k in acc[0]}})
    return rows


# ------------------------------------------------------------------ E5
def _fit_growth(y: np.ndarray) -> dict:
    from scipy.optimize import curve_fit
    t = np.arange(1, len(y) + 1, dtype=float)
    models = {
        "linear": (lambda t, a, b: a * t + b, [1, 0]),
        "power": (lambda t, a, b: a * t ** b, [1, 1]),
        "logistic": (lambda t, L, k, t0: L / (1 + np.exp(-k * (t - t0))), [max(y.max(), 1) * 1.5, 0.2, len(y) / 2]),
    }
    out = {}
    for name, (f, p0) in models.items():
        try:
            p, _ = curve_fit(f, t, y, p0=p0, maxfev=20000)
            rss = float(np.sum((y - f(t, *p)) ** 2))
            out[name] = {"aic": len(y) * np.log(rss / len(y) + 1e-12) + 2 * len(p),
                         "params": [float(v) for v in p]}
        except Exception:  # noqa: BLE001
            out[name] = {"aic": float("inf"), "params": []}
    out["best"] = min(out, key=lambda k: out[k]["aic"])
    return out


def e5_growth(seeds=range(5), T=30, per_round=150, tau=1.5,
              conditions=("no_verifier", "verifier", "gate_verifier", "gate_verifier_audit")):
    res = {}
    for cond in conditions:
        traj = []
        for s in seeds:
            w = World(seed=s)
            rng = np.random.default_rng(500 + s)
            g = Generator(w, seed=s + 7)
            initially_known = w.known.copy()
            ledger, ver, audit = Ledger(), Verifier(), Verifier(fp=0.01, fn=0.01, cost=3.0)
            gate = EpistemicGate(alpha=0.4, confidence=0.9)
            held = w.sample(1500, 0.25, np.random.default_rng(77 + s))
            cost, cum_val, series, calib = 0.0, 0.0, [], []
            for t in range(T):
                b = w.sample(per_round, 0.25, rng)
                o = g.generate(b, tau, rng)
                cost += 0.2 * b.n
                if cond.startswith("gate"):
                    # calibrate on last round's verifier verdicts (noisy labels, no extra cost);
                    # a 10% random exploration slice limits selection bias.
                    if calib:
                        cs, cl = map(np.concatenate, zip(*calib[-3:]))
                        gate.calibrate(cs, 1.0 - cl)   # verifier verdicts as labels
                        send = gate.admit(o.confidence) | (rng.random(b.n) < 0.1)
                    else:
                        send = np.ones(b.n, bool)
                else:
                    send = np.ones(b.n, bool)
                if cond == "no_verifier":
                    ok = send
                else:
                    verdict = ver.check(o.truth, rng)
                    ok = send & verdict
                    cost += ver.cost * send.sum()
                    calib.append((o.confidence[send], 1.0 - verdict[send]))
                idx = np.flatnonzero(ok)
                if len(idx):
                    sub = type(b)(b.c[idx], b.mask[idx], b.y[idx], b.p_full[idx], b.p_obs[idx])
                    dW = g.learn(sub, o.y_hat[idx])
                    for i in idx:
                        e = ledger.propose(f"r{t}q{i}", int(o.y_hat[i]), "gen0", t,
                                           oracle_truth=float(o.truth[i]), conf=float(o.confidence[i]))
                        # no_verifier = the generator admits its own claims ("self")
                        ledger.admit(e.key, "self" if cond == "no_verifier" else "verifier", t, dW / len(idx))
                if cond.endswith("audit") and t % 5 == 4:
                    v = ledger.verified()
                    pick = rng.choice(len(v), size=min(40, len(v)), replace=False) if v else []
                    for j in pick:
                        e = v[j]
                        cost += audit.cost
                        if not audit.check(np.array([e.oracle_truth]), rng)[0]:
                            for u in ledger.retract(e.key, t, "audit"):
                                g.W_hat -= u
                cum_val = sum(e.oracle_truth * (not initially_known[e.answer]) for e in ledger.verified())
                held_acc = float(np.mean(g.predict(held).argmax(1) == held.y))
                n_false = sum(1 - e.oracle_truth for e in ledger.verified())
                series.append(dict(verified=len(ledger.verified()), precision=ledger.precision(),
                                   false_in_store=float(n_false),
                                   validated_novel=float(cum_val), cost=cost, held_acc=held_acc))
            traj.append(series)
        mean = [{k: float(np.nanmean([tr[t][k] for tr in traj])) for k in traj[0][t]} for t in range(T)]
        res[cond] = {"final": mean[-1], "series": mean,
                     "growth_fit": _fit_growth(np.array([m["validated_novel"] for m in mean])),
                     "novel_per_cost": mean[-1]["validated_novel"] / mean[-1]["cost"],
                     "net_per_cost": (mean[-1]["validated_novel"] - mean[-1]["false_in_store"]) / mean[-1]["cost"]}
    return res


# ------------------------------------------------------------------ E6
def e6_ontology(seeds=range(5), T=25, per_round=120, penalty=1.0):
    out = []
    for s in seeds:
        w = World(seed=s)
        rng = np.random.default_rng(600 + s)
        true = Partition.identity(w.k)
        onto = Partition.random_pairs(w.k, np.random.default_rng(s), 1.0)   # fully coarse
        g = Generator(w, seed=s + 7, model_err=0.4, ontology=onto, familiarity=0.0)
        gate = OntologyGate(penalty=penalty)
        store_b, store_y = [], []
        hist = []
        held = w.sample(1500, 0.25, np.random.default_rng(88 + s))
        for t in range(T):
            b = w.sample(per_round, 0.25, rng)
            # labelling evaluator: returns the realised answer with 8% label noise
            noisy = np.where(rng.random(b.n) < 0.08, rng.integers(0, w.k, b.n), b.y)
            store_b.append(b); store_y.append(noisy)
            # refinement test per group with >= 2 members
            X = np.concatenate([g.features(bb) for bb in store_b])
            Yv = np.concatenate(store_y)
            P = softmax(w.signal * X @ g.W_hat.T)
            lab = g.ontology.arr()
            best_gain, best_grp = 0.0, None
            for grp in np.unique(lab):
                mem = g.ontology.members(grp)
                if len(mem) < 2:
                    continue
                sel = np.isin(Yv, mem)
                if not sel.any():
                    continue
                pin = P[sel][:, mem]
                pin = pin / pin.sum(1, keepdims=True)
                pos = np.searchsorted(mem, Yv[sel])
                lr = np.log(np.clip(pin[np.arange(sel.sum()), pos], 1e-12, 1))
                lc = np.full(sel.sum(), -np.log(len(mem)))
                gain = gate.gain(lr, lc)
                if gain > best_gain:            # argmax: invariant to block labelling
                    best_gain, best_grp = gain, grp
            if best_grp is not None:
                g.ontology = g.ontology.split(best_grp)   # one restructuring per round
            hist.append(dict(vi=variation_of_information(g.ontology, true),
                             groups=g.ontology.n_groups,
                             held_acc=float(np.mean(g.predict(held).argmax(1) == held.y))))
        out.append(hist)
    T_ = len(out[0])
    return [{k: float(np.mean([h[t][k] for h in out])) for k in out[0][t]} | {"round": t}
            for t in range(T_)]
