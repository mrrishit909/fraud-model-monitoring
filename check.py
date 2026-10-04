"""Step 5: the project's check. Recompute with different code, in plain Python straight from the downloaded files (the csv module, math, bisect, array and loops: no pandas, no scipy): the 203,769 transactions are parsed by hand, every count in the audit
and in steps.csv; the logistic model's stored coefficients are proved to be the optimum of its penalised log-likelihood (its gradient, w / C + X'(p - y) for the weights and sum(p - y) for the intercept, is zero on the training rows: the objective is strictly
convex, so only the optimum satisfies it); then its log-odds for every transaction; precision, recall with Wilson intervals, F1, average precision and AUC for every step (ties handled by hand); the flag rates; the PSI of every score and of every one of the
165 features for every step (reference deciles by linear interpolation); the alarm rules; and the retraining table. The one library step is the random forest: check.py hands the matrix it parsed to scikit-learn and numpy (with the same settings and seed) to
refit the forest (46 fits), and does everything after the fit by hand.

    ./venv/bin/python check.py
"""
import bisect
import csv
import math
from array import array
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
D, R = HERE / "data", HERE / "results"
TRAIN_END, VAL_START, VAL_END, DEPLOY_START, LAST, BREAK = 29, 30, 34, 35, 49, 43
C_LR, PSI_MAJOR, FLOOR, Z = 0.1, 0.25, 1e-4, 1.959963984540054
n_ok = 0


def same(label, got, want, rel=1e-9):
    global n_ok
    n_ok += 1
    want = float(want) if want not in ("", "nan") else float("nan")
    if math.isnan(want):
        assert math.isnan(got), f"{label}: recount {got} != results nan"
    else:
        assert abs(got - want) <= rel * max(1.0, abs(want)), f"{label}: recount {got} != results {want}"


def eq(label, got, want):
    global n_ok
    n_ok += 1
    assert got == want, f"{label}: recount {got!r} != results {want!r}"


def table(name):
    return list(csv.DictReader(open(R / f"{name}.csv")))


def wilson(k, n):
    p = k / n; c = (p + Z * Z / (2 * n)) / (1 + Z * Z / n); h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n); return c - h, c + h


def metrics(y, s, thr):
    pred = [v >= thr for v in s]; tp = sum(1 for p_, t in zip(pred, y) if p_ and t == 1); fp = sum(1 for p_, t in zip(pred, y) if p_ and t == 0); npos = sum(y); prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / npos
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0; lo, hi = wilson(tp, npos)
    order = sorted(range(len(y)), key=lambda i: (-s[i], i)); ctp = cfp = 0; ap = 0.0; prev_rec = 0.0
    for a, i in enumerate(order):
        if y[i] == 1:
            ctp += 1
        else:
            cfp += 1
        if a == len(order) - 1 or s[order[a + 1]] != s[i]:
            r = ctp / npos; ap += (r - prev_rec) * (ctp / (ctp + cfp)); prev_rec = r
    asc = sorted(range(len(y)), key=lambda i: s[i]); ranks = [0.0] * len(y); a = 0
    while a < len(asc):
        b = a
        while b + 1 < len(asc) and s[asc[b + 1]] == s[asc[a]]:
            b += 1
        for k in range(a, b + 1):
            ranks[asc[k]] = (a + b) / 2 + 1
        a = b + 1
    nneg = len(y) - npos; au = (sum(ranks[i] for i in range(len(y)) if y[i] == 1) - npos * (npos + 1) / 2) / (npos * nneg)
    return {"labelled": len(y), "illicit": npos, "flagged": sum(pred), "true_positives": tp, "precision": prec, "recall": rec, "recall_low": lo, "recall_high": hi, "f1": f1, "average_precision": ap, "auc": au}


def make_edges(values):
    v = sorted(values); m = len(v) - 1; e = sorted(set(v[m * k // 10] + (v[min(m * k // 10 + 1, m)] - v[m * k // 10]) * (m * k % 10) / 10 for k in range(11))); e[0], e[-1] = -math.inf, math.inf; return e


def counts(values, edges):
    c = [0] * (len(edges) - 1)
    for v in values:
        c[bisect.bisect_right(edges, v) - 1] += 1
    return c


def psi_of(a_counts, e_counts):
    na, ne = sum(a_counts), sum(e_counts); tot = 0.0
    for a, e in zip(a_counts, e_counts):
        pa, pe = max(a / na, FLOOR), max(e / ne, FLOOR); tot += (pa - pe) * math.log(pa / pe)
    return tot


def main():
    ids, step = [], []; cols = [array("d") for _ in range(165)]
    with open(D / "elliptic_txs_features.csv") as f:
        for line in f:
            p = line.rstrip("\n").split(","); ids.append(int(p[0])); step.append(int(float(p[1])))
            for j in range(165):
                cols[j].append(float(p[2 + j]))
    n = len(ids); cl = list(csv.reader(open(D / "elliptic_txs_classes.csv")))[1:]; assert [int(r[0]) for r in cl] == ids
    label = [r[1] for r in cl]; yv = [1 if c == "1" else 0 if c == "2" else None for c in label]; lab = [v is not None for v in yv]
    aud = {r["check"]: float(r["value"]) for r in table("audit")}
    def A(name, got):
        same(name, got, aud[name])
    by_step = defaultdict(list)
    for i, t in enumerate(step):
        by_step[t].append(i)
    A("transactions", n); A("columns", 167); A("features", 165); A("duplicate transaction ids", n - len(set(ids))); A("time steps", len(by_step)); A("first time step", min(step)); A("last time step", max(step))
    A("fewest transactions in a step", min(len(v) for v in by_step.values())); A("most transactions in a step", max(len(v) for v in by_step.values())); A("illicit", sum(v == 1 for v in yv)); A("licit", sum(v == 0 for v in yv)); A("unknown", sum(not l for l in lab)); A("unknown share", sum(not l for l in lab) / n)
    shares = [sum(lab[i] for i in v) / len(v) for v in by_step.values()]; A("lowest labelled share of a step", min(shares)); A("highest labelled share of a step", max(shares)); A("blank feature values", sum(1 for c in cols for v in c if v != v))
    tr = [i for i in range(n) if lab[i] and step[i] <= TRAIN_END]; ref = [i for i in range(n) if VAL_START <= step[i] <= VAL_END]; dep = [i for i in range(n) if lab[i] and step[i] >= DEPLOY_START]
    A("training transactions (labelled, steps 1 to 29)", len(tr)); A("training illicit", sum(yv[i] for i in tr)); A("reference transactions (steps 30 to 34)", len(ref)); A("labelled transactions in the reference steps", sum(lab[i] for i in ref))
    A("labelled transactions in the deployment steps", len(dep)); A("illicit among them", sum(yv[i] for i in dep)); ill_by = {t: sum(yv[i] for i in v if lab[i]) for t, v in by_step.items()}; A("steps after the break with fewer than 25 labelled illicit", sum(1 for t in by_step if t >= BREAK and ill_by[t] < 25))
    for r in table("steps"):
        t = int(r["step"]); v = by_step[t]; lb = sum(lab[i] for i in v); il = ill_by[t]
        same(f"step {t} transactions", len(v), r["transactions"]); same("labelled", lb, r["labelled"]); same("illicit", il, r["illicit"]); same("licit", lb - il, r["licit"]); same("unknown", len(v) - lb, r["unknown"]); same("labelled share", lb / len(v), r["labelled_share"]); same("illicit share", il / lb, r["illicit_share_of_labelled"])
    # the logistic model: the stored coefficients are the optimum
    coef = [float(r["coefficient"]) for r in table("lr_coefficients")]; assert len(coef) == 166; w, b0 = coef[:165], coef[165]; zl = [b0] * n
    for j in range(165):
        wj, col = w[j], cols[j]
        for i in range(n):
            zl[i] += wj * col[i]
    def sig(z):
        return 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))
    g = [w[j] / C_LR for j in range(165)]; gb = 0.0
    for i in tr:
        r_ = sig(zl[i]) - yv[i]; gb += r_
        for j in range(165):
            g[j] += r_ * cols[j][i]
    gmax = max(max(abs(v) for v in g), abs(gb)); assert gmax < 1e-6, ("logistic coefficients are not the optimum", gmax)
    # the random forest: the library's fit on the matrix parsed above
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    Xnp = np.column_stack([np.frombuffer(c, dtype=np.float64) for c in cols]); stepn = np.array(step); labn = np.array(lab); yn = np.array([v if v is not None else 0 for v in yv])
    def forest(lo, hi):
        m = labn & (stepn >= lo) & (stepn <= hi); return RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1).fit(Xnp[m], yn[m])
    rf = forest(1, TRAIN_END); n_fit = 1; prf = rf.predict_proba(Xnp)[:, 1].tolist()
    models = {"random forest": (prf, 0.5), "logistic regression": (zl, 0.0)}; perf = {}
    for r in table("performance"):
        s_, thr = models[r["model"]]; t = int(r["step"]); idx = [i for i in by_step[t] if lab[i]]; m = metrics([yv[i] for i in idx], [s_[i] for i in idx], thr); perf[(r["model"], t)] = m
        for k in ("labelled", "illicit", "flagged", "true_positives"):
            same(f"{r['model']} {t} {k}", m[k], r[k])
        for k in ("precision", "recall", "recall_low", "recall_high", "f1", "average_precision", "auc"):
            same(f"{r['model']} {t} {k}", m[k], r[k], 1e-9)
    # monitors
    mon = {}
    for m_, (s_, thr) in models.items():
        e = make_edges([s_[i] for i in ref]); ec = counts([s_[i] for i in ref], e)
        for t in range(VAL_START, LAST + 1):
            v = by_step[t]; mon[(m_, t)] = ((sum(1 for i in v if s_[i] >= thr) / len(v)), psi_of(counts([s_[i] for i in v], e), ec))
    for r in table("monitors"):
        fr, ps = mon[(r["model"], int(r["step"]))]; same("transactions", len(by_step[int(r["step"])]), r["transactions"]); same(f"{r['model']} {r['step']} flag rate", fr, r["flag_rate"]); same(f"{r['model']} {r['step']} score psi", ps, r["score_psi"], 1e-9)
    fpsi = {t: [] for t in range(VAL_START, LAST + 1)}
    for j in range(165):
        col = cols[j]; e = make_edges([col[i] for i in ref]); ec = counts([col[i] for i in ref], e)
        for t in range(VAL_START, LAST + 1):
            fpsi[t].append(psi_of(counts([col[i] for i in by_step[t]], e), ec))
    for r in table("feature_drift"):
        v = sorted(fpsi[int(r["step"])]); same(f"step {r['step']} drifting features", sum(x > PSI_MAJOR for x in v), r["features_over_025"]); same("median feature psi", v[82], r["median_feature_psi"], 1e-9); same("largest feature psi", v[-1], r["largest_feature_psi"], 1e-9)
    # alarms
    val = range(VAL_START, VAL_END + 1); fd = {t: sum(x > PSI_MAJOR for x in fpsi[t]) for t in fpsi}; rules = {}
    for m_ in models:
        vf = sum(perf[(m_, t)]["f1"] for t in val) / 5; flags = [mon[(m_, t)][0] for t in val]; lo, hi = min(flags), max(flags)
        rules[f"{m_}: score PSI above 0.25"] = {t: mon[(m_, t)][1] > PSI_MAJOR for t in range(DEPLOY_START, LAST + 1)}; rules[f"{m_}: flag rate outside the validation range"] = {t: not (lo <= mon[(m_, t)][0] <= hi) for t in range(DEPLOY_START, LAST + 1)}
        rules[f"{m_}: F1 below half the validation mean"] = {t: perf[(m_, t)]["f1"] < vf / 2 for t in range(DEPLOY_START, LAST + 1)}
    rules["more drifting features than any validation step"] = {t: fd[t] > max(fd[v] for v in val) for t in range(DEPLOY_START, LAST + 1)}
    for r in table("alarms"):
        fired = rules[r["rule"]]; before = [t for t, v in fired.items() if v and t < BREAK]; after = [t for t, v in fired.items() if v and t >= BREAK]
        same(f"{r['rule']} before", len(before), r["steps_fired_before_break"]); same("from break", len(after), r["steps_fired_from_break"]); eq("at break", fired[BREAK], r["fired_at_break"] == "True"); eq("steps before", " ".join(map(str, before)), r["steps_before"]); eq("steps from break", " ".join(map(str, after)), r["steps_from_break"])
    # retraining the forest
    pol_rows = table("retraining"); rt = {}
    for pol, delay in (("never", 0), ("every step, all labelled so far", 0), ("every step, labels two steps late", 2), ("every step, last ten steps only", 0)):
        for t in range(DEPLOY_START, LAST + 1):
            if pol == "never":
                lo_, hi_ = 1, TRAIN_END; p = prf
            else:
                hi_ = t - 1 - delay; lo_ = max(1, hi_ - 9) if "last ten" in pol else 1; p = None
            mask = [i for i in range(n) if lab[i] and lo_ <= step[i] <= hi_]; idx = [i for i in by_step[t] if lab[i]]
            if p is None:
                mdl = forest(lo_, hi_); n_fit += 1; sc_ = mdl.predict_proba(Xnp[idx])[:, 1].tolist(); m = metrics([yv[i] for i in idx], sc_, 0.5)
            else:
                m = metrics([yv[i] for i in idx], [p[i] for i in idx], 0.5)
            rt[(pol, t)] = (m, f"{lo_}-{hi_}", sum(yv[i] for i in mask))
    for r in pol_rows:
        m, trained, ill_tr = rt[(r["policy"], int(r["step"]))]; eq("trained on steps", r["trained_on_steps"], trained); same("trained on illicit", ill_tr, r["trained_on_illicit"]); same("illicit", m["illicit"], r["illicit"])
        for k in ("precision", "recall", "f1", "average_precision"):
            same(f"{r['policy']} {r['step']} {k}", m[k], r[k], 1e-9)
    sm = {r["key"]: float(r["value"]) for r in table("summary")}
    def S(k, got):
        same("summary " + k, got, sm[k])
    mean = lambda v: sum(v) / len(v)
    S("transactions", n); S("break_step", BREAK); S("rf_mean_f1_steps_35_42", mean([perf[("random forest", t)]["f1"] for t in range(35, 43)])); S("rf_mean_f1_steps_43_49", mean([perf[("random forest", t)]["f1"] for t in range(43, 50)])); S("rf_min_f1_steps_35_42", min(perf[("random forest", t)]["f1"] for t in range(35, 43)))
    S("rf_mean_ap_steps_35_42", mean([perf[("random forest", t)]["average_precision"] for t in range(35, 43)])); S("rf_mean_ap_steps_43_49", mean([perf[("random forest", t)]["average_precision"] for t in range(43, 50)])); S("rf_validation_mean_f1", mean([perf[("random forest", t)]["f1"] for t in range(30, 35)]))
    for pol in ("never", "every step, all labelled so far", "every step, labels two steps late", "every step, last ten steps only"):
        k = pol.replace(", ", "_").replace(" ", "_"); S(f"retrain_mean_f1_43_49_{k}", mean([rt[(pol, t)][0]["f1"] for t in range(43, 50)])); S(f"retrain_mean_ap_43_49_{k}", mean([rt[(pol, t)][0]["average_precision"] for t in range(43, 50)]))
    print(f"check.py: {n_ok} recomputed numbers agree with results/; the logistic coefficients solve their optimality conditions (largest gradient {gmax:.1e}); {n_fit} random forests refitted by scikit-learn; every statistic after the fits written out in plain Python")


if __name__ == "__main__":
    main()
