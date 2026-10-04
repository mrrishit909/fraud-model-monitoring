"""Steps 2-4: audit the data, deploy two models and watch them step by step, and ask which monitors would have noticed that they broke.

    ./venv/bin/python analyze.py
        -> results/audit.csv  steps.csv  lr_coefficients.csv  performance.csv  monitors.csv  feature_drift.csv  alarms.csv  retraining.csv  summary.csv

Protocol (fixed before looking at the results). Time steps 1 to 29: the models are trained on the labelled transactions (illicit = 1, licit = 0; "unknown" transactions are never trained on or scored for accuracy). Steps 30 to 34: validation; the models have not seen
them, so their scores, flag rates and features here are the reference for every monitor. Steps 35 to 49: deployment, one step at a time. Models: a random forest (100 trees, random_state 0) and an L2-penalised logistic regression (minimise
w'w / (2C) + the sum of the logistic losses, C = 0.1, intercept not penalised, solved by Newton's method to a gradient below 1e-8); a transaction is flagged if the forest's score is at least 0.5 (for the logistic model the score is the log-odds and the threshold is 0, the same thing). Performance monitor (needs labels): precision, recall, F1 at 0.5, average
precision and AUC among the labelled transactions of the step. Label-free monitors (all transactions of the step): the share flagged; the population stability index (PSI) of the score against the reference (ten bins from the reference's deciles, shares
floored at 1e-4); and the number of the 165 features whose own PSI is above 0.25. Alarm rules: score PSI above 0.25 (the usual "major shift"); the flag rate outside the range seen in the five validation steps; more drifting features than any validation step;
and F1 below half of the validation mean. Retraining (random forest): never; every step on all labelled transactions up to the step before; the same with labels two steps late; the last ten steps only.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier

HERE = Path(__file__).parent
D, R = HERE / "data", HERE / "results"
TRAIN_END, VAL_START, VAL_END, DEPLOY_START, LAST, BREAK = 29, 30, 34, 35, 49, 43
C_LR, THRESHOLD, PSI_MAJOR, FLOOR = 0.1, 0.5, 0.25, 1e-4
Z = 1.959963984540054


def wilson(k, n):
    p = k / n; c = (p + Z * Z / (2 * n)) / (1 + Z * Z / n); h = Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n); return float(c - h), float(c + h)


def fit_lr(X, y):
    n, k = X.shape; Xa = np.c_[X, np.ones(n)]; pen = np.r_[np.ones(k), 0.0] / C_LR; w = np.zeros(k + 1)
    def loss(w):
        eta = Xa @ w; return float(np.sum(np.logaddexp(0, eta) - y * eta) + 0.5 * np.sum(pen * w * w))
    for _ in range(100):
        p = expit(Xa @ w); g = Xa.T @ (p - y) + pen * w
        if np.max(np.abs(g)) < 1e-8:
            break
        H = (Xa * (p * (1 - p))[:, None]).T @ Xa + np.diag(pen); d = np.linalg.solve(H, g); t = 1.0
        while loss(w - t * d) > loss(w) and t > 1e-8:
            t /= 2
        w = w - t * d
    p = expit(Xa @ w); g = Xa.T @ (p - y) + pen * w; assert np.max(np.abs(g)) < 1e-6, ("not at the optimum", np.max(np.abs(g)))
    return w


def lr_scores(w, X):
    return X @ w[:-1] + w[-1]                              # the log-odds: monotone in the probability, and never saturates


def average_precision(y, s):
    order = np.argsort(-s, kind="stable"); ys, ss = y[order], s[order]; last = np.r_[ss[1:] != ss[:-1], True]; tp = np.cumsum(ys)[last]; fp = np.cumsum(1 - ys)[last]; npos = ys.sum(); rec = tp / npos; prec = tp / (tp + fp)
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def auc(y, s):
    ranks = pd.Series(s).rank(method="average").to_numpy(); npos = int(y.sum()); nneg = len(y) - npos
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def metrics(y, s, thr=THRESHOLD):
    pred = s >= thr; tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); npos = int(y.sum()); prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / npos; f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0; lo, hi = wilson(tp, npos)
    return {"labelled": len(y), "illicit": npos, "flagged": int(pred.sum()), "true_positives": tp, "precision": prec, "recall": rec, "recall_low": lo, "recall_high": hi, "f1": f1, "average_precision": average_precision(y, s), "auc": auc(y, s)}


def edges_of(v):
    s = np.sort(v); m = len(s) - 1; lo = [m * k // 10 for k in range(11)]; rem = [m * k % 10 for k in range(11)]           # the deciles, linear interpolation with the position kept in whole numbers so that no rounding decides which bin a value on an edge falls in
    e = np.unique([s[a_] + (s[min(a_ + 1, m)] - s[a_]) * r / 10 for a_, r in zip(lo, rem)]); e[0], e[-1] = -np.inf, np.inf; return e


def psi(a, e, edges):
    pa = np.maximum(np.histogram(a, bins=edges)[0] / len(a), FLOOR); pe = np.maximum(np.histogram(e, bins=edges)[0] / len(e), FLOOR); return float(np.sum((pa - pe) * np.log(pa / pe)))


def main():
    R.mkdir(exist_ok=True)
    # the default parser is not correctly rounded: in a test of 4.95 million cells, 60% differed from Python's float() in the last bits
    F = pd.read_csv(D / "elliptic_txs_features.csv", header=None, dtype=np.float64, float_precision="round_trip"); Cl = pd.read_csv(D / "elliptic_txs_classes.csv"); n = len(F)
    assert (F[0].to_numpy().astype(np.int64) == Cl["txId"].to_numpy()).all()
    step = F[1].to_numpy().astype(int); X = F.iloc[:, 2:].to_numpy(); lab_s = Cl["class"].to_numpy(); y = np.where(lab_s == "1", 1.0, np.where(lab_s == "2", 0.0, np.nan)); lab = ~np.isnan(y)
    ref = (step >= VAL_START) & (step <= VAL_END); tr = lab & (step <= TRAIN_END)
    st = pd.DataFrame({"step": step, "lab": lab, "ill": np.where(lab, y, 0)}).groupby("step").agg(transactions=("lab", "size"), labelled=("lab", "sum"), illicit=("ill", "sum")).reset_index(); st["licit"] = st["labelled"] - st["illicit"]; st["unknown"] = st["transactions"] - st["labelled"]
    st["labelled_share"] = st["labelled"] / st["transactions"]; st["illicit_share_of_labelled"] = st["illicit"] / st["labelled"]; st.to_csv(R / "steps.csv", index=False)
    audit = [("transactions", n), ("columns", F.shape[1]), ("features", X.shape[1]), ("duplicate transaction ids", int(F[0].duplicated().sum())), ("time steps", int(len(set(step)))), ("first time step", int(step.min())), ("last time step", int(step.max())),
             ("fewest transactions in a step", int(st["transactions"].min())), ("most transactions in a step", int(st["transactions"].max())), ("illicit", int((y == 1).sum())), ("licit", int((y == 0).sum())), ("unknown", int((~lab).sum())), ("unknown share", float((~lab).mean())),
             ("lowest labelled share of a step", float(st["labelled_share"].min())), ("highest labelled share of a step", float(st["labelled_share"].max())), ("blank feature values", int(np.isnan(X).sum())),
             ("training transactions (labelled, steps 1 to 29)", int(tr.sum())), ("training illicit", int(y[tr].sum())), ("reference transactions (steps 30 to 34)", int(ref.sum())), ("labelled transactions in the reference steps", int((lab & ref).sum())),
             ("labelled transactions in the deployment steps", int((lab & (step >= DEPLOY_START)).sum())), ("illicit among them", int(y[lab & (step >= DEPLOY_START)].sum())), ("steps after the break with fewer than 25 labelled illicit", int(((st["step"] >= BREAK) & (st["illicit"] < 25)).sum()))]
    pd.DataFrame(audit, columns=["check", "value"]).to_csv(R / "audit.csv", index=False)

    w = fit_lr(X[tr], y[tr]); pd.DataFrame({"term": [f"feature {i + 1}" for i in range(X.shape[1])] + ["intercept"], "coefficient": w}).to_csv(R / "lr_coefficients.csv", index=False)
    rf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1).fit(X[tr], y[tr].astype(int)); scores = {"random forest": (rf.predict_proba(X)[:, 1], THRESHOLD), "logistic regression": (lr_scores(w, X), 0.0)}
    perf, mon = [], []
    redges = {m: edges_of(s[ref]) for m, (s, _) in scores.items()}
    for m, (s, thr) in scores.items():
        for t in range(VAL_START, LAST + 1):
            ml = lab & (step == t); perf.append({"model": m, "step": t, **metrics(y[ml], s[ml], thr)}); mt = step == t
            mon.append({"model": m, "step": t, "transactions": int(mt.sum()), "flag_rate": float((s[mt] >= thr).mean()), "score_psi": psi(s[mt], s[ref], redges[m])})
    pd.DataFrame(perf).to_csv(R / "performance.csv", index=False); mon = pd.DataFrame(mon); fe = [edges_of(X[ref, j]) for j in range(X.shape[1])]; fd = []
    for t in range(VAL_START, LAST + 1):
        mt = step == t; ps = np.array([psi(X[mt, j], X[ref, j], fe[j]) for j in range(X.shape[1])]); fd.append({"step": t, "features_over_025": int((ps > PSI_MAJOR).sum()), "median_feature_psi": float(np.median(ps)), "largest_feature_psi": float(ps.max())})
    fd = pd.DataFrame(fd); fd.to_csv(R / "feature_drift.csv", index=False); mon.to_csv(R / "monitors.csv", index=False); perf = pd.DataFrame(perf)

    # alarms: which steps each rule would have raised
    rules, val = [], range(VAL_START, VAL_END + 1)
    for m in scores:
        pm, mo = perf[perf["model"] == m].set_index("step"), mon[mon["model"] == m].set_index("step"); vf = pm.loc[list(val), "f1"].mean(); lo, hi = mo.loc[list(val), "flag_rate"].min(), mo.loc[list(val), "flag_rate"].max()
        rules += [(f"{m}: score PSI above 0.25", {t: mo.loc[t, "score_psi"] > PSI_MAJOR for t in range(DEPLOY_START, LAST + 1)}), (f"{m}: flag rate outside the validation range", {t: not (lo <= mo.loc[t, "flag_rate"] <= hi) for t in range(DEPLOY_START, LAST + 1)}),
                  (f"{m}: F1 below half the validation mean", {t: pm.loc[t, "f1"] < vf / 2 for t in range(DEPLOY_START, LAST + 1)})]
    fi = fd.set_index("step"); rules.append(("more drifting features than any validation step", {t: fi.loc[t, "features_over_025"] > fi.loc[list(val), "features_over_025"].max() for t in range(DEPLOY_START, LAST + 1)}))
    al = []
    for name, fired in rules:
        before = [t for t, v in fired.items() if v and t < BREAK]; after = [t for t, v in fired.items() if v and t >= BREAK]; al.append({"rule": name, "steps_fired_before_break": len(before), "steps_fired_from_break": len(after), "fired_at_break": bool(fired[BREAK]), "first_alarm_from_break": min(after) if after else np.nan, "steps_before": " ".join(map(str, before)), "steps_from_break": " ".join(map(str, after))})
    pd.DataFrame(al).to_csv(R / "alarms.csv", index=False)

    # retraining the random forest: never, every step on everything before it (labels on time, or two steps late), or on the last ten steps only
    rt = []
    for pol, delay in (("never", 0), ("every step, all labelled so far", 0), ("every step, labels two steps late", 2), ("every step, last ten steps only", 0)):
        for t in range(DEPLOY_START, LAST + 1):
            if pol == "never":
                lo_, hi_ = 1, TRAIN_END
            else:
                hi_ = t - 1 - delay; lo_ = max(1, hi_ - 9) if "last ten" in pol else 1
            m = lab & (step >= lo_) & (step <= hi_); mdl = rf if pol == "never" else RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1).fit(X[m], y[m].astype(int)); te = lab & (step == t); s = rf.predict_proba(X[te])[:, 1] if pol == "never" else mdl.predict_proba(X[te])[:, 1]
            rt.append({"policy": pol, "step": t, "trained_on_steps": f"{lo_}-{hi_}", "trained_on_illicit": int(y[m].sum()), **{k: v for k, v in metrics(y[te], s).items() if k in ("illicit", "precision", "recall", "f1", "average_precision")}})
    rt = pd.DataFrame(rt); rt.to_csv(R / "retraining.csv", index=False)
    pf = perf[perf["model"] == "random forest"].set_index("step"); sm = {"transactions": n, "break_step": BREAK, "rf_mean_f1_steps_35_42": float(pf.loc[35:42, "f1"].mean()), "rf_mean_f1_steps_43_49": float(pf.loc[43:49, "f1"].mean()), "rf_min_f1_steps_35_42": float(pf.loc[35:42, "f1"].min()),
          "rf_mean_ap_steps_35_42": float(pf.loc[35:42, "average_precision"].mean()), "rf_mean_ap_steps_43_49": float(pf.loc[43:49, "average_precision"].mean()), "rf_validation_mean_f1": float(pf.loc[30:34, "f1"].mean())}
    for pol in rt["policy"].unique():
        t = rt[rt["policy"] == pol].set_index("step"); k = pol.replace(", ", "_").replace(" ", "_")
        sm[f"retrain_mean_f1_43_49_{k}"] = float(t.loc[43:49, "f1"].mean()); sm[f"retrain_mean_ap_43_49_{k}"] = float(t.loc[43:49, "average_precision"].mean())
    pd.DataFrame(list(sm.items()), columns=["key", "value"]).to_csv(R / "summary.csv", index=False)
    for f in ("audit", "performance", "monitors", "feature_drift", "alarms", "summary"):
        print("==", f); print(pd.read_csv(R / f"{f}.csv").round(3).to_string(index=False))
    print("== retraining"); print(rt.pivot(index="step", columns="policy", values="f1").round(3).to_string())


if __name__ == "__main__":
    main()
