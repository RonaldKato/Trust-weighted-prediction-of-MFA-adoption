#!/usr/bin/env python3
"""Supplementary experiment: TWL versus alternative weighting strategies.

Strategies (all Gradient Boosting with the BCE-selected hyperparameters, SMOTE in training):
  bce        uniform weights (standard training)
  twl        trust weights,  w = alpha + (1 - alpha) * T     (alpha = CV-selected value)
  placebo    the same trust weights randomly permuted across training respondents
             (same weight distribution, no link to trust) - tests whether trust alignment matters
  confidence data-driven reweighting: T replaced by the out-of-fold probability that a first-pass
             model assigns to the observed label (small-loss idea; needs no trust items)
  trustfeat  standard training with the three trust items as features (real data only)

Synthetic: 5 independent copula draws x 4 trust-correlated noise rates, evaluated on clean labels.
Real: FinScope hold-out set.  Writes results_real/compare_strategies.json
"""
import json, sys, importlib.util, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, brier_score_loss

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("p", HERE / "trust_mfa_pipeline.py")
p = importlib.util.module_from_spec(spec); sys.modules["p"] = p; spec.loader.exec_module(p)

DATA = sys.argv[1]; OUT = HERE / "results_real"
R = json.loads((OUT / "results.json").read_text())
cfg = p.CONFIG; seed = cfg["seed"]; T = p.TRUST_COL
ALPHA = R["params"]["GBC.twl"]["alpha"]
gbc_params = {k: v for k, v in R["params"]["GBC.bce"].items() if k != "alpha"}
EST = GradientBoostingClassifier(random_state=seed, **gbc_params)
SEEDS, RATES = [11, 22, 33, 44, 55], cfg["noise_rates"]


def pipe(prep, alpha):
    return p.make_pipeline(prep, EST, alpha, seed)


def oof_confidence(prep, X, y, rs):
    """Out-of-fold probability of the OBSERVED label from a first-pass standard model."""
    conf = np.zeros(len(y))
    for tr, va in StratifiedKFold(3, shuffle=True, random_state=rs).split(X, y):
        m = pipe(prep, 1.0).fit(X.iloc[tr], y[tr])
        pr = m.predict_proba(X.iloc[va])[:, 1]
        conf[va] = np.where(y[va] == 1, pr, 1 - pr)
    return conf


def with_T(X, t):
    X = X.copy(); X[T] = np.clip(t, 0, 1); return X


def fit_eval(prep, Xtr, ytr, Xte, yte_eval, strategy, rs):
    rng = np.random.default_rng(rs)
    if strategy == "bce":
        m = pipe(prep, 1.0).fit(Xtr, ytr)
    elif strategy == "twl":
        m = pipe(prep, ALPHA).fit(Xtr, ytr)
    elif strategy == "placebo":
        m = pipe(prep, ALPHA).fit(with_T(Xtr, rng.permutation(Xtr[T].to_numpy())), ytr)
    elif strategy == "confidence":
        m = pipe(prep, ALPHA).fit(with_T(Xtr, oof_confidence(prep, Xtr, ytr, rs)), ytr)
    pr = m.predict_proba(Xte)[:, 1]
    return {"roc_auc": roc_auc_score(yte_eval, pr), "accuracy": accuracy_score(yte_eval, pr >= .5),
            "f1_macro": f1_score(yte_eval, pr >= .5, average="macro"), "brier": brier_score_loss(yte_eval, pr)}


t0 = time.time()
df = p.load_data(DATA); p.check_config(df, cfg); prep = p.prepare(df, cfg)
idx = np.arange(len(prep.y))
i_tr, i_te = train_test_split(idx, test_size=cfg["test_size"], stratify=prep.y, random_state=seed)
Xtr, Xte, ytr, yte = prep.X.iloc[i_tr], prep.X.iloc[i_te], prep.y[i_tr], prep.y[i_te]
STRATS = ["bce", "twl", "placebo", "confidence"]

out = {"alpha": ALPHA, "seeds": SEEDS, "real": {}, "synthetic": {}}
print("real data", flush=True)
for s in STRATS:
    out["real"][s] = fit_eval(prep, Xtr, ytr, Xte, yte, s, seed)
out["real"]["trustfeat"] = {"roc_auc": R["ablation"]["bce_trust_as_features"]["roc_auc"],
                            "accuracy": R["ablation"]["bce_trust_as_features"]["accuracy"],
                            "f1_macro": R["ablation"]["bce_trust_as_features"]["f1_macro"]}

runs = []
for sd in SEEDS:
    rng = np.random.default_rng(sd)
    S, y_true = p.make_synthetic(prep, i_tr, len(prep.y), rng)
    j_tr, j_te = train_test_split(np.arange(len(y_true)), test_size=cfg["test_size"], stratify=y_true, random_state=sd)
    for r in RATES:
        y_noisy = p.add_trust_noise(y_true, S[T].to_numpy(), r, rng)
        for s in STRATS:
            m = fit_eval(prep, S.iloc[j_tr], y_noisy[j_tr], S.iloc[j_te], y_true[j_te], s, sd)
            runs.append({"seed": sd, "rate": r, "strategy": s, **m})
        print(f"seed {sd} rate {r} done ({time.time() - t0:.0f}s)", flush=True)

d = pd.DataFrame(runs)
summ = d.groupby(["strategy", "rate"])["roc_auc"].agg(["mean", "std"]).reset_index()
piv = d.pivot_table(index=["strategy", "seed"], columns="rate", values="roc_auc")
drop = (piv[RATES[0]] - piv[RATES[-1]]).groupby("strategy").agg(["mean", "std"])
# paired comparison of AUC drops against BCE across seeds
paired = {}
for s in STRATS:
    if s == "bce": continue
    diff = (piv.loc["bce"][RATES[0]] - piv.loc["bce"][RATES[-1]]) - (piv.loc[s][RATES[0]] - piv.loc[s][RATES[-1]])
    paired[s] = {"mean_drop_reduction": float(diff.mean()), "sd": float(diff.std(ddof=1)),
                 "seeds_better_than_bce": int((diff > 0).sum())}
out["synthetic"] = {
    "auc": {s: {f"{int(r * 100)}": {"mean": float(summ[(summ.strategy == s) & (summ.rate == r)]["mean"].iloc[0]),
                                       "sd": float(summ[(summ.strategy == s) & (summ.rate == r)]["std"].iloc[0])}
                for r in RATES} for s in STRATS},
    "auc_drop": {s: {"mean": float(drop.loc[s, "mean"]), "sd": float(drop.loc[s, "std"])} for s in STRATS},
    "drop_vs_bce": paired,
    "n_runs": len(runs)}
out["synthetic"]["drop_reduction_pct"] = {
    s: 100 * (out["synthetic"]["auc_drop"]["bce"]["mean"] - out["synthetic"]["auc_drop"][s]["mean"]) / out["synthetic"]["auc_drop"]["bce"]["mean"]
    for s in STRATS if s != "bce"}
out["runtime_s"] = round(time.time() - t0, 1)
d.to_csv(OUT / "compare_strategies_runs.csv", index=False)
(OUT / "compare_strategies.json").write_text(json.dumps(out, indent=2))
print(json.dumps({k: out[k] for k in ("real",)}, indent=1)); print(json.dumps(out["synthetic"]["auc_drop"], indent=1))
print(json.dumps(out["synthetic"]["drop_vs_bce"], indent=1)); print("runtime", out["runtime_s"])
