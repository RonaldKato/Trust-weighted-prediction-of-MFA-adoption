#!/usr/bin/env python3
"""
Trust-weighted ML for predicting MFA adoption (UTAUT framework)
==============================================================

End-to-end research pipeline that follows the paper's architecture (Figure 1)
and produces EVERY number reported in the manuscript:

  Stage 1  Data acquisition ........ load FinScope Uganda 2023
  Stage 2  Data preparation ........ proxy label, trust score T_i, UTAUT features
  Stage 3  Synthetic data .......... Gaussian copula + trust-correlated label noise
  Stage 4  Data splitting .......... stratified 80/20, test set locked away
  Stage 5  Model training .......... LR / RF / GBC / XGBoost, BCE vs Trust-Weighted Loss
  Stage 6  Validation (V1-V6) ...... CV, noise robustness, hold-out, statistics,
                                     alpha sensitivity / ablation / fairness,
                                     trust reliability, Precision@Top-K, SHAP
  Stage 7  Reporting ............... results.json, CSV tables, 300-dpi figures

The manuscript build reads results.json and fills every result placeholder.

Usage
-----
  python trust_mfa_pipeline.py --data FinScope2023.dta          # full run
  python trust_mfa_pipeline.py --data FinScope2023.dta --quick  # small grids, fast check
  python trust_mfa_pipeline.py --mock --quick                   # smoke test on MOCK data
                                                                # (never report mock numbers)

Before the first real run, complete the three TODO entries in CONFIG
(label item, trust items, demographic codes) using the FinScope 2023 codebook.

Requirements: pandas numpy scipy scikit-learn imbalanced-learn xgboost shap matplotlib
              (+ pyreadstat to read .dta/.sav files)
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.calibration import calibration_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
plt.rcParams.update({"font.family": "serif", "font.size": 10})

# =============================================================================
# CONFIGURATION
# =============================================================================
# UTAUT construct -> FinScope 2023 item codes, as published in Kato, Obbo & Kimera (2026),
# Academia AI and Applications 2(1), Figure 2 (doi:10.20935/AcadAI8107).
# Items that make up the outcome label are removed from the features automatically
# (LABEL_ITEMS below) to prevent target leakage; the published model did not do this.
UTAUT_MAPPING = {
    "Performance expectancy": ["h1_1_8", "h1_1_9", "h1_1_10", "h1_1_11", "h1_1_16", "h1_1_17",
                               "h1_1_18", "h1_1_20", "h5_1", "h5_2", "h2_2_5", "h2_2_7", "h2_2_8"],
    "Effort expectancy":      ["c6_2_1", "c6_2_2", "c6_1_1", "c6_1_2", "c7_1_4", "h1_1_3", "h1_1_7",
                               "h1_1_13", "h1_1_14", "km1_1_7", "km3_11", "km3_12", "km3_13",
                               "km6_11", "km6_12"],
    "Social influence":       ["f3_4", "g2_11", "h1_1_14", "g3_1", "g1_1_7", "l3_1_6", "e3_1", "e4_11",
                               "e4_12", "e4_13", "h3_11", "h3_12", "h3_13", "g11_1_9", "g11_1_3"],
    "Facilitating conditions": ["h2_2_8", "c7_1_1", "c7_1_2", "c8_1_2", "c7_1_4", "h1_1_13", "k3_3_1",
                                "k3_3_2", "k3_3_3", "k3_3_4", "k3_3_5", "k3_3_6", "k3_3_7", "k3_3_8",
                                "k3_3_9"],
    # Security-perception items of Kato et al. (2026) not used for the label or the trust score
    "Security perceptions":   ["h1_1_8", "h1_1_7", "km9_1_9", "h1_1_16", "km2_11", "km1_1_3", "km1_1_4",
                               "km1_1_5", "km1_1_6", "g11_1_1", "g11_1_2", "g11_1_4", "g11_1_5",
                               "g11_1_7", "g11_1_8"],
}
SECURITY_PERCEPTION_ITEMS = UTAUT_MAPPING["Security perceptions"]
# FinScope 2023 codings, verified against the data: three-point attitude statements are
# 1 = agree, 2 = disagree, 3 = don't know; channel-usage items are 1 = yes, 2 = no and are blank
# when the respondent was not asked (no electronic payments), which is treated as "no".
# Composite MFA-adoption proxy (items of Kato et al., 2026, Section 2.2): each item is coded 1 for
# agree / yes, and adopter = 1 when the mean of the five binary items exceeds 0.5.
# NOTE: the published rule ("> 2") coded the attitude items' "don't know" answers as adoption.
LABEL_ITEMS = {"h1_1_6": ("eq", 1, None),   # cards/machines safer than cash: agree
               "km1_1_3": ("eq", 1, None),  # paying by phone safer than cash: agree
               "km1_1_7": ("eq", 1, None),  # PIN can easily be changed: agree
               "h2_2_5": ("eq", 1, 0),      # uses mobile or internet banking: yes (not asked -> 0)
               "h2_2_8": ("eq", 1, 0)}      # uses mobile-money / e-money wallet: yes (not asked -> 0)
# Trust score: confidence in the security of digital money. Each statement describes a risk, so
# disagree = 1 (confident), don't know = 0.5, agree = 0 (distrustful).
TRUST_ITEMS = ["h1_1_7",   # You fear fraud on electronic payment platforms
               "km1_1_4",  # One can easily lose money sending/receiving it by mobile phone
               "km1_1_5"]  # If your phone is lost or stolen you cannot get back money saved on it
TRUST_VALUE_MAP = {1: 0.0, 3: 0.5, 2: 1.0}

CONFIG = {
    "label": {"items": LABEL_ITEMS, "threshold": 0.5},
    "trust": {"columns": TRUST_ITEMS, "value_map": TRUST_VALUE_MAP},
    "demographics": {"age_band": "c1", "gender": "c2", "marital": "c3", "education": "c4",
                     "employment": "c5", "location": "Rural_Urban", "region": "Region",
                     "disabled": "disabled"},
    "categorical": ["gender", "marital", "employment", "location", "region", "disabled"],
    "group_labels": {"gender": {"1": "Male", "2": "Female"},
                     "location": {"Rural": "Rural", "Urban": "Urban"}},
    "missing_codes": {"c5": [99]},          # 99 = refused / don't know
    "survey_weight": "Pweight",
    "seed": 42,
    "test_size": 0.20,
    "cv_folds": 5,
    "min_support": 600,
    "alphas": [0.0, 0.25, 0.5, 0.75, 1.0],
    "noise_rates": [0.0, 0.10, 0.20, 0.30],
    "main_noise_rate": 0.20,
    "n_synthetic": None,
    "n_bootstrap": 1000,
    "top_k_fraction": 0.20,
    # alpha is tuned jointly with all hyperparameters for the primary model (GBC); for the other
    # models alpha is tuned with their BCE-selected hyperparameters held fixed (limits computation)
    "primary_model": "GBC",
}

PARAM_GRIDS = {   # search spaces of Kato et al. (2026, Table 2), plus the TWL alpha
    "LR":  {"model__estimator__C": [0.1, 1.0, 10.0]},
    "RF":  {"model__estimator__n_estimators": [100, 300, 500],
            "model__estimator__max_depth": [None, 10, 20],
            "model__estimator__min_samples_split": [2, 5],
            "model__estimator__min_samples_leaf": [1, 2]},
    "GBC": {"model__estimator__learning_rate": [0.01, 0.05, 0.1],
            "model__estimator__n_estimators": [100, 200, 300],
            "model__estimator__max_depth": [3, 5],
            "model__estimator__subsample": [0.8, 1.0]},
    "XGB": {"model__estimator__learning_rate": [0.01, 0.1],
            "model__estimator__max_depth": [3, 6],
            "model__estimator__reg_alpha": [0, 1],
            "model__estimator__reg_lambda": [0, 1],
            "model__estimator__subsample": [0.8, 1.0],
            "model__estimator__colsample_bytree": [0.8, 1.0]},
}
QUICK_GRIDS = {
    "LR":  {"model__estimator__C": [1.0]},
    "RF":  {"model__estimator__n_estimators": [100], "model__estimator__max_depth": [8]},
    "GBC": {"model__estimator__learning_rate": [0.1], "model__estimator__max_depth": [3],
            "model__estimator__n_estimators": [100]},
    "XGB": {"model__estimator__learning_rate": [0.1], "model__estimator__max_depth": [3],
            "model__estimator__n_estimators": [100]},
}
MODEL_NAMES = {"LR": "Logistic Regression", "RF": "Random Forest",
               "GBC": "Gradient Boosting", "XGB": "XGBoost"}
TRUST_COL = "__trust__"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# =============================================================================
# STAGE 1 - DATA ACQUISITION
# =============================================================================
def load_data(path: str) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() == ".csv":
        return pd.read_csv(p, low_memory=False)
    if p.suffix.lower() in (".dta", ".sav"):
        import pyreadstat  # noqa: F401
        reader = pd.read_stata if p.suffix.lower() == ".dta" else pd.read_spss
        try:
            return reader(p, convert_categoricals=False) if p.suffix.lower() == ".dta" else reader(p, convert_categoricals=False)
        except TypeError:
            return reader(p)
    if p.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(p)
    raise ValueError(f"Unsupported file type: {p.suffix}")


def make_mock_data(n: int = 3176, seed: int = 0) -> pd.DataFrame:
    """MOCK FinScope-shaped data for smoke-testing the code only. Never report these numbers."""
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=n)
    trust_latent = 0.6 * latent + rng.normal(scale=0.8, size=n)
    cols = sorted({c for v in UTAUT_MAPPING.values() for c in v} | set(SECURITY_PERCEPTION_ITEMS) | set(LABEL_ITEMS))
    df = pd.DataFrame({c: np.clip(np.round(3 + 0.8 * latent * rng.uniform(.2, 1) + rng.normal(size=n)), 1, 5) for c in cols})
    for c in SECURITY_PERCEPTION_ITEMS:
        df[c] = np.clip(np.round(3 + trust_latent + rng.normal(scale=.8, size=n)), 1, 5)
    for c in LABEL_ITEMS:
        df[c] = np.clip(np.round(2.2 + 1.1 * latent + rng.normal(scale=.9, size=n)), 1, 5)
    for k in ["c1", "c2", "c3", "c4", "c5"]:
        df[k] = rng.integers(1, 6, n)
    df["TODO_gender"] = rng.choice([1, 2], n)
    df["Rural_Urban"] = rng.choice([1, 2], n, p=[.3, .7])
    df["Region"] = rng.choice(list("ABCD"), n)
    df["disabled"] = rng.choice([0, 1], n, p=[.9, .1])
    return df


# =============================================================================
# STAGE 2 - DATA PREPARATION
# =============================================================================
@dataclass
class Prepared:
    X: pd.DataFrame            # features incl. TRUST_COL as the last column
    y: np.ndarray              # proxy label (0/1)
    trust_items: pd.DataFrame  # raw trust items (for Cronbach's alpha / ablation)
    num_cols: list
    cat_cols: list
    groups: pd.DataFrame       # gender / location for fairness analysis
    duplicated_items: list


def check_config(df: pd.DataFrame, cfg: dict) -> None:
    needed = [*cfg["label"]["items"], *cfg["trust"]["columns"], *cfg["demographics"].values()]
    absent = sorted({c for v in UTAUT_MAPPING.values() for c in v if c not in df.columns})
    if absent:
        log(f"  Mapped items not in the data file (dropped): {absent}")
        for k in UTAUT_MAPPING:
            UTAUT_MAPPING[k] = [c for c in UTAUT_MAPPING[k] if c in df.columns]
    missing = sorted({c for c in needed if c not in df.columns})
    if missing:
        sys.exit("ERROR - these configured columns are not in the data file:\n  "
                 + "\n  ".join(missing)
                 + "\nComplete the TODO entries in CONFIG using the FinScope 2023 codebook.")


def cronbach_alpha(items: pd.DataFrame) -> float:
    items = items.dropna()
    k = items.shape[1]
    if k < 2 or len(items) < 3:
        return float("nan")
    var_sum = items.var(axis=0, ddof=1).sum()
    total_var = items.sum(axis=1).var(ddof=1)
    return float(k / (k - 1) * (1 - var_sum / total_var))


def compute_trust(items: pd.DataFrame, reverse: list) -> np.ndarray:
    """T_i in [0,1]: mean of min-max normalised items (reverse-coded where needed)."""
    norm = (items - items.min()) / (items.max() - items.min()).replace(0, np.nan)
    for c in reverse:
        norm[c] = 1 - norm[c]
    t = norm.mean(axis=1, skipna=True)
    return t.fillna(t.median()).clip(0, 1).to_numpy()


def prepare(df: pd.DataFrame, cfg: dict) -> Prepared:
    df = df.copy()
    for col, codes in cfg["missing_codes"].items():
        df[col] = df[col].replace(codes, np.nan)

    lab = cfg["label"]
    items = lab["items"]
    L = df[list(items)].apply(pd.to_numeric, errors="coerce")
    for c, (op, v, na) in items.items():
        if na is not None:
            L[c] = L[c].fillna(na)
    keep = L.notna().all(axis=1)
    df, L = df[keep].reset_index(drop=True), L[keep].reset_index(drop=True)
    B = pd.DataFrame({c: (L[c] == v).astype(float) for c, (op, v, na) in items.items()})
    y = (B.mean(axis=1) > lab["threshold"]).astype(int).to_numpy()
    label_item_rates = {c: float(B[c].mean()) for c in items}

    trust_items = df[cfg["trust"]["columns"]].apply(pd.to_numeric, errors="coerce").apply(
        lambda s: s.map(cfg["trust"]["value_map"]))
    T = trust_items.mean(axis=1, skipna=True)
    T = T.fillna(T.median()).clip(0, 1).to_numpy()

    all_items = [c for v in UTAUT_MAPPING.values() for c in v]
    dup = sorted({c for c in all_items if all_items.count(c) > 1})
    leaked = sorted({c for c in all_items if c in cfg["label"]["items"]})
    utaut_cols = [c for c in dict.fromkeys(all_items) if c not in cfg["label"]["items"]
                  and c not in cfg["trust"]["columns"]]   # no label items; trust items enter as weights
    demo = cfg["demographics"]
    # survey items are coded answer categories (agree/disagree/don't know, yes/no, reason codes),
    # so they are one-hot encoded; a blank (not asked) is kept as its own category
    cat_cols = utaut_cols + [demo[k] for k in cfg["categorical"]]
    num_cols = [demo[k] for k in demo if k not in cfg["categorical"]]

    X = df[num_cols + cat_cols].copy()
    X[num_cols] = X[num_cols].apply(pd.to_numeric, errors="coerce")
    for c in cat_cols:
        X[c] = X[c].map(lambda v: "NA" if pd.isna(v) else str(v).replace(".0", "")).astype(object)
    X[TRUST_COL] = T
    def as_code(s):  # 1.0 -> "1" so codes match CONFIG["group_labels"]
        return s.astype(str).str.replace(r"\.0$", "", regex=True).to_numpy()
    groups = pd.DataFrame({"gender": as_code(df[demo["gender"]]),
                           "location": as_code(df[demo["location"]])})
    prep = Prepared(X, y, trust_items, num_cols, cat_cols, groups, dup)
    prep.leaked = leaked
    prep.label_value_counts = {c: L[c].value_counts(dropna=False).sort_index().to_dict() for c in items}
    prep.label_item_rates = label_item_rates
    prep.n_raw = int(keep.size)
    prep.utaut_cols = utaut_cols
    return prep


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each numeric column at percentiles learned on the training data only."""
    def __init__(self, lower=1.0, upper=99.0):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.lo_ = np.nanpercentile(X, self.lower, axis=0)
        self.hi_ = np.nanpercentile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, float), self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def make_preprocessor(num_cols, cat_cols) -> ColumnTransformer:
    num = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("winsor", Winsorizer()),
                    ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="NA")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    # TRUST_COL is passed through untouched and is always the LAST column.
    return ColumnTransformer([("num", num, num_cols), ("cat", cat, cat_cols),
                              ("trust", "passthrough", [TRUST_COL])],
                             verbose_feature_names_out=False)


# =============================================================================
# STAGE 3 - SYNTHETIC DATA (Gaussian copula + trust-correlated label noise)
# =============================================================================
class GaussianCopula:
    """Preserves marginals (via empirical quantiles) and rank correlations."""
    def fit(self, D: pd.DataFrame):
        self.cols = list(D.columns)
        self.sorted_ = [np.sort(D[c].to_numpy()) for c in self.cols]
        U = D.rank(method="average").to_numpy() / (len(D) + 1)
        Z = stats.norm.ppf(U)
        C = np.corrcoef(Z, rowvar=False)
        self.corr_ = C + 1e-6 * np.eye(len(C))
        return self

    def sample(self, n: int, rng) -> pd.DataFrame:
        Z = rng.multivariate_normal(np.zeros(len(self.cols)), self.corr_, size=n)
        U = stats.norm.cdf(Z)
        out = {}
        for j, c in enumerate(self.cols):
            s = self.sorted_[j]
            idx = np.clip((U[:, j] * len(s)).astype(int), 0, len(s) - 1)
            out[c] = s[idx]
        return pd.DataFrame(out)


def make_synthetic(prep: Prepared, idx_train: np.ndarray, n: int, rng):
    """Fit the copula on TRAINING rows only (no test leakage)."""
    X = prep.X.iloc[idx_train].copy()
    codes = {}
    for c in prep.cat_cols:  # categories -> integer codes for the copula
        cat = pd.Categorical(X[c].fillna("__missing__"))
        codes[c] = cat.categories
        X[c] = cat.codes
    for c in prep.num_cols:
        X[c] = X[c].fillna(X[c].median())
    D = X.assign(__y__=prep.y[idx_train])
    S = GaussianCopula().fit(D).sample(n, rng)
    for c in prep.cat_cols:
        S[c] = [codes[c][int(k)] for k in S[c]]
        S[c] = S[c].replace("__missing__", np.nan).astype(object)
    y_true = S.pop("__y__").astype(int).to_numpy()
    return S[list(prep.X.columns)], y_true


def add_trust_noise(y_true: np.ndarray, T: np.ndarray, rate: float, rng) -> np.ndarray:
    """Flip labels with probability proportional to (1 - T); mean flip rate == rate."""
    if rate <= 0:
        return y_true.copy()
    w = (1 - T) / (1 - T).mean()
    p = np.clip(rate * w, 0, 1)
    flip = rng.uniform(size=len(y_true)) < p
    return np.where(flip, 1 - y_true, y_true)


# =============================================================================
# STAGE 5 - MODELS AND THE TRUST-WEIGHTED LOSS
# =============================================================================
class TrustWeightedClassifier(ClassifierMixin, BaseEstimator):
    """Wraps any sklearn-style classifier and trains it with the TWL.

    The last input column is the trust score T_i. During fit:
      1. SMOTE oversamples the minority class on [features, T] jointly, so
         synthetic minority samples receive interpolated trust scores;
      2. weights w_i = alpha + (1 - alpha) * T_i  (Eq. 1), rescaled to mean 1;
      3. the base estimator is fitted with sample_weight = w (Eq. 2).
    alpha = 1 gives every sample weight 1, i.e. standard BCE (the baseline).
    The trust column is dropped before prediction, so T is never a feature.
    """
    def __init__(self, estimator=None, alpha=1.0, smote=True, random_state=42):
        self.estimator, self.alpha, self.smote, self.random_state = estimator, alpha, smote, random_state

    def _split(self, X):
        X = np.asarray(X, dtype=float)
        return X[:, :-1], X[:, -1]

    def fit(self, X, y):
        Z, T = self._split(X)
        y = np.asarray(y)
        if self.smote:
            from imblearn.over_sampling import SMOTE
            k = max(1, min(5, int(np.bincount(y).min()) - 1))
            ZT, y = SMOTE(random_state=self.random_state, k_neighbors=k).fit_resample(np.c_[Z, T], y)
            Z, T = ZT[:, :-1], ZT[:, -1]
        w = self.alpha + (1 - self.alpha) * np.clip(T, 0, 1)
        w = w / w.mean()
        self.estimator_ = clone(self.estimator).fit(Z, y, sample_weight=w)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(self._split(X)[0])

    def predict(self, X):
        return self.estimator_.predict(self._split(X)[0])


def base_estimators(seed: int) -> dict:
    from xgboost import XGBClassifier
    return {
        "LR":  LogisticRegression(max_iter=3000, random_state=seed),
        "RF":  RandomForestClassifier(random_state=seed, n_jobs=-1),
        "GBC": GradientBoostingClassifier(random_state=seed),
        "XGB": XGBClassifier(random_state=seed, eval_metric="logloss", n_jobs=-1, verbosity=0),
    }


def make_pipeline(prep: Prepared, est, alpha: float, seed: int) -> Pipeline:
    return Pipeline([("prep", make_preprocessor(prep.num_cols, prep.cat_cols)),
                     ("model", TrustWeightedClassifier(est, alpha=alpha, random_state=seed))])


# =============================================================================
# STAGE 6 - METRICS AND STATISTICAL TESTS
# =============================================================================
def metrics(y, proba, thr=0.5) -> dict:
    pred = (proba >= thr).astype(int)
    return {"accuracy": accuracy_score(y, pred),
            "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
            "roc_auc": roc_auc_score(y, proba),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "brier": brier_score_loss(y, proba),
            "confusion_matrix": confusion_matrix(y, pred).tolist()}


def delong_test(y, p1, p2):
    """Two-sided DeLong test for two correlated AUCs (Sun & Xu fast algorithm)."""
    y = np.asarray(y)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    m, n = len(pos), len(neg)

    def midrank(x):
        return stats.rankdata(x)

    aucs, v01, v10 = [], [], []
    for p in (p1, p2):
        px, py = p[pos], p[neg]
        tz = midrank(np.r_[px, py])
        tx, ty = midrank(px), midrank(py)
        aucs.append((tz[:m].sum() / m - (m + 1) / 2) / n)
        v01.append((tz[:m] - tx) / n)
        v10.append(1 - (tz[m:] - ty) / m)
    sx, sy = np.cov(np.vstack(v01)), np.cov(np.vstack(v10))
    s = sx / m + sy / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    z = (aucs[1] - aucs[0]) / np.sqrt(var) if var > 0 else 0.0
    return float(aucs[1] - aucs[0]), float(2 * stats.norm.sf(abs(z)))


def mcnemar_exact(y, pred1, pred2):
    c1, c2 = pred1 == y, pred2 == y
    b, c = int(np.sum(c1 & ~c2)), int(np.sum(~c1 & c2))
    if b + c == 0:
        return b, c, 1.0
    return b, c, float(stats.binomtest(min(b, c), b + c, 0.5).pvalue)


def bootstrap_gains(y, p_base, p_twl, n_boot, rng) -> dict:
    out = {k: [] for k in ("accuracy", "f1_macro", "roc_auc")}
    n = len(y)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        mb, mt = metrics(y[i], p_base[i]), metrics(y[i], p_twl[i])
        for k in out:
            out[k].append(mt[k] - mb[k])
    res = {}
    for k, g in out.items():
        g = np.asarray(g)
        res[k] = {"ci_lo": float(np.percentile(g, 2.5)), "ci_hi": float(np.percentile(g, 97.5)),
                  "p": float(min(1.0, 2 * min((g <= 0).mean(), (g >= 0).mean())))}
    return res


# =============================================================================
# MAIN EXPERIMENT
# =============================================================================
def run(args) -> dict:
    cfg = CONFIG
    seed = cfg["seed"]
    rng = np.random.default_rng(seed)
    out_dir = Path(args.out)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    grids = QUICK_GRIDS if args.quick else PARAM_GRIDS
    n_boot = 200 if args.quick else cfg["n_bootstrap"]
    R: dict = {"meta": {"mock_data": bool(args.mock), "quick_mode": bool(args.quick),
                        "seed": seed, "python": platform.python_version(),
                        "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
                        "cpu_count": __import__("os").cpu_count()}}
    import sklearn, imblearn, xgboost, shap
    R["meta"].update(sklearn=sklearn.__version__, imblearn=imblearn.__version__, shap=shap.__version__,
                     xgboost=xgboost.__version__, pandas=pd.__version__, numpy=np.__version__)

    # ---- Stage 1-2 -------------------------------------------------------------
    log("Stage 1  Loading data")
    df = make_mock_data(seed=seed) if args.mock else load_data(args.data)
    check_config(df, cfg)
    log("Stage 2  Preparing label, trust score and UTAUT features")
    prep = prepare(df, cfg)
    n_pos, n_neg = int(prep.y.sum()), int((1 - prep.y).sum())
    R["data"] = {"n_total": len(prep.y), "n_pos": n_pos, "n_neg": n_neg,
                 "pos_rate": n_pos / len(prep.y), "n_features_raw": prep.X.shape[1] - 1,
                 "duplicated_items": prep.duplicated_items, "label_items_removed_from_features": prep.leaked,
                 "label_item_value_counts": {k: {str(a): int(b) for a, b in v.items()} for k, v in prep.label_value_counts.items()},
                 "n_utaut_items": len(prep.utaut_cols), "n_raw": prep.n_raw,
                 "label_item_rates": prep.label_item_rates,
                 "min_support_met": bool(min(n_pos, n_neg) >= cfg["min_support"])}
    if not R["data"]["min_support_met"]:
        log(f"  WARNING: smallest class has {min(n_pos, n_neg)} < {cfg['min_support']} observations")
    R["trust"] = {"cronbach_alpha": cronbach_alpha(prep.trust_items), "items": cfg["trust"]["columns"],
                  "k_items": len(cfg["trust"]["columns"]),
                  "mean": float(prep.X[TRUST_COL].mean()), "sd": float(prep.X[TRUST_COL].std())}

    # ---- Stage 4: split (test set locked away) ------------------------------
    log("Stage 4  Stratified 80/20 split")
    idx = np.arange(len(prep.y))
    i_tr, i_te = train_test_split(idx, test_size=cfg["test_size"], stratify=prep.y, random_state=seed)
    Xtr, Xte, ytr, yte = prep.X.iloc[i_tr], prep.X.iloc[i_te], prep.y[i_tr], prep.y[i_te]
    R["data"].update(n_train=len(i_tr), n_test=len(i_te), n_test_pos=int(yte.sum()))
    cv = StratifiedKFold(cfg["cv_folds"], shuffle=True, random_state=seed)

    # ---- Stage 5: tuning + V1 internal validation + V3 hold-out -------------
    ests = base_estimators(seed)
    fitted, R["params"], R["cv"], R["holdout"] = {}, {}, {}, {}
    proba = {}
    for name, est in ests.items():
        for variant in ("bce", "twl"):
            log(f"Stage 5  Tuning {name} [{variant.upper()}]")
            grid = dict(grids[name])
            if variant == "bce":
                grid["model__alpha"] = [1.0]
            elif name == cfg["primary_model"] or args.quick:
                grid["model__alpha"] = cfg["alphas"]
            else:   # keep BCE-selected hyperparameters, tune alpha only
                bp = fitted[(name, "bce")].get_params()
                grid = {k: [bp[k]] for k in grids[name]}
                grid["model__alpha"] = cfg["alphas"]
            gs = GridSearchCV(make_pipeline(prep, est, 1.0, seed), grid, scoring="roc_auc",
                              cv=cv, n_jobs=-1, refit=True)
            gs.fit(Xtr, ytr)
            best = gs.best_estimator_
            fitted[(name, variant)] = best
            R["params"][f"{name}.{variant}"] = {k.replace("model__estimator__", "").replace("model__", ""): v
                                                 for k, v in gs.best_params_.items()}
            cvr = cross_validate(clone(best), Xtr, ytr, cv=cv, n_jobs=-1,
                                 scoring=["accuracy", "f1_macro", "roc_auc"])
            R["cv"][f"{name}.{variant}"] = {m: {"mean": float(cvr[f"test_{m}"].mean()),
                                               "sd": float(cvr[f"test_{m}"].std(ddof=1))}
                                           for m in ("accuracy", "f1_macro", "roc_auc")}
            p = best.predict_proba(Xte)[:, 1]
            proba[(name, variant)] = p
            R["holdout"][f"{name}.{variant}"] = metrics(yte, p)
    R["grids"] = {k: {kk.replace("model__estimator__", ""): vv for kk, vv in v.items()} for k, v in grids.items()}
    R["grids"]["TWL"] = {"alpha": cfg["alphas"]}

    # ---- V4: statistical validation on GBC ----------------------------------
    log("V4  DeLong, McNemar and bootstrap tests (GBC)")
    pb, pt = proba[("GBC", "bce")], proba[("GBC", "twl")]
    d_auc, p_delong = delong_test(yte, pb, pt)
    b, c, p_mcn = mcnemar_exact(yte, (pb >= .5).astype(int), (pt >= .5).astype(int))
    boot = bootstrap_gains(yte, pb, pt, n_boot, rng)
    R["stats"] = {"delong": {"auc_diff": d_auc, "p": p_delong},
                  "mcnemar": {"base_only_correct": b, "twl_only_correct": c, "p": p_mcn},
                  "bootstrap": boot, "n_boot": n_boot}
    hb, ht = R["holdout"]["GBC.bce"], R["holdout"]["GBC.twl"]
    R["gain"] = {m: {"abs": ht[m] - hb[m], "rel_pct": 100 * (ht[m] - hb[m]) / hb[m]}
                 for m in ("accuracy", "f1_macro", "roc_auc", "precision", "recall")}
    R["gain"]["brier"] = {"abs": ht["brier"] - hb["brier"],
                          "rel_pct": 100 * (hb["brier"] - ht["brier"]) / hb["brier"]}

    # ---- V5: alpha sensitivity, ablation, subgroup fairness ------------------
    log("V5  Alpha sweep, ablation and subgroup fairness (GBC)")
    gbc_params = {k: v for k, v in fitted[("GBC", "twl")].get_params().items()
                  if k.startswith("model__estimator__")}
    R["alpha_sweep"] = {}
    for a in cfg["alphas"]:
        pipe = make_pipeline(prep, ests["GBC"], a, seed).set_params(**gbc_params)
        pipe.fit(Xtr, ytr)
        m = metrics(yte, pipe.predict_proba(Xte)[:, 1])
        R["alpha_sweep"][f"{a:.2f}"] = {k: m[k] for k in ("accuracy", "f1_macro", "roc_auc")}

    # ablation: trust items as ordinary features (BCE) vs trust as weights (TWL)
    tcols = cfg["trust"]["columns"]
    Xab = prep.X.copy()
    for c in tcols:
        Xab.insert(len(Xab.columns) - 1, f"trustitem_{c}", prep.trust_items[c].to_numpy())  # 0 / 0.5 / 1
    prep_ab = Prepared(Xab, prep.y, prep.trust_items, prep.num_cols + [f"trustitem_{c}" for c in tcols],
                       prep.cat_cols, prep.groups, prep.duplicated_items)
    gbc_bce_params = {k: v for k, v in fitted[("GBC", "bce")].get_params().items()
                      if k.startswith("model__estimator__")}
    pipe = make_pipeline(prep_ab, ests["GBC"], 1.0, seed).set_params(**gbc_bce_params)
    pipe.fit(Xab.iloc[i_tr], ytr)
    m_ab = metrics(yte, pipe.predict_proba(Xab.iloc[i_te])[:, 1])
    R["ablation"] = {"bce_no_trust": {k: hb[k] for k in ("accuracy", "f1_macro", "roc_auc")},
                     "bce_trust_as_features": {k: m_ab[k] for k in ("accuracy", "f1_macro", "roc_auc")},
                     "twl_trust_as_weights": {k: ht[k] for k in ("accuracy", "f1_macro", "roc_auc")}}

    R["fairness"] = {}
    g_te = prep.groups.iloc[i_te].reset_index(drop=True)
    for attr in ("gender", "location"):
        R["fairness"][attr] = {}
        tprs = {"bce": [], "twl": []}
        for g in sorted(g_te[attr].unique()):
            mask = (g_te[attr] == g).to_numpy()
            if mask.sum() < 10:
                continue
            row = {"n": int(mask.sum()), "label": cfg["group_labels"].get(attr, {}).get(g, g)}
            for v, pp in (("bce", pb), ("twl", pt)):
                pr = (pp[mask] >= .5).astype(int)
                row[f"accuracy_{v}"] = accuracy_score(yte[mask], pr)
                row[f"tpr_{v}"] = recall_score(yte[mask], pr, zero_division=0)
                tprs[v].append(row[f"tpr_{v}"])
            R["fairness"][attr][g] = row
        R["fairness"][attr]["eo_gap"] = {v: float(max(t) - min(t)) if t else float("nan") for v, t in tprs.items()}

    # ---- V6: behavioural validation ------------------------------------------
    log("V6  Precision@Top-K Trust and SHAP")
    T_te = Xte[TRUST_COL].to_numpy()
    k = max(1, int(round(cfg["top_k_fraction"] * len(T_te))))
    top = np.argsort(-T_te)[:k]
    pred_t = (pt >= .5).astype(int)
    R["p_at_k"] = {"k": k, "fraction": cfg["top_k_fraction"],
                   "precision_topk": precision_score(yte[top], pred_t[top], zero_division=0),
                   "accuracy_topk": accuracy_score(yte[top], pred_t[top]),
                   "precision_all": precision_score(yte, pred_t, zero_division=0),
                   "accuracy_all": accuracy_score(yte, pred_t)}
    R["shap"] = shap_analysis(fitted[("GBC", "twl")], Xte, prep, out_dir)

    # ---- V2: controlled robustness on synthetic data --------------------------
    log("V2  Synthetic data: Gaussian copula + noise sweep")
    n_syn = cfg["n_synthetic"] or len(prep.y)
    S, y_true = make_synthetic(prep, i_tr, n_syn, rng)
    j_tr, j_te = train_test_split(np.arange(n_syn), test_size=cfg["test_size"], stratify=y_true, random_state=seed)
    R["synthetic"] = {"n": n_syn, "pos_rate": float(y_true.mean()), "noise": {}}
    curves = {}
    for r in cfg["noise_rates"]:
        y_noisy = add_trust_noise(y_true, S[TRUST_COL].to_numpy(), r, rng)
        row = {"observed_flip_rate": float((y_noisy != y_true).mean())}
        for v, params, a in (("bce", gbc_bce_params, 1.0),
                             ("twl", gbc_params, fitted[("GBC", "twl")].get_params()["model__alpha"])):
            pipe = make_pipeline(prep, ests["GBC"], a, seed).set_params(**params)
            pipe.fit(S.iloc[j_tr], y_noisy[j_tr])
            pp = pipe.predict_proba(S.iloc[j_te])[:, 1]
            row[v] = metrics(y_true[j_te], pp)          # evaluated against CLEAN labels
        R["synthetic"]["noise"][f"{int(r * 100)}"] = row
        curves[r] = row
    r0 = curves[cfg["noise_rates"][0]]
    rmax = curves[cfg["noise_rates"][-1]]
    drop_b = r0["bce"]["roc_auc"] - rmax["bce"]["roc_auc"]
    drop_t = r0["twl"]["roc_auc"] - rmax["twl"]["roc_auc"]
    R["synthetic"]["auc_drop"] = {"bce": drop_b, "twl": drop_t,
                                  "reduction_pct": 100 * (drop_b - drop_t) / drop_b if drop_b > 0 else float("nan")}
    main = R["synthetic"]["noise"][f"{int(cfg['main_noise_rate'] * 100)}"]
    R["synthetic"]["main_gain"] = {m: main["twl"][m] - main["bce"][m] for m in ("accuracy", "f1_macro", "roc_auc", "brier")}
    R["synthetic"]["brier_reduction_pct"] = 100 * (main["bce"]["brier"] - main["twl"]["brier"]) / main["bce"]["brier"]

    # ---- Stage 7: figures --------------------------------------------------------
    log("Stage 7  Figures and tables")
    make_figures(R, yte, proba, cfg, out_dir)
    write_tables(R, out_dir)
    return R


def shap_analysis(pipe: Pipeline, Xte: pd.DataFrame, prep: Prepared, out_dir: Path) -> dict:
    import shap
    ct = pipe.named_steps["prep"]
    Z = ct.transform(Xte)[:, :-1]
    names = list(ct.get_feature_names_out())[:-1]
    est = pipe.named_steps["model"].estimator_
    sv = shap.TreeExplainer(est).shap_values(Z)
    sv = sv[1] if isinstance(sv, list) else sv
    imp = pd.Series(np.abs(sv).mean(axis=0), index=names)

    cats = sorted(prep.cat_cols, key=len, reverse=True)   # longest first: h1_1_1 vs h1_1_10
    def source(feat):  # map one-hot names back to the original column
        for c in cats:
            if feat.startswith(f"{c}_"):
                return c
        return feat
    by_col = imp.groupby([source(f) for f in names]).sum().sort_values(ascending=False)
    constructs = {}
    for k, items in UTAUT_MAPPING.items():
        constructs[k] = float(by_col.reindex(items).fillna(0).sum())
    demo_cols = list(CONFIG["demographics"].values())
    constructs["Demographics"] = float(by_col.reindex(demo_cols).fillna(0).sum())
    total = sum(constructs.values()) or 1.0
    shares = {k: v / total for k, v in constructs.items()}

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    s = pd.Series(shares).sort_values()
    ax.barh(s.index, s.values, color="#2E4057")
    for i, v in enumerate(s.values):
        ax.text(v + 0.005, i, f"{v:.2f}", va="center", fontsize=9)
    ax.set_xlabel("Share of mean |SHAP value|")
    ax.set_title("Construct-level importance (trust-weighted GBC)", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out_dir / "figures" / "fig_shap_constructs.png", dpi=300); plt.close(fig)

    plt.figure()
    shap.summary_plot(sv, Z, feature_names=names, max_display=12, show=False)
    plt.tight_layout(); plt.savefig(out_dir / "figures" / "fig_shap_beeswarm.png", dpi=300, bbox_inches="tight"); plt.close()
    utaut_only = {k: v for k, v in shares.items() if k != "Demographics"}
    return {"top_features": list(by_col.index[:5]), "top_values": [float(v) for v in by_col.values[:5]],
            "construct_share": shares, "top_construct": max(utaut_only, key=utaut_only.get).lower()}


def make_figures(R, yte, proba, cfg, out_dir: Path) -> None:
    plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    C = {"bce": "#F18F01", "twl": "#C73E1D", "sbce": "#2E86AB", "stwl": "#A23B72"}
    f = out_dir / "figures"
    # Performance (real hold-out and synthetic at main noise rate) - computed, not typed
    ms, labels = ["accuracy", "f1_macro", "roc_auc"], ["Accuracy", "Macro F1", "AUC-ROC"]
    syn = R["synthetic"]["noise"][f"{int(cfg['main_noise_rate'] * 100)}"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (b, t, cb, ctt, title) in zip(axes, [
            (R["holdout"]["GBC.bce"], R["holdout"]["GBC.twl"], C["bce"], C["twl"], "Real data (FinScope hold-out)"),
            (syn["bce"], syn["twl"], C["sbce"], C["stwl"], f"Synthetic data ({int(cfg['main_noise_rate']*100)}% trust-correlated noise)")]):
        x = np.arange(3)
        for off, d, col, lab in ((-.18, b, cb, "Baseline (BCE)"), (.18, t, ctt, "Trust-weighted (TWL)")):
            vals = [d[m] for m in ms]
            bars = ax.bar(x + off, vals, .36, color=col, edgecolor="black", linewidth=.6, label=lab)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v + .01, f"{v:.3f}", ha="center", fontsize=8)
        ax.set_xticks(x, labels); ax.set_ylim(0, 1.15); ax.set_title(title, fontsize=11)
        ax.legend(loc="upper center", ncol=2, fontsize=8, frameon=False)
    axes[0].set_ylabel("Score")
    fig.tight_layout(); fig.savefig(f / "fig_performance.png", dpi=300); plt.close(fig)

    # ROC curves (real hold-out)
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    for v in ("bce", "twl"):
        fpr, tpr, _ = roc_curve(yte, proba[("GBC", v)])
        ax.plot(fpr, tpr, color=C[v], lw=2, label=f"{'Baseline' if v == 'bce' else 'Trust-weighted'} "
                                                 f"(AUC = {R['holdout'][f'GBC.{v}']['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f / "fig_roc.png", dpi=300); plt.close(fig)

    # Noise robustness curve
    fig, ax = plt.subplots(figsize=(5, 3.8))
    rates = cfg["noise_rates"]
    for v, col, lab in (("bce", C["sbce"], "Baseline (BCE)"), ("twl", C["stwl"], "Trust-weighted (TWL)")):
        ax.plot([100 * r for r in rates], [R["synthetic"]["noise"][f"{int(r*100)}"][v]["roc_auc"] for r in rates],
                "o-", color=col, label=lab)
    ax.set_xlabel("Trust-correlated label-flip rate (%)"); ax.set_ylabel("AUC-ROC (clean test labels)")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(f / "fig_noise_robustness.png", dpi=300); plt.close(fig)

    # Alpha sensitivity
    fig, ax = plt.subplots(figsize=(5, 3.8))
    al = sorted(R["alpha_sweep"], key=float)
    for m, lab in zip(ms, labels):
        ax.plot([float(a) for a in al], [R["alpha_sweep"][a][m] for a in al], "o-", label=lab)
    ax.set_xlabel(r"TWL parameter $\alpha$ ($\alpha$ = 1 is standard BCE)"); ax.set_ylabel("Score")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(f / "fig_alpha_sensitivity.png", dpi=300); plt.close(fig)

    # Calibration
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    for v in ("bce", "twl"):
        fy, fx = calibration_curve(yte, proba[("GBC", v)], n_bins=10, strategy="quantile")
        ax.plot(fx, fy, "o-", color=C[v], label=f"{'Baseline' if v == 'bce' else 'Trust-weighted'} "
                                               f"(Brier = {R['holdout'][f'GBC.{v}']['brier']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=.8)
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed adoption rate"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f / "fig_calibration.png", dpi=300); plt.close(fig)


def write_tables(R, out_dir: Path) -> None:
    rows = []
    for k, m in R["holdout"].items():
        name, v = k.split(".")
        rows.append({"model": MODEL_NAMES[name], "loss": v.upper(),
                     **{x: round(m[x], 3) for x in ("accuracy", "f1_macro", "roc_auc", "precision", "recall", "brier")}})
    pd.DataFrame(rows).to_csv(out_dir / "table_holdout.csv", index=False)
    rows = [{"model": MODEL_NAMES[k.split('.')[0]], "loss": k.split('.')[1].upper(),
             **{f"{m}_mean": round(v[m]['mean'], 3) for m in v}, **{f"{m}_sd": round(v[m]['sd'], 3) for m in v}}
            for k, v in R["cv"].items()]
    pd.DataFrame(rows).to_csv(out_dir / "table_cv.csv", index=False)


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="FinScope Uganda 2023 file (.dta, .sav, .csv or .xlsx)")
    ap.add_argument("--out", default="results", help="output folder")
    ap.add_argument("--quick", action="store_true", help="small grids and 200 bootstrap samples")
    ap.add_argument("--mock", action="store_true", help="run on MOCK data to test the code")
    args = ap.parse_args()
    if not args.mock and not args.data:
        ap.error("--data is required (or use --mock to test the code)")
    t0 = time.time()
    R = run(args)
    R["meta"]["runtime_s"] = round(time.time() - t0, 1)
    path = Path(args.out) / "results.json"
    path.write_text(json.dumps(to_jsonable(R), indent=2))
    log(f"Done in {R['meta']['runtime_s']} s -> {path}")
    if args.mock:
        log("MOCK DATA RUN: these numbers test the code only and must not be reported.")


if __name__ == "__main__":
    main()
