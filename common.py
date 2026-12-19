"""Shared data loading, preprocessing, models and SHAP utilities.

Both datasets are read from the folder data/ (or $CREDIT_DATA). All preprocessing statistics are
fitted on the training portion only.
"""
import os
import numpy as np
import pandas as pd
import pyreadr
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression

DATA = os.environ.get("CREDIT_DATA", "data")  # folder with application_train.csv and german.rda
SEED = 42


# ---------------------------------------------------------------- data
def load_german():
    df = pyreadr.read_r(f"{DATA}/german.rda")["german"]
    y = (df["credit_risk"].astype(str) == "bad").astype(int).values
    # protected / proxy attributes excluded (sex+marital status, foreign worker)
    X = df.drop(columns=["credit_risk", "personal_status_sex", "foreign_worker"])
    for c in X.columns:
        if str(X[c].dtype) == "category":
            X[c] = X[c].astype(str).astype("category")
        else:
            X[c] = X[c].astype(float)
    return X.reset_index(drop=True), y


def load_homecredit():
    df = pd.read_csv(f"{DATA}/application_train.csv")
    y = df["TARGET"].values.astype(int)
    X = df.drop(columns=["TARGET", "SK_ID_CURR", "CODE_GENDER"])
    # documented anomaly: 365243 days employed == pensioners / unknown
    X["DAYS_EMPLOYED"] = X["DAYS_EMPLOYED"].replace(365243, np.nan)
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype("category")
        else:
            X[c] = X[c].astype(float)
    return X.reset_index(drop=True), y


# ---------------------------------------------------------------- LR preprocessing
class LRPrep:
    """Median imputation + missing indicators + 1/99 winsorising + standardising
    for numeric columns; one-hot encoding (missing = own level, rare levels
    pooled) for categorical columns. Keeps a map from each output column to the
    original feature so that SHAP values can be aggregated per feature."""

    def __init__(self, min_freq=0.005):
        self.min_freq = min_freq

    def fit(self, X):
        self.num = [c for c in X.columns if str(X[c].dtype) != "category"]
        self.cat = [c for c in X.columns if str(X[c].dtype) == "category"]
        self.med, self.lo, self.hi, self.miss = {}, {}, {}, []
        for c in self.num:
            v = X[c]
            self.med[c] = v.median()
            self.lo[c], self.hi[c] = v.quantile(0.01), v.quantile(0.99)
            if v.isna().any():
                self.miss.append(c)
        self.levels = {}
        n = len(X)
        for c in self.cat:
            vc = X[c].astype(str).value_counts()  # NaN -> 'nan'
            keep = vc[vc / n >= self.min_freq].index.tolist()
            self.levels[c] = keep[1:]  # first (most frequent) level is reference
        Z = self._raw(X)
        self.mu = Z.mean(0)
        self.sd = Z.std(0)
        self.sd[self.sd == 0] = 1.0
        return self

    def _raw(self, X):
        cols, groups = [], []
        for c in self.num:
            v = X[c].fillna(self.med[c]).clip(self.lo[c], self.hi[c]).values
            cols.append(v); groups.append(c)
        for c in self.miss:
            cols.append(X[c].isna().values.astype(float)); groups.append(c)
        for c in self.cat:
            s = X[c].astype(str).values
            for lev in self.levels[c]:
                cols.append((s == lev).astype(float)); groups.append(c)
        self.groups = np.array(groups)
        return np.column_stack(cols).astype(np.float64)

    def transform(self, X):
        return (self._raw(X) - self.mu) / self.sd

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def feature_index(groups, features):
    """Matrix G (n_cols x n_features) with G[j,k]=1 if column j belongs to feature k."""
    pos = {f: k for k, f in enumerate(features)}
    G = np.zeros((len(groups), len(features)))
    for j, g in enumerate(groups):
        G[j, pos[g]] = 1.0
    return G


# ---------------------------------------------------------------- models
def fit_lr(Xtr, ytr, C):
    prep = LRPrep().fit(Xtr)
    Z = prep.transform(Xtr)
    m = LogisticRegression(C=C, max_iter=3000, solver="lbfgs")
    m.fit(Z, ytr)
    return prep, m


def lr_predict_shap(prep, m, X, features):
    """Exact interventional SHAP for a linear model in log-odds space:
    phi_j = beta_j * (z_j - E_train[z_j]); E_train[z]=0 after standardising.
    Column contributions are summed per original feature."""
    Z = prep.transform(X)
    p = m.predict_proba(Z)[:, 1]
    phi_cols = Z * m.coef_[0]
    G = feature_index(prep.groups, features)
    return p, phi_cols @ G


def fit_lgb(Xtr, ytr, params, n_estimators):
    m = lgb.LGBMClassifier(n_estimators=n_estimators, verbose=-1,
                           random_state=SEED, deterministic=True,
                           force_col_wise=True, **params)
    m.fit(Xtr, ytr)
    return m


def lgb_predict_shap(m, X):
    """TreeSHAP (path-dependent) contributions in log-odds space."""
    p = m.predict_proba(X)[:, 1]
    contrib = m.predict(X, pred_contrib=True)
    return p, contrib[:, :-1]


# ---------------------------------------------------------------- metrics
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, f1_score, roc_curve


def ks_stat(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def metrics(y, p, thr=None):
    out = {"auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
           "brier": brier_score_loss(y, p), "ks": ks_stat(y, p)}
    out["gini"] = 2 * out["auc"] - 1
    if thr is not None:
        out["f1"] = f1_score(y, (p >= thr).astype(int))
    return out


def best_f1_threshold(y, p):
    qs = np.unique(np.quantile(p, np.linspace(0.05, 0.995, 200)))
    f = [f1_score(y, (p >= t).astype(int)) for t in qs]
    return float(qs[int(np.argmax(f))])
