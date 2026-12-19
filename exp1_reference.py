"""Experiment 1: tuning on the training split, hold-out test performance with
paired bootstrap confidence intervals, and repeated stratified CV.

usage: python exp1_reference.py german|homecredit
"""
import sys, json, time, itertools
import numpy as np, pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.model_selection import train_test_split, StratifiedKFold, RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score
from common import *

ds = sys.argv[1]
X, y = load_german() if ds == "german" else load_homecredit()
features = list(X.columns)
idx = np.arange(len(y))
tr_idx, te_idx = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)
np.savez(f"results/{ds}_split.npz", tr=tr_idx, te=te_idx)
Xtr, Xte, ytr, yte = X.iloc[tr_idx], X.iloc[te_idx], y[tr_idx], y[te_idx]
log = {"dataset": ds, "n": int(len(y)), "n_features": len(features),
       "default_rate": float(y.mean()), "n_train": int(len(tr_idx)), "n_test": int(len(te_idx))}

if ds == "german":
    k_tune, lr_rate, max_trees = 5, 0.02, 3000
    C_grid = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
    lgb_grid = [dict(num_leaves=nl, min_child_samples=mcs, reg_lambda=l2)
                for nl, mcs, l2 in itertools.product([4, 8, 16], [10, 30], [0.0, 10.0])]
    xgb_grid = [dict(max_depth=d, min_child_weight=w) for d in (2, 3, 4) for w in (1, 5)]
    cv_rep = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
else:
    k_tune, lr_rate, max_trees = 3, 0.05, 3000
    C_grid = [0.001, 0.003, 0.01, 0.03, 0.1]
    lgb_grid = [dict(num_leaves=nl, min_child_samples=100, reg_lambda=l2)
                for nl, l2 in itertools.product([15, 31, 63], [0.0, 10.0])]
    xgb_grid = [dict(max_depth=d, min_child_weight=w) for d in (4, 6) for w in (10,)]
    cv_rep = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)

skf = StratifiedKFold(n_splits=k_tune, shuffle=True, random_state=SEED)
folds = list(skf.split(Xtr, ytr))


def cv_lr(C):
    oof = np.zeros(len(ytr))
    for a, b in folds:
        prep, m = fit_lr(Xtr.iloc[a], ytr[a], C)
        oof[b] = m.predict_proba(prep.transform(Xtr.iloc[b]))[:, 1]
    return roc_auc_score(ytr, oof), oof


def cv_lgb(params):
    oof, iters = np.zeros(len(ytr)), []
    for a, b in folds:
        m = lgb.LGBMClassifier(n_estimators=max_trees, learning_rate=lr_rate, verbose=-1,
                               random_state=SEED, deterministic=True, force_col_wise=True, **params)
        m.fit(Xtr.iloc[a], ytr[a], eval_set=[(Xtr.iloc[b], ytr[b])], eval_metric="auc",
              callbacks=[lgb.early_stopping(100, verbose=False)])
        iters.append(m.best_iteration_)
        oof[b] = m.predict_proba(Xtr.iloc[b], num_iteration=m.best_iteration_)[:, 1]
    return roc_auc_score(ytr, oof), int(np.mean(iters)), oof


def make_xgb(params, n):
    return xgb.XGBClassifier(n_estimators=n, learning_rate=lr_rate, tree_method="hist",
                             enable_categorical=True, max_cat_to_onehot=1, random_state=SEED,
                             n_jobs=2, eval_metric="auc", **params)


def cv_xgb(params):
    oof, iters = np.zeros(len(ytr)), []
    for a, b in folds:
        m = make_xgb(params, max_trees)
        m.set_params(early_stopping_rounds=100)
        m.fit(Xtr.iloc[a], ytr[a], eval_set=[(Xtr.iloc[b], ytr[b])], verbose=False)
        iters.append(m.best_iteration + 1)
        oof[b] = m.predict_proba(Xtr.iloc[b], iteration_range=(0, m.best_iteration + 1))[:, 1]
    return roc_auc_score(ytr, oof), int(np.mean(iters)), oof


t0 = time.time()
tune = {"lr": [], "lgb": [], "xgb": []}
best = {}
for C in C_grid:
    auc, oof = cv_lr(C); tune["lr"].append({"C": C, "cv_auc": auc})
    if "lr" not in best or auc > best["lr"][0]: best["lr"] = (auc, {"C": C}, oof)
print("LR tuned", best["lr"][:2], time.time() - t0, flush=True)
for p in lgb_grid:
    auc, n, oof = cv_lgb(p); tune["lgb"].append({**p, "n_estimators": n, "cv_auc": auc})
    if "lgb" not in best or auc > best["lgb"][0]: best["lgb"] = (auc, {**p, "n_estimators": n}, oof)
    print(" lgb", p, n, round(auc, 4), round(time.time() - t0), flush=True)
for p in xgb_grid:
    auc, n, oof = cv_xgb(p); tune["xgb"].append({**p, "n_estimators": n, "cv_auc": auc})
    if "xgb" not in best or auc > best["xgb"][0]: best["xgb"] = (auc, {**p, "n_estimators": n}, oof)
    print(" xgb", p, n, round(auc, 4), round(time.time() - t0), flush=True)
log["tuning"] = tune
log["best"] = {k: {"cv_auc": v[0], "params": v[1]} for k, v in best.items()}
log["lgb_learning_rate"] = lr_rate
thr = {k: best_f1_threshold(ytr, v[2]) for k, v in best.items()}
log["f1_thresholds"] = thr

# ---------------- final models on the full training split, evaluated on test
lgb_params = {k: v for k, v in best["lgb"][1].items() if k != "n_estimators"}
lgb_params["learning_rate"] = lr_rate
prep, mlr = fit_lr(Xtr, ytr, best["lr"][1]["C"])
p_lr = mlr.predict_proba(prep.transform(Xte))[:, 1]
mlgb = fit_lgb(Xtr, ytr, lgb_params, best["lgb"][1]["n_estimators"])
p_lgb = mlgb.predict_proba(Xte)[:, 1]
xp = {k: v for k, v in best["xgb"][1].items() if k != "n_estimators"}
mxgb = make_xgb(xp, best["xgb"][1]["n_estimators"]).fit(Xtr, ytr)
p_xgb = mxgb.predict_proba(Xte)[:, 1]
P = {"lr": p_lr, "lgb": p_lgb, "xgb": p_xgb}
np.savez(f"results/{ds}_testpred.npz", y=yte, **P)
log["test"] = {k: metrics(yte, p, thr[k]) for k, p in P.items()}

# paired bootstrap on the test set
rng = np.random.default_rng(SEED)
B = 1000
boot = {k: {m: [] for m in ("auc", "pr_auc", "brier")} for k in P}
dif = {"lgb-lr": {m: [] for m in ("auc", "pr_auc", "brier")},
       "xgb-lr": {m: [] for m in ("auc", "pr_auc", "brier")}}
for _ in range(B):
    s = rng.integers(0, len(yte), len(yte))
    if yte[s].min() == yte[s].max():
        continue
    r = {k: metrics(yte[s], p[s]) for k, p in P.items()}
    for k in P:
        for m in boot[k]: boot[k][m].append(r[k][m])
    for d in dif:
        a = d.split("-")[0]
        for m in dif[d]: dif[d][m].append(r[a][m] - r["lr"][m])
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
log["test_ci"] = {k: {m: ci(v) for m, v in d.items()} for k, d in boot.items()}
log["test_diff"] = {d: {m: {"mean": float(np.mean(v)), "ci": ci(v),
                            "p_le_0": float(np.mean(np.array(v) <= 0))} for m, v in dd.items()}
                    for d, dd in dif.items()}
print("test", json.dumps(log["test"], indent=1), flush=True)

# ---------------- repeated stratified CV on the full dataset with fixed hyper-parameters
rep = {k: [] for k in P}
for i, (a, b) in enumerate(cv_rep.split(X, y)):
    prep_, m_ = fit_lr(X.iloc[a], y[a], best["lr"][1]["C"])
    rep["lr"].append(metrics(y[b], m_.predict_proba(prep_.transform(X.iloc[b]))[:, 1]))
    m_ = fit_lgb(X.iloc[a], y[a], lgb_params, best["lgb"][1]["n_estimators"])
    rep["lgb"].append(metrics(y[b], m_.predict_proba(X.iloc[b])[:, 1]))
    m_ = make_xgb(xp, best["xgb"][1]["n_estimators"]).fit(X.iloc[a], y[a])
    rep["xgb"].append(metrics(y[b], m_.predict_proba(X.iloc[b])[:, 1]))
    print(" rep fold", i, round(time.time() - t0), flush=True)
log["repcv"] = {k: {m: {"mean": float(np.mean([r[m] for r in v])), "sd": float(np.std([r[m] for r in v], ddof=1))}
                    for m in v[0]} for k, v in rep.items()}
log["repcv_raw"] = rep
log["runtime_s"] = time.time() - t0
json.dump(log, open(f"results/{ds}_ref.json", "w"), indent=1, default=float)
print("done", time.time() - t0)
