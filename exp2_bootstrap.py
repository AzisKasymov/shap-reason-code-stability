"""Experiment 2: bootstrap perturbation of the training data.

For each of B bootstrap resamples of the training pool, LR and LightGBM are
refitted with fixed hyper-parameters. Predictions and SHAP values are stored
for a fixed evaluation sample of test applicants, and performance is measured
on the full hold-out test set.

usage: python exp2_bootstrap.py <dataset> <n_train|full> <B>
"""
import sys, json, time
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score
from common import *

ds, cond, B = sys.argv[1], sys.argv[2], int(sys.argv[3])
X, y = load_german() if ds == "german" else load_homecredit()
features = list(X.columns)
sp = np.load(f"results/{ds}_split.npz")
tr_idx, te_idx = sp["tr"], sp["te"]
ref = json.load(open(f"results/{ds}_ref.json"))
C = ref["best"]["lr"]["params"]["C"]
lgbp = {k: v for k, v in ref["best"]["lgb"]["params"].items() if k != "n_estimators"}
lgbp["learning_rate"] = ref["lgb_learning_rate"]
n_est = ref["best"]["lgb"]["params"]["n_estimators"]

rng = np.random.default_rng(SEED)
pool = tr_idx
if cond != "full":
    pool, _ = train_test_split(tr_idx, train_size=int(cond), stratify=y[tr_idx], random_state=SEED)
    # re-select number of trees and C for the smaller training pool (3-fold CV inside the pool)
    Xp, yp = X.iloc[pool], y[pool]
    skf = list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(Xp, yp))
    its = []
    for a, b in skf:
        m = lgb.LGBMClassifier(n_estimators=3000, verbose=-1, random_state=SEED, deterministic=True,
                               force_col_wise=True, **lgbp)
        m.fit(Xp.iloc[a], yp[a], eval_set=[(Xp.iloc[b], yp[b])], eval_metric="auc",
              callbacks=[lgb.early_stopping(100, verbose=False)])
        its.append(m.best_iteration_)
    n_est = int(np.mean(its))
    best = (-1, None)
    for c in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]:
        oof = np.zeros(len(yp))
        for a, b in skf:
            pr, m = fit_lr(Xp.iloc[a], yp[a], c)
            oof[b] = m.predict_proba(pr.transform(Xp.iloc[b]))[:, 1]
        auc = roc_auc_score(yp, oof)
        if auc > best[0]: best = (auc, c)
    C = best[1]

# fixed evaluation sample for explanations
if len(te_idx) > 3000:
    ev_idx, _ = train_test_split(te_idx, train_size=3000, stratify=y[te_idx], random_state=SEED)
else:
    ev_idx = te_idx
Xte, yte, Xev = X.iloc[te_idx], y[te_idx], X.iloc[ev_idx]

P = {m: np.zeros((B, len(ev_idx)), np.float32) for m in ("lr", "lgb")}
S = {m: np.zeros((B, len(ev_idx), len(features)), np.float32) for m in ("lr", "lgb")}
perf = {m: [] for m in ("lr", "lgb")}
t0 = time.time()
for b in range(B):
    s = rng.choice(pool, size=len(pool), replace=True)
    Xb, yb = X.iloc[s], y[s]
    prep, mlr = fit_lr(Xb, yb, C)
    P["lr"][b], S["lr"][b] = lr_predict_shap(prep, mlr, Xev, features)
    perf["lr"].append(metrics(yte, mlr.predict_proba(prep.transform(Xte))[:, 1]))
    mg = fit_lgb(Xb, yb, lgbp, n_est)
    P["lgb"][b], S["lgb"][b] = lgb_predict_shap(mg, Xev)
    perf["lgb"].append(metrics(yte, mg.predict_proba(Xte)[:, 1]))
    print(f" b={b} lr_auc={perf['lr'][-1]['auc']:.4f} lgb_auc={perf['lgb'][-1]['auc']:.4f} t={time.time()-t0:.0f}s", flush=True)

tag = f"{ds}_{cond}"
np.savez_compressed(f"results/boot_{tag}.npz", ev_idx=ev_idx, y_ev=y[ev_idx],
                    P_lr=P["lr"], P_lgb=P["lgb"], S_lr=S["lr"], S_lgb=S["lgb"])
json.dump({"dataset": ds, "cond": cond, "B": B, "n_pool": int(len(pool)), "n_eval": int(len(ev_idx)),
           "C": C, "lgb_params": lgbp, "n_estimators": n_est, "features": features,
           "perf": perf, "runtime_s": time.time() - t0},
          open(f"results/boot_{tag}.json", "w"), indent=1, default=float)
print("done", tag, time.time() - t0)
