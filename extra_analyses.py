"""Additional analyses for the revision (review comments C13, C18, C19, C22, C23).

Home Credit only. Uses the stored outputs of exp1_reference.py and
exp2_bootstrap.py (folder results/) and the helpers in common.py, so the
baseline numbers are exactly those of the paper.

  C19  full reason-code listing of the example applicant      (stored results)
  C18  applicants rejected by >= 25 of 30 re-fits of both models (stored results)
  C23  reason codes from SHAP values averaged over re-fits     (stored results)
  C13  LR re-fitted without AMT_GOODS_PRICE                    (30 new LR re-fits)
  C22  LightGBM with max_depth = 1 (additive, no interactions)  (30 new re-fits)

The control models are re-fitted on exactly the same bootstrap samples as in
exp2_bootstrap.py (same generator, same seed, same order) and explained for the
same 3,000 evaluation applicants.

Run from the project folder, after exp1, exp2 and exp3 for Home Credit:
    python extra_analyses.py              # everything
    python extra_analyses.py --skip-refits  # only the analyses of stored results
Re-fits are cached in results/extra_refits/, so an interrupted run can be resumed.
Output: results/extra_analyses.json
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
from scipy.stats import rankdata, spearmanr, wilcoxon

# LightGBM, scikit-learn and common.py are imported only for the re-fits, so that
# --skip-refits runs with numpy and scipy alone.
SEED = 42

DS, Q, K = "homecredit", 0.10, 10
RES = "results"
REFITS = os.path.join(RES, "extra_refits")


# ----------------------------------------------------------------------------
# Stability measures, computed exactly as in exp3_analyze.py
# ----------------------------------------------------------------------------
def stability(P, S):
    P, S = P.astype(float), S.astype(float)
    B, n, p = S.shape
    pairs = list(itertools.combinations(range(B), 2))
    I = np.abs(S).mean(1)
    rho = np.array([spearmanr(I[a], I[b]).statistic for a, b in pairs])
    top = np.argsort(-I, 1)[:, :K]
    jac = np.array([len(set(top[a]) & set(top[b])) / len(set(top[a]) | set(top[b])) for a, b in pairs])
    R = np.argsort(-S, axis=2)[:, :, :3]
    M = np.zeros((B, n, p), bool)
    np.put_along_axis(M, R, True, axis=2)
    jl = np.zeros(n)
    t1 = np.zeros(n)
    for a, b in pairs:
        inter = (M[a] & M[b]).sum(1)
        jl += inter / (6 - inter)
        t1 += R[a, :, 0] == R[b, :, 0]
    jl /= len(pairs)
    t1 /= len(pairs)
    nsets = np.array([len({tuple(sorted(R[b, i])) for b in range(B)}) for i in range(n)])
    sd = P.std(0, ddof=1)
    thr = np.quantile(P, 1 - Q, axis=1, keepdims=True)
    fr = (P >= thr).mean(0)
    summary = {
        "global_spearman_mean": float(rho.mean()),
        "global_topk_jaccard_mean": float(jac.mean()),
        "local_top3_jaccard_mean": float(jl.mean()),
        "local_top1_agreement_mean": float(t1.mean()),
        "share_applicants_top1_agreement_below_0.5": float(np.mean(t1 < 0.5)),
        "local_distinct_top3_sets_median": float(np.median(nsets)),
        "pd_sd_median": float(np.median(sd)),
        "decision_pairwise_flip_rate": float(np.mean(2 * fr * (1 - fr)) * B / (B - 1)),
        "decision_unstable_share": float(np.mean((fr > 0) & (fr < 1))),
    }
    return summary, dict(jl=jl, t1=t1, fr=fr, R=R)


def paired(a, b, seed=0):
    """b minus a, per applicant: mean, bootstrap 95% CI, Wilcoxon p (as in exp3)."""
    rng = np.random.default_rng(seed)
    d = b - a
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return {"mean_diff": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "wilcoxon_p": float(wilcoxon(b, a, zero_method="wilcox").pvalue),
            "share_lower": float(np.mean(d < 0)), "share_equal": float(np.mean(d == 0))}


def top3_sets(S2):
    """Top-3 sets per applicant from an n x p matrix (same rule as exp3)."""
    return [frozenset(r) for r in np.argsort(-S2, axis=1)[:, :3]]


def jaccard_lists(A, Bs):
    return np.array([len(a & b) / len(a | b) for a, b in zip(A, Bs)])


# ----------------------------------------------------------------------------
# Re-fits of the control models on the exp2 bootstrap samples
# ----------------------------------------------------------------------------
def refit_controls(B, which):
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from common import SEED as COMMON_SEED, fit_lgb, fit_lr, lgb_predict_shap, load_homecredit, lr_predict_shap
    assert COMMON_SEED == SEED
    X, y = load_homecredit()
    sp = np.load(f"{RES}/{DS}_split.npz")
    tr_idx, te_idx = sp["tr"], sp["te"]
    ref = json.load(open(f"{RES}/{DS}_ref.json"))
    C = ref["best"]["lr"]["params"]["C"]
    lgbp = {k: v for k, v in ref["best"]["lgb"]["params"].items() if k != "n_estimators"}
    lgbp["learning_rate"] = ref["lgb_learning_rate"]
    ev_idx, _ = train_test_split(te_idx, train_size=3000, stratify=y[te_idx], random_state=SEED)
    stored_ev = np.load(f"{RES}/boot_{DS}_full.npz")["ev_idx"]
    assert np.array_equal(ev_idx, stored_ev), "evaluation sample differs from exp2"
    Xte, yte, Xev = X.iloc[te_idx], y[te_idx], X.iloc[ev_idx]
    features = list(X.columns)
    os.makedirs(REFITS, exist_ok=True)
    info = {}

    # depth-1 LightGBM: number of trees by 3-fold CV on the training split (as in exp2)
    d1p = dict(lgbp, num_leaves=2, max_depth=1)
    d1_path = os.path.join(REFITS, "d1_trees.json")
    if "d1" in which:
        if os.path.exists(d1_path):
            info["d1"] = json.load(open(d1_path))
        else:
            Xp, yp = X.iloc[tr_idx], y[tr_idx]
            its = []
            for a, b in StratifiedKFold(3, shuffle=True, random_state=SEED).split(Xp, yp):
                m = lgb.LGBMClassifier(n_estimators=20000, verbose=-1, random_state=SEED, deterministic=True,
                                       force_col_wise=True, **d1p)
                m.fit(Xp.iloc[a], yp[a], eval_set=[(Xp.iloc[b], yp[b])], eval_metric="auc",
                      callbacks=[lgb.early_stopping(100, verbose=False)])
                its.append(int(m.best_iteration_))
            info["d1"] = {"params": d1p, "n_estimators": int(np.mean(its)), "fold_best": its}
            json.dump(info["d1"], open(d1_path, "w"), indent=1, default=float)
        print("depth-1 LightGBM:", info["d1"], flush=True)

    feats_nogp = [f for f in features if f != "AMT_GOODS_PRICE"]
    rng = np.random.default_rng(SEED)  # identical to exp2_bootstrap.py
    out = {m: {"P": [], "S": [], "auc": []} for m in which}
    t0 = time.time()
    for b in range(B):
        s = rng.choice(tr_idx, size=len(tr_idx), replace=True)  # same draw order as exp2
        for m in which:
            f = os.path.join(REFITS, f"{m}_{b:02d}.npz")
            if not os.path.exists(f):
                Xb, yb = X.iloc[s], y[s]
                if m == "lr_nogp":
                    prep, mod = fit_lr(Xb[feats_nogp], yb, C)
                    p, S = lr_predict_shap(prep, mod, Xev[feats_nogp], feats_nogp)
                    auc = roc_auc_score(yte, mod.predict_proba(prep.transform(Xte[feats_nogp]))[:, 1])
                else:
                    mod = fit_lgb(Xb, yb, d1p, info["d1"]["n_estimators"])
                    p, S = lgb_predict_shap(mod, Xev)
                    auc = roc_auc_score(yte, mod.predict_proba(Xte)[:, 1])
                np.savez_compressed(f, p=p.astype(np.float32), S=S.astype(np.float32), auc=auc)
                print(f" {m} b={b} auc={auc:.4f} t={time.time() - t0:.0f}s", flush=True)
            z = np.load(f)
            out[m]["P"].append(z["p"]); out[m]["S"].append(z["S"]); out[m]["auc"].append(float(z["auc"]))
    for m in which:
        out[m] = {k: np.array(v) for k, v in out[m].items()}
    return out, info, feats_nogp


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-refits", action="store_true")
    args = ap.parse_args()

    D = np.load(f"{RES}/boot_{DS}_full.npz")
    meta = json.load(open(f"{RES}/boot_{DS}_full.json"))
    feats = np.array(meta["features"])
    B = meta["B"]
    base = {}
    for m in ("lr", "lgb"):
        summ, c = stability(D[f"P_{m}"], D[f"S_{m}"])
        summ["test_auc_mean"] = float(np.mean([d["auc"] for d in meta["perf"][m]]))
        base[m] = (summ, c)
    res = {"B": B, "n_eval": int(D["P_lr"].shape[1]), "baseline": {m: base[m][0] for m in base}}

    # ---- C19: example applicant, full listing
    both = (base["lr"][1]["fr"] == 1) & (base["lgb"][1]["fr"] == 1)
    g = np.where(both)[0]
    jl_g = base["lgb"][1]["jl"][g]
    i = int(g[np.argmin(np.abs(jl_g - np.median(jl_g)))])
    ex = {"n_rejected_by_all_refits_of_both": int(both.sum()), "eval_position": i,
          "eval_index_in_data": int(D["ev_idx"][i])}
    for m in ("lr", "lgb"):
        R = base[m][1]["R"][:, i, :]
        cnt = {feats[j]: int((R == j).any(1).sum()) for j in np.unique(R)}
        first = {feats[j]: int((R[:, 0] == j).sum()) for j in np.unique(R[:, 0])}
        ex[m] = {"in_top3": dict(sorted(cnt.items(), key=lambda kv: -kv[1])), "first_reason": first,
                 "slots_total": int(sum(cnt.values())), "mean_pd": float(D[f"P_{m}"][:, i].mean()),
                 "S_i": float(base[m][1]["jl"][i])}
    res["C19_example_applicant"] = ex

    # ---- C18: less extreme group
    res["C18_same_decision"] = {}
    for label, thr in (("rejected_by_all_30", B), ("rejected_by_at_least_25_of_30", int(np.ceil(25 * B / 30)))):
        g = np.where((base["lr"][1]["fr"] * B >= thr - 1e-9) & (base["lgb"][1]["fr"] * B >= thr - 1e-9))[0]
        r = {"n": int(len(g))}
        for m in ("lr", "lgb"):
            jl, t1 = base[m][1]["jl"][g], base[m][1]["t1"][g]
            r[m] = {"mean_S": float(jl.mean()), "mean_top1": float(t1.mean()),
                    "share_reason_set_changes": float((jl < 1).mean())}
        r["paired_S_lgb_minus_lr"] = paired(base["lr"][1]["jl"][g], base["lgb"][1]["jl"][g])
        res["C18_same_decision"][label] = r

    # ---- C23: reason codes from SHAP averaged over re-fits
    rng = np.random.default_rng(SEED)
    c23 = {}
    for m in ("lr", "lgb"):
        S = D[f"S_{m}"].astype(float)
        cons = top3_sets(S.mean(0))
        single_vs_cons = np.mean([jaccard_lists(top3_sets(S[b]), cons).mean() for b in range(B)])
        halves = []
        for _ in range(50):
            perm = rng.permutation(B)
            halves.append(jaccard_lists(top3_sets(S[perm[:B // 2]].mean(0)),
                                        top3_sets(S[perm[B // 2:]].mean(0))).mean())
        c23[m] = {"single_refit_pairwise_S": base[m][0]["local_top3_jaccard_mean"],
                  "single_refit_vs_30_refit_average": float(single_vs_cons),
                  "average_of_15_vs_average_of_other_15": float(np.mean(halves))}
    res["C23_averaged_shap"] = c23

    # ---- C13 and C22: control re-fits
    if not args.skip_refits:
        ctrl, info, feats_nogp = refit_controls(B, ["lr_nogp", "d1"])
        res["C13_lr_without_AMT_GOODS_PRICE"] = {}
        res["C22_lightgbm_depth1"] = {"n_estimators": info["d1"]["n_estimators"], "fold_best": info["d1"]["fold_best"]}
        for m, key in (("lr_nogp", "C13_lr_without_AMT_GOODS_PRICE"), ("d1", "C22_lightgbm_depth1")):
            summ, c = stability(ctrl[m]["P"], ctrl[m]["S"])
            summ["test_auc_mean"] = float(ctrl[m]["auc"].mean())
            summ["test_auc_sd"] = float(ctrl[m]["auc"].std(ddof=1))
            res[key]["stability"] = summ
            res[key]["paired_S_minus_lr_baseline"] = paired(base["lr"][1]["jl"], c["jl"])
            res[key]["paired_S_minus_lgb_baseline"] = paired(base["lgb"][1]["jl"], c["jl"])
            res[key]["paired_top1_minus_lr_baseline"] = paired(base["lr"][1]["t1"], c["t1"])
            if m == "lr_nogp":
                # global ranking of AMT_CREDIT once its collinear partner is removed
                I = np.abs(ctrl[m]["S"]).mean(1)
                ranks = np.array([rankdata(-row, method="min") for row in I])
                order = np.argsort(-I.mean(0))[:10]
                res[key]["global_top10"] = [{"feature": feats_nogp[j], "rank_median": float(np.median(ranks[:, j])),
                                             "rank_min": int(ranks[:, j].min()), "rank_max": int(ranks[:, j].max())}
                                            for j in order]

    json.dump(res, open(f"{RES}/extra_analyses.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
