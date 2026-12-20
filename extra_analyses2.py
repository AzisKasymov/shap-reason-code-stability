"""Second round of analyses for the revision (review comments C19, C28, C40).

  C19  accuracy table: point differences between the models (South German Credit
       and Home Credit), next to the mean of the paired bootstrap differences
  C28  LR in which AMT_GOODS_PRICE is replaced by the ratio AMT_CREDIT / AMT_GOODS_PRICE
       (the scorecard fix for the collinear pair), 30 re-fits
  C40  tuned LightGBM explained with exact INTERVENTIONAL TreeSHAP (itreeshap.py),
       the same SHAP variant as for LR, 30 re-fits

All re-fits use exactly the same bootstrap samples (same generator, seed and order as
exp2_bootstrap.py) and the same 3,000 evaluation applicants. LightGBM re-fits are
deterministic, so they reproduce the models of exp2; the script checks this against the
stored predictions and path-dependent SHAP values and records the largest differences.

Run from the project folder (after exp1, exp2, exp3 and extra_analyses.py):
    python extra_analyses2.py                  # everything (about 30-60 minutes)
    python extra_analyses2.py --only-accuracy  # C19 only, a few seconds
Re-fits are cached in results/extra_refits2/, so an interrupted run can be resumed.
Output: results/extra_analyses2.json
"""
import argparse
import json
import os
import time

import numpy as np
from scipy.stats import rankdata

from extra_analyses import DS, RES, SEED, paired, stability

REFITS2 = os.path.join(RES, "extra_refits2")
N_BACKGROUND = 1000


def accuracy_differences():
    out = {}
    for ds in ("german", "homecredit"):
        f = f"{RES}/{ds}_ref.json"
        if not os.path.exists(f):
            out[ds] = "missing " + f
            continue
        L = json.load(open(f))
        out[ds] = {}
        for d in ("lgb-lr", "xgb-lr"):
            a = d.split("-")[0]
            out[ds][d] = {}
            for m in ("auc", "pr_auc", "brier"):
                out[ds][d][m] = {
                    "point_estimate_difference": L["test"][a][m] - L["test"]["lr"][m],
                    "mean_of_bootstrap_differences": L["test_diff"][d][m]["mean"],
                    "bootstrap_ci95": L["test_diff"][d][m]["ci"],
                    "model_value": L["test"][a][m], "lr_value": L["test"]["lr"][m]}
    return out


def ranks_top10(S, feats):
    I = np.abs(S).mean(1)
    ranks = np.array([rankdata(-row, method="min") for row in I])
    order = np.argsort(-I.mean(0))[:10]
    return [{"feature": feats[j], "rank_median": float(np.median(ranks[:, j])),
             "rank_min": int(ranks[:, j].min()), "rank_max": int(ranks[:, j].max())} for j in order]


def refits(B):
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from common import fit_lgb, fit_lr, lgb_predict_shap, load_homecredit, lr_predict_shap
    from itreeshap import check_paths, interventional_shap

    X, y = load_homecredit()
    features = list(X.columns)
    sp = np.load(f"{RES}/{DS}_split.npz")
    tr_idx, te_idx = sp["tr"], sp["te"]
    ref = json.load(open(f"{RES}/{DS}_ref.json"))
    C = ref["best"]["lr"]["params"]["C"]
    lgbp = {k: v for k, v in ref["best"]["lgb"]["params"].items() if k != "n_estimators"}
    lgbp["learning_rate"] = ref["lgb_learning_rate"]
    n_est = ref["best"]["lgb"]["params"]["n_estimators"]
    ev_idx, _ = train_test_split(te_idx, train_size=3000, stratify=y[te_idx], random_state=SEED)
    stored = np.load(f"{RES}/boot_{DS}_full.npz")
    assert np.array_equal(ev_idx, stored["ev_idx"]), "evaluation sample differs from exp2"
    Xte, yte, Xev = X.iloc[te_idx], y[te_idx], X.iloc[ev_idx]

    # LR with the ratio in place of AMT_GOODS_PRICE (same position in the variable list)
    def with_ratio(D):
        D = D.copy()
        D["AMT_GOODS_PRICE"] = D["AMT_CREDIT"] / D["AMT_GOODS_PRICE"]
        return D.rename(columns={"AMT_GOODS_PRICE": "CREDIT_TO_GOODS_RATIO"})
    Xr = with_ratio(X)
    feats_r = list(Xr.columns)
    Xr_te, Xr_ev = Xr.iloc[te_idx], Xr.iloc[ev_idx]

    # fixed background sample for interventional SHAP: 1,000 training applicants
    bg_idx = np.random.default_rng(2024).choice(tr_idx, N_BACKGROUND, replace=False)
    Xbg = X.iloc[bg_idx]

    os.makedirs(REFITS2, exist_ok=True)
    rng = np.random.default_rng(SEED)  # identical to exp2_bootstrap.py
    out = {"lr_ratio": {"P": [], "S": [], "auc": []}, "lgb_int": {"P": [], "S": [], "Spd": []}}
    checks = []
    t0 = time.time()
    for b in range(B):
        s = rng.choice(tr_idx, size=len(tr_idx), replace=True)  # same draw order as exp2
        f1 = os.path.join(REFITS2, f"lr_ratio_{b:02d}.npz")
        if not os.path.exists(f1):
            prep, mod = fit_lr(Xr.iloc[s], y[s], C)
            p, S = lr_predict_shap(prep, mod, Xr_ev, feats_r)
            auc = roc_auc_score(yte, mod.predict_proba(prep.transform(Xr_te))[:, 1])
            np.savez_compressed(f1, p=p.astype(np.float32), S=S.astype(np.float32), auc=auc)
            print(f" lr_ratio b={b} auc={auc:.4f} t={time.time() - t0:.0f}s", flush=True)
        f2 = os.path.join(REFITS2, f"lgb_int_{b:02d}.npz")
        if not os.path.exists(f2):
            mg = fit_lgb(X.iloc[s], y[s], lgbp, n_est)
            p, Spd = lgb_predict_shap(mg, Xev)
            Sint = interventional_shap(mg, Xev, Xbg)
            raw_ev = mg.predict(Xev, raw_score=True)
            raw_bg = mg.predict(Xbg, raw_score=True)
            chk = {"b": b,
                   "paths_match_pred_leaf_eval": check_paths(mg, Xev),
                   "paths_match_pred_leaf_background": check_paths(mg, Xbg),
                   "additivity_max_error": float(np.abs(Sint.sum(1) - (raw_ev - raw_bg.mean())).max()),
                   "max_diff_pd_vs_stored": float(np.abs(p - stored["P_lgb"][b]).max()),
                   "max_diff_pathshap_vs_stored": float(np.abs(Spd - stored["S_lgb"][b]).max())}
            np.savez_compressed(f2, p=p.astype(np.float32), S=Sint.astype(np.float32),
                                Spd=Spd.astype(np.float32), chk=json.dumps(chk))
            print(f" lgb_int b={b} {chk} t={time.time() - t0:.0f}s", flush=True)
        z1, z2 = np.load(f1), np.load(f2)
        out["lr_ratio"]["P"].append(z1["p"]); out["lr_ratio"]["S"].append(z1["S"])
        out["lr_ratio"]["auc"].append(float(z1["auc"]))
        out["lgb_int"]["P"].append(z2["p"]); out["lgb_int"]["S"].append(z2["S"])
        out["lgb_int"]["Spd"].append(z2["Spd"])
        checks.append(json.loads(str(z2["chk"])))
    for m in out:
        out[m] = {k: np.array(v) for k, v in out[m].items()}
    return out, checks, feats_r, features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-accuracy", action="store_true")
    args = ap.parse_args()
    res = {"C19_accuracy_differences": accuracy_differences()}
    if not args.only_accuracy:
        z = np.load(f"{RES}/boot_{DS}_full.npz")
        B = z["S_lr"].shape[0]
        base = {m: stability(z[f"P_{m}"], z[f"S_{m}"]) for m in ("lr", "lgb")}
        R, checks, feats_r, features = refits(B)
        res["n_background"] = N_BACKGROUND
        res["checks"] = {
            "all_paths_match": bool(all(c["paths_match_pred_leaf_eval"] == 1.0 and
                                        c["paths_match_pred_leaf_background"] == 1.0 for c in checks)),
            "max_additivity_error": max(c["additivity_max_error"] for c in checks),
            "max_diff_pd_vs_stored": max(c["max_diff_pd_vs_stored"] for c in checks),
            "max_diff_pathshap_vs_stored": max(c["max_diff_pathshap_vs_stored"] for c in checks)}

        # C28: LR with the credit-to-goods ratio
        summ, c = stability(R["lr_ratio"]["P"], R["lr_ratio"]["S"])
        summ["test_auc_mean"] = float(R["lr_ratio"]["auc"].mean())
        summ["test_auc_sd"] = float(R["lr_ratio"]["auc"].std(ddof=1))
        res["C28_lr_credit_to_goods_ratio"] = {
            "stability": summ,
            "paired_S_minus_lr_baseline": paired(base["lr"][1]["jl"], c["jl"]),
            "paired_S_minus_lgb_baseline": paired(base["lgb"][1]["jl"], c["jl"]),
            "paired_top1_minus_lr_baseline": paired(base["lr"][1]["t1"], c["t1"]),
            "global_top10": ranks_top10(R["lr_ratio"]["S"], feats_r)}
        f = os.path.join(RES, "extra_refits", "lr_nogp_00.npz")
        if os.path.exists(f):
            Snogp = np.array([np.load(os.path.join(RES, "extra_refits", f"lr_nogp_{b:02d}.npz"))["S"]
                              for b in range(B)])
            Pnogp = np.array([np.load(os.path.join(RES, "extra_refits", f"lr_nogp_{b:02d}.npz"))["p"]
                              for b in range(B)])
            _, cn = stability(Pnogp, Snogp)
            res["C28_lr_credit_to_goods_ratio"]["paired_S_minus_lr_without_goods_price"] = paired(cn["jl"], c["jl"])

        # C40: LightGBM with interventional TreeSHAP (explainer-matched comparison with LR)
        s_int, ci = stability(R["lgb_int"]["P"], R["lgb_int"]["S"])
        s_pd, cp = stability(R["lgb_int"]["P"], R["lgb_int"]["Spd"])
        res["C40_lightgbm_interventional"] = {
            "stability_interventional": s_int,
            "stability_path_dependent_same_refits": s_pd,
            "paired_S_int_minus_lr": paired(base["lr"][1]["jl"], ci["jl"]),
            "paired_S_int_minus_lgb_path_dependent": paired(cp["jl"], ci["jl"]),
            "paired_top1_int_minus_lr": paired(base["lr"][1]["t1"], ci["t1"]),
            "share_top3_same_int_vs_pd": float(np.mean(np.all(
                np.sort(np.argsort(-R["lgb_int"]["S"], 2)[:, :, :3], 2) ==
                np.sort(np.argsort(-R["lgb_int"]["Spd"], 2)[:, :, :3], 2), axis=2))),
            "global_top10_interventional": ranks_top10(R["lgb_int"]["S"], features)}

    json.dump(res, open(f"{RES}/extra_analyses2.json", "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
