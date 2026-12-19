"""Applicants rejected by every re-fit of BOTH models: how often do their reasons change?"""
import json, numpy as np
out = {}
for t in ["homecredit_full", "homecredit_20000", "homecredit_5000", "german_full"]:
    st = np.load(f"results/stab_{t}.npz"); D = np.load(f"results/boot_{t}.npz")
    both = st["lr_always"] & st["lgb_always"]
    r = {"n_both": int(both.sum())}
    for m in ("lr", "lgb"):
        r[m] = {"mean_S": float(st[f"{m}_jl"][both].mean()), "mean_top1": float(st[f"{m}_t1"][both].mean()),
                "share_reason_set_changes": float((st[f"{m}_jl"][both] < 1).mean()),
                "share_top1_changes": float((st[f"{m}_t1"][both] < 1).mean())}
    r["lgb_zero_importance_features_min_max"] = [int(v) for v in ((np.abs(D["S_lgb"]).mean(1) == 0).sum(1)[[0]].tolist() + [0])][:1]
    z = (np.abs(D["S_lgb"]).mean(1) == 0).sum(1)
    r["lgb_zero_importance_features_min_max"] = [int(z.min()), int(z.max())]
    out[t] = r
json.dump(out, open("results/same_decision.json", "w"), indent=1)
print(json.dumps(out["homecredit_full"], indent=1))
