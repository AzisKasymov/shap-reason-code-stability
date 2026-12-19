"""Stability analysis of the bootstrap ensembles produced by exp2_bootstrap.py.

usage: python exp3_analyze.py <tag> <reject_share> <top_k_global>
"""
import sys, json, itertools
import numpy as np
from scipy.stats import spearmanr, wilcoxon, rankdata

tag, q, K = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
D = np.load(f"results/boot_{tag}.npz")
meta = json.load(open(f"results/boot_{tag}.json"))
feats = np.array(meta["features"])
B = meta["B"]
pairs = list(itertools.combinations(range(B), 2))
rng = np.random.default_rng(0)
out = {"tag": tag, "B": B, "n_pool": meta["n_pool"], "n_eval": meta["n_eval"], "reject_share": q,
       "top_k_global": K, "models": {}}
cache = {}

for m in ("lr", "lgb"):
    P, S = D[f"P_{m}"].astype(float), D[f"S_{m}"].astype(float)
    n, p = P.shape[1], S.shape[2]
    r = {}
    perf = meta["perf"][m]
    for k in ("auc", "pr_auc", "brier"):
        v = np.array([d[k] for d in perf])
        r[f"test_{k}_mean"], r[f"test_{k}_sd"] = float(v.mean()), float(v.std(ddof=1))
        r[f"test_{k}_range"] = [float(v.min()), float(v.max())]

    # ---- global importance stability
    I = np.abs(S).mean(1)                       # B x p
    rho = np.array([spearmanr(I[a], I[b]).statistic for a, b in pairs])
    top = np.argsort(-I, 1)[:, :K]
    jac = np.array([len(set(top[a]) & set(top[b])) / len(set(top[a]) | set(top[b])) for a, b in pairs])
    ranks = np.array([rankdata(-row, method="min") for row in I])  # B x p
    order = np.argsort(-I.mean(0))
    r["global_spearman_mean"], r["global_spearman_p05"] = float(rho.mean()), float(np.percentile(rho, 5))
    r["global_topk_jaccard_mean"], r["global_topk_jaccard_min"] = float(jac.mean()), float(jac.min())
    r["global_top1_share"] = float(np.mean(top[:, 0] == np.bincount(top[:, 0]).argmax()))
    r["global_table"] = [{"feature": feats[j], "mean_abs_shap": float(I[:, j].mean()),
                          "share": float(I[:, j].mean() / I.mean(0).sum()),
                          "rank_median": float(np.median(ranks[:, j])),
                          "rank_min": int(ranks[:, j].min()), "rank_max": int(ranks[:, j].max()),
                          "in_topk_share": float((top == j).any(1).mean())}
                         for j in order[:12]]
    r["n_features_ever_topk"] = int(len(np.unique(top)))

    # ---- local reason codes: three most risk-increasing features per applicant
    R = np.argsort(-S, axis=2)[:, :, :3]        # B x n x 3
    M = np.zeros((B, n, p), bool)
    np.put_along_axis(M, R, True, axis=2)
    jl = np.zeros(n); t1 = np.zeros(n); rc = np.zeros(n)
    Rk = np.apply_along_axis(rankdata, 2, S)    # ranks of attributions, B x n x p
    Rk = (Rk - Rk.mean(2, keepdims=True)) / Rk.std(2, keepdims=True)
    for a, b in pairs:
        inter = (M[a] & M[b]).sum(1)
        jl += inter / (6 - inter)
        t1 += (R[a, :, 0] == R[b, :, 0])
        rc += (Rk[a] * Rk[b]).mean(1)
    jl /= len(pairs); t1 /= len(pairs); rc /= len(pairs)
    nsets = np.array([len({tuple(sorted(R[b, i])) for b in range(B)}) for i in range(n)])
    r["local_top3_jaccard_mean"], r["local_top3_jaccard_median"] = float(jl.mean()), float(np.median(jl))
    r["local_top3_jaccard_p10"] = float(np.percentile(jl, 10))
    r["local_top1_agreement_mean"] = float(t1.mean())
    r["local_rank_corr_mean"] = float(rc.mean())
    r["local_distinct_top3_sets_median"] = float(np.median(nsets))
    r["share_applicants_top1_agreement_below_0.5"] = float(np.mean(t1 < 0.5))

    # ---- prediction and decision stability
    sd = P.std(0, ddof=1)
    r["pd_sd_median"], r["pd_sd_p90"] = float(np.median(sd)), float(np.percentile(sd, 90))
    r["pd_cv_median"] = float(np.median(sd / P.mean(0)))
    thr = np.quantile(P, 1 - q, axis=1, keepdims=True)
    rej = P >= thr                               # B x n
    fr = rej.mean(0)
    r["decision_unstable_share"] = float(np.mean((fr > 0) & (fr < 1)))
    r["decision_pairwise_flip_rate"] = float(np.mean(2 * fr * (1 - fr)) * B / (B - 1))
    always = fr == 1
    r["n_always_rejected"] = int(always.sum())
    r["always_rejected_top3_jaccard_mean"] = float(jl[always].mean())
    r["always_rejected_top1_agreement_mean"] = float(t1[always].mean())
    r["always_rejected_share_top1_agreement_below_0.5"] = float(np.mean(t1[always] < 0.5))
    r["corr_pdsd_vs_jaccard"] = float(spearmanr(sd, jl).statistic)
    out["models"][m] = r
    cache[m] = dict(jl=jl, t1=t1, I=I, fr=fr, sd=sd, always=always, R=R)

# ---- paired comparison per applicant (LR vs LightGBM)
cmp = {}
for k in ("jl", "t1"):
    a, b = cache["lr"][k], cache["lgb"][k]
    d = b - a
    w = wilcoxon(b, a, zero_method="wilcox")
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    cmp[k] = {"mean_diff_lgb_minus_lr": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
              "wilcoxon_stat": float(w.statistic), "wilcoxon_p": float(w.pvalue),
              "share_lgb_less_stable": float(np.mean(d < 0)), "share_equal": float(np.mean(d == 0))}
both = cache["lr"]["always"] & cache["lgb"]["always"]
cmp["n_always_rejected_by_both"] = int(both.sum())
out["paired"] = cmp
# global agreement between the two model families (mean importance)
Ilr, Ilg = cache["lr"]["I"].mean(0), cache["lgb"]["I"].mean(0)
out["cross_model_global_spearman"] = float(spearmanr(Ilr, Ilg).statistic)
tl, tg = set(np.argsort(-Ilr)[:K]), set(np.argsort(-Ilg)[:K])
out["cross_model_topk_overlap"] = len(tl & tg)
# reason-code agreement between LR and LightGBM fitted on the same bootstrap sample
Rl, Rg = cache["lr"]["R"], cache["lgb"]["R"]
cj = []
for bb in range(B):
    inter = np.array([len(set(Rl[bb, i]) & set(Rg[bb, i])) for i in range(Rl.shape[1])])
    cj.append((inter / (6 - inter)).mean())
out["cross_model_local_top3_jaccard"] = float(np.mean(cj))
np.savez(f"results/stab_{tag}.npz", **{f"{m}_{k}": v for m in cache for k, v in cache[m].items() if k != "R"})
json.dump(out, open(f"results/stab_{tag}.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

for m in ("lr", "lgb"):
    r = out["models"][m]
    print(m, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "global_table"})
print(json.dumps(out["paired"], indent=1))
print("cross", out["cross_model_global_spearman"], out["cross_model_topk_overlap"], out["cross_model_local_top3_jaccard"])
