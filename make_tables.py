"""Write LaTeX tables and macros for Chapter 4 directly from the result files."""
import json, os, itertools
import numpy as np

R = "results"
T = "output/Tables"
os.makedirs(T, exist_ok=True)
J = lambda f: json.load(open(f"{R}/{f}"))
hc, sg = J("homecredit_ref.json"), J("german_ref.json")
f3 = lambda v: f"{v:.3f}"
f4 = lambda v: f"{v:.4f}"


def sel_lgb(L):
    p = L["best"]["lgb"]["params"]
    return f"{p['num_leaves']} leaves, min.\\ leaf {p['min_child_samples']}, $\\lambda_2={p['reg_lambda']:g}$, {p['n_estimators']} trees"


def sel_xgb(L):
    p = L["best"]["xgb"]["params"]
    return f"depth {p['max_depth']}, min.\\ child weight {p['min_child_weight']}, {p['n_estimators']} trees"


with open("output/values.tex", "w") as f:
    f.write(f"\\newcommand{{\\HCLRC}}{{{hc['best']['lr']['params']['C']:g}}}\n")
    f.write(f"\\newcommand{{\\SGCLRC}}{{{sg['best']['lr']['params']['C']:g}}}\n")
    f.write(f"\\newcommand{{\\HCLGBsel}}{{{sel_lgb(hc)}}}\n\\newcommand{{\\SGCLGBsel}}{{{sel_lgb(sg)}}}\n")
    f.write(f"\\newcommand{{\\HCXGBsel}}{{{sel_xgb(hc)}}}\n\\newcommand{{\\SGCXGBsel}}{{{sel_xgb(sg)}}}\n")

# ---------------- Table: test performance
NM = {"lr": "Logistic regression", "lgb": "LightGBM", "xgb": "XGBoost"}
rows = []
for L, name in ((hc, "Home Credit"), (sg, "South German Credit")):
    rows.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{name}}} (test $n={L['n_test']:,}$)}}\\\\".replace(",", "{,}"))
    for m in ("lr", "lgb", "xgb"):
        t, c = L["test"][m], L["test_ci"][m]
        rows.append(f"\\quad {NM[m]} & {f3(t['auc'])} [{f3(c['auc'][0])}, {f3(c['auc'][1])}] & "
                    f"{f3(t['pr_auc'])} [{f3(c['pr_auc'][0])}, {f3(c['pr_auc'][1])}] & "
                    f"{f4(t['brier'])} & {f3(t['gini'])} & {f3(t['ks'])} & {f3(t['f1'])}\\\\")
    for d, lab in (("lgb-lr", "LightGBM $-$ LR"), ("xgb-lr", "XGBoost $-$ LR")):
        dd = L["test_diff"][d]
        rows.append(f"\\quad $\\Delta$ {lab} & {dd['auc']['mean']:+.3f} [{dd['auc']['ci'][0]:+.3f}, {dd['auc']['ci'][1]:+.3f}] & "
                    f"{dd['pr_auc']['mean']:+.3f} [{dd['pr_auc']['ci'][0]:+.3f}, {dd['pr_auc']['ci'][1]:+.3f}] & "
                    f"{dd['brier']['mean']:+.4f} & & & \\\\")
    rows.append("\\midrule")
rows = rows[:-1]
open(f"{T}/tab_perf.tex", "w").write(
    "\\begin{tabular}{lllcccc}\n\\toprule\nModel & ROC-AUC [95\\% CI] & PR-AUC [95\\% CI] & Brier & Gini & KS & F1\\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------- Table: repeated CV
rows = []
for L, name, sch in ((hc, "Home Credit", "2$\\times$5"), (sg, "South German Credit", "10$\\times$5")):
    for m in ("lr", "lgb", "xgb"):
        r = L["repcv"][m]
        rows.append(f"{name if m == 'lr' else ''} & {sch if m == 'lr' else ''} & {NM[m]} & "
                    + " & ".join(f"{r[k]['mean']:.3f} ({r[k]['sd']:.3f})" for k in ("auc", "pr_auc", "ks"))
                    + f" & {r['brier']['mean']:.4f} ({r['brier']['sd']:.4f})\\\\")
    rows.append("\\midrule")
rows = rows[:-1]
open(f"{T}/tab_repcv.tex", "w").write(
    "\\begin{tabular}{llllccc}\n\\toprule\nDataset & Folds & Model & ROC-AUC & PR-AUC & KS & Brier\\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------- Table: stability summary
S = {t: J(f"stab_{t}.json") for t in ("homecredit_full", "german_full")}
spec = [("test_auc_mean", "Test ROC-AUC, mean over re-fits", f3),
        ("test_auc_sd", "Test ROC-AUC, SD over re-fits", f4),
        ("global_spearman_mean", "Global ranking: mean Spearman $\\rho$", f3),
        ("global_topk_jaccard_mean", "Global ranking: mean top-$k$ Jaccard", f3),
        ("n_features_ever_topk", "Variables ever in a top-$k$ list", str),
        ("local_top3_jaccard_mean", "Reason codes: mean $S_i$ (top-3 Jaccard)", f3),
        ("local_top1_agreement_mean", "Reason codes: mean top-1 agreement", f3),
        ("share_applicants_top1_agreement_below_0.5", "Applicants with top-1 agreement $<0.5$", lambda v: f"{100*v:.1f}\\%"),
        ("local_distinct_top3_sets_median", "Distinct top-3 sets per applicant (median)", lambda v: f"{v:.0f}"),
        ("local_rank_corr_mean", "Local attribution rank correlation", f3),
        ("pd_sd_median", "PD standard deviation (median)", f4),
        ("decision_pairwise_flip_rate", "Pairwise decision flip rate", lambda v: f"{100*v:.1f}\\%"),
        ("decision_unstable_share", "Applicants with unstable decision", lambda v: f"{100*v:.1f}\\%"),
        ("n_always_rejected", "Applicants rejected by every re-fit", str),
        ("always_rejected_top3_jaccard_mean", "\\quad their mean $S_i$", f3),
        ("always_rejected_top1_agreement_mean", "\\quad their mean top-1 agreement", f3)]
rows = []
for k, lab, fm in spec:
    vals = []
    for t in ("homecredit_full", "german_full"):
        for m in ("lr", "lgb"):
            vals.append(fm(S[t]["models"][m][k]))
    rows.append(f"{lab} & " + " & ".join(vals) + "\\\\")
hdr = ("\\begin{tabular}{lcccc}\n\\toprule\n & \\multicolumn{2}{c}{Home Credit} & "
       "\\multicolumn{2}{c}{South German Credit}\\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
       "Measure & LR & LightGBM & LR & LightGBM\\\\\n\\midrule\n")
open(f"{T}/tab_stab.tex", "w").write(hdr + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------- Table: paired tests
rows = []
for t, name in (("homecredit_full", "Home Credit"), ("german_full", "South German Credit")):
    p = S[t]["paired"]
    for k, lab in (("jl", "$S_i$ (top-3 Jaccard)"), ("t1", "Top-1 agreement")):
        d = p[k]
        pv = d["wilcoxon_p"]
        if pv < 1e-15:
            pvs = "$<10^{-15}$"
        elif pv < 1e-3:
            mant, ex = f"{pv:.1e}".split("e")
            pvs = f"${mant}\\times10^{{{int(ex)}}}$"
        else:
            pvs = f"{pv:.3f}"
        rows.append(f"{name if k == 'jl' else ''} & {lab} & {d['mean_diff_lgb_minus_lr']:+.3f} & "
                    f"[{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] & {100*d['share_lgb_less_stable']:.1f}\\% & {pvs}\\\\")
open(f"{T}/tab_paired.tex", "w").write(
    "\\begin{tabular}{llcccc}\n\\toprule\nDataset & Measure & Mean diff. & 95\\% CI & LightGBM lower & Wilcoxon $p$\\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------- Table: training size
rows = []
for t, lab in (("homecredit_5000", "5{,}000"), ("homecredit_20000", "20{,}000"), ("homecredit_full", "246{,}008")):
    if not os.path.exists(f"{R}/stab_{t}.json"):
        continue
    s = J(f"stab_{t}.json")
    for m in ("lr", "lgb"):
        r = s["models"][m]
        rows.append(f"{lab if m == 'lr' else ''} & {'LR' if m == 'lr' else 'LightGBM'} & {r['test_auc_mean']:.3f} ({r['test_auc_sd']:.3f}) & "
                    f"{r['global_spearman_mean']:.3f} & {r['global_topk_jaccard_mean']:.3f} & {r['local_top3_jaccard_mean']:.3f} & "
                    f"{r['local_top1_agreement_mean']:.3f} & {r['pd_sd_median']:.4f} & {100*r['decision_pairwise_flip_rate']:.1f}\\%\\\\")
    rows.append("\\midrule")
rows = rows[:-1]
open(f"{T}/tab_size.tex", "w").write(
    "\\begin{tabular}{llccccccc}\n\\toprule\nTraining pool & Model & ROC-AUC (SD) & Global $\\rho$ & Top-10 Jacc. & $S_i$ & Top-1 agr. & PD SD & Flip rate\\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
print("tables written")

# ---------------- Example applicant (selection rule: rejected by all re-fits of both models,
# LightGBM reason-code stability closest to the median of that group)
def example(tag, fname, k_show=5):
    D = np.load(f"{R}/boot_{tag}.npz")
    st = np.load(f"{R}/stab_{tag}.npz")
    feats = np.array(J(f"boot_{tag}.json")["features"])
    both = st["lr_always"] & st["lgb_always"]
    idx = np.where(both)[0]
    med = np.median(st["lgb_jl"][idx])
    i = idx[np.argmin(np.abs(st["lgb_jl"][idx] - med))]
    B = D["S_lr"].shape[0]
    out = {"applicant_pos": int(i), "B": B, "lr_S": float(st["lr_jl"][i]), "lgb_S": float(st["lgb_jl"][i]),
           "lr_pd_mean": float(D["P_lr"][:, i].mean()), "lgb_pd_mean": float(D["P_lgb"][:, i].mean())}
    rows = []
    for m in ("lr", "lgb"):
        S = D[f"S_{m}"][:, i, :]
        top3 = np.argsort(-S, 1)[:, :3]
        cnt3 = np.bincount(top3.ravel(), minlength=len(feats))
        cnt1 = np.bincount(top3[:, 0], minlength=len(feats))
        order = np.argsort(-cnt3)[:k_show]
        out[m] = [{"feature": feats[j], "in_top3": int(cnt3[j]), "top1": int(cnt1[j])} for j in order if cnt3[j] > 0]
        out[m + "_n_distinct_top1"] = int((cnt1 > 0).sum())
    json.dump(out, open(f"{R}/example_{tag}.json", "w"), indent=1)
    L = max(len(out["lr"]), len(out["lgb"]))
    esc = lambda s: s.replace("_", "\\_")
    for r in range(L):
        a = out["lr"][r] if r < len(out["lr"]) else None
        b = out["lgb"][r] if r < len(out["lgb"]) else None
        ca = f"\\texttt{{{esc(a['feature'])}}} & {a['in_top3']} & {a['top1']}" if a else " & & "
        cb = f"\\texttt{{{esc(b['feature'])}}} & {b['in_top3']} & {b['top1']}" if b else " & & "
        rows.append(f"{ca} & {cb}\\\\")
    open(f"{T}/{fname}", "w").write(
        "\\begin{tabular}{lcc@{\\hspace{1.2em}}lcc}\n\\toprule\n\\multicolumn{3}{c}{Logistic regression} & \\multicolumn{3}{c}{LightGBM}\\\\\n"
        "\\cmidrule(lr){1-3}\\cmidrule(lr){4-6}\nVariable & In top 3 & Top 1 & Variable & In top 3 & Top 1\\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    return out

print(example("homecredit_full", "tab_example_hc.tex"))
