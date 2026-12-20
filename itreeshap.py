"""Exact interventional TreeSHAP for LightGBM models, including categorical splits.

shap.TreeExplainer refuses interventional explanations for LightGBM models with
categorical splits, so this module computes them directly from the tree dump.

For a background sample z, the interventional SHAP value of x is the Shapley value
of the game v(S) = f(x_S, z_notS) ("baseline Shapley"); the interventional value
with respect to a background set is its average over the set. A leaf of a tree
contributes its value to f(x_S, z_notS) only if, for every feature on its path,
the source chosen for that feature satisfies the feature's split conditions. Let
A be the path features satisfied by x only and B those satisfied by z only (a
feature satisfied by neither makes the leaf unreachable for every S). The leaf is
then a unanimity-type game, and its Shapley values have the closed form

    j in A:  +v * (|A|-1)! |B|! / (|A|+|B|)!
    j in B:  -v * |A|! (|B|-1)! / (|A|+|B|)!

Summing over leaves and trees and averaging over the background gives the exact
interventional values. Split decisions follow LightGBM's own rules for missing
values and categories; check_paths() verifies them against pred_leaf.
"""
from math import factorial

import numpy as np


def encode(model, X):
    """Numeric matrix in LightGBM's internal coding (categories -> training codes)."""
    booster = model.booster_ if hasattr(model, "booster_") else model
    cats = booster.pandas_categorical or []
    M = np.empty(X.shape, float)
    ci = 0
    for j, c in enumerate(X.columns):
        col = X[c]
        if str(col.dtype) == "category":
            codes = col.cat.set_categories(cats[ci]).cat.codes.to_numpy().astype(float)
            codes[codes < 0] = np.nan
            M[:, j] = codes
            ci += 1
        else:
            M[:, j] = col.to_numpy(float)
    return M


def _go_left(node, v):
    mt, dl = node.get("missing_type", "None"), bool(node["default_left"])
    isn = np.isnan(v)
    if node["decision_type"] == "<=":
        w = v if mt == "NaN" else np.where(isn, 0.0, v)
        if mt == "Zero":
            miss = np.abs(w) <= 1e-35
        elif mt == "NaN":
            miss = isn
        else:
            miss = np.zeros(len(v), bool)
        return np.where(miss, dl, w <= node["threshold"])
    cats = np.array([int(t) for t in str(node["threshold"]).split("||")])
    iv = np.where(isn, 0, np.nan_to_num(v, nan=0.0)).astype(np.int64)
    left = np.isin(iv, cats) & (iv >= 0)
    if mt == "NaN":
        left &= ~isn
    return left


def _leaves(tree):
    """List of (leaf_value, leaf_index, [(node, went_left), ...])."""
    out, stack = [], [(tree["tree_structure"], [])]
    while stack:
        nd, path = stack.pop()
        if "leaf_value" in nd:
            out.append((nd["leaf_value"], nd.get("leaf_index", 0), path))
        else:
            stack.append((nd["left_child"], path + [(nd, True)]))
            stack.append((nd["right_child"], path + [(nd, False)]))
    return out


def _popcount(a):
    a = a.astype(np.int64)
    c = np.zeros(a.shape, np.int64)
    while np.any(a):
        c += a & 1
        a = a >> 1
    return c


def interventional_shap(model, X, Z):
    """n x p interventional SHAP values (raw / log-odds scale) of X w.r.t. background Z."""
    booster = model.booster_ if hasattr(model, "booster_") else model
    dump = booster.dump_model()
    MX, MZ = encode(model, X), encode(model, Z)
    n, p = MX.shape
    m = len(MZ)
    phi = np.zeros((n, p))
    fact = np.array([factorial(k) for k in range(64)], float)
    for tree in dump["tree_info"]:
        cache = {}
        for v, _, path in _leaves(tree):
            if not path:
                continue
            feats = sorted({nd["split_feature"] for nd, _ in path})
            d = len(feats)
            bitx = np.zeros(n, np.int64)
            bitz = np.zeros(m, np.int64)
            for t, f in enumerate(feats):
                okx = np.ones(n, bool)
                okz = np.ones(m, bool)
                for nd, went_left in path:
                    if nd["split_feature"] != f:
                        continue
                    k = id(nd)
                    if k not in cache:
                        cache[k] = (_go_left(nd, MX[:, f]), _go_left(nd, MZ[:, f]))
                    gx, gz = cache[k]
                    okx &= gx == went_left
                    okz &= gz == went_left
                bitx |= okx.astype(np.int64) << t
                bitz |= okz.astype(np.int64) << t
            full = (1 << d) - 1
            ux, inv = np.unique(bitx, return_inverse=True)
            uz, cnt = np.unique(bitz, return_counts=True)
            valid = (ux[:, None] | uz[None, :]) == full
            A = ux[:, None] & ~uz[None, :] & full
            Bm = uz[None, :] & ~ux[:, None] & full
            a, b = _popcount(A), _popcount(Bm)
            tot = fact[a + b]
            wA = np.where(valid & (a > 0), v * fact[np.maximum(a - 1, 0)] * fact[b] / tot, 0.0) * cnt
            wB = np.where(valid & (b > 0), -v * fact[a] * fact[np.maximum(b - 1, 0)] / tot, 0.0) * cnt
            for t, f in enumerate(feats):
                c = (wA * ((A >> t) & 1)).sum(1) + (wB * ((Bm >> t) & 1)).sum(1)
                phi[:, f] += c[inv] / m
    return phi


def check_paths(model, X):
    """Share of rows whose leaf, followed with _go_left, equals LightGBM's pred_leaf."""
    booster = model.booster_ if hasattr(model, "booster_") else model
    dump = booster.dump_model()
    MX = encode(model, X)
    pl = booster.predict(X, pred_leaf=True)
    ok = np.ones(len(MX), bool)
    for ti, tree in enumerate(dump["tree_info"]):
        reach = np.full(len(MX), -1)
        for _, li, path in _leaves(tree):
            r = np.ones(len(MX), bool)
            for nd, went_left in path:
                r &= _go_left(nd, MX[:, nd["split_feature"]]) == went_left
            reach[r] = li
        ok &= reach == pl[:, ti]
    return float(ok.mean())
