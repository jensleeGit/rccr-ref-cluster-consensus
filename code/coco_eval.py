"""P14 second dataset evaluation on MS-COCO val2014 (1000-val / 1000-test protocol).

Mirrors run_p14_p20.py + extra_p14_p20.py + extra_appendices.py exactly:
  val split (first 1000 sampled images) selects RCCR (k,beta), IS tau, SN tau,
  row/col-softmax tau; test split (last 1000) is never used for selection.
Outputs p14_coco_results.json.
"""
import json
import numpy as np
from scipy.stats import binomtest

O = "/home/jens/acl2027_pos/04_experiments/outputs/"


def ranks_i2t(S, ci):
    nI = len(S)
    out = np.zeros(nI, dtype=int)
    for i in range(nI):
        order = np.argsort(-S[i], kind="stable")
        out[i] = np.where(ci[order] == i)[0][0] + 1
    return out


def summ(r):
    r1 = float((r <= 1).mean()); r5 = float((r <= 5).mean()); r10 = float((r <= 10).mean())
    return {"R@1": r1, "R@5": r5, "R@10": r10,
            "mean_recall": (r1 + r5 + r10) / 3.0, "mean_rank": float(r.mean())}


def csls(S, k=10):
    r = np.sort(S, axis=1)[:, -k:].mean(1)
    c = np.sort(S, axis=0)[-k:, :].mean(0)
    return 2 * S - r[:, None] - c[None, :]


def sinkhorn(S, tau, iters=30):
    n, m = S.shape
    row = 1.0 / n; col = 1.0 / m
    K = np.exp((S - S.max()) / tau).astype(np.float64) + 1e-300
    u = np.ones(n); v = np.ones(m)
    for _ in range(iters):
        u = row / (K @ v); v = col / (K.T @ u)
    return K * u[:, None] * v[None, :]


def lse(a, axis):
    m = a.max(axis=axis, keepdims=True)
    return m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))


def inv_softmax_i2t(S, tau):
    return S - tau * lse(S / tau, axis=0)


def rcsoft_(S, tau=0.02):
    R = np.exp((S - S.max(1, keepdims=True)) / tau); R /= R.sum(1, keepdims=True)
    C = np.exp((S - S.max(0, keepdims=True)) / tau); C /= C.sum(0, keepdims=True)
    return 0.5 * (R + C)


def rccr(base, raw, nI, k, beta):
    nC = raw.shape[1]
    G = np.sort(raw.reshape(nI, nC // 5, 5), axis=2)[:, :, -k:].mean(2)
    return base + beta * np.repeat(G, 5, axis=1)


def mcn(a_hit, b_hit):
    x = int((~a_hit & b_hit).sum()); z = int((a_hit & ~b_hit).sum())
    p = float(min(1.0, binomtest(min(x, z), x + z, 0.5).pvalue * 2)) if x + z else 1.0
    return {"b_fixed": x, "c_broken": z, "p": p}


def boot(ra, rb, n_boot=5000, seed=0):
    """image-level paired bootstrap; ra, rb are rank arrays (1-based)."""
    rng = np.random.RandomState(seed); n = len(ra)
    ha = (ra <= 1).astype(float); hb = (rb <= 1).astype(float)
    # mean recall: per-image (avg of <=1,<=5,<=10 indicators); cast before adding (bool+bool is OR)
    ma = ((ra <= 1).astype(float) + (ra <= 5).astype(float) + (ra <= 10).astype(float)) / 3.0
    mb = ((rb <= 1).astype(float) + (rb <= 5).astype(float) + (rb <= 10).astype(float)) / 3.0
    d1 = []; dm = []
    for _ in range(n_boot):
        ii = rng.randint(0, n, n)
        d1.append(hb[ii].mean() - ha[ii].mean())
        dm.append(mb[ii].mean() - ma[ii].mean())
    return {"R@1": {"mean": float(np.mean(d1)), "ci": [float(np.percentile(d1, 2.5)), float(np.percentile(d1, 97.5))]},
            "mean_recall": {"mean": float(np.mean(dm)), "ci": [float(np.percentile(dm, 2.5)), float(np.percentile(dm, 97.5))]}}


z = np.load(O + "coco_clip_feats.npz")
im = z["im"].astype(np.float32); tx = z["tx"].astype(np.float32)
ci_all = z["cap_img"].astype(int); split = z["split"].astype(int)

data = {}
for s in (0, 1):
    ii = np.where(split == s)[0]
    jj = np.where(split[ci_all] == s)[0]
    ims = im[ii]; txs = tx[jj]
    ci = np.searchsorted(ii, ci_all[jj])
    data[s] = (ims, txs, ci)
    assert len(ii) == 1000 and len(jj) == 5000 and ci.min() == 0 and ci.max() == 999

TAUS = [0.005, 0.01, 0.015, 0.02, 0.03, 0.05]
KS = [2, 3, 5]; BETAS = [0.1, 0.3, 0.5, 0.8, 1.0]
out = {"dataset": "MS-COCO val2014", "protocol": {"seed": 0, "n_val_images": 1000, "n_test_images": 1000,
                                                    "captions_per_image": 5, "encoder": "openai/clip-vit-base-patch32",
                                                    "selection": "first 1000 sampled images = val (selection), last 1000 = test"}}
res = {}
grids = {}
for s, tag in ((0, "val"), (1, "test")):
    ims, txs, ci = data[s]
    nI = len(ims); nC = len(txs)
    S = ims @ txs.T
    Sc = csls(S, 10)
    r_clip = ranks_i2t(S, ci); r_csls = ranks_i2t(Sc, ci)
    d = {"clip": summ(r_clip), "csls": summ(r_csls)}
    # row/col softmax: main tau 0.02 + val grid
    rcs_grid = {str(t): summ(ranks_i2t(rcsoft_(S, t), ci))["R@1"] for t in TAUS}
    d["rowcol_softmax_0.02"] = summ(ranks_i2t(rcsoft_(S, 0.02), ci))
    d["rowcol_softmax_valgrid_R1"] = rcs_grid
    # IS grid
    is_grid = {str(t): summ(ranks_i2t(inv_softmax_i2t(S, t), ci)) for t in TAUS}
    d["is_grid"] = is_grid
    # SN grids (raw S and on CSLS)
    sn_grid = {str(t): summ(ranks_i2t(sinkhorn(S, t), ci)) for t in TAUS}
    snc_grid = {str(t): summ(ranks_i2t(sinkhorn(Sc, t), ci)) for t in TAUS}
    d["sn_raw_grid"] = sn_grid
    d["sn_csls_grid"] = snc_grid
    # RCCR grid
    g = {}
    for k in KS:
        for b in BETAS:
            g[f"k{k}_b{b}"] = summ(ranks_i2t(rccr(Sc, S, nI, k, b), ci))["R@1"]
    d["rccr_grid_R1"] = g
    res[tag] = d
    grids[tag] = g

# ---- select on val (ties: IS/SN/rcsoft -> larger tau; RCCR -> first cell in grid order = smaller beta)
def sel_tau(grid_dict, key="R@1"):
    best_v = max(v[key] if isinstance(v, dict) else v for v in grid_dict.values())
    cands = [float(t) for t, v in grid_dict.items() if (v[key] if isinstance(v, dict) else v) == best_v]
    return max(cands)

tau_is = sel_tau(res["val"]["is_grid"])
tau_sn = sel_tau(res["val"]["sn_raw_grid"])
tau_snc = sel_tau(res["val"]["sn_csls_grid"])
tau_rcs = sel_tau(res["val"]["rowcol_softmax_valgrid_R1"])
val_g = res["val"]["rccr_grid_R1"]
best_cell = max(val_g, key=val_g.get)  # first max in insertion order (matches run_p14_p20.py)
k_sel = int(best_cell.split("_")[0][1:]); b_sel = float(best_cell.split("_")[1][1:])
print("selected on COCO val:", "k", k_sel, "beta", b_sel, "tau_is", tau_is, "tau_sn", tau_sn,
      "tau_snc", tau_snc, "tau_rcs", tau_rcs, flush=True)

# ---- test evaluation with validation-selected hyperparameters
ims, txs, ci = data[1]
nI = len(ims); S = ims @ txs.T
Sc = csls(S, 10)
methods = {
    "clip": S,
    "csls": Sc,
    "rowcol_softmax": rcsoft_(S, tau_rcs),
    "rowcol_softmax_0.02": rcsoft_(S, 0.02),
    "is": inv_softmax_i2t(S, tau_is),
    "sn_raw": sinkhorn(S, tau_sn),
    "sn_csls": sinkhorn(Sc, tau_snc),
    "sn_raw_0.02": sinkhorn(S, 0.02),
    "rccr": rccr(Sc, S, nI, k_sel, b_sel),
}
ranks = {k: ranks_i2t(M, ci) for k, M in methods.items()}
test_res = {k: summ(r) for k, r in ranks.items()}
test_res["rccr_flickr_settings_k5_b0.8"] = summ(ranks_i2t(rccr(Sc, S, nI, 5, 0.8), ci))

# significance on test (5000 resamples, seed 0)
hit = lambda k: (ranks[k] <= 1)
sig = {
    "rccr_vs_csls": {"bootstrap": boot(ranks["csls"], ranks["rccr"]), "mcnemar": mcn(hit("csls"), hit("rccr"))},
    "rccr_vs_clip": {"bootstrap": boot(ranks["clip"], ranks["rccr"]), "mcnemar": mcn(hit("clip"), hit("rccr"))},
    "sn_raw_vs_csls": {"bootstrap": boot(ranks["csls"], ranks["sn_raw"]), "mcnemar": mcn(hit("csls"), hit("sn_raw"))},
    "rccr_vs_sn_raw": {"bootstrap": boot(ranks["sn_raw"], ranks["rccr"]), "mcnemar": mcn(hit("sn_raw"), hit("rccr"))},
}
# fix/break decomposition RCCR vs CSLS
r_c = ranks["csls"]; r_r = ranks["rccr"]
fix = np.where((r_c > 1) & (r_r <= 1))[0]; brk = np.where((r_c <= 1) & (r_r > 1))[0]
fixbrk = {"n_fix": int(len(fix)), "n_break": int(len(brk)),
          "median_old_rank_fixed": float(np.median(r_c[fix])) if len(fix) else None,
          "max_old_rank_fixed": int(r_c[fix].max()) if len(fix) else None,
          "hist_old_rank_fixed": {str(k): int((r_c[fix] == k).sum()) for k in range(2, 11)}}

# half-query stress test (500 queries, seeds 0/1, same recipe as Flickr run3)
sq = ims @ txs.T
G5 = np.repeat(np.sort(S.reshape(nI, sz := len(txs) // 5, 5), axis=2)[:, :, -k_sel:].mean(2), 5, axis=1)
half = {}
for seed in (0, 1):
    rng = np.random.RandomState(seed); rows = np.sort(rng.choice(nI, 500, replace=False))
    def acc_rows(M):
        r = np.array([np.where(ci[np.argsort(-M[k], kind="stable")] == i)[0][0] + 1 for k, i in enumerate(rows)])
        return {"R@1": float((r <= 1).mean()), "R@5": float((r <= 5).mean()), "R@10": float((r <= 10).mean())}
    half[str(seed)] = {
        "clip": acc_rows(sq[rows]), "csls": acc_rows(csls(sq, 10)[rows]),
        "rccr": acc_rows((csls(sq, 10) + b_sel * G5)[rows]),
        "is": acc_rows(inv_softmax_i2t(sq, tau_is)[rows]),
        "sn_csls_0.02": acc_rows(sinkhorn(csls(sq, 10)[rows], 0.02)),
        "sn_raw": acc_rows(sinkhorn(sq[rows], tau_sn)),
    }

out.update({
    "selected": {"k": k_sel, "beta": b_sel, "tau_is": tau_is, "tau_sn": tau_sn, "tau_snc": tau_snc,
                 "tau_rcs": tau_rcs, "rccr_cell": best_cell,
                 "rccr_grid_val_R1": val_g, "rccr_grid_test_R1": grids["test"]},
    "val": res["val"], "test": test_res, "significance": sig, "fix_break_rccr_vs_csls": fixbrk,
    "half_query": half,
    "criteria": {"rccr_vs_csls_R1_delta": test_res["rccr"]["R@1"] - test_res["csls"]["R@1"],
                 "rccr_vs_csls_ci": sig["rccr_vs_csls"]["bootstrap"]["R@1"]["ci"],
                 "ci_excludes_zero_positive": bool(sig["rccr_vs_csls"]["bootstrap"]["R@1"]["ci"][0] > 0)},
})
json.dump(out, open(O + "p14_coco_results.json", "w"), indent=1)
for k, v in out["test"].items():
    if isinstance(v, dict) and "R@1" in v:
        print(f"{k:22s} R@1 {v['R@1']*100:.2f} R@5 {v['R@5']*100:.2f} R@10 {v['R@10']*100:.2f} mR {v['mean_recall']*100:.2f}")
print("sig rccr_vs_csls", out["significance"]["rccr_vs_csls"])
print("fixbrk", out["fix_break_rccr_vs_csls"])
print("selected:", k_sel, b_sel, tau_is, tau_sn, tau_snc, tau_rcs)
