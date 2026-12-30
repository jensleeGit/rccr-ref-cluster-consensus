"""Evaluate P14 method family on BLIP-ITM-base ITC features (Flickr30K val/test)."""
import json, numpy as np
from scipy.stats import binomtest

O = "/home/jens/acl2027_pos/04_experiments/outputs/"
KS = [2, 3, 5]
BETAS = [0.1, 0.3, 0.5, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0]
TS = [3, 5, 10, 20]
BETAS_S = [0.3, 0.5, 0.8, 1.0, 1.5]
TAUS = [0.005, 0.01, 0.015, 0.02, 0.03, 0.05]

def ranks_i2t(S, ci):
    out = np.zeros(len(S), dtype=int)
    for i in range(len(S)):
        order = np.argsort(-S[i], kind="stable")
        out[i] = np.where(ci[order] == i)[0][0] + 1
    return out

def summ(r):
    r1 = float((r <= 1).mean()); r5 = float((r <= 5).mean()); r10 = float((r <= 10).mean())
    return {"R@1": r1, "R@5": r5, "R@10": r10, "mean_recall": (r1 + r5 + r10) / 3.0}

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

def Gmat(raw, nI, k):
    nC = raw.shape[1]
    G = np.sort(raw.reshape(nI, nC // 5, 5), axis=2)[:, :, -k:].mean(2)
    return np.repeat(G, 5, axis=1)

def rccr_global(Sc, S, nI, k, beta):
    return Sc + beta * Gmat(S, nI, k)

def rccr_shortlist(Sc, S, nI, k, T, beta):
    G = Gmat(S, nI, k); out = Sc.copy()
    idx = np.argsort(-Sc, axis=1)[:, :T]
    rows = np.arange(nI)[:, None]
    out[rows, idx] += beta * G[rows, idx]
    return out

def mcn(a, b):
    x = int((~a & b).sum()); z = int((a & ~b).sum())
    p = float(min(1.0, binomtest(min(x, z), x + z, 0.5).pvalue * 2)) if x + z else 1.0
    return {"fixed": x, "broken": z, "p": p}

def boot(ra, rb, n_boot=5000, seed=0):
    rng = np.random.RandomState(seed); n = len(ra)
    d1 = (rb <= 1).astype(float) - (ra <= 1).astype(float)
    ma = ((ra <= 1).astype(float) + (ra <= 5).astype(float) + (ra <= 10).astype(float)) / 3
    mb = ((rb <= 1).astype(float) + (rb <= 5).astype(float) + (rb <= 10).astype(float)) / 3
    dm = mb - ma
    o1 = np.empty(n_boot); om = np.empty(n_boot)
    for b in range(n_boot):
        ii = rng.randint(0, n, n)
        o1[b] = d1[ii].mean(); om[b] = dm[ii].mean()
    return {"r1_mean": float(o1.mean()), "r1_ci": [float(np.percentile(o1, 2.5)), float(np.percentile(o1, 97.5))],
            "mr_mean": float(om.mean()), "mr_ci": [float(np.percentile(om, 2.5)), float(np.percentile(om, 97.5))]}

res = {}
for split, f in [("val", "flickr_blipitm_val_feats.npz"), ("test", "flickr_blipitm_test_feats.npz")]:
    z = np.load(O + f)
    im = z["im"].astype(np.float32); tx = z["tx"].astype(np.float32); ci = z["cap_img"].astype(int)
    nI = len(im); S = im @ tx.T
    base_clip = summ(ranks_i2t(S, ci))
    Sc = csls(S, 10)
    base_csls = summ(ranks_i2t(Sc, ci))
    r = {"base": {"itc": base_clip, "csls": base_csls}, "global_grid": {}, "is_grid": {}, "sn_grid": {}}
    for k in KS:
        r["global_grid"][str(k)] = {str(b): summ(ranks_i2t(rccr_global(Sc, S, nI, k, b), ci))["R@1"] for b in BETAS}
    for tau in TAUS:
        r["is_grid"][str(tau)] = summ(ranks_i2t(inv_softmax_i2t(S, tau), ci))["R@1"]
        r["sn_grid"][str(tau)] = summ(ranks_i2t(sinkhorn(S, tau), ci))["R@1"]
    # shortlist
    r["shortlist_grid"] = {}
    for T in TS:
        r["shortlist_grid"][str(T)] = {}
        for k in KS:
            for b in BETAS_S:
                r["shortlist_grid"][str(T)][f"k{k}_b{b}"] = summ(ranks_i2t(rccr_shortlist(Sc, S, nI, k, T, b), ci))["R@1"]
    res[split] = r
    print(split, "itc", base_clip, "csls", base_csls, flush=True)

# selection
vg = res["val"]["global_grid"]
bc = None
for k in KS:
    for b in BETAS:
        v = vg[str(k)][str(b)]
        if bc is None or v > bc[0] or (v == bc[0] and b < bc[2]):
            bc = (v, k, b)
_, ksel, bsel = bc
vg_t = res["test"]["global_grid"]
sel = {"k": ksel, "beta": bsel, "val_R1": bc[0], "test_R1": vg_t[str(ksel)][str(bsel)]}
print("GLOBAL SELECTED", sel, flush=True)

sg = res["val"]["shortlist_grid"]
cells = [(sg[str(T)][key], T, key) for T in TS for key in sg[str(T)]]
cells.sort(key=lambda x: (-x[0], x[1], x[2]))
best = cells[0]; Tsel = best[1]; ck = best[2]
ks = int(ck.split("_b")[0][1:]); bs = float(ck.split("_b")[1])
selS = {"T": Tsel, "k": ks, "beta": bs, "val_R1": best[0],
        "test_R1": res["test"]["shortlist_grid"][str(Tsel)][ck]}
print("SHORTLIST SELECTED", selS, flush=True)

# full metrics at selected
zt = np.load(O + "flickr_blipitm_test_feats.npz")
im_t = zt["im"].astype(np.float32); tx_t = zt["tx"].astype(np.float32); ci_t = zt["cap_img"].astype(int)
S_t = im_t @ tx_t.T; Sc_t = csls(S_t, 10)
r_itc = ranks_i2t(S_t, ci_t); r_csls = ranks_i2t(Sc_t, ci_t)
M = rccr_global(Sc_t, S_t, len(im_t), ksel, bsel)
r_rccr = ranks_i2t(M, ci_t)
M2 = rccr_shortlist(Sc_t, S_t, len(im_t), ks, Tsel, bs)
r_rccr_s = ranks_i2t(M2, ci_t)
# IS/SN selected on val
is_tau = max(res["val"]["is_grid"], key=res["val"]["is_grid"].get)
sn_tau = max(res["val"]["sn_grid"], key=res["val"]["sn_grid"].get)
r_is = ranks_i2t(inv_softmax_i2t(S_t, float(is_tau)), ci_t)
r_sn = ranks_i2t(sinkhorn(S_t, float(sn_tau)), ci_t)

out = {
    "model": "Salesforce/blip-itm-base-coco (ITC features, 256-d)",
    "baselines": {"itc": summ(r_itc), "csls_k10": summ(r_csls),
                  "inv_softmax_tau" + is_tau: summ(r_is),
                  "sinkhorn_tau" + sn_tau: summ(r_sn)},
    "rccr_selected": {"k": ksel, "beta": bsel, "val_R1": bc[0], "metrics": summ(r_rccr),
                      "vs_csls": {"bootstrap": boot(r_csls, r_rccr), "mcnemar": mcn(r_csls <= 1, r_rccr <= 1)}},
    "rccr_shortlist_selected": {"T": Tsel, "k": ks, "beta": bs, "val_R1": best[0], "metrics": summ(r_rccr_s),
                                 "vs_csls": {"bootstrap": boot(r_csls, r_rccr_s), "mcnemar": mcn(r_csls <= 1, r_rccr_s <= 1)}},
    "grids": {"val_global": vg, "test_global": vg_t, "val_shortlist": sg},
    "val_is_grid": res["val"]["is_grid"], "val_sn_grid": res["val"]["sn_grid"],
}
json.dump(out, open(O + "p14_blip_results.json", "w"), indent=1)
print("RESULTS")
for k, v in out["baselines"].items():
    print(" ", k, v)
print("  RCCR", out["rccr_selected"]["metrics"])
print("  RCCR-S", out["rccr_shortlist_selected"]["metrics"])
print("SAVED", flush=True)
