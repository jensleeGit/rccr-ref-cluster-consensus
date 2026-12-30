"""Extra stats for the paper tables at the newly selected settings."""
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


def ranks_t2i(St, ci):
    nC = St.shape[0]
    out = np.zeros(nC, dtype=int)
    for j in range(nC):
        order = np.argsort(-St[j], kind="stable")
        out[j] = np.where(order == ci[j])[0][0] + 1
    return out


def summ(r):
    r1 = float((r <= 1).mean()); r5 = float((r <= 5).mean()); r10 = float((r <= 10).mean())
    return {"R@1": r1, "R@5": r5, "R@10": r10, "mean_recall": (r1 + r5 + r10) / 3.0}


def csls(S, k=10):
    r = np.sort(S, axis=1)[:, -k:].mean(1)
    c = np.sort(S, axis=0)[-k:, :].mean(0)
    return 2 * S - r[:, None] - c[None, :]


def Gmat_i2t(raw, nI, k):
    nC = raw.shape[1]
    G = np.sort(raw.reshape(nI, nC // 5, 5), axis=2)[:, :, -k:].mean(2)
    return np.repeat(G, 5, axis=1)


def rccr(Sc, S, nI, k, beta):
    return Sc + beta * Gmat_i2t(S, nI, k)


def rccr_shortlist(Sc, S, nI, k, T, beta):
    G = Gmat_i2t(S, nI, k)
    out = Sc.copy()
    idx = np.argsort(-Sc, axis=1)[:, :T]
    rows = np.arange(nI)[:, None]
    out[rows, idx] += beta * G[rows, idx]
    return out


def boot_i2t(ra, rb, n_boot=5000, seed=0):
    rng = np.random.RandomState(seed)
    n = len(ra)
    dt1 = (rb <= 1).astype(float) - (ra <= 1).astype(float)
    ma = ((ra <= 1).astype(float) + (ra <= 5).astype(float) + (ra <= 10).astype(float)) / 3
    mb = ((rb <= 1).astype(float) + (rb <= 5).astype(float) + (rb <= 10).astype(float)) / 3
    dm = mb - ma
    d1 = np.empty(n_boot); dmr = np.empty(n_boot)
    for b in range(n_boot):
        ii = rng.randint(0, n, n)
        d1[b] = dt1[ii].mean(); dmr[b] = dm[ii].mean()
    return {"r1_mean": float(d1.mean()), "r1_ci": [float(np.percentile(d1, 2.5)), float(np.percentile(d1, 97.5))],
            "mr_mean": float(dmr.mean()), "mr_ci": [float(np.percentile(dmr, 2.5)), float(np.percentile(dmr, 97.5))]}


def mcn(a_hit, b_hit):
    x = int((~a_hit & b_hit).sum()); z = int((a_hit & ~b_hit).sum())
    p = float(min(1.0, binomtest(min(x, z), x + z, 0.5).pvalue * 2)) if x + z else 1.0
    return {"b_fixed": x, "c_broken": z, "p": p}


def load_i2t(f):
    z = np.load(O + f)
    return z["im"].astype(np.float32), z["tx"].astype(np.float32), z["cap_img"].astype(int)


def load_coco_split(s):
    z = np.load(O + "coco_clip_feats.npz")
    im = z["im"].astype(np.float32); tx = z["tx"].astype(np.float32)
    cia = z["cap_img"].astype(int); sp = z["split"].astype(int)
    ii = np.where(sp == s)[0]; jj = np.where(sp[cia] == s)[0]
    return im[ii], tx[jj], np.searchsorted(ii, cia[jj])


def decomp(r_csls, r_new):
    fixed = np.where((r_csls > 1) & (r_new <= 1))[0]
    old = r_csls[fixed]
    return {"n_fixed": int(len(fixed)), "n_broken": int(((r_csls <= 1) & (r_new > 1)).sum()),
            "ranks": {int(k): int((old == k).sum()) for k in sorted(set(old.tolist()))},
            "median": float(np.median(old)) if len(old) else None, "max": int(old.max()) if len(old) else None,
            "fixed_ids": [int(x) for x in fixed[:20]]}


out = {}
# COCO shortlist T=5 k=5 beta=1.2 significance
imv, txv, civ = load_coco_split(0); imt, txt, cit = load_coco_split(1)
nI = len(imt); S = imt @ txt.T; Sc = csls(S, 10)
r_csls = ranks_i2t(Sc, cit)
r_s = ranks_i2t(rccr_shortlist(Sc, S, nI, 5, 5, 1.2), cit)
out["coco"] = {}
out["coco_shortlist_T5"] = {"metrics": summ(r_s), "vs_csls": {"bootstrap": boot_i2t(r_csls, r_s),
                                                             "mcnemar": mcn(r_csls <= 1, r_s <= 1)},
                            "decomp": decomp(r_csls, r_s)}
print("COCO shortlist T5:", out["coco_shortlist_T5"], flush=True)

# Extended-selected decomp for all three
for name, vf, tf in (("flickr_b32", "flickr_clip_val_feats.npz", "flickr_clip_feats.npz"),
                     ("flickr_l14", "flickr_L14_val_feats.npz", "flickr_L14_test_feats.npz")):
    imt, txt, cit = load_i2t(tf)
    S = imt @ txt.T; Sc = csls(S, 10); nI = len(imt)
    r_csls = ranks_i2t(Sc, cit)
    # selected from rev5: b32 k5 b2.5 ; l14 k5 b1.0
    kb = (5, 2.5) if name == "flickr_b32" else (5, 1.0)
    r_new = ranks_i2t(rccr(Sc, S, nI, kb[0], kb[1]), cit)
    out[name] = {"decomp_global": decomp(r_csls, r_new)}
    r_sh = ranks_i2t(rccr_shortlist(Sc, S, nI, 5, 5, kb[1]), cit)
    out[name]["decomp_shortlist_T5"] = decomp(r_csls, r_sh)
    print(name, out[name], flush=True)

imv, txv, civ = load_coco_split(0); imt, txt, cit = load_coco_split(1)
S = imt @ txt.T; Sc = csls(S, 10); nI = len(imt)
r_csls = ranks_i2t(Sc, cit)
r_new = ranks_i2t(rccr(Sc, S, nI, 5, 1.2), cit)
out["coco"]["decomp_global"] = decomp(r_csls, r_new)
print("coco extended decomp:", out["coco"]["decomp_global"], flush=True)

with open(O + "p14_rev5_stats.json", "w") as f:
    json.dump(out, f, indent=1)
print("saved")
