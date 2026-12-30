"""COCO: extended-beta selected RCCR (k=5, beta=1.2) vs CLIP / Sinkhorn, 1000-resample image-level bootstrap."""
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


def rccr(base, raw, nI, k, beta):
    nC = raw.shape[1]
    G = np.sort(raw.reshape(nI, nC // 5, 5), axis=2)[:, :, -k:].mean(2)
    return base + beta * np.repeat(G, 5, axis=1)


def mcn(a_hit, b_hit):
    x = int((~a_hit & b_hit).sum()); z = int((a_hit & ~b_hit).sum())
    p = float(min(1.0, binomtest(min(x, z), x + z, 0.5).pvalue * 2)) if x + z else 1.0
    return {"b_fixed": x, "c_broken": z, "p": p}


def boot(ra, rb, n_boot=1000, seed=0, cuts=(1, 5, 10)):
    rng = np.random.RandomState(seed)
    n = len(ra)
    out = {}
    for c in cuts:
        ha = (ra <= c).astype(float); hb = (rb <= c).astype(float)
        d = np.empty(n_boot)
        for b in range(n_boot):
            ii = rng.randint(0, n, n)
            d[b] = hb[ii].mean() - ha[ii].mean()
        out["R@%d" % c] = {"mean": float(d.mean()), "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    # mean recall
    ma = ((ra <= 1).astype(float) + (ra <= 5).astype(float) + (ra <= 10).astype(float)) / 3.0
    mb = ((rb <= 1).astype(float) + (rb <= 5).astype(float) + (rb <= 10).astype(float)) / 3.0
    d = np.empty(n_boot)
    for b in range(n_boot):
        ii = rng.randint(0, n, n)
        d[b] = mb[ii].mean() - ma[ii].mean()
    out["mean_recall"] = {"mean": float(d.mean()), "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    return out


z = np.load(O + "coco_clip_feats.npz")
im = z["im"].astype(np.float32); tx = z["tx"].astype(np.float32)
cia = z["cap_img"].astype(int); sp = z["split"].astype(int)
ii = np.where(sp == 1)[0]; jj = np.where(sp[cia] == 1)[0]
imt, txt, cit = im[ii], tx[jj], np.searchsorted(ii, cia[jj])
S = imt @ txt.T
Sc = csls(S, 10)
SN = sinkhorn(S.astype(np.float64), 0.01)
r_clip = ranks_i2t(S, cit)
r_csls = ranks_i2t(Sc, cit)
r_sn = ranks_i2t(SN, cit)
r_ext = ranks_i2t(rccr(Sc, S, 1000, 5, 1.2), cit)
r_sh = None

out = {"clip": summ(r_clip), "csls": summ(r_csls), "sn": summ(r_sn), "ext": summ(r_ext),
       "ext_vs_clip": {"boot": boot(r_clip, r_ext), "mcnemar": mcn(r_clip <= 1, r_ext <= 1)},
       "ext_vs_sn": {"boot": boot(r_sn, r_ext), "mcnemar": mcn(r_sn <= 1, r_ext <= 1)},
       "ext_vs_csls": {"boot": boot(r_csls, r_ext), "mcnemar": mcn(r_csls <= 1, r_ext <= 1)},
       "sn_vs_csls": {"boot": boot(r_csls, r_sn), "mcnemar": mcn(r_csls <= 1, r_sn <= 1)}}
with open(O + "p14_rev5_coco_ext.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1))
