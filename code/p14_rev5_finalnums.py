"""Final numbers bundle for the paper (B32 test, extended cells, shortlist T=5 bootstrap)."""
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


def boot_all(ra, rb, n_boot=5000, seed=0):
    """bootstrap the difference for R@1, R@5, R@10, mean recall."""
    rng = np.random.RandomState(0)
    n = len(ra)
    keys = ["R@1", "R@5", "R@10", "mean_recall"]
    d = {}
    for nm, th in zip(keys[:3], (1, 5, 10)):
        d[nm] = ((rb <= th).astype(float) - (ra <= th).astype(float))
    d["mean_recall"] = (d["R@1"] + d["R@5"] + d["R@10"]) / 3.0
    ci = {}
    for nm in keys:
        bs = np.empty(n_boot)
        rs = np.random.RandomState(seed)
        for b in range(n_boot):
            ii = rs.randint(0, n, n)
            bs[b] = d[nm][ii].mean()
        ci[nm] = {"mean": float(bs.mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    return ci


def mcn(a_hit, b_hit):
    x = int((~a_hit & b_hit).sum()); z = int((a_hit & ~b_hit).sum())
    p = float(min(1.0, binomtest(min(x, z), x + z, 0.5).pvalue * 2)) if x + z else 1.0
    return {"b_fixed": x, "c_broken": z, "p": p}


out = {}
z = np.load(O + "flickr_clip_feats.npz")
im = z["im"].astype(np.float32); tx = z["tx"].astype(np.float32); ci = z["cap_img"].astype(int)
nI = len(im); S = im @ tx.T; Sc = csls(S, 10)
r_csls = ranks_i2t(Sc, ci)
out["b32_test_grid_full"] = {}
for b in [1.2, 1.5, 1.8, 2.0, 2.5, 3.0]:
    out["b32_test_grid_full"][str(b)] = summ(ranks_i2t(rccr(Sc, S, nI, 5, b), ci))
out["b32_beta25_boot"] = boot_all(r_csls, ranks_i2t(rccr(Sc, S, nI, 5, 2.5), ci))
out["b32_beta25_vs_clip_boot"] = boot_all(ranks_i2t(S, ci), ranks_i2t(rccr(Sc, S, nI, 5, 2.5), ci))
# shortlist T=5 beta=2.5
r_sh = ranks_i2t(rccr_shortlist(Sc, S, nI, 5, 5, 2.5), ci)
out["b32_shortT5_metrics"] = summ(r_sh)
out["b32_shortT5_vs_csls"] = {"boot": boot_all(r_csls, r_sh), "mcnemar": mcn(r_csls <= 1, r_sh <= 1),
                              "fix": int(((r_csls > 1) & (r_sh <= 1)).sum()), "break": int(((r_csls <= 1) & (r_sh > 1)).sum())}
print(json.dumps(out, indent=1))
with open(O + "p14_rev5_finalnums.json", "w") as f:
    json.dump(out, f, indent=1)
