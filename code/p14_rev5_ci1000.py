"""Confidence intervals at the protocol used in the paper: 1,000 image-level resamples, seed 0."""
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


def rccr_shortlist(Sc, S, nI, k, T, beta):
    G = Gmat_i2t(S, nI, k)
    out = Sc.copy()
    idx = np.argsort(-Sc, axis=1)[:, :T]
    rows = np.arange(nI)[:, None]
    out[rows, idx] += beta * G[rows, idx]
    return out


def boot_i2t(ra, rb, n_boot=1000, seed=0):
    rng = np.random.RandomState(seed)
    n = len(ra)
    out = {}
    for nm, th in (("R@1", 1), ("R@5", 5), ("R@10", 10)):
        d = (rb <= th).astype(float) - (ra <= th).astype(float)
        bs = np.empty(n_boot)
        for b in range(n_boot):
            ii = rng.randint(0, n, n)
            bs[b] = d[ii].mean()
        out[nm] = {"mean": float(bs.mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    dm = (((rb <= 1).astype(float) + (rb <= 5).astype(float) + (rb <= 10).astype(float)) / 3
          - ((ra <= 1).astype(float) + (ra <= 5).astype(float) + (ra <= 10).astype(float)) / 3)
    bs = np.empty(n_boot)
    for b in range(n_boot):
        ii = rng.randint(0, n, n)
        bs[b] = dm[ii].mean()
    out["mean_recall"] = {"mean": float(bs.mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    return out


def boot_t2i(ra, rb, ci, n_boot=1000, seed=0):
    rng = np.random.RandomState(seed)
    nI = int(ci.max()) + 1
    groups = [np.where(ci == i)[0] for i in range(nI)]
    out = {}
    for nm, th in (("R@1", 1), ("R@5", 5), ("R@10", 10)):
        d = (rb <= th).astype(float) - (ra <= th).astype(float)
        bs = np.empty(n_boot)
        for b in range(n_boot):
            ii = rng.randint(0, nI, nI)
            idx = np.concatenate([groups[i] for i in ii])
            bs[b] = d[idx].mean()
        out[nm] = {"mean": float(bs.mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    dm = (((rb <= 1).astype(float) + (rb <= 5).astype(float) + (rb <= 10).astype(float)) / 3
          - ((ra <= 1).astype(float) + (ra <= 5).astype(float) + (ra <= 10).astype(float)) / 3)
    bs = np.empty(n_boot)
    for b in range(n_boot):
        ii = rng.randint(0, nI, nI)
        idx = np.concatenate([groups[i] for i in ii])
        bs[b] = dm[idx].mean()
    out["mean_recall"] = {"mean": float(bs.mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    return out


def mcn(a_hit, b_hit):
    x = int((~a_hit & b_hit).sum()); z = int((a_hit & ~b_hit).sum())
    p = float(min(1.0, binomtest(min(x, z), x + z, 0.5).pvalue * 2)) if x + z else 1.0
    return {"b_fixed": x, "c_broken": z, "p": p}


def load_i2t(f):
    z = np.load(O + f)
    return z["im"].astype(np.float32), z["tx"].astype(np.float32), z["cap_img"].astype(int)


def load_coco(s):
    z = np.load(O + "coco_clip_feats.npz")
    im = z["im"].astype(np.float32); tx = z["tx"].astype(np.float32)
    cia = z["cap_img"].astype(int); sp = z["split"].astype(int)
    ii = np.where(sp == s)[0]; jj = np.where(sp[cia] == s)[0]
    return im[ii], tx[jj], np.searchsorted(ii, cia[jj])


out = {}
# --- Flickr B/32 & L14 main extended cells + shortlist T=5
for name, tf, kb in (("flickr_b32", "flickr_clip_feats.npz", (5, 2.5)), ("flickr_l14", "flickr_L14_test_feats.npz", (5, 1.0))):
    im, tx, ci = load_i2t(tf); nI = len(im); S = im @ tx.T; Sc = csls(S, 10)
    r_c = ranks_i2t(Sc, ci)
    r_e = ranks_i2t(Sc + kb[1] * Gmat_i2t(S, nI, kb[0]), ci)
    r_s = ranks_i2t(rccr_shortlist(Sc, S, nI, kb[0], 5, kb[1]), ci)
    out[name] = {
        "ext_metrics": summ(r_e), "ext_vs_csls": boot_i2t(r_c, r_e), "ext_mcn": mcn(r_c <= 1, r_e <= 1),
        "ext_vs_clip": boot_i2t(ranks_i2t(S, ci), r_e),
        "shortT5_metrics": summ(r_s), "shortT5_vs_csls": boot_i2t(r_c, r_s), "shortT5_mcn": mcn(r_c <= 1, r_s <= 1)}
    print(name, "ext", out[name]["ext_vs_csls"]["R@1"], out[name]["ext_vs_csls"]["mean_recall"], out[name]["ext_mcn"])
    print(name, "shortT5", out[name]["shortT5_vs_csls"]["R@1"], out[name]["shortT5_vs_csls"]["mean_recall"], out[name]["shortT5_mcn"])

im, tx, ci = load_coco(1); nI = len(im); S = im @ tx.T; Sc = csls(S, 10)
r_c = ranks_i2t(Sc, ci)
r_e = ranks_i2t(Sc + 1.2 * Gmat_i2t(S, nI, 5), ci)
r_s = ranks_i2t(rccr_shortlist(Sc, S, nI, 5, 5, 1.2), ci)
out["coco"] = {"ext_metrics": summ(r_e), "ext_vs_csls": boot_i2t(r_c, r_e), "ext_mcn": mcn(r_c <= 1, r_e <= 1),
               "shortT5_metrics": summ(r_s), "shortT5_vs_csls": boot_i2t(r_c, r_s), "shortT5_mcn": mcn(r_c <= 1, r_s <= 1)}
print("coco ext", out["coco"]["ext_vs_csls"]["R@1"], out["coco"]["ext_vs_csls"]["mean_recall"], out["coco"]["ext_mcn"])
print("coco shortT5", out["coco"]["shortT5_vs_csls"]["R@1"], out["coco"]["shortT5_vs_csls"]["mean_recall"], out["coco"]["shortT5_mcn"])

# --- t2i exclude (leak-free) at k=2 beta=0.5
def t2i_exc(im, tx, ci):
    nI = len(im); nC = len(tx)
    S = tx @ im.T; Sc = csls(S, 10)
    Cg = (tx @ tx.T).reshape(nC, nI, 5).astype(np.float32)
    Cg[np.arange(nC), ci, np.arange(nC) % 5] = -np.inf
    G = np.sort(Cg, axis=2)[:, :, -2:].mean(2)
    return Sc, G

for name, tf in (("flickr_b32", "flickr_clip_feats.npz"), ("flickr_l14", "flickr_L14_test_feats.npz")):
    im, tx, ci = load_i2t(tf)
    Sc, G = t2i_exc(im, tx, ci)
    r_c = ranks_t2i(Sc, ci); r_e = ranks_t2i(Sc + 0.5 * G, ci)
    out[name]["t2i_exc"] = {"csls": summ(r_c), "new": summ(r_e), "vs_csls": boot_t2i(r_c, r_e, ci),
                            "mcn": mcn(r_c <= 1, r_e <= 1)}
    print(name, "t2i", out[name]["t2i_exc"]["vs_csls"]["R@1"], out[name]["t2i_exc"]["mcn"])

im, tx, ci = load_coco(1)
Sc, G = t2i_exc(im, tx, ci)
r_c = ranks_t2i(Sc, ci); r_e = ranks_t2i(Sc + 0.5 * G, ci)
out["coco"]["t2i_exc"] = {"csls": summ(r_c), "new": summ(r_e), "vs_csls": boot_t2i(r_c, r_e, ci),
                          "mcn": mcn(r_c <= 1, r_e <= 1)}
print("coco t2i", out["coco"]["t2i_exc"]["vs_csls"]["R@1"], out["coco"]["t2i_exc"]["mcn"])

with open(O + "p14_rev5_ci1000.json", "w") as f:
    json.dump(out, f, indent=1)
print("saved")
