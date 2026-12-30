"""P14 rev5c: exact numbers for the paper tables."""
import json
import numpy as np

O = "/home/jens/acl2027_pos/04_experiments/outputs/"
BETAS_S = [0.3, 0.5, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0]
KS = [2, 3, 5]
TS = [3, 5, 10, 20]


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


def rccr_shortlist(Sc, S, nI, k, T, beta):
    G = Gmat_i2t(S, nI, k)
    out = Sc.copy()
    idx = np.argsort(-Sc, axis=1)[:, :T]
    rows = np.arange(nI)[:, None]
    out[rows, idx] += beta * G[rows, idx]
    return out


def load_i2t(f):
    z = np.load(O + f)
    return z["im"].astype(np.float32), z["tx"].astype(np.float32), z["cap_img"].astype(int)


def load_coco_split(s):
    z = np.load(O + "coco_clip_feats.npz")
    im = z["im"].astype(np.float32); tx = z["tx"].astype(np.float32)
    cia = z["cap_img"].astype(int); sp = z["split"].astype(int)
    ii = np.where(sp == s)[0]; jj = np.where(sp[cia] == s)[0]
    return im[ii], tx[jj], np.searchsorted(ii, cia[jj])


out = {}
for name, vfile, tfile in (("flickr_b32", "flickr_clip_val_feats.npz", "flickr_clip_feats.npz"),
                           ("flickr_l14", "flickr_L14_val_feats.npz", "flickr_L14_test_feats.npz")):
    imv, txv, civ = load_i2t(vfile); imt, txt, cit = load_i2t(tfile)
    nIv = len(imv); Sv = imv @ txv.T; Scv = csls(Sv, 10)
    S = imt @ txt.T; Sc = csls(S, 10); nI = len(imt)
    res = {"T5": {}, "T3": {}, "T10": {}}
    for T in (5, 3, 10):
        best = None
        for k in KS:
            for b in BETAS_S:
                r = summ(ranks_i2t(rccr_shortlist(Scv, Sv, nIv, k, T, b), civ))
                if best is None or r["R@1"] > best[0] or (r["R@1"] == best[0] and b < best[2]):
                    best = (r["R@1"], k, b)
        _, k, b = best
        res["T%d" % T] = {"val_R1": best[0], "k": k, "beta": b,
                          "test": summ(ranks_i2t(rccr_shortlist(Sc, S, nI, k, T, b), cit))}
    out[name] = res

imv, txv, civ = load_coco_split(0); imt, txt, cit = load_coco_split(1)
nIv = len(imv); Sv = imv @ txv.T; Scv = csls(Sv, 10)
S = imt @ txt.T; Sc = csls(S, 10); nI = len(imt)
res = {}
for T in (5, 3, 10):
    best = None
    for k in KS:
        for b in BETAS_S:
            r = summ(ranks_i2t(rccr_shortlist(Scv, Sv, nIv, k, T, b), civ))
            if best is None or r["R@1"] > best[0] or (r["R@1"] == best[0] and b < best[2]):
                best = (r["R@1"], k, b)
    _, k, b = best
    res["T%d" % T] = {"val_R1": best[0], "k": k, "beta": b,
                      "test": summ(ranks_i2t(rccr_shortlist(Sc, S, nI, k, T, b), cit))}
out["coco"] = res

print(json.dumps(out, indent=1))
with open(O + "p14_rev5c_tables.json", "w") as f:
    json.dump(out, f, indent=1)
