"""Analyse BLIP ITM rerank: does group consensus (RCCR) add to an ITM cross-encoder?
Uses p14_blip_itm_top20.npy (ITM scores on top-20) + ITC matrix."""
import json, numpy as np
from scipy.stats import binomtest
O = "/home/jens/acl2027_pos/04_experiments/outputs/"
z = np.load(O + "flickr_blipitm_test_feats.npz")
im = z["im"].astype(np.float32); tx = z["tx"].astype(np.float32); ci = z["cap_img"].astype(int)
S = im @ tx.T
itm = np.load(O + "p14_blip_itm_top20.npy")
nI = 1000; N = itm.shape[1]

def ranks_i2t(Sm, ci):
    out = np.zeros(len(Sm), dtype=int)
    for i in range(len(Sm)):
        o = np.argsort(-Sm[i], kind="stable")
        out[i] = np.where(ci[o] == i)[0][0] + 1
    return out

def summ(r):
    r1 = float((r <= 1).mean()); r5 = float((r <= 5).mean()); r10 = float((r <= 10).mean())
    return {"R@1": r1, "R@5": r5, "R@10": r10, "mean_recall": (r1 + r5 + r10) / 3.0}

def csls(S, k=10):
    r = np.sort(S, axis=1)[:, -k:].mean(1); c = np.sort(S, axis=0)[-k:, :].mean(0)
    return 2 * S - r[:, None] - c[None, :]

def Gmat(raw, nI, k):
    nC = raw.shape[1]
    G = np.sort(raw.reshape(nI, nC // 5, 5), axis=2)[:, :, -k:].mean(2)
    return np.repeat(G, 5, axis=1)

Sc = csls(S, 10)
r_itc = ranks_i2t(S, ci); r_csls = ranks_i2t(Sc, ci)

# ITM rerank: candidate set is top-N images by ITC per query image; rank within candidate list by ITM.
topn_idx = np.argsort(-S, axis=1)[:, :N]          # caption indices
topn_img = ci[topn_idx]                             # image ids
hit_itm = (topn_img[np.arange(nI), np.argmax(itm, axis=1)] == np.arange(nI))
print("ITC top1", (topn_img[:, 0] == np.arange(nI)).mean(), "ITM top1", hit_itm.mean(), flush=True)

# ITC-only top1 within same top-N candidates == ITC top1
# Combine: ITM + beta*G on candidate images
Gs = {k: Gmat(S, nI, k) for k in (2, 3, 5)}
res = {}
for tag, base in [("itm", itm), ("itc", np.take_along_axis(S, topn_idx, axis=1))]:
    res[tag] = {}
    for k in (2, 3, 5):
        g = np.take_along_axis(Gs[k], topn_idx, axis=1)
        res[tag][str(k)] = {str(b): float((topn_img[np.arange(nI), np.argmax(base + b * g, axis=1)] == np.arange(nI)).mean())
                            for b in [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]}
print("results (R@1 within top20 candidate set):", flush=True)
for tag in res:
    best = max((v, k, b) for k in res[tag] for b, v in res[tag][k].items())
    print(" ", tag, "best", best, flush=True)
    print("   k5:", res[tag]["5"], flush=True)
json.dump({"itc_topn_grid": res["itc"], "itm_grid": res["itm"]}, open(O + "p14_blip_itm_analysis.json", "w"), indent=1)
