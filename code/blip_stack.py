"""Does RCCR stack on top of the strongest normalizer? Sinkhorn + beta*G, and IS + beta*G.
Run on BLIP-ITM ITC features and on CLIP B/32."""
import json, numpy as np
O = "/home/jens/acl2027_pos/04_experiments/outputs/"

def ranks_i2t(S, ci):
    out = np.zeros(len(S), dtype=int)
    for i in range(len(S)):
        order = np.argsort(-S[i], kind="stable")
        out[i] = np.where(ci[order] == i)[0][0] + 1
    return out

def summ(r):
    r1 = float((r <= 1).mean()); r5 = float((r <= 5).mean()); r10 = float((r <= 10).mean())
    return {"R@1": r1, "R@5": r5, "R@10": r10, "mean_recall": (r1 + r5 + r10) / 3.0}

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

def run(tag, im, tx, ci, taus):
    nI = len(im); S = im @ tx.T
    out = {}
    Gs = {k: Gmat(S, nI, k) for k in (2, 3, 5)}
    for tau in taus:
        Sm = sinkhorn(S, tau)
        rec = {"sinkhorn": summ(ranks_i2t(Sm, ci)), "grid": {}}
        for k in (2, 3, 5):
            rec["grid"][str(k)] = {}
            for b in [0.1, 0.3, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5]:
                rec["grid"][str(k)][str(b)] = summ(ranks_i2t(Sm + b * Gs[k], ci))["R@1"]
        # inverted softmax
        Si = inv_softmax_i2t(S, tau)
        rec["is"] = summ(ranks_i2t(Si, ci))
        rec["is_grid"] = {}
        for k in (2, 3, 5):
            rec["is_grid"][str(k)] = {}
            for b in [0.1, 0.3, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5]:
                rec["is_grid"][str(k)][str(b)] = summ(ranks_i2t(Si + b * Gs[k], ci))["R@1"]
        out[str(tau)] = rec
    return out

out = {}
for name, (fv, ft) in {
    "blip_itc": ("flickr_blipitm_val_feats.npz", "flickr_blipitm_test_feats.npz"),
    "clip_b32": ("flickr_clip_val_feats.npz", "flickr_clip_feats.npz"),
    "clip_l14": ("flickr_L14_val_feats.npz", "flickr_L14_test_feats.npz"),
}.items():
    zv = np.load(O + fv); zt = np.load(O + ft)
    out[name] = {
        "val": run("v", zv["im"].astype(np.float32), zv["tx"].astype(np.float32), zv["cap_img"].astype(int),
                   [0.005, 0.01, 0.015, 0.02, 0.03]),
        "test": run("t", zt["im"].astype(np.float32), zt["tx"].astype(np.float32), zt["cap_img"].astype(int),
                    [0.005, 0.01, 0.015, 0.02, 0.03]),
    }
    print("DONE", name, flush=True)
    for tau, rec in out[name]["test"].items():
        print("  test tau", tau, "SN", round(rec["sinkhorn"]["R@1"] * 100, 2),
              "best SN+G", round(max(max(v.values()) for v in rec["grid"].values()) * 100, 2), flush=True)
json.dump(out, open(O + "p14_stack_results.json", "w"), indent=1)

# selection: pick (tau,k,b) on val, then report test
print("\n=== SELECTED (val->test) ===")
for name in out:
    best = None
    for tau, rec in out[name]["val"].items():
        for k, d in rec["grid"].items():
            for b, v in d.items():
                if best is None or v > best[0]:
                    best = (v, tau, k, b)
    v, tau, k, b = best
    tr = out[name]["test"][tau]
    print(name, "SN tau=%s k=%s beta=%s" % (tau, k, b),
          "val %.2f" % (v * 100),
          "test SN %.2f -> SN+RCCR %.2f" % (tr["sinkhorn"]["R@1"] * 100, tr["grid"][k][b] * 100))
    # same for IS
    best = None
    for tau, rec in out[name]["val"].items():
        for k, d in rec["is_grid"].items():
            for b, v in d.items():
                if best is None or v > best[0]:
                    best = (v, tau, k, b)
    v, tau, k, b = best
    tr = out[name]["test"][tau]
    print(name, "IS tau=%s k=%s beta=%s" % (tau, k, b), "val %.2f" % (v * 100),
          "test IS %.2f -> IS+RCCR %.2f" % (tr["is"]["R@1"] * 100, tr["is_grid"][k][b] * 100))
