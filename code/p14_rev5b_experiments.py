"""P14 revision-5b:
 1. Extend the shortlist (RCCR-S) beta grid to 3.0 on val/test for the three settings.
 2. Extend the trimmed-consensus (t2i) beta grid to 3.0 on val/test.
 3. Leave-one-out t2i check: the query caption is removed from the gallery group
    (selection on validation LOO, report on test LOO).
Writes outputs/p14_rev5b_results.json
"""
import json
import numpy as np
from scipy.stats import binomtest

O = "/home/jens/acl2027_pos/04_experiments/outputs/"

BETAS_S = [0.3, 0.5, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0]
KS = [2, 3, 5]
TS = [3, 5, 10, 20]
T2I_KS = [2, 3, 4]
T2I_BETAS = [0.5, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0]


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


def r1_i2t(M, ci):
    return float((ci[np.argmax(M, axis=1)] == np.arange(len(M))).mean())


def r1_t2i(St, ci):
    return float((np.argmax(St, axis=1) == ci).mean())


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


def boot_t2i(ra, rb, ci, n_boot=5000, seed=0):
    rng = np.random.RandomState(seed)
    nI = int(ci.max()) + 1
    groups = [np.where(ci == i)[0] for i in range(nI)]
    dt1 = (rb <= 1).astype(float) - (ra <= 1).astype(float)
    ma = ((ra <= 1).astype(float) + (ra <= 5).astype(float) + (ra <= 10).astype(float)) / 3
    mb = ((rb <= 1).astype(float) + (rb <= 5).astype(float) + (rb <= 10).astype(float)) / 3
    dm = mb - ma
    d1 = np.empty(n_boot); dmr = np.empty(n_boot)
    for b in range(n_boot):
        ii = rng.randint(0, nI, nI)
        idx = np.concatenate([groups[i] for i in ii])
        d1[b] = dt1[idx].mean(); dmr[b] = dm[idx].mean()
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


# ------------------------------------------------ shortlist grid (R1 over extended beta)
def shortlist_grid(S, Sc, nI, ci):
    grid = {}
    rows = np.arange(nI)[:, None]
    order = np.argsort(-Sc, axis=1)
    Gs = {k: Gmat_i2t(S, nI, k) for k in KS}
    for T in TS:
        idx = order[:, :T]
        grid[str(T)] = {}
        for k in KS:
            Gm = np.zeros_like(Gs[k])
            Gm[rows, idx] = Gs[k][rows, idx]
            grid[str(T)][str(k)] = {str(b): r1_i2t(Sc + b * Gm, ci) for b in BETAS_S}
    return grid


def pick_shortlist(grid):
    best = None
    for T in TS:
        for k in KS:
            for b in BETAS_S:
                v = grid[str(T)][str(k)][str(b)]
                cand = (-v, b, k, T)
                if best is None or cand < best[0]:
                    best = (cand, T, k, b, v)
    _, T, k, b, v = best
    return {"T": T, "k": k, "beta": b, "val_R1": v}


# ------------------------------------------------ t2i trimmed consensus
def trim_parts(C, nI):
    """C: (nQ, nGcap) caption-caption. Returns dict k -> (nQ, nI) trimmed-consensus matrix."""
    nQ, nG = C.shape
    Cg = C.reshape(nQ, nI, 5)
    part = np.sort(Cg, axis=2)[:, :, :-1]
    return {k: part[:, :, -k:].mean(2).astype(np.float32) for k in T2I_KS}


def t2i_trim_grid(St, Sc, C, nI, ci):
    Gs = trim_parts(C, nI)
    grid = {}
    for k in T2I_KS:
        grid[str(k)] = {str(b): r1_t2i(Sc + b * Gs[k], ci) for b in T2I_BETAS}
    return grid


def pick_t2i(grid):
    best = None
    for k in T2I_KS:
        for b in T2I_BETAS:
            v = grid[str(k)][str(b)]
            cand = (-v, b, k)
            if best is None or cand < best[0]:
                best = (cand, k, b, v)
    _, k, b, v = best
    return {"k": k, "beta": b, "val_R1": v}


# ------------------------------------------------ LOO t2i (query removed from its group)
def loo_t2i(im, tx, qsel=4):
    """queries = caption qsel of each image; its own group entry is masked to -inf."""
    nI = len(im)
    Q = tx[qsel::5]
    S = Q @ im.T
    Sc = csls(S, 10)
    C = (Q @ tx.T).reshape(nI, nI, 5).astype(np.float32)
    C[np.arange(nI), np.arange(nI), qsel] = -np.inf
    return S, Sc, C, nI, np.arange(nI)


def loo_trim_grid(Sc, C, nI):
    part = np.sort(C, axis=2)[:, :, :-1]  # (nI, nI, 4); diagonal has 3 valid + 1 -inf
    grid = {}
    for k in T2I_KS:
        G = part[:, :, -k:].mean(2).astype(np.float32)
        grid[str(k)] = {str(b): r1_t2i(Sc + b * G, np.arange(nI)) for b in T2I_BETAS}
    return grid


results = {}
CFG = [
    ("flickr_b32", "flickr_clip_val_feats.npz", "flickr_clip_feats.npz"),
    ("flickr_l14", "flickr_L14_val_feats.npz", "flickr_L14_test_feats.npz"),
]

for name, vfile, tfile in CFG:
    print("==", name, "==", flush=True)
    imv, txv, civ = load_i2t(vfile)
    imt, txt, cit = load_i2t(tfile)
    out = {"val": {}, "test": {}}
    for tag, (im, tx, ci) in (("val", (imv, txv, civ)), ("test", (imt, txt, cit))):
        nI = len(im)
        S = im @ tx.T
        Sc = csls(S, 10)
        out[tag]["shortlist"] = shortlist_grid(S, Sc, nI, ci)
        St = S.T; Scr = csls(St, 10)
        C = tx @ tx.T
        out[tag]["t2i_trim"] = t2i_trim_grid(St, Scr, C, nI, ci)
    sel = pick_shortlist(out["val"]["shortlist"])
    out["shortlist_selected"] = sel
    # test metrics at selected shortlist config
    S = imt @ txt.T; Sc = csls(S, 10); nI = len(imt)
    r_csls = ranks_i2t(Sc, cit)
    M = rccr_shortlist(Sc, S, nI, sel["k"], sel["T"], sel["beta"])
    r_sel = ranks_i2t(M, cit)
    out["shortlist_test_metrics"] = {
        "R1": summ(r_sel),
        "vs_csls": {"bootstrap": boot_i2t(r_csls, r_sel), "mcnemar": mcn(r_csls <= 1, r_sel <= 1),
                    "fix": int(((r_csls > 1) & (r_sel <= 1)).sum()), "break": int(((r_csls <= 1) & (r_sel > 1)).sum())},
        "csls_metrics": summ(r_csls)}
    sel2 = pick_t2i(out["val"]["t2i_trim"])
    out["t2i_selected"] = sel2
    St = (imt @ txt.T).T; Scr = csls(St, 10); C = txt @ txt.T
    r_t2i_csls = ranks_t2i(Scr, cit)
    G = trim_parts(C, nI)[sel2["k"]]
    r_t2i_sel = ranks_t2i(Scr + sel2["beta"] * G, cit)
    out["t2i_test_metrics"] = {
        "R1": summ(r_t2i_sel),
        "vs_csls": {"bootstrap": boot_t2i(r_t2i_csls, r_t2i_sel, cit),
                    "mcnemar": mcn(r_t2i_csls <= 1, r_t2i_sel <= 1),
                    "fix": int(((r_t2i_csls > 1) & (r_t2i_sel <= 1)).sum()),
                    "break": int(((r_t2i_csls <= 1) & (r_t2i_sel > 1)).sum())},
        "csls_metrics": summ(r_t2i_csls)}
    # LOO t2i
    if name == "flickr_b32":
        sv, scv, Cv, nv, civ_q = loo_t2i(imv, txv)
        st, sct, Ct, nt, cit_q = loo_t2i(imt, txt)
        out["loo_val"] = {"csls_R1": r1_t2i(scv, civ_q), "grid": loo_trim_grid(scv, Cv, nv)}
        out["loo_test"] = {"csls_R1": r1_t2i(sct, cit_q), "grid": loo_trim_grid(sct, Ct, nt)}
        out["loo_selected"] = pick_t2i(out["loo_val"]["grid"])
        s2 = out["loo_selected"]
        part = np.sort(Ct, axis=2)[:, :, :-1]
        Gt = part[:, :, -s2["k"]:].mean(2).astype(np.float32)
        rl_csls = ranks_t2i(sct, cit_q); rl_sel = ranks_t2i(sct + s2["beta"] * Gt, cit_q)
        out["loo_test_metrics"] = {
            "R1": summ(rl_sel), "csls": summ(rl_csls),
            "vs_csls": {"bootstrap": boot_t2i(rl_csls, rl_sel, cit_q),
                        "mcnemar": mcn(rl_csls <= 1, rl_sel <= 1)}}
    results[name] = out
    print(name, "shortlist sel", sel, "| t2i sel", sel2, flush=True)
    print(name, "shortlist test", out["shortlist_test_metrics"]["R1"], flush=True)
    print(name, "t2i test", out["t2i_test_metrics"]["R1"], flush=True)
    if name == "flickr_b32":
        print("LOO sel", out["loo_selected"], "LOO test", out["loo_test_metrics"]["R1"], out["loo_test_metrics"]["csls"], flush=True)

# ---- COCO
print("== coco ==", flush=True)
imv, txv, civ = load_coco_split(0)
imt, txt, cit = load_coco_split(1)
out = {"val": {}, "test": {}}
for tag, (im, tx, ci) in (("val", (imv, txv, civ)), ("test", (imt, txt, cit))):
    nI = len(im)
    S = im @ tx.T
    Sc = csls(S, 10)
    out[tag]["shortlist"] = shortlist_grid(S, Sc, nI, ci)
    St = S.T; Scr = csls(St, 10)
    C = tx @ tx.T
    out[tag]["t2i_trim"] = t2i_trim_grid(St, Scr, C, nI, ci)
sel = pick_shortlist(out["val"]["shortlist"])
out["shortlist_selected"] = sel
S = imt @ txt.T; Sc = csls(S, 10); nI = len(imt)
r_csls = ranks_i2t(Sc, cit)
r_sel = ranks_i2t(rccr_shortlist(Sc, S, nI, sel["k"], sel["T"], sel["beta"]), cit)
out["shortlist_test_metrics"] = {
    "R1": summ(r_sel),
    "vs_csls": {"bootstrap": boot_i2t(r_csls, r_sel), "mcnemar": mcn(r_csls <= 1, r_sel <= 1),
                "fix": int(((r_csls > 1) & (r_sel <= 1)).sum()), "break": int(((r_csls <= 1) & (r_sel > 1)).sum())},
    "csls_metrics": summ(r_csls)}
sel2 = pick_t2i(out["val"]["t2i_trim"])
out["t2i_selected"] = sel2
St = (imt @ txt.T).T; Scr = csls(St, 10); C = txt @ txt.T
r_t2i_csls = ranks_t2i(Scr, cit)
G = trim_parts(C, nI)[sel2["k"]]
r_t2i_sel = ranks_t2i(Scr + sel2["beta"] * G, cit)
out["t2i_test_metrics"] = {
    "R1": summ(r_t2i_sel),
    "vs_csls": {"bootstrap": boot_t2i(r_t2i_csls, r_t2i_sel, cit),
                "mcnemar": mcn(r_t2i_csls <= 1, r_t2i_sel <= 1),
                "fix": int(((r_t2i_csls > 1) & (r_t2i_sel <= 1)).sum()),
                "break": int(((r_t2i_csls <= 1) & (r_t2i_sel > 1)).sum())},
    "csls_metrics": summ(r_t2i_csls)}
# LOO on COCO val/test too (cheap)
sv, scv, Cv, nv, civ_q = loo_t2i(imv, txv)
st, sct, Ct, nt, cit_q = loo_t2i(imt, txt)
out["loo_val"] = {"csls_R1": r1_t2i(scv, civ_q), "grid": loo_trim_grid(scv, Cv, nv)}
out["loo_test"] = {"csls_R1": r1_t2i(sct, cit_q), "grid": loo_trim_grid(sct, Ct, nt)}
out["loo_selected"] = pick_t2i(out["loo_val"]["grid"])
s2 = out["loo_selected"]
part = np.sort(Ct, axis=2)[:, :, :-1]
Gt = part[:, :, -s2["k"]:].mean(2).astype(np.float32)
rl_csls = ranks_t2i(sct, cit_q); rl_sel = ranks_t2i(sct + s2["beta"] * Gt, cit_q)
out["loo_test_metrics"] = {"R1": summ(rl_sel), "csls": summ(rl_csls),
                           "vs_csls": {"bootstrap": boot_t2i(rl_csls, rl_sel, cit_q), "mcnemar": mcn(rl_csls <= 1, rl_sel <= 1)}}
results["coco"] = out
print("coco shortlist sel", sel, "t2i sel", sel2, flush=True)
print("coco shortlist test", out["shortlist_test_metrics"]["R1"], flush=True)
print("coco t2i test", out["t2i_test_metrics"]["R1"], flush=True)
print("coco LOO", out["loo_selected"], out["loo_test_metrics"]["R1"], out["loo_test_metrics"]["csls"], flush=True)

with open(O + "p14_rev5b_results.json", "w") as f:
    json.dump(results, f, indent=1)
print("saved p14_rev5b_results.json", flush=True)
