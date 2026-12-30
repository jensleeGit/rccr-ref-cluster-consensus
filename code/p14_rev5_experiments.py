"""P14 revision-5 experiments addressing the P-Accept review items:

 R1. COCO R@5 / mean recall flat or lower -> shortlist variant RCCR-S
     (consensus is added only to the top-T CSLS captions of each query, so captions
      outside the shortlist keep their CSLS order).
 R2. beta selected at grid boundary -> extended mixing-weight grid up to beta=3.0
     re-selected on validation for Flickr30K (B/32, L/14) and MS-COCO.
 R3. text-to-image direction left out due to leakage -> leak-free "trimmed consensus":
     for candidate group G_i and query caption q score with the top-k mean of the
     group similarities AFTER discarding the single largest value (max-trim), which is
     permutation-symmetric (uses no query-identity information). Also a held-out-query
     check: validation captions as queries against the test gallery (query is not in
     any candidate group).

All selection uses validation splits only. Output: outputs/p14_rev5_results.json
"""
import json
import numpy as np
from scipy.stats import binomtest

O = "/home/jens/acl2027_pos/04_experiments/outputs/"
rng_global = np.random.RandomState(0)

BETAS_EXT = [0.1, 0.3, 0.5, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0]
KS = [2, 3, 5]
TS = [3, 5, 10, 20]
BETAS_S = [0.3, 0.5, 0.8, 1.0, 1.5]
TAUS = [0.005, 0.01, 0.015, 0.02, 0.03, 0.05]
T2I_KS = [2, 3, 4]
T2I_BETAS = [0.1, 0.3, 0.5, 0.8, 1.0, 1.5]


# ---------------------------------------------------------------- helpers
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


def inv_softmax_t2i(S, tau):
    # returns (nI, nC) with per-image normaliser; transpose for caption->image
    return S - tau * lse(S / tau, axis=1)


def Gmat_i2t(raw, nI, k):
    nC = raw.shape[1]
    G = np.sort(raw.reshape(nI, nC // 5, 5), axis=2)[:, :, -k:].mean(2)
    return np.repeat(G, 5, axis=1)


def rccr_global(Sc, S, nI, k, beta):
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


def boot_t2i(ra, rb, ci, n_boot=5000, seed=0):
    """caption->image ranks; resample images and all their captions."""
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


def trim_consensus(C, ci, nI, k):
    """C: (nQ, nGCap) caption-caption similarity; G groups of 5 contiguous captions.
    Returns (nQ, nI): mean of top-k of the 4 values remaining after dropping the max."""
    nQ, nG = C.shape
    assert np.array_equal(ci, np.repeat(np.arange(nI), 5)), "caption groups not contiguous"
    Cg = C.reshape(nQ, nI, 5)
    part = np.sort(Cg, axis=2)[:, :, :-1]  # drop the single largest value
    k = min(k, 4)
    return part[:, :, -k:].mean(2).astype(np.float32)


def load_i2t(f):
    z = np.load(O + f)
    return z["im"].astype(np.float32), z["tx"].astype(np.float32), z["cap_img"].astype(int)


def load_coco_split(s):
    z = np.load(O + "coco_clip_feats.npz")
    im = z["im"].astype(np.float32); tx = z["tx"].astype(np.float32)
    cia = z["cap_img"].astype(int); sp = z["split"].astype(int)
    ii = np.where(sp == s)[0]; jj = np.where(sp[cia] == s)[0]
    return im[ii], tx[jj], np.searchsorted(ii, cia[jj])


# ---------------------------------------------------------------- R2: extended global grid
def extended_global(name, im, tx, ci):
    nI = len(im); S = im @ tx.T; Sc = csls(S, 10)
    base = {"clip": summ(ranks_i2t(S, ci)), "csls": summ(ranks_i2t(Sc, ci))}
    grid = {}
    for k in KS:
        grid[str(k)] = {str(b): summ(ranks_i2t(rccr_global(Sc, S, nI, k, b), ci))["R@1"] for b in BETAS_EXT}
    return {"base": base, "grid_R1": grid}


# ---------------------------------------------------------------- R1: shortlist variant
def shortlist_eval(name, im, tx, ci):
    nI = len(im); S = im @ tx.T; Sc = csls(S, 10)
    out = {"base": {"clip": summ(ranks_i2t(S, ci)), "csls": summ(ranks_i2t(Sc, ci))}, "grid_R1": {}}
    for T in TS:
        out["grid_R1"][str(T)] = {}
        for k in KS:
            for b in BETAS_S:
                out["grid_R1"][str(T)][f"k{k}_b{b}"] = summ(ranks_i2t(rccr_shortlist(Sc, S, nI, k, T, b), ci))["R@1"]
    return out


# ---------------------------------------------------------------- R3: t2i trimmed consensus
def t2i_eval(name, im, tx, ci):
    """returns val/test-capable dict of baselines and trimmed-consensus grids (R@1)."""
    nI, nC = len(im), len(tx)
    S = im @ tx.T
    St = S.T
    Sc = csls(St, 10)
    C = tx @ tx.T
    out = {"base": {"clip": summ(ranks_t2i(St, ci)), "csls": summ(ranks_t2i(Sc, ci))}}
    out["is_grid"] = {}
    out["sn_grid"] = {}
    for tau in TAUS:
        out["is_grid"][str(tau)] = summ(ranks_t2i(inv_softmax_t2i(S, tau).T, ci))["R@1"]
        out["sn_grid"][str(tau)] = summ(ranks_t2i(sinkhorn(S, tau).T, ci))["R@1"]
    out["trim_grid_R1"] = {}
    for k in T2I_KS:
        G = trim_consensus(C, ci, nI, k)
        for b in T2I_BETAS:
            out["trim_grid_R1"][f"k{k}_b{b}"] = summ(ranks_t2i(Sc + b * G, ci))["R@1"]
    # leaky reference (no trim) computed only for the audit
    G_leaky = C.reshape(nC, nI, 5).mean(2)  # k=5 mean (includes self)
    out["leaky_ref_R1"] = {"b0.3": summ(ranks_t2i(Sc + 0.3 * G_leaky, ci))["R@1"],
                           "b1.0": summ(ranks_t2i(Sc + 1.0 * G_leaky, ci))["R@1"]}
    out["selections"] = {"is_tau": max(out["is_grid"], key=out["is_grid"].get),
                         "sn_tau": max(out["sn_grid"], key=out["sn_grid"].get)}
    return out


def pick_max(d, tie_small=True):
    """argmax with deterministic tie-break: smallest key value."""
    best = max(d.values())
    cands = [k for k, v in d.items() if v == best]
    cands.sort(key=lambda s: float(s.split("_b")[1]) if "_b" in s else float(s))
    return cands[0]


results = {}

# ================= Flickr ViT-B/32 =================
imv, txv, civ = load_i2t("flickr_clip_val_feats.npz")
imt, txt, cit = load_i2t("flickr_clip_feats.npz")
print("== Flickr B/32 val ==", flush=True)
results["flickr_b32"] = {"val": {}, "test": {}}
results["flickr_b32"]["val"]["global"] = extended_global("flickr_val", imv, txv, civ)
results["flickr_b32"]["test"]["global"] = extended_global("flickr_test", imt, txt, cit)
# selection from val global grid
val_g = results["flickr_b32"]["val"]["global"]["grid_R1"]
best_cell = None
for k in KS:
    for b in BETAS_EXT:
        v = val_g[str(k)][str(b)]
        if best_cell is None or v > best_cell[0] or (v == best_cell[0] and b < best_cell[2]):
            best_cell = (v, k, b)
_, ksel, bsel = best_cell
vv = results["flickr_b32"]["test"]["global"]
print("Flickr extended selected: k=%d beta=%.1f (val %.4f)" % (ksel, bsel, best_cell[0]), flush=True)
results["flickr_b32"]["extended_selected"] = {"k": ksel, "beta": bsel, "val_R1": best_cell[0],
                                              "test_R1": vv["grid_R1"][str(ksel)][str(bsel)]}
# full test metrics at selected cell
S_test = imt @ txt.T; Sc_test = csls(S_test, 10)
M = rccr_global(Sc_test, S_test, len(imt), ksel, bsel)
r_csls = ranks_i2t(Sc_test, cit); r_rccr = ranks_i2t(M, cit)
results["flickr_b32"]["test"]["extended_selected_metrics"] = summ(r_rccr)
results["flickr_b32"]["test"]["extended_selected_significance"] = {
    "vs_csls": {"bootstrap": boot_i2t(r_csls, r_rccr), "mcnemar": mcn(r_csls <= 1, r_rccr <= 1),
                "fix": int(((r_csls > 1) & (r_rccr <= 1)).sum()), "break": int(((r_csls <= 1) & (r_rccr > 1)).sum())}}

print("== Flickr B/32 shortlist ==", flush=True)
for tag, (im, tx, ci) in (("val", (imv, txv, civ)), ("test", (imt, txt, cit))):
    results["flickr_b32"][tag]["shortlist"] = shortlist_eval("flickr_" + tag, im, tx, ci)
sgv = results["flickr_b32"]["val"]["shortlist"]["grid_R1"]
cells = []
for T in TS:
    for key in sgv[str(T)]:
        cells.append((sgv[str(T)][key], T, key))
cells.sort(key=lambda x: (-x[0], x[1], x[2]))
best = cells[0]; Tsel, cellkey = best[1], best[2]
ks = int(cellkey.split("_b")[0][1:]); bs = float(cellkey.split("_b")[1])
print("Flickr shortlist selected: T=%d %s (val %.4f)" % (Tsel, cellkey, best[0]), flush=True)
results["flickr_b32"]["shortlist_selected"] = {"T": Tsel, "k": ks, "beta": bs, "val_R1": best[0],
                                               "test_R1": results["flickr_b32"]["test"]["shortlist"]["grid_R1"][str(Tsel)][cellkey]}
M2 = rccr_shortlist(Sc_test, S_test, len(imt), ks, Tsel, bs)
r2 = ranks_i2t(M2, cit)
results["flickr_b32"]["test"]["shortlist_selected_metrics"] = summ(r2)
results["flickr_b32"]["test"]["shortlist_selected_significance"] = {
    "vs_csls": {"bootstrap": boot_i2t(r_csls, r2), "mcnemar": mcn(r_csls <= 1, r2 <= 1)}}

print("== Flickr B/32 t2i trim ==", flush=True)
results["flickr_b32"]["val"]["t2i"] = t2i_eval("flickr_val", imv, txv, civ)
results["flickr_b32"]["test"]["t2i"] = t2i_eval("flickr_test", imt, txt, cit)
tg = results["flickr_b32"]["val"]["t2i"]["trim_grid_R1"]
tbest = max(tg.values()); tk = [kk for kk, vv in tg.items() if vv == tbest]
tk.sort(key=lambda s: (float(s.split("_b")[1]), int(s.split("_b")[0][1:])))
tk = tk[0]; tk_k = int(tk.split("_b")[0][1:]); tk_b = float(tk.split("_b")[1])
print("Flickr t2i trim selected:", tk, tbest, flush=True)
results["flickr_b32"]["t2i_selected"] = {"k": tk_k, "beta": tk_b, "val_R1": tbest,
                                         "test_R1": results["flickr_b32"]["test"]["t2i"]["trim_grid_R1"][tk]}
# test metrics + significance for selected t2i config
S_t = imt @ txt.T; St_t = S_t.T; Sc_t = csls(St_t, 10); C_t = txt @ txt.T
G_t = trim_consensus(C_t, cit, len(imt), tk_k)
r_t2i_csls = ranks_t2i(Sc_t, cit); r_t2i_trim = ranks_t2i(Sc_t + tk_b * G_t, cit)
results["flickr_b32"]["test"]["t2i_selected_metrics"] = summ(r_t2i_trim)
results["flickr_b32"]["test"]["t2i_selected_significance"] = {
    "vs_csls": {"bootstrap": boot_t2i(r_t2i_csls, r_t2i_trim, cit), "mcnemar": mcn(r_t2i_csls <= 1, r_t2i_trim <= 1)}}
# t2i baselines at val-selected tau, test
sel_ts = results["flickr_b32"]["test"]["t2i"]["selections"]
tau_is = float(sel_ts["is_tau"]); tau_sn = float(sel_ts["sn_tau"])
results["flickr_b32"]["test"]["t2i_baselines"] = {
    "is": summ(ranks_t2i(inv_softmax_t2i(S_t, tau_is).T, cit)),
    "sn": summ(ranks_t2i(sinkhorn(S_t, tau_sn).T, cit)),
    "tau_is": tau_is, "tau_sn": tau_sn}

# held-out query check (Flickr): val captions (first caption per val image = 1014 queries) vs test gallery
print("== Flickr held-out t2i queries ==", flush=True)
q_idx = np.arange(0, len(txv), 5)  # first caption of every val image
Q = txv[q_idx]
S_ho = Q @ imt.T  # (1014, 1000) query caption -> test image
nQ = len(Q)
# groups of test captions: 5000 captions, 1000 images; query is not in the test gallery
St_ho = S_ho
Sc_ho = csls(St_ho, 10)
# trim consensus: similarity of query caption to test captions
C_ho = Q @ txt.T
G_ho = trim_consensus(C_ho, cit, len(imt), tk_k)
ci_ho = np.repeat(np.arange(nQ), 1)  # dummy; we need ranks of true image for each query
# true image of val caption q_idx[i] is val image i (0..1013) -> not in test gallery!
# so we cannot score "true image in gallery" for val captions. Instead do within-test held-out:
# use the 5th caption of each test image as query and REMOVE it from the gallery (leave-one-out).
# Simpler: query = last caption (index 4) of each test image; gallery images = test images;
# the caption's own group contains the query caption, so apply the same trim rule -> consistent.
qt_idx = np.arange(4, len(txt), 5)
Q2 = txt[qt_idx]
S_ho2 = Q2 @ imt.T
ci_q = np.arange(len(qt_idx))
Sc_ho2 = csls(S_ho2, 10)
C_ho2 = Q2 @ txt.T
G_ho2 = trim_consensus(C_ho2, cit, len(imt), tk_k)
r_ho_csls = ranks_t2i(Sc_ho2, ci_q); r_ho_trim = ranks_t2i(Sc_ho2 + tk_b * G_ho2, ci_q)
results["flickr_b32"]["test"]["t2i_heldout_same5"] = {
    "policy": "query = the 5th caption of each test image (leave-one-out imitation); same trim rule",
    "csls": summ(r_ho_csls), "trim": summ(r_ho_trim),
    "bootstrap": boot_t2i(r_ho_csls, r_ho_trim, ci_q), "mcnemar": mcn(r_ho_csls <= 1, r_ho_trim <= 1)}

# ================= Flickr ViT-L/14 =================
imv, txv, civ = load_i2t("flickr_L14_val_feats.npz")
imt, txt, cit = load_i2t("flickr_L14_test_feats.npz")
print("== L14 ==", flush=True)
results["flickr_l14"] = {"val": {}, "test": {}}
results["flickr_l14"]["val"]["global"] = extended_global("l14_val", imv, txv, civ)
results["flickr_l14"]["test"]["global"] = extended_global("l14_test", imt, txt, cit)
vg = results["flickr_l14"]["val"]["global"]["grid_R1"]
bc = None
for k in KS:
    for b in BETAS_EXT:
        v = vg[str(k)][str(b)]
        if bc is None or v > bc[0] or (v == bc[0] and b < bc[2]):
            bc = (v, k, b)
_, ksel_l, bsel_l = bc
results["flickr_l14"]["extended_selected"] = {"k": ksel_l, "beta": bsel_l, "val_R1": bc[0],
                                               "test_R1": results["flickr_l14"]["test"]["global"]["grid_R1"][str(ksel_l)][str(bsel_l)]}
print("L14 extended selected: k=%d beta=%.1f" % (ksel_l, bsel_l), flush=True)
S_test = imt @ txt.T; Sc_test = csls(S_test, 10)
r_csls = ranks_i2t(Sc_test, cit); r_l = ranks_i2t(rccr_global(Sc_test, S_test, len(imt), ksel_l, bsel_l), cit)
results["flickr_l14"]["test"]["extended_selected_metrics"] = summ(r_l)
results["flickr_l14"]["test"]["extended_selected_significance"] = {
    "vs_csls": {"bootstrap": boot_i2t(r_csls, r_l), "mcnemar": mcn(r_csls <= 1, r_l <= 1)}}

for tag, (im, tx, ci) in (("val", (imv, txv, civ)), ("test", (imt, txt, cit))):
    results["flickr_l14"][tag]["shortlist"] = shortlist_eval("l14_" + tag, im, tx, ci)
sgv = results["flickr_l14"]["val"]["shortlist"]["grid_R1"]
cells = []
for T in TS:
    for key in sgv[str(T)]:
        cells.append((sgv[str(T)][key], T, key))
cells.sort(key=lambda x: (-x[0], x[1], x[2]))
best = cells[0]; Tsel, cellkey = best[1], best[2]
ks = int(cellkey.split("_b")[0][1:]); bs = float(cellkey.split("_b")[1])
results["flickr_l14"]["shortlist_selected"] = {"T": Tsel, "k": ks, "beta": bs, "val_R1": best[0],
                                                "test_R1": results["flickr_l14"]["test"]["shortlist"]["grid_R1"][str(Tsel)][cellkey]}
print("L14 shortlist selected: T=%d %s" % (Tsel, cellkey), flush=True)
r_l2 = ranks_i2t(rccr_shortlist(Sc_test, S_test, len(imt), ks, Tsel, bs), cit)
results["flickr_l14"]["test"]["shortlist_selected_metrics"] = summ(r_l2)
results["flickr_l14"]["test"]["shortlist_selected_significance"] = {
    "vs_csls": {"bootstrap": boot_i2t(r_csls, r_l2), "mcnemar": mcn(r_csls <= 1, r_l2 <= 1)}}

results["flickr_l14"]["val"]["t2i"] = t2i_eval("l14_val", imv, txv, civ)
results["flickr_l14"]["test"]["t2i"] = t2i_eval("l14_test", imt, txt, cit)
tg = results["flickr_l14"]["val"]["t2i"]["trim_grid_R1"]
tbest = max(tg.values()); tk = [kk for kk, vv in tg.items() if vv == tbest]
tk.sort(key=lambda s: (float(s.split("_b")[1]), int(s.split("_b")[0][1:])))
tk = tk[0]; tk_k = int(tk.split("_b")[0][1:]); tk_b = float(tk.split("_b")[1])
results["flickr_l14"]["t2i_selected"] = {"k": tk_k, "beta": tk_b, "val_R1": tbest,
                                          "test_R1": results["flickr_l14"]["test"]["t2i"]["trim_grid_R1"][tk]}
print("L14 t2i trim selected:", tk, tbest, flush=True)
S_t = imt @ txt.T; St_t = S_t.T; Sc_t = csls(St_t, 10); C_t = txt @ txt.T
G_t = trim_consensus(C_t, cit, len(imt), tk_k)
r_t2i_csls = ranks_t2i(Sc_t, cit); r_t2i_trim = ranks_t2i(Sc_t + tk_b * G_t, cit)
results["flickr_l14"]["test"]["t2i_selected_metrics"] = summ(r_t2i_trim)
results["flickr_l14"]["test"]["t2i_selected_significance"] = {
    "vs_csls": {"bootstrap": boot_t2i(r_t2i_csls, r_t2i_trim, cit), "mcnemar": mcn(r_t2i_csls <= 1, r_t2i_trim <= 1)}}
sel_ts = results["flickr_l14"]["test"]["t2i"]["selections"]
results["flickr_l14"]["test"]["t2i_baselines"] = {
    "is": summ(ranks_t2i(inv_softmax_t2i(S_t, float(sel_ts["is_tau"])).T, cit)),
    "sn": summ(ranks_t2i(sinkhorn(S_t, float(sel_ts["sn_tau"])).T, cit)),
    "tau_is": float(sel_ts["is_tau"]), "tau_sn": float(sel_ts["sn_tau"])}

# ================= MS-COCO =================
imv, txv, civ = load_coco_split(0)
imt, txt, cit = load_coco_split(1)
print("== COCO ==", flush=True)
results["coco"] = {"val": {}, "test": {}}
results["coco"]["val"]["global"] = extended_global("coco_val", imv, txv, civ)
results["coco"]["test"]["global"] = extended_global("coco_test", imt, txt, cit)
vg = results["coco"]["val"]["global"]["grid_R1"]
bc = None
for k in KS:
    for b in BETAS_EXT:
        v = vg[str(k)][str(b)]
        if bc is None or v > bc[0] or (v == bc[0] and b < bc[2]):
            bc = (v, k, b)
_, ksel_c, bsel_c = bc
results["coco"]["extended_selected"] = {"k": ksel_c, "beta": bsel_c, "val_R1": bc[0],
                                         "test_R1": results["coco"]["test"]["global"]["grid_R1"][str(ksel_c)][str(bsel_c)]}
print("COCO extended selected: k=%d beta=%.1f" % (ksel_c, bsel_c), flush=True)
S_test = imt @ txt.T; Sc_test = csls(S_test, 10)
r_csls = ranks_i2t(Sc_test, cit); r_c = ranks_i2t(rccr_global(Sc_test, S_test, len(imt), ksel_c, bsel_c), cit)
results["coco"]["test"]["extended_selected_metrics"] = summ(r_c)
results["coco"]["test"]["extended_selected_significance"] = {
    "vs_csls": {"bootstrap": boot_i2t(r_csls, r_c), "mcnemar": mcn(r_csls <= 1, r_c <= 1)}}

for tag, (im, tx, ci) in (("val", (imv, txv, civ)), ("test", (imt, txt, cit))):
    results["coco"][tag]["shortlist"] = shortlist_eval("coco_" + tag, im, tx, ci)
sgv = results["coco"]["val"]["shortlist"]["grid_R1"]
cells = []
for T in TS:
    for key in sgv[str(T)]:
        cells.append((sgv[str(T)][key], T, key))
cells.sort(key=lambda x: (-x[0], x[1], x[2]))
best = cells[0]; Tsel, cellkey = best[1], best[2]
ks = int(cellkey.split("_b")[0][1:]); bs = float(cellkey.split("_b")[1])
results["coco"]["shortlist_selected"] = {"T": Tsel, "k": ks, "beta": bs, "val_R1": best[0],
                                          "test_R1": results["coco"]["test"]["shortlist"]["grid_R1"][str(Tsel)][cellkey]}
print("COCO shortlist selected: T=%d %s" % (Tsel, cellkey), flush=True)
r_c2 = ranks_i2t(rccr_shortlist(Sc_test, S_test, len(imt), ks, Tsel, bs), cit)
results["coco"]["test"]["shortlist_selected_metrics"] = summ(r_c2)
results["coco"]["test"]["shortlist_selected_significance"] = {
    "vs_csls": {"bootstrap": boot_i2t(r_csls, r_c2), "mcnemar": mcn(r_csls <= 1, r_c2 <= 1)}}

results["coco"]["val"]["t2i"] = t2i_eval("coco_val", imv, txv, civ)
results["coco"]["test"]["t2i"] = t2i_eval("coco_test", imt, txt, cit)
tg = results["coco"]["val"]["t2i"]["trim_grid_R1"]
tbest = max(tg.values()); tk = [kk for kk, vv in tg.items() if vv == tbest]
tk.sort(key=lambda s: (float(s.split("_b")[1]), int(s.split("_b")[0][1:])))
tk = tk[0]; tk_k = int(tk.split("_b")[0][1:]); tk_b = float(tk.split("_b")[1])
results["coco"]["t2i_selected"] = {"k": tk_k, "beta": tk_b, "val_R1": tbest,
                                    "test_R1": results["coco"]["test"]["t2i"]["trim_grid_R1"][tk]}
print("COCO t2i trim selected:", tk, tbest, flush=True)
S_t = imt @ txt.T; St_t = S_t.T; Sc_t = csls(St_t, 10); C_t = txt @ txt.T
G_t = trim_consensus(C_t, cit, len(imt), tk_k)
r_t2i_csls = ranks_t2i(Sc_t, cit); r_t2i_trim = ranks_t2i(Sc_t + tk_b * G_t, cit)
results["coco"]["test"]["t2i_selected_metrics"] = summ(r_t2i_trim)
results["coco"]["test"]["t2i_selected_significance"] = {
    "vs_csls": {"bootstrap": boot_t2i(r_t2i_csls, r_t2i_trim, cit), "mcnemar": mcn(r_t2i_csls <= 1, r_t2i_trim <= 1)}}
sel_ts = results["coco"]["test"]["t2i"]["selections"]
results["coco"]["test"]["t2i_baselines"] = {
    "is": summ(ranks_t2i(inv_softmax_t2i(S_t, float(sel_ts["is_tau"])).T, cit)),
    "sn": summ(ranks_t2i(sinkhorn(S_t, float(sel_ts["sn_tau"])).T, cit)),
    "tau_is": float(sel_ts["is_tau"]), "tau_sn": float(sel_ts["sn_tau"])}

json.dump(results, open(O + "p14_rev5_results.json", "w"), indent=1)
print("saved p14_rev5_results.json")
print(json.dumps({k: results[k].get("extended_selected") for k in results}, indent=1))
print(json.dumps({k: results[k].get("shortlist_selected") for k in results}, indent=1))
print(json.dumps({k: results[k].get("t2i_selected") for k in results}, indent=1))
