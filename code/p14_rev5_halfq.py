"""Half-query stress check at the extended-grid operating point (Flickr B/32 k=5 beta=2.5)."""
import numpy as np

O = "/home/jens/acl2027_pos/04_experiments/outputs/"
z = np.load(O + "flickr_clip_feats.npz")
im = z["im"].astype(np.float32); tx = z["tx"].astype(np.float32); ci = z["cap_img"].astype(int)
nI = len(im)
S = im @ tx.T
r = np.sort(S, axis=1)[:, -10:].mean(1)
c = np.sort(S, axis=0)[-10:, :].mean(0)
Sc = 2 * S - r[:, None] - c[None, :]
G = np.repeat(np.sort(S.reshape(nI, len(tx) // 5, 5), axis=2)[:, :, -5:].mean(2), 5, axis=1)
for seed in (0, 1):
    rng = np.random.RandomState(seed)
    rows = np.sort(rng.choice(nI, 500, replace=False))
    out = []
    for M, nm in ((Sc, "csls"), (Sc + 2.5 * G, "rccr_b2.5"), (Sc + 0.8 * G, "rccr_b0.8")):
        rr = np.array([np.where(ci[np.argsort(-M[rows[t]], kind="stable")] == rows[t])[0][0] + 1 for t in range(len(rows))])
        out.append("%s %.1f" % (nm, 100 * (rr <= 1).mean()))
    print("seed", seed, " | ".join(out))
