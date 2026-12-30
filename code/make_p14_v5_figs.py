"""v5 redraw of all P14 (RCCR) figures from the rev5 JSONs. Does not touch P11/P20.

Figures are drawn at their native printed size (inches) so that fonts are not
shrunk by \\includegraphics scaling.
"""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

O = '/home/jens/acl2027_pos/04_experiments/outputs/'
ROOT = '/home/jens/acl2027_pos'
FIG = ROOT + '/paper_P14/figures/'
C = {'blue': '#2C6E9B', 'orange': '#D97706', 'green': '#2A9D8F', 'red': '#B23A48', 'gray': '#6B7280', 'purple': '#6D5BD0'}
plt.rcParams.update({'font.family': 'serif', 'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'xtick.labelsize': 6, 'ytick.labelsize': 6, 'axes.labelsize': 6.5, 'legend.fontsize': 5.8,
                     'xtick.major.pad': 1.5, 'ytick.major.pad': 1.5, 'axes.labelpad': 2.6})

COL = 3.35  # printed \columnwidth in inches
R = json.load(open(O + 'p14_rev5_results.json'))
BS = [0.1, 0.3, 0.5, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0]
KS = ['2', '3', '5']

# ---------- fig2 main bars (test, v5 numbers from tab:main) ----------
meth = ['CLIP', 'PRF', 'row/col softmax', 'CSLS', 'Inverted Softmax',
        'RCCR', 'RCCR-S']
r1 = [79.30, 79.30, 83.80, 82.90, 85.30, 86.40, 86.30]
mr = [90.80, 90.17, 92.97, 92.63, 93.47, 93.40, 93.77]
y = np.arange(len(meth))[::-1]
fig, ax = plt.subplots(figsize=(COL * 0.98, 1.70)); w = .38
b1 = ax.barh(y + w / 2, r1, w, label='R@1', color=C['blue'])
b2 = ax.barh(y - w / 2, mr, w, label='mean recall', color=C['orange'])
for b, v in zip(b1, r1): ax.text(v + .3, b.get_y() + b.get_height() / 2, f'{v:.1f}', va='center', fontsize=4.6)
for b, v in zip(b2, mr): ax.text(v + .3, b.get_y() + b.get_height() / 2, f'{v:.1f}', va='center', fontsize=4.6)
ax.set_yticks(y); ax.set_yticklabels(meth, fontsize=5.6); ax.set_xlim(76, 99)
ax.set_xlabel('Score (%)', labelpad=5.0); ax.set_xticks([78, 81, 84, 87, 90, 93, 96])
ax.legend(fontsize=5.6, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=2, handlelength=1.1, columnspacing=1.0)
fig.savefig(FIG + 'fig2_main_bars.pdf', bbox_inches='tight', pad_inches=0.07); plt.close(fig)

# ---------- fig3 val heatmap (extended grid) ----------
g = R['flickr_b32']['val']['global']['grid_R1']
M = np.array([[g[k][str(b)] * 100 for b in BS] for k in KS])
fig, ax = plt.subplots(figsize=(COL * 0.90, 1.55)); im = ax.imshow(M, aspect='auto', cmap='viridis')
for i in range(len(KS)):
    for j in range(len(BS)):
        ax.text(j, i, f'{M[i, j]:.1f}', ha='center', va='center', fontsize=5.0,
                color='white' if M[i, j] < M.max() - 1.6 else 'black')
ax.set_xticks(range(len(BS))); ax.set_xticklabels([str(b) for b in BS], fontsize=5.2)
ax.set_yticks(range(len(KS))); ax.set_yticklabels(KS, fontsize=6)
ax.set_xlabel('$\\beta$'); ax.set_ylabel('group top-$k$')
cb = fig.colorbar(im, ax=ax, shrink=.9, pad=.02); cb.ax.tick_params(labelsize=5); cb.set_label('val R@1 (%)', fontsize=5.5)
fig.savefig(FIG + 'fig3_val_heatmap.pdf', bbox_inches='tight', pad_inches=0.07); plt.close(fig)

# ---------- fig4 test beta curves ----------
tg = R['flickr_b32']['test']['global']['grid_R1']
fig, ax = plt.subplots(figsize=(COL * 0.95, 1.6))
for k, col, mk in zip(KS, [C['blue'], C['orange'], C['green']], ['o', 's', '^']):
    ax.plot(BS, [tg[k][str(b)] * 100 for b in BS], marker=mk, label=f'k={k}', color=col, ms=2.6, lw=1.0)
ax.axhline(82.9, ls='--', lw=.7, color=C['gray'], label='CSLS')
ax.set_xlabel('$\\beta$'); ax.set_ylabel('test R@1 (%)')
ax.legend(fontsize=5.6, frameon=False, loc='lower right')
ax.set_xticks(BS); ax.set_xticklabels([str(b) for b in BS], fontsize=5.4)
fig.savefig(FIG + 'fig4_test_beta.pdf', bbox_inches='tight', pad_inches=0.07); plt.close(fig)

# ---------- app_val_test_beta (dual panel, 11 points) ----------
fig, axes = plt.subplots(1, 2, figsize=(COL, 1.62), sharey=True)
for ax, split, base, sel in [(axes[0], 'val', 83.14, (2.5, 88.26)), (axes[1], 'test', 82.90, (2.5, 86.40))]:
    gg = R['flickr_b32'][split]['global']['grid_R1']
    for k, col, mk in zip(KS, [C['blue'], C['orange'], C['green']], ['o', 's', '^']):
        ax.plot(BS, [gg[k][str(b)] * 100 for b in BS], marker=mk, label=f'k={k}', color=col, ms=2.2, lw=.9)
    ax.axhline(base, ls='--', lw=.7, color=C['gray'])
    ax.scatter([sel[0]], [sel[1]], s=26, facecolors='none', edgecolors=C['red'], lw=1.0, zorder=5)
    ax.set_xlabel('$\\beta$'); ax.set_title(split, fontsize=6.5, pad=2)
    ax.set_xticks([0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]); ax.tick_params(labelsize=5.4)
axes[0].set_ylabel('R@1 (%)'); axes[0].legend(fontsize=5.4, frameon=False, loc='lower right', handlelength=1.1)
fig.tight_layout(pad=0.15, w_pad=0.6)
fig.savefig(FIG + 'app_val_test_beta.pdf', bbox_inches='tight', pad_inches=0.07); plt.close(fig)

# ---------- app_recall_cdf (RCCR at beta=2.5) ----------
def csls(S, k=10):
    r = np.sort(S, axis=1)[:, -k:].mean(1); c = np.sort(S, axis=0)[-k:, :].mean(0)
    return 2 * S - r[:, None] - c[None, :]
def sinkhorn(S, tau, iters=30):
    n, m = S.shape
    K = np.exp((S - S.max()) / tau).astype(np.float64) + 1e-300
    u = np.ones(n); v = np.ones(m)
    for _ in range(iters):
        u = (1 / n) / (K @ v); v = (1 / m) / (K.T @ u)
    return K * u[:, None] * v[None, :]
def lse(a, axis):
    m = a.max(axis=axis, keepdims=True)
    return m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))
def ranks_i2t(M, ci):
    return np.array([np.where(ci[np.argsort(-M[i], kind='stable')] == i)[0][0] + 1 for i in range(len(M))])

z = np.load(O + 'flickr_clip_feats.npz')
im = z['im'].astype(np.float32); tx = z['tx'].astype(np.float32); ci = z['cap_img'].astype(int)
S = im @ tx.T; nI, nC = S.shape
Sc = csls(S, 10)
G = np.repeat(np.sort(S.reshape(nI, nC // 5, 5), axis=2)[:, :, -5:].mean(2), 5, axis=1)
IS = (S - 0.01 * lse(S / 0.01, axis=0)).astype(np.float32)
SN = sinkhorn(S, 0.01)
RCCR = (Sc + 2.5 * G).astype(np.float32)
mk = {'CLIP': S, 'CSLS': Sc, 'IS': IS, 'RCCR': RCCR}
rk = {k: ranks_i2t(M, ci) for k, M in mk.items()}
print('CHECK r@1:', {k: round(float((v <= 1).mean()) * 100, 2) for k, v in rk.items()})
print('CHECK mR:', {k: round(float(np.mean([(v <= q).mean() for q in (1, 5, 10)])) * 100, 2) for k, v in rk.items()})
Ks = [1, 2, 3, 5, 10, 20, 50, 100, 500, 1000]
fig, ax = plt.subplots(figsize=(COL, 1.68))
for k, c, ls in [('CLIP', C['gray'], '--'), ('CSLS', C['blue'], '-'), ('IS', C['red'], '-'), ('RCCR', C['orange'], '-')]:
    ax.plot(Ks, [(rk[k] <= q).mean() * 100 for q in Ks], marker='.', color=c, ls=ls, label=k, ms=2.5, lw=.9)
ax.set_xscale('log'); ax.set_xlabel('rank cutoff (log)'); ax.set_ylabel('recall (%)')
ax.legend(fontsize=5.5, frameon=False, ncol=2, loc='lower right', handlelength=1.2, columnspacing=.9)
ax.set_ylim(78, 101)
fig.savefig(FIG + 'app_recall_cdf.pdf', bbox_inches='tight', pad_inches=0.07); plt.close(fig)

# ---------- app_kc_k1 ----------
fig, axes = plt.subplots(1, 2, figsize=(COL, 1.62))
kcs = [3, 5, 10, 20, 50]
val = [85.4, 84.42, 83.14, 82.35, 81.36]
test = [83.5, 83.2, 82.9, 82.4, 81.5]
ax = axes[0]
ax.plot(kcs, val, marker='o', color=C['blue'], label='CSLS val', ms=2.6, lw=.9)
ax.plot(kcs, test, marker='s', color=C['orange'], label='CSLS test', ms=2.6, lw=.9)
ax.scatter([3], [87.1], marker='*', s=40, color=C['green'], zorder=5, label='RCCR test\n($k_c{=}3$)')
ax.set_xscale('log'); ax.set_xticks(kcs); ax.set_xticklabels([str(k) for k in kcs], fontsize=5.2)
ax.xaxis.set_minor_formatter(plt.NullFormatter()); ax.xaxis.set_minor_locator(plt.NullLocator())
ax.set_xlabel('$k_c$'); ax.set_ylabel('R@1 (%)'); ax.set_title('CSLS neighborhood', fontsize=6.2, pad=2)
ax.legend(fontsize=4.8, frameon=False, loc='upper right', handlelength=.9, labelspacing=.35, borderpad=.1)
ax.set_ylim(80, 90)
ax = axes[1]
kk = ['1', '2', '3', '5']
vv = [80.9, 83.9, 84.8, 86.4]
bars = ax.bar(range(len(kk)), vv, color=[C['red'], C['blue'], C['blue'], C['green']], width=.58)
for b, v in zip(bars, vv): ax.text(b.get_x() + b.get_width() / 2, v + .2, f'{v:.1f}', ha='center', fontsize=5.2)
ax.axhline(82.9, ls='--', lw=.7, color=C['gray'])
ax.text(3.42, 82.3, 'CSLS', fontsize=5.2, color=C['gray'], ha='right')
ax.set_xticks(range(len(kk))); ax.set_xticklabels([f'k={k}' for k in kk], fontsize=5.4)
ax.set_ylim(79, 88.4); ax.set_title('test R@1 at $\\beta{=}2.5$', fontsize=6.2, pad=2)
fig.tight_layout(pad=0.15, w_pad=0.6)
fig.savefig(FIG + 'app_kc_k1.pdf', bbox_inches='tight', pad_inches=0.07); plt.close(fig)

# ---------- app_halfquery (Flickr, 500 queries, seeds 0/1) ----------
hq = json.load(open(O + 'p14_p20_halfquery.json'))
names = ['CLIP', 'CSLS', 'Inv. Softmax', 'RCCR']
keys = ['clip', 'csls', 'is_tau0.01']
seed0 = [hq['0'][k]['R@1'] * 100 for k in keys] + [84.6]
seed1 = [hq['1'][k]['R@1'] * 100 for k in keys] + [86.2]
x = np.arange(len(names)); w = .38
fig, ax = plt.subplots(figsize=(COL, 1.66))
b1 = ax.bar(x - w / 2, seed0, w, label='seed 0', color=C['blue'])
b2 = ax.bar(x + w / 2, seed1, w, label='seed 1', color=C['orange'])
for b, v in zip(b1, seed0): ax.text(b.get_x() + b.get_width() / 2, v + .2, f'{v:.1f}', ha='center', fontsize=4.8)
for b, v in zip(b2, seed1): ax.text(b.get_x() + b.get_width() / 2, v + .2, f'{v:.1f}', ha='center', fontsize=4.8)
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=5.2); ax.set_ylim(74, 90); ax.set_ylabel('R@1 (%)')
ax.legend(fontsize=5.2, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=2, handlelength=1.1, columnspacing=1.2, borderpad=.1)
ax.set_ylim(74, 93)
fig.savefig(FIG + 'app_halfquery.pdf', bbox_inches='tight', pad_inches=0.07); plt.close(fig)

print('P14 v5 figures done')
