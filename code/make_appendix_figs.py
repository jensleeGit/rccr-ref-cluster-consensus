import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O='/home/jens/acl2027_pos/04_experiments/outputs/'; ROOT='/home/jens/acl2027_pos'
C={'blue':'#2C6E9B','orange':'#D97706','green':'#2A9D8F','red':'#B23A48','gray':'#6B7280'}
plt.rcParams.update({'font.family':'serif','font.size':8.5,'axes.spines.top':False,'axes.spines.right':False})
# ---- P11 appendix fig: per-scenario accuracy bars (linear pool)
e=json.load(open(O+'p11_extra.json'))
rows=e['per_scenario_tests']; sc=[r['scenario'] for r in rows]
fig,ax=plt.subplots(figsize=(6.2,2.6)); x=np.arange(len(sc)); w=0.27
ax.bar(x-w,[r['none']*100 for r in rows],w,label='query-only',color=C['gray'])
ax.bar(x,[r['all']*100 for r in rows],w,label='all-retrieved',color=C['red'])
ax.bar(x+w,[r['qaef']*100 for r in rows],w,label='QAEF (linear, λ=2)',color=C['green'])
ax.set_xticks(x); ax.set_xticklabels(sc,fontsize=7.5,rotation=20,ha='right'); ax.set_ylabel('Accuracy (%)'); ax.legend(fontsize=7,frameon=False,ncol=3,loc='lower center',bbox_to_anchor=(0.5,1.0)); ax.set_ylim(20,80)
fig.savefig(ROOT+'/paper_P11/figures/app_scenario_bars.pdf',bbox_inches='tight'); plt.close(fig)
# ---- P14 appendix fig: val/test beta curves + k=1 + subsample R@1
d14=json.load(open(O+'p14_p20_results.json')); bs=[0.1,0.3,0.5,0.8,1.0]
vg=d14['p14']['val_grid_R1']; tg=json.load(open(O+'p14_test_grid.json'))
fig,axs=plt.subplots(1,2,figsize=(6.6,2.5))
for k,col,mk in [(2,C['blue'],'o'),(3,C['orange'],'s'),(5,C['green'],'^')]:
    axs[0].plot(bs,[vg[f'k{k}_b{b}']*100 for b in bs],marker=mk,color=col,label=f'val k={k}')
    axs[1].plot(bs,[tg[str(k)][str(b)]['R@1']*100 for b in bs],marker=mk,color=col,label=f'test k={k}')
for ax,lab in zip(axs,['validation R@1 (%)','test R@1 (%)']):
    ax.axhline(83.14 if 'validation' in lab else 82.90,ls='--',lw=.8,color=C['gray'],label='CSLS'); ax.set_xlabel('$\\beta$'); ax.set_ylabel(lab); ax.legend(fontsize=6.5,frameon=False)
fig.savefig(ROOT+'/paper_P14/figures/app_val_test_beta.pdf',bbox_inches='tight'); plt.close(fig)
# P14 break examples table data
exbr=json.load(open(O+'appendices_extra.json'))['rccr_examples']['break']
print('P14 break examples:', json.dumps(exbr,ensure_ascii=False)[:600])
# ---- P20 appendix fig: convergence + test tau curves
d20=json.load(open(O+'p14_p20_extra.json'))
curve=d20['test']['sinkhorn_iter_curve']; its=[r['iter'] for r in curve]
fig,axs=plt.subplots(1,2,figsize=(6.6,2.5))
axs[0].semilogy(its,[r['row_viol'] for r in curve],'o-',color=C['blue'],label='row-marginal violation')
axs[0].set_xlabel('Sinkhorn iterations'); axs[0].set_ylabel('max row violation'); axs[0].set_xscale('log')
ax2=axs[0].twinx(); ax2.plot(its,[r['i2t_R1']*100 for r in curve],'s--',color=C['green'],label='i2t R@1 (%)'); ax2.set_ylabel('i2t R@1 (%)'); ax2.spines['top'].set_visible(False)
axs[0].legend(fontsize=6.5,frameon=False,loc='center right'); ax2.legend(fontsize=6.5,frameon=False,loc='lower right')
taus=[0.005,0.01,0.015,0.02,0.03,0.05]
raw=d20['test']['sn_raw']; csls=d20['test']['sn_csls']
axs[1].plot(taus,[raw[str(t)]['i2t']['R@1']*100 for t in taus],'o-',color=C['blue'],label='raw SN i2t')
axs[1].plot(taus,[csls[str(t)]['i2t']['R@1']*100 for t in taus],'s-',color=C['orange'],label='CSLS+SN i2t')
axs[1].plot(taus,[raw[str(t)]['t2i']['R@1']*100 for t in taus],'o--',color=C['blue'],alpha=.6,label='raw SN t2i')
axs[1].plot(taus,[csls[str(t)]['t2i']['R@1']*100 for t in taus],'s--',color=C['orange'],alpha=.6,label='CSLS+SN t2i')
axs[1].set_xlabel('$\\tau$'); axs[1].set_ylabel('test R@1 (%)'); axs[1].legend(fontsize=6,frameon=False,ncol=2)
fig.savefig(ROOT+'/paper_P20/figures/app_conv_tau.pdf',bbox_inches='tight'); plt.close(fig)
print('appendix figs done')
