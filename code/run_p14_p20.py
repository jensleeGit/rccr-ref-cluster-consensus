"""P14 RCCR (image->text) + P20 Sinkhorn (bidirectional) official Flickr30K evaluation."""
import numpy as np, json, os
O='/home/jens/acl2027_pos/04_experiments/outputs'
def load(f):
 z=np.load(O+'/'+f); im=z['im'].astype(np.float32); tx=z['tx'].astype(np.float32); ci=z['cap_img'].astype(int); S=im@tx.T; return im,tx,ci,S
def ranks_i2t(S,ci):
 nI=len(S); out=np.zeros(nI,dtype=int)
 for i in range(nI):
  order=np.argsort(-S[i],kind='stable'); out[i]=np.where(ci[order]==i)[0][0]+1
 return out
def ranks_t2i(St,ci):
 nC=St.shape[0]; out=np.zeros(nC,dtype=int)
 for j in range(nC):
  order=np.argsort(-St[j],kind='stable'); out[j]=np.where(order==ci[j])[0][0]+1
 return out
def summ(r): return {'R@1':float((r<=1).mean()),'R@5':float((r<=5).mean()),'R@10':float((r<=10).mean()),'mR':float(r.mean())}
def csls(S,k=10):
 r=np.sort(S,axis=1)[:,-k:].mean(1); c=np.sort(S,axis=0)[-k:,:].mean(0); return 2*S-r[:,None]-c[None,:]
def rccr(base,raw,ci,nI,k,beta):
 R=raw.reshape(nI,nI,5); G=np.sort(R,axis=2)[:,:,-k:].mean(2)
 return base+beta*np.repeat(G,5,axis=1)
def prf_i2t(im,tx,ci,S,alpha=0.1,k=1,temp=0.07):
 nI=len(im); idx=np.argsort(-S,axis=1)[:,:k]; vals=np.take_along_axis(S,idx,1); w=np.exp(vals/temp); w/=w.sum(1,keepdims=True)
 qexp=im+alpha*np.einsum('ik,ikd->id',w,tx[idx]); qexp/=np.linalg.norm(qexp,axis=1,keepdims=True); return qexp@tx.T
def sinkhorn(S,tau,iters=30):
 nI,nC=S.shape; row=1.0/nI; col=1.0/nC
 K=np.exp((S-S.max())/tau).astype(np.float64)+1e-300
 u=np.ones(nI); v=np.ones(nC)
 for _ in range(iters):
  u=row/(K@v); v=col/(K.T@u)
 return K*u[:,None]*v[None,:]
def boot_i2t(Sa,Sb,ci,n_boot=1000,seed=0):
 rng=np.random.RandomState(seed); nI=len(Sa); ra=ranks_i2t(Sa,ci); rb=ranks_i2t(Sb,ci); ds=[]; dm=[]
 for _ in range(n_boot):
  ii=rng.randint(0,nI,nI); ds.append(float((rb[ii]<=1).mean()-(ra[ii]<=1).mean())); dm.append(float(rb[ii].mean()-ra[ii].mean()))
 return {'r1_mean':float(np.mean(ds)),'r1_ci':[float(np.percentile(ds,2.5)),float(np.percentile(ds,97.5))],'mr_mean':float(np.mean(dm)),'mr_ci':[float(np.percentile(dm,2.5)),float(np.percentile(dm,97.5))]}
def boot_t2i(Sa,Sb,ci,n_boot=1000,seed=0):
 # Sa,Sb are nC x nI ; resample images and their 5 captions
 rng=np.random.RandomState(seed); nI=Sa.shape[1]; ra=ranks_t2i(Sa,ci); rb=ranks_t2i(Sb,ci); ds=[]; dm=[]
 cap_by=[[j for j in range(len(ci)) if ci[j]==i] for i in range(nI)]
 for _ in range(n_boot):
  ii=rng.randint(0,nI,nI); ci_idx=np.concatenate([cap_by[i] for i in ii]); ds.append(float((rb[ci_idx]<=1).mean()-(ra[ci_idx]<=1).mean())); dm.append(float(rb[ci_idx].mean()-ra[ci_idx].mean()))
 return {'r1_mean':float(np.mean(ds)),'r1_ci':[float(np.percentile(ds,2.5)),float(np.percentile(ds,97.5))],'mr_mean':float(np.mean(dm)),'mr_ci':[float(np.percentile(dm,2.5)),float(np.percentile(dm,97.5))]}
# load val/test
imv,txv,civ,Sv=load('flickr_clip_val_feats.npz'); imt,txt,cit,St=load('flickr_clip_feats.npz')
nIv=len(imv); nIt=len(imt)
# ---- P14 tune on val
base_v=summ(ranks_i2t(Sv,civ)); Scv=csls(Sv,10); csls_v=summ(ranks_i2t(Scv,civ))
p14_grid={}
for k in [2,3,5]:
 for beta in [0.1,0.3,0.5,0.8,1.0]:
  p14_grid[f'k{k}_b{beta}']=summ(ranks_i2t(rccr(Scv,Sv,civ,nIv,k,beta),civ))['R@1']
best14=max(p14_grid,key=p14_grid.get); k14=int(best14.split('_')[0][1:]); b14=float(best14.split('_')[1][1:])
# ---- P20 tune on val
Scalv=csls(Sv,10); grid20={}
for tau in [0.01,0.02,0.03,0.05]:
 P=sinkhorn(Scalv,tau); i2=summ(ranks_i2t(P,civ)); t2=summ(ranks_t2i(P.T,civ)); grid20[str(tau)]={'i2t_R1':i2['R@1'],'t2i_R1':t2['R@1'],'mR':(i2['mR']+t2['mR'])/2,'avg_R1':(i2['R@1']+t2['R@1'])/2}
best20=max(grid20,key=lambda t:grid20[t]['avg_R1']); tau20=float(best20)
# ---- test evaluation
Sct=csls(St,10)
res={'n_test_images':nIt,'n_test_caps':len(cit),'p14':{'val_baselines':{'clip':base_v,'csls':csls_v},'val_grid_R1':p14_grid,'chosen':{'k':k14,'beta':b14}},
 'p20':{'val_grid':grid20,'chosen_tau':tau20},'test':{}}
# baselines on test
res['test']['clip']={'i2t':summ(ranks_i2t(St,cit)),'t2i':summ(ranks_t2i(St.T,cit))}
res['test']['csls']={'i2t':summ(ranks_i2t(Sct,cit)),'t2i':summ(ranks_t2i(Sct.T,cit))}
# PRF i2t
S_prf=prf_i2t(imt,txt,cit,St,alpha=0.1,k=1); res['test']['prf_i2t']={'i2t':summ(ranks_i2t(S_prf,cit))}
# row-col softmax baseline
def rcsoft(S,tau=0.02):
 R=np.exp((S-S.max(1,keepdims=True))/tau); R/=R.sum(1,keepdims=True)
 C=np.exp((S-S.max(0,keepdims=True))/tau); C/=C.sum(0,keepdims=True)
 return 0.5*(R+C)
S_rcs=rcsoft(St,0.02); res['test']['rowcol_softmax']={'i2t':summ(ranks_i2t(S_rcs,cit)),'t2i':summ(ranks_t2i(S_rcs.T,cit))}
# P14 test
S_r=rccr(Sct,St,cit,nIt,k14,b14); res['test']['rccr']={'i2t':summ(ranks_i2t(S_r,cit))}
res['test']['rccr_significance']={'vs_csls':boot_i2t(Sct,S_r,cit),'vs_clip':boot_i2t(St,S_r,cit)}
# P20 test
P_t=sinkhorn(Sct,tau20); res['test']['bgs']={'i2t':summ(ranks_i2t(P_t,cit)),'t2i':summ(ranks_t2i(P_t.T,cit))}
res['test']['bgs_significance']={'vs_csls_i2t':boot_i2t(Sct,P_t,cit),'vs_csls_t2i':boot_t2i(Sct.T,P_t.T,cit)}
# criteria
i2r=res['test']['bgs']['i2t']['R@1']; t2r=res['test']['bgs']['t2i']['R@1']; i2b=res['test']['csls']['i2t']['R@1']; t2b=res['test']['csls']['t2i']['R@1']
res['criteria']={'p14_i2t_vs_clip':res['test']['rccr']['i2t']['R@1']-base_v['R@1'],'p14_i2t_vs_csls':res['test']['rccr']['i2t']['R@1']-csls_v['R@1'],
 'p14_ci_lower':res['test']['rccr_significance']['vs_csls']['r1_ci'][0],
 'p20_i2t_vs_csls':i2r-i2b,'p20_t2i_vs_csls':t2r-t2b,'p20_mr_delta':((res['test']['bgs']['i2t']['mR']+res['test']['bgs']['t2i']['mR'])/2 - (res['test']['csls']['i2t']['mR']+res['test']['csls']['t2i']['mR'])/2),
 'p20_ci_i2t':res['test']['bgs_significance']['vs_csls_i2t']['r1_ci'],'p20_ci_t2i':res['test']['bgs_significance']['vs_csls_t2i']['r1_ci']}
json.dump(res,open(O+'/p14_p20_results.json','w'),indent=1)
print(json.dumps(res,indent=1))
