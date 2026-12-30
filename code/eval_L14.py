"""Second-encoder (CLIP ViT-L/14) evaluation of P14/P20 methods on Flickr30K val+test."""
import numpy as np, json
O='/home/jens/acl2027_pos/04_experiments/outputs/'
def load(f): return np.load(O+f)
def ranks_i2t(S,ci):
    out=np.zeros(len(S),dtype=int)
    for i in range(len(S)):
        order=np.argsort(-S[i],kind='stable'); out[i]=np.where(ci[order]==i)[0][0]+1
    return out
def ranks_t2i(St,ci):
    out=np.zeros(St.shape[0],dtype=int)
    for j in range(St.shape[0]):
        order=np.argsort(-St[j],kind='stable'); out[j]=np.where(order==ci[j])[0][0]+1
    return out
def summ(r): return {'R@1':float((r<=1).mean()),'R@5':float((r<=5).mean()),'R@10':float((r<=10).mean()),'mR':float(r.mean())}
def csls(S,k=10):
    r=np.sort(S,axis=1)[:,-k:].mean(1); c=np.sort(S,axis=0)[-k:,:].mean(0); return 2*S-r[:,None]-c[None,:]
def sinkhorn(S,tau,iters=30):
    n,m=S.shape; row=1.0/n; col=1.0/m
    K=np.exp((S-S.max())/tau).astype(np.float64)+1e-300
    u=np.ones(n); v=np.ones(m)
    for _ in range(iters):
        u=row/(K@v); v=col/(K.T@u)
    return K*u[:,None]*v[None,:]
def lse(a,axis): m=a.max(axis=axis,keepdims=True); return m+np.log(np.exp(a-m).sum(axis=axis,keepdims=True))
def rccr(base,raw,ci,nI,k,beta):
    nC=raw.shape[1]; G=np.sort(raw.reshape(nI,nC//5,5),axis=2)[:,:,-k:].mean(2)
    return base+beta*np.repeat(G,5,axis=1)
def G5(raw,nI,k):
    nC=raw.shape[1]; G=np.sort(raw.reshape(nI,nC//5,5),axis=2)[:,:,-k:].mean(2); return np.repeat(G,5,axis=1)
out={}
data={}
for tag,f in [('val','flickr_L14_val_feats.npz'),('test','flickr_L14_test_feats.npz')]:
    z=load(f); im=z['im'].astype(np.float32); tx=z['tx'].astype(np.float32); ci=z['cap_img'].astype(int)
    S=im@tx.T; data[tag]=(im,tx,ci,S)
    out[tag]={'clip':{'i2t':summ(ranks_i2t(S,ci)),'t2i':summ(ranks_t2i(S.T,ci))}}
# tune tau (IS, SN) and (k,beta) for RCCR on val
r={}
imv,txv,civ,Sv=data['val']; nIv=len(imv)
Scv=csls(Sv,10)
r['csls_val']=summ(ranks_i2t(Scv,civ))['R@1']
is_val={}; sn_val={}; snc_val={}
for tau in [0.005,0.01,0.015,0.02,0.03,0.05]:
    Si=Sv-tau*lse(Sv/tau,axis=0); is_val[str(tau)]=summ(ranks_i2t(Si,civ))['R@1']
    sn_val[str(tau)]=summ(ranks_i2t(sinkhorn(Sv,tau),civ))['R@1']
    snc_val[str(tau)]=summ(ranks_i2t(sinkhorn(Scv,tau),civ))['R@1']
best_is=max(is_val,key=is_val.get); best_sn=max(sn_val,key=sn_val.get); best_snc=max(snc_val,key=snc_val.get)
grid={}
for k in [2,3,5]:
    for beta in [0.1,0.3,0.5,0.8,1.0]:
        grid[f'k{k}_b{beta}']=summ(ranks_i2t(rccr(Scv,Sv,civ,nIv,k,beta),civ))['R@1']
bestr=max(grid,key=grid.get); kk=int(bestr.split('_')[0][1:]); bb=float(bestr.split('_')[1][1:])
r.update({'is_val':is_val,'sn_val':sn_val,'sn_csls_val':snc_val,'rccr_val_grid':grid,
          'best':{'is_tau':best_is,'sn_tau':best_sn,'snc_tau':best_snc,'rccr_k':kk,'rccr_beta':bb}})
# test
imt,txt,cit,St=data['test']; nIt=len(imt); Sct=csls(St,10)
out['test']['csls']={'i2t':summ(ranks_i2t(Sct,cit)),'t2i':summ(ranks_t2i(Sct.T,cit))}
for name,M in [('is_i2t', St-float(best_is)*lse(St/float(best_is),axis=0)),
               ('sn_raw', sinkhorn(St,float(best_sn))),
               ('sn_csls', sinkhorn(Sct,float(best_snc))),
               ('rccr', rccr(Sct,St,cit,nIt,kk,bb))]:
    out['test'][name]={'i2t':summ(ranks_i2t(M,cit))}
    if name in ('sn_raw','sn_csls'):
        out['test'][name]['t2i']=summ(ranks_t2i(M.T,cit))
# combo on test with SN tau from raw selection, fixed k=5, beta=1.0
tau_combo=float(best_sn)
G=rccr(np.zeros_like(St),St,cit,nIt,5,1.0)
Pcombo=sinkhorn(St+G,tau_combo)
out['test']['combo_rawSN_G_beta1']={'i2t':summ(ranks_i2t(Pcombo,cit))}
out['val_summary']=r
json.dump(out,open(O+'eval_L14_results.json','w'),indent=1)
print(json.dumps(out,indent=1)[:5000])
