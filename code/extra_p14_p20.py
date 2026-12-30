"""P14/P20 extra analyses: IS/DSL/SN baselines, SN+RCCR combos, P20 tau sweep raw vs CSLS,
Sinkhorn convergence, marginal violations, block/streaming approximations."""
import numpy as np, json
O='/home/jens/acl2027_pos/04_experiments/outputs/'
def load(f): return np.load(O+f)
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
def sinkhorn(S,tau,iters=30,ret_hist=False):
    nI,nC=S.shape; row=1.0/nI; col=1.0/nC
    K=np.exp((S-S.max())/tau).astype(np.float64)+1e-300
    u=np.ones(nI); v=np.ones(nC); hist=[]
    for it in range(1,iters+1):
        u=row/(K@v); v=col/(K.T@u)
        if ret_hist and it in (1,2,3,5,10,20,30,50,100):
            P=K*u[:,None]*v[None,:]
            hist.append({'iter':it,'row_viol':float(np.abs(P.sum(1)-row).max()),'col_viol':float(np.abs(P.sum(0)-col).max())})
    P=K*u[:,None]*v[None,:]
    if ret_hist: return P,hist
    return P
def lse(a,axis): m=a.max(axis=axis,keepdims=True); return m+np.log(np.exp(a-m).sum(axis=axis,keepdims=True))
def inv_softmax_i2t(S,tau):
    return S - tau*lse(S/tau,axis=0)   # target-wise over query images
def inv_softmax_t2i(S,tau):
    return S - tau*lse(S/tau,axis=1)   # target-wise over query captions (for t2i, matrix transposed use)
def rcsoft(S,tau=0.02):
    R=np.exp((S-S.max(1,keepdims=True))/tau); R/=R.sum(1,keepdims=True)
    C=np.exp((S-S.max(0,keepdims=True))/tau); C/=C.sum(0,keepdims=True)
    return 0.5*(R+C)
def rccr(base,raw,ci,nI,k,beta):
    R=raw.reshape(nI,nI if raw.shape[0]==nI else nI,5) if False else None
    nC=raw.shape[1]; G=np.sort(raw.reshape(nI,nC//5,5),axis=2)[:,:,-k:].mean(2)
    assert G.shape==(nI,nC//5), (G.shape,nI,nC)
    return base+beta*np.repeat(G,5,axis=1)
out={}
for tag,f in [('test','flickr_clip_feats.npz'),('val','flickr_clip_val_feats.npz')]:
    z=load(f); im=z['im'].astype(np.float32); tx=z['tx'].astype(np.float32); ci=z['cap_img'].astype(int); S=im@tx.T
    nI=len(im); nC=len(tx)
    out[tag]={'nI':nI,'nC':nC}
    Sc=csls(S,10)
    out[tag]['clip']={'i2t':summ(ranks_i2t(S,ci)),'t2i':summ(ranks_t2i(S.T,ci))}
    out[tag]['csls']={'i2t':summ(ranks_i2t(Sc,ci)),'t2i':summ(ranks_t2i(Sc.T,ci))}
    out[tag]['rowcol_softmax']={'i2t':summ(ranks_i2t(rcsoft(S),ci)),'t2i':summ(ranks_t2i(rcsoft(S).T,ci))}
    # IS grid
    out[tag]['inv_softmax']={}
    for tau in [0.005,0.01,0.015,0.02,0.03,0.05]:
        Si=inv_softmax_i2t(S,tau); St=inv_softmax_t2i(S,tau).T
        out[tag]['inv_softmax'][str(tau)]={'i2t':summ(ranks_i2t(Si,ci)),'t2i':summ(ranks_t2i(St,ci))}
    # SN on raw S and on CSLS: tau grid
    out[tag]['sn_raw']={}; out[tag]['sn_csls']={}
    for tau in [0.005,0.01,0.015,0.02,0.03,0.05]:
        P=sinkhorn(S,tau); out[tag]['sn_raw'][str(tau)]={'i2t':summ(ranks_i2t(P,ci)),'t2i':summ(ranks_t2i(P.T,ci))}
        Pc=sinkhorn(Sc,tau); out[tag]['sn_csls'][str(tau)]={'i2t':summ(ranks_i2t(Pc,ci)),'t2i':summ(ranks_t2i(Pc.T,ci))}
    # RCCR test grid (val k,b selection known); compute full grid on both splits quickly
    out[tag]['rccr_grid']={}
    for k in [2,3,5]:
        for beta in [0.1,0.3,0.5,0.8,1.0]:
            S_r=rccr(Sc,S,ci,nI,k,beta)
            out[tag]['rccr_grid'][f'k{k}_b{beta}']=summ(ranks_i2t(S_r,ci))['R@1']
    # SN + group consensus combos: Sinkhorn( S + beta*G ) on raw S and on CSLS
    out[tag]['sn_rccr_combo']={}
    for base_name,base in [('csls',Sc),('raw',S)]:
        for tau in [0.01,0.02]:
            for k in [5]:
                for beta in [0.1,0.3,0.5,0.8,1.0]:
                    R=base.copy()
                    G=np.sort(S.reshape(nI,nC//5,5),axis=2)[:,:,-k:].mean(2)
                    R=R+beta*np.repeat(G,5,axis=1)
                    P=sinkhorn(R,tau)
                    out[tag]['sn_rccr_combo'][f'{base_name}_tau{tau}_k{k}_b{beta}']={'i2t':summ(ranks_i2t(P,ci))['R@1'],'t2i':summ(ranks_t2i(P.T,ci))['R@1']}
    # alt: add beta*G to log P of SN (equivalent to base+tau*beta*G then SN for Sinkhorn base)
    # P20 convergence + marginal violations on test
    if tag=='test':
        P,h=sinkhorn(Sc,0.02,iters=100,ret_hist=True)
        out[tag]['sinkhorn_convergence']=h
        P30,h30=sinkhorn(Sc,0.02,iters=30,ret_hist=True)
        out[tag]['sinkhorn_30_viol']={'row_max':float(np.abs(P30.sum(1)-1.0/nI).max()),'col_max':float(np.abs(P30.sum(0)-1.0/nC).max())}
        # chunked/streaming approximations (i2t)
        out[tag]['streaming']={}
        out[tag]['streaming']['chunked']={}
        for B in [100,250,500]:
            scores=np.zeros((nI,nC))
            for s in range(0,nI,B):
                e=min(s+B,nI)
                sub=Sc[s:e]
                # sinkhorn on chunk x gallery with row marginal 1/(e-s), col 1/nC
                K=np.exp((sub-sub.max())/0.02).astype(np.float64)+1e-300
                u=np.ones(e-s); v=np.ones(nC)
                for _ in range(30):
                    u=(1.0/(e-s))/(K@v); v=(1.0/nC)/(K.T@u)
                scores[s:e]=K*u[:,None]*v[None,:]
            out[tag]['streaming']['chunked'][str(B)]={'i2t':summ(ranks_i2t(scores,ci))}
        # bank-based: column scaling from a bank of queries (val or subset of test)
        zv=load('flickr_clip_val_feats.npz'); imv=zv['im'].astype(np.float32); txv=zv['tx'].astype(np.float32)
        # bank = val images against the SAME test caption gallery (texts differ between val and test! use test tx)
        # Build bank matrix using val images and test captions
        Sb=imv@tx.T
        K=np.exp((Sb-Sb.max())/0.02).astype(np.float64)+1e-300
        nb=len(imv); u=np.ones(nb); v=np.ones(nC)
        for _ in range(30):
            u=(1.0/nb)/(K@v); v=(1.0/nC)/(K.T@u)
        # score test queries using column scaling v (u does not affect row ranking)
        S_bank=Sc*v[None,:]
        out[tag]['streaming']['val_bank_colscale']={'i2t':summ(ranks_i2t(S_bank,ci))}
        # small test bank: use B test images to compute v, evaluate all test rows (still transductive-lite)
        for B in [50,100,250]:
            K=np.exp((Sc[:B]-Sc[:B].max())/0.02).astype(np.float64)+1e-300
            ub=np.ones(B); v=np.ones(nC)
            for _ in range(30):
                ub=(1.0/B)/(K@v); v=(1.0/nC)/(K.T@ub)
            Sb2=Sc*v[None,:]
            out[tag]['streaming'][f'test_bank{B}_colscale']={'i2t':summ(ranks_i2t(Sb2,ci))}
json.dump(out,open(O+'p14_p20_extra.json','w'),indent=1)
print(json.dumps({k:v for k,v in out['test'].items() if k in ('clip','csls','rowcol_softmax','sinkhorn_30_viol','sinkhorn_convergence','streaming')},indent=1)[:4000])
print('IS val/test i2t R@1:', {t:{k:v['i2t']['R@1'] for k,v in out[t]['inv_softmax'].items()} for t in ['val','test']})
print('SN raw i2t R@1:', {t:{k:v['i2t']['R@1'] for k,v in out[t]['sn_raw'].items()} for t in ['val','test']})
print('SN csls i2t R@1:', {t:{k:v['i2t']['R@1'] for k,v in out[t]['sn_csls'].items()} for t in ['val','test']})
print('combo test:', sorted(out['test']['sn_rccr_combo'].items(), key=lambda x: -x[1]['i2t'])[:8])
print('combo val:', sorted(out['val']['sn_rccr_combo'].items(), key=lambda x: -x[1]['i2t'])[:8])
