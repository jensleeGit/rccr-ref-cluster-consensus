"""Extra numbers for appendix tables: P11 grid McNemar, P14/P20 IS-SN τ selection, examples, timing."""
import json, numpy as np, time
from scipy.stats import binomtest
O='/home/jens/acl2027_pos/04_experiments/outputs/'
S='/home/jens/acl2027_work/04_experiments/outputs/'
# ---------- P11 grid with McNemar
def load(p): return {int(json.loads(l)['id']):json.loads(l) for l in open(p)}
none=load(S+'mrag_full_none.jsonl'); allr=load(S+'mrag_full_all.jsonl')
ids=sorted(none); y=np.array(['ABCD'.index(str(allr[i]['answer_choice'])) for i in ids])
Pn=np.array([none[i]['probs'] for i in ids]); Pa=np.array([allr[i]['probs'] for i in ids]); Pn/=Pn.sum(1,keepdims=True); Pa/=Pa.sum(1,keepdims=True)
pn=Pn.argmax(1)
def mcn(a,b):
    ca=a==y; cb=b==y; x=int((ca&~cb).sum()); z=int((~ca&cb).sum()); p=float(min(1,binomtest(min(x,z),x+z,.5).pvalue*2)) if x+z else 1.0
    return {'b':x,'c':z,'p':p}
grid=[0.0,0.5,1.0,1.5,2.0,2.5,3.0]
g11={'linear':{},'geometric':{}}
for l in grid:
    P=Pa+l*Pn; P/=P.sum(1,keepdims=True); g11['linear'][str(l)]={'acc':float((P.argmax(1)==y).mean()),**mcn(pn,P.argmax(1))}
    Q=Pa*(Pn**l); Q/=Q.sum(1,keepdims=True); g11['geometric'][str(l)]={'acc':float((Q.argmax(1)==y).mean()),**mcn(pn,Q.argmax(1))}
json.dump(g11,open(O+'p11_grid_full.json','w'),indent=1)
print('P11 grid full saved')

# ---------- Flickr helpers
def ranks_i2t(M,ci):
    out=np.zeros(len(M),dtype=int)
    for i in range(len(M)):
        out[i]=np.where(ci[np.argsort(-M[i],kind='stable')]==i)[0][0]+1
    return out
def ranks_t2i(St,ci):
    out=np.zeros(St.shape[0],dtype=int)
    for j in range(St.shape[0]):
        out[j]=np.where(np.argsort(-St[j],kind='stable')==ci[j])[0][0]+1
    return out
def summ(r): return {'R@1':float((r<=1).mean()),'R@5':float((r<=5).mean()),'R@10':float((r<=10).mean()),'mR':float(r.mean())}
def csls(S,k=10):
    r=np.sort(S,axis=1)[:,-k:].mean(1); c=np.sort(S,axis=0)[-k:,:].mean(0); return 2*S-r[:,None]-c[None,:]
def sinkhorn(S,tau,iters=30):
    n,m=S.shape; row=1.0/n; col=1.0/m
    K=np.exp((S-S.max())/tau).astype(np.float64)+1e-300
    u=np.ones(n); v=np.ones(m)
    for _ in range(iters): u=row/(K@v); v=col/(K.T@u)
    return K*u[:,None]*v[None,:]
def lse(a,axis): m=a.max(axis=axis,keepdims=True); return m+np.log(np.exp(a-m).sum(axis=axis,keepdims=True))
data={}
for tag,f in [('val','flickr_clip_val_feats.npz'),('test','flickr_clip_feats.npz')]:
    z=np.load(O+f); im=z['im'].astype(np.float32); tx=z['tx'].astype(np.float32); ci=z['cap_img'].astype(int); S_=im@tx.T
    data[tag]=(im,tx,ci,S_)
out={}
for tag in ['val','test']:
    im,tx,ci,S_=data[tag]
    res={'is':{},'sn_raw':{},'sn_csls':{}}
    Sc=csls(S_,10)
    for tau in [0.005,0.01,0.015,0.02,0.03,0.05]:
        ISi=S_-tau*lse(S_/tau,axis=0); ISt=S_-tau*lse(S_/tau,axis=1)
        res['is'][str(tau)]={'i2t':summ(ranks_i2t(ISi,ci)),'t2i':summ(ranks_t2i(ISt.T,ci))}
        P=sinkhorn(S_,tau); res['sn_raw'][str(tau)]={'i2t':summ(ranks_i2t(P,ci)),'t2i':summ(ranks_t2i(P.T,ci))}
        Pc=sinkhorn(Sc,tau); res['sn_csls'][str(tau)]={'i2t':summ(ranks_i2t(Pc,ci)),'t2i':summ(ranks_t2i(Pc.T,ci))}
    out[tag]=res
# val-selected per-direction tau for IS and SN
sel={}
for name in ['is','sn_raw','sn_csls']:
    best_i=max(out['val'][name],key=lambda t:out['val'][name][t]['i2t']['R@1'])
    best_t=max(out['val'][name],key=lambda t:out['val'][name][t]['t2i']['R@1'])
    sel[name]={'tau_i2t':best_i,'tau_t2i':best_t,
      'test_i2t_R1':out['test'][name][best_i]['i2t']['R@1'],'test_t2i_R1':out['test'][name][best_t]['t2i']['R@1'],
      'test_i2t':out['test'][name][best_i]['i2t'],'test_t2i':out['test'][name][best_t]['t2i']}
out['selected_per_direction']=sel
print('IS/SN val-selected:', json.dumps(sel,indent=1)[:1500])

# ---------- P14: beta large grid + error examples
im,tx,ci,S_=data['test']; nI=len(im); nC=len(tx); Sc=csls(S_,10)
G5=np.repeat(np.sort(S_.reshape(nI,nC//5,5),axis=2)[:,:,-5:].mean(2),5,axis=1)
big={}
for beta in [1.0,1.5,2.0,3.0,5.0,10.0]:
    big[str(beta)]=summ(ranks_i2t(Sc+beta*G5,ci))
out['rccr_beta_large']=big
# fix/break examples for RCCR vs CSLS (k=5,beta=0.8)
G=np.repeat(np.sort(S_.reshape(nI,nC//5,5),axis=2)[:,:,-5:].mean(2),5,axis=1)
Sr=Sc+0.8*G
r_c=ranks_i2t(Sc,ci); r_r=ranks_i2t(Sr,ci)
fix=np.where((r_c>1)&(r_r==1))[0]; brk=np.where((r_c==1)&(r_r>1))[0]
meta=json.load(open(O+'flickr_meta.json')); caps=meta['caps']; filenames=meta['filenames']
def old_top1(i,M):
    order=np.argsort(-M[i],kind='stable')[:5]
    return [(int(j), caps[j], int(ci[j])) for j in order]
ex_fix=[]; ex_brk=[]
for i in fix[:3]:
    j=int(np.where(ci[np.argsort(-Sr[i],kind='stable')]==i)[0][0])
    ex_fix.append({'image_idx':int(i),'filename':filenames[i],'csls_rank':int(r_c[i]),'new_rank':int(r_r[i]),
        'csls_top5':old_top1(i,Sc),'rccr_top5':old_top1(i,Sr),'promoted_caption':caps[int(np.argsort(-Sr[i],kind='stable')[0])]})
for i in brk[:2]:
    ex_brk.append({'image_idx':int(i),'filename':filenames[i],'csls_rank':int(r_c[i]),'new_rank':int(r_r[i]),
        'csls_top5':old_top1(i,Sc),'rccr_top5':old_top1(i,Sr)})
out['rccr_examples']={'fix':ex_fix,'break':ex_brk,'n_fix':int(len(fix)),'n_break':int(len(brk)),
   'max_fixed_old_rank':int(r_c[fix].max()) if len(fix) else None,
   'hist_fixed_old_rank':{str(k):int((r_c[fix]==k).sum()) for k in range(2,11)}}
# ---------- P20: timing + fix/break examples
Sc=csls(S_,10)
t0=time.time(); P=sinkhorn(Sc,0.02,30); dt=time.time()-t0
r_c=ranks_i2t(Sc,ci); r_b=ranks_i2t(P,ci); rt_c=ranks_t2i(Sc.T,ci); rt_b=ranks_t2i(P.T,ci)
fix_i=np.where((r_c>1)&(r_b==1))[0]; brk_i=np.where((r_c==1)&(r_b>1))[0]
fix_t=np.where((rt_c>1)&(rt_b==1))[0]; brk_t=np.where((rt_c==1)&(rt_b>1))[0]
out['p20_timing']={'sinkhorn_30_iters_sec':float(dt),'matrix_shape':[nI,nC]}
out['p20_fixbreak']={'i2t_fix':int(len(fix_i)),'i2t_break':int(len(brk_i)),'t2i_fix':int(len(fix_t)),'t2i_break':int(len(brk_t)),
  'i2t_fixed_old_rank_hist':{str(k):int((r_c[fix_i]==k).sum()) for k in range(2,11)},
  't2i_fixed_old_rank_hist':{str(k):int((rt_c[fix_t]==k).sum()) for k in range(2,11)}}
exi=[]
for i in fix_i[:3]:
    j=int(np.where(ci[np.argsort(-P[i],kind='stable')]==i)[0][0])
    exi.append({'image_idx':int(i),'filename':filenames[i],'csls_rank':int(r_c[i]),'bgs_rank':int(r_b[i]),
       'bgs_top1_caption':caps[int(np.argsort(-P[i],kind='stable')[0])],'gold_is_top1':bool(ci[np.argsort(-P[i],kind='stable')[0]]==i)})
out['p20_examples_i2t_fix']=exi
json.dump(out,open(O+'appendices_extra.json','w'),indent=1,ensure_ascii=False)
print('appendices_extra saved; sinkhorn time',round(dt,3))
