import os,glob,json,time,zipfile,io,re
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch,numpy as np,pandas as pd
from PIL import Image
from safetensors.torch import load_file
from transformers import CLIPModel,CLIPConfig,CLIPProcessor
O='/home/jens/acl2027_pos/04_experiments/outputs'; os.makedirs(O,exist_ok=True)
base=os.path.expanduser('~/.cache/huggingface/hub/models--openai--clip-vit-base-patch32/snapshots'); snaps=sorted(glob.glob(base+'/*'))
s_cfg=[s for s in snaps if os.path.exists(os.path.join(s,'config.json'))][0]; s_st=[s for s in snaps if os.path.exists(os.path.join(s,'model.safetensors'))][0]
cfg=CLIPConfig.from_pretrained(s_cfg); model=CLIPModel(cfg); model.load_state_dict(load_file(os.path.join(s_st,'model.safetensors')),strict=False); model.eval(); proc=CLIPProcessor.from_pretrained(s_cfg)
csv=glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--nlphuji--flickr30k/snapshots/*/flickr_annotations_30k.csv'))[0]
zpath=glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--nlphuji--flickr30k/snapshots/*/flickr30k-images.zip'))[0]
df=pd.read_csv(csv); test=df[df['split']=='test'].reset_index(drop=True)
print('test rows',len(test),flush=True)
# load 1000 images from zip
t0=time.time(); imgs=[]
with zipfile.ZipFile(zpath) as z:
 names=set(z.namelist())
 for fn in test['filename']:
  cand=[fn,'flickr30k-images/'+fn,fn.replace('.jpg','.jpg')]
  nm=next((c for c in cand if c in names),None)
  if nm is None: raise KeyError(fn)
  imgs.append(Image.open(io.BytesIO(z.read(nm))).convert('RGB'))
print('imgs loaded',time.time()-t0,flush=True)
with torch.no_grad():
 em=[]
 for i in range(0,len(imgs),32):
  inp=proc(images=imgs[i:i+32],return_tensors='pt'); f=model.get_image_features(**inp); f=f/f.norm(dim=-1,keepdim=True); em.append(f)
 imemb=torch.cat(em).numpy()
print('img emb',imemb.shape,time.time()-t0,flush=True)
caps=[]; cap_img=[]; cap_ref=[]
for i,row in test.iterrows():
 cs=json.loads(row['raw']);
 for j,c in enumerate(cs): caps.append(c); cap_img.append(i); cap_ref.append(j)
# text emb
with torch.no_grad():
 te=[]
 for i in range(0,len(caps),128):
  inp=proc(text=caps[i:i+128],return_tensors='pt',padding=True,truncation=True,max_length=77); f=model.get_text_features(**inp); f=f/f.norm(dim=-1,keepdim=True); te.append(f)
 temb=torch.cat(te).numpy()
print('text emb',temb.shape,time.time()-t0,flush=True)
np.savez(O+'/flickr_clip_feats.npz',im=imemb,tx=temb,cap_img=np.array(cap_img),cap_ref=np.array(cap_ref))
json.dump({'caps':caps,'filenames':test['filename'].tolist()},open(O+'/flickr_meta.json','w'))
# eval baseline image-to-text and text-to-image
S=imemb@temb.T # 1000 x 5000
# i2t: rank captions for each image; hit if any of 5 captions of image in top1
i2t_r1=[];i2t_r5=[];i2t_r10=[]
for i in range(len(test)):
 order=np.argsort(-S[i]); ranks=np.where(np.array(cap_img)[order]==i)[0]
 best=ranks[0]+1; i2t_r1.append(best<=1); i2t_r5.append(best<=5); i2t_r10.append(best<=10)
# t2i: per caption, rank images
t2i_r1=[];t2i_r5=[];t2i_r10=[]
for j in range(len(caps)):
 order=np.argsort(-S[:,j]); r=np.where(order==cap_img[j])[0][0]+1; t2i_r1.append(r<=1); t2i_r5.append(r<=5); t2i_r10.append(r<=10)
print('CLIP i2t',np.mean(i2t_r1),np.mean(i2t_r5),np.mean(i2t_r10),'t2i',np.mean(t2i_r1),np.mean(t2i_r5),np.mean(t2i_r10))
