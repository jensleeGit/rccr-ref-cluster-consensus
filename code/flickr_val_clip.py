import os,glob,json,time,zipfile,io
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch,numpy as np,pandas as pd
from PIL import Image
from safetensors.torch import load_file
from transformers import CLIPModel,CLIPConfig,CLIPProcessor
O='/home/jens/acl2027_pos/04_experiments/outputs'
base=os.path.expanduser('~/.cache/huggingface/hub/models--openai--clip-vit-base-patch32/snapshots'); snaps=sorted(glob.glob(base+'/*'))
s_cfg=[s for s in snaps if os.path.exists(os.path.join(s,'config.json'))][0]; s_st=[s for s in snaps if os.path.exists(os.path.join(s,'model.safetensors'))][0]
cfg=CLIPConfig.from_pretrained(s_cfg); model=CLIPModel(cfg); model.load_state_dict(load_file(os.path.join(s_st,'model.safetensors')),strict=False); model.eval(); proc=CLIPProcessor.from_pretrained(s_cfg)
csv=glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--nlphuji--flickr30k/snapshots/*/flickr_annotations_30k.csv'))[0]
zpath=glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--nlphuji--flickr30k/snapshots/*/flickr30k-images.zip'))[0]
df=pd.read_csv(csv); val=df[df['split']=='val'].reset_index(drop=True)
t0=time.time(); imgs=[]
with zipfile.ZipFile(zpath) as z:
 names=set(z.namelist())
 for fn in val['filename']:
  nm='flickr30k-images/'+fn if 'flickr30k-images/'+fn in names else fn
  imgs.append(Image.open(io.BytesIO(z.read(nm))).convert('RGB'))
with torch.no_grad():
 em=[]
 for i in range(0,len(imgs),32):
  inp=proc(images=imgs[i:i+32],return_tensors='pt'); f=model.get_image_features(**inp); f=f/f.norm(dim=-1,keepdim=True); em.append(f)
 imemb=torch.cat(em).numpy()
caps=[]; cap_img=[]
for i,row in val.iterrows():
 for j,c in enumerate(json.loads(row['raw'])): caps.append(c); cap_img.append(i)
with torch.no_grad():
 te=[]
 for i in range(0,len(caps),128):
  inp=proc(text=caps[i:i+128],return_tensors='pt',padding=True,truncation=True,max_length=77); f=model.get_text_features(**inp); f=f/f.norm(dim=-1,keepdim=True); te.append(f)
 temb=torch.cat(te).numpy()
np.savez(O+'/flickr_clip_val_feats.npz',im=imemb,tx=temb,cap_img=np.array(cap_img))
print('done',imemb.shape,temb.shape,round(time.time()-t0,1),flush=True)
