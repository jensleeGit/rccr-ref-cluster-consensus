"""Extract CLIP ViT-L/14 (openai/clip-vit-large-patch14) features for Flickr30K val+test (GPU).
Used as a second encoder for external-validity checks of P14/P20."""
import os,glob,json,time,zipfile,io
os.environ.setdefault('HF_HUB_OFFLINE','1'); os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
import torch,numpy as np,pandas as pd
from PIL import Image
from transformers import CLIPModel,CLIPProcessor
O='/home/jens/acl2027_pos/04_experiments/outputs'
base=os.path.expanduser('~/.cache/huggingface/hub/models--openai--clip-vit-large-patch14/snapshots')
snaps=sorted(glob.glob(base+'/*')); s=[x for x in snaps if os.path.exists(os.path.join(x,'config.json'))][0]
model=CLIPModel.from_pretrained(s,local_files_only=True).cuda().eval(); proc=CLIPProcessor.from_pretrained(s,local_files_only=True)
csv=glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--nlphuji--flickr30k/snapshots/*/flickr_annotations_30k.csv'))[0]
zpath=glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--nlphuji--flickr30k/snapshots/*/flickr30k-images.zip'))[0]
df=pd.read_csv(csv)
with zipfile.ZipFile(zpath) as z:
    names=set(z.namelist())
    for split in ['val','test']:
        t0=time.time(); sub=df[df['split']==split].reset_index(drop=True); imgs=[]
        for fn in sub['filename']:
            nm='flickr30k-images/'+fn if 'flickr30k-images/'+fn in names else fn
            imgs.append(Image.open(io.BytesIO(z.read(nm))).convert('RGB'))
        with torch.no_grad():
            em=[]
            for i in range(0,len(imgs),32):
                inp=proc(images=imgs[i:i+32],return_tensors='pt'); inp={k:v.cuda() for k,v in inp.items()}
                f=model.get_image_features(**inp); f=f/f.norm(dim=-1,keepdim=True); em.append(f.cpu())
            imemb=torch.cat(em).numpy()
        caps=[]; cap_img=[]
        for i,row in sub.iterrows():
            for j,c in enumerate(json.loads(row['raw'])): caps.append(c); cap_img.append(i)
        with torch.no_grad():
            te=[]
            for i in range(0,len(caps),128):
                inp=proc(text=caps[i:i+128],return_tensors='pt',padding=True,truncation=True,max_length=77); inp={k:v.cuda() for k,v in inp.items()}
                f=model.get_text_features(**inp); f=f/f.norm(dim=-1,keepdim=True); te.append(f.cpu())
            temb=torch.cat(te).numpy()
        np.savez(O+f'/flickr_L14_{split}_feats.npz',im=imemb,tx=temb,cap_img=np.array(cap_img))
        print(split,imemb.shape,temb.shape,'time',round(time.time()-t0,1),flush=True)
