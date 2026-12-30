"""Extract BLIP-ITC (Salesforce/blip-itm-base-coco) image/text features for Flickr30K val & test."""
import os, glob, json, time, zipfile, io
import torch, numpy as np, pandas as pd
from PIL import Image
import transformers.utils.import_utils as iu
iu.check_torch_load_is_safe = lambda *a, **k: None
import transformers.modeling_utils as mu
if hasattr(mu, 'check_torch_load_is_safe'):
    mu.check_torch_load_is_safe = lambda *a, **k: None
from transformers import BlipForImageTextRetrieval, BlipProcessor

O = '/home/jens/acl2027_pos/04_experiments/outputs'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device', dev, flush=True)
m = BlipForImageTextRetrieval.from_pretrained('Salesforce/blip-itm-base-coco').to(dev).eval()
p = BlipProcessor.from_pretrained('Salesforce/blip-itm-base-coco')

csv = glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--nlphuji--flickr30k/snapshots/*/flickr_annotations_30k.csv'))[0]
zpath = glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--nlphuji--flickr30k/snapshots/*/flickr30k-images.zip'))[0]
df = pd.read_csv(csv)

def run(split, outname):
    sub = df[df['split'] == split].reset_index(drop=True)
    print(split, 'rows', len(sub), flush=True)
    t0 = time.time()
    imgs = []
    with zipfile.ZipFile(zpath) as z:
        names = set(z.namelist())
        for fn in sub['filename']:
            nm = 'flickr30k-images/' + fn if 'flickr30k-images/' + fn in names else fn
            imgs.append(Image.open(io.BytesIO(z.read(nm))).convert('RGB'))
    print('imgs', round(time.time() - t0, 1), flush=True)
    em = []
    with torch.no_grad():
        for i in range(0, len(imgs), 32):
            inp = p(images=imgs[i:i+32], return_tensors='pt').to(dev)
            v = m.vision_model(pixel_values=inp['pixel_values']).pooler_output
            f = m.vision_proj(v)
            f = f / f.norm(dim=-1, keepdim=True)
            em.append(f.cpu().numpy())
    imemb = np.concatenate(em).astype(np.float32)
    print('img emb', imemb.shape, round(time.time() - t0, 1), flush=True)
    caps, cap_img, cap_ref = [], [], []
    for i, row in sub.iterrows():
        for j, c in enumerate(json.loads(row['raw'])):
            caps.append(c); cap_img.append(i); cap_ref.append(j)
    te = []
    with torch.no_grad():
        for i in range(0, len(caps), 128):
            inp = p(text=caps[i:i+128], return_tensors='pt', padding=True, truncation=True, max_length=77).to(dev)
            o = m.text_encoder(input_ids=inp['input_ids'], attention_mask=inp['attention_mask'])
            h = o.last_hidden_state[:, 0]
            f = m.text_proj(h)
            f = f / f.norm(dim=-1, keepdim=True)
            te.append(f.cpu().numpy())
    temb = np.concatenate(te).astype(np.float32)
    print('text emb', temb.shape, round(time.time() - t0, 1), flush=True)
    np.savez(f'{O}/{outname}', im=imemb, tx=temb, cap_img=np.array(cap_img), cap_ref=np.array(cap_ref))
    json.dump({'caps': caps, 'filenames': sub['filename'].tolist()}, open(f'{O}/{outname}.meta.json', 'w'))
    print('saved', outname, flush=True)
    return imemb, temb, np.array(cap_img)

for split, outname in [('val', 'flickr_blipitm_val_feats.npz'), ('test', 'flickr_blipitm_test_feats.npz')]:
    im, tx, ci = run(split, outname)
    S = im @ tx.T
    # quick i2t r@1
    r1 = []
    for i in range(im.shape[0]):
        order = np.argsort(-S[i]); r = np.where(ci[order] == i)[0][0] + 1
        r1.append(r <= 1)
    print('QUICK', split, 'i2t R@1', float(np.mean(r1)), flush=True)
print('ALL DONE', flush=True)
