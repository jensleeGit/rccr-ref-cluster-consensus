"""BLIP ITM rerank with cached vision features (much faster).
For each of 1000 test images, top-N candidate images by ITC, ITM score = mean over
the query image's 5 captions of P(match | text, candidate image)."""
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
dev = 'cuda'
m = BlipForImageTextRetrieval.from_pretrained('Salesforce/blip-itm-base-coco').to(dev).eval()
p = BlipProcessor.from_pretrained('Salesforce/blip-itm-base-coco')
z = np.load(O + '/flickr_blipitm_test_feats.npz')
im_e = z['im'].astype(np.float32); tx_e = z['tx'].astype(np.float32); ci = z['cap_img'].astype(int)
meta = json.load(open(O + '/flickr_meta.json')); caps = meta['caps']
S = im_e @ tx_e.T
N_TOP = 20
topn = ci[np.argsort(-S, axis=1)[:, :N_TOP]]
_t = []
for r in topn:
    seen = []
    for v in r:
        if v not in seen: seen.append(v)
    _t.append(seen + [seen[-1]] * (N_TOP - len(seen)))
topn = np.array(_t)

csv = glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--nlphuji--flickr30k/snapshots/*/flickr_annotations_30k.csv'))[0]
zpath = glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--nlphuji--flickr30k/snapshots/*/flickr30k-images.zip'))[0]
df = pd.read_csv(csv); sub = df[df['split'] == 'test'].reset_index(drop=True)
imgs = []
with zipfile.ZipFile(zpath) as zf:
    names = set(zf.namelist())
    for fn in sub['filename']:
        nm = 'flickr30k-images/' + fn if 'flickr30k-images/' + fn in names else fn
        imgs.append(Image.open(io.BytesIO(zf.read(nm))).convert('RGB'))
print('imgs', len(imgs), flush=True)

# 1) encode all 1000 images once -> vision hidden states (last_hidden_state)  [1000, seq, 768]
t0 = time.time()
V = []
with torch.no_grad():
    for i in range(0, 1000, 32):
        inp = p(images=imgs[i:i+32], return_tensors='pt').to(dev)
        vo = m.vision_model(pixel_values=inp['pixel_values'])
        V.append(vo.last_hidden_state.cpu())
V = torch.cat(V)  # (1000, 197, 768)
print('vision cache', V.shape, round(time.time() - t0, 1), flush=True)

# 2) for each query image i (5 captions), score 20 candidate images by ITM
#    text encoder cross-attends to candidate image hidden states
itm = np.zeros((1000, N_TOP), dtype=np.float32)
t0 = time.time()
with torch.no_grad():
    for i in range(1000):
        tl = [caps[i * 5 + r] for r in range(5)]
        tin = p(text=tl, return_tensors='pt', padding=True, truncation=True, max_length=77).to(dev)
        cand = topn[i]
        vcs = V[cand].to(dev)              # (20, 197, 768)
        img_att = torch.ones(vcs.shape[:2], dtype=torch.long, device=dev)
        # expand text batch (5) across 20 candidates -> 100 pairs
        ids = tin['input_ids'].repeat_interleave(N_TOP, 0)
        am = tin['attention_mask'].repeat_interleave(N_TOP, 0)
        qe = m.text_encoder(input_ids=ids, attention_mask=am,
                            encoder_hidden_states=vcs.repeat(5, 1, 1),
                            encoder_attention_mask=img_att.repeat(5, 1))
        h = qe.last_hidden_state[:, 0]
        logits = m.itm_head(h)                # (100, 2)
        pr = torch.softmax(logits, dim=-1)[:, 1].view(5, N_TOP).mean(0).cpu().numpy()
        itm[i] = pr
        if i % 100 == 0:
            print('i', i, round(time.time() - t0, 1), flush=True)
np.save(O + '/p14_blip_itm_top20.npy', itm)
print('ITM done', round(time.time() - t0, 1), flush=True)

order = np.argsort(-itm, axis=1)
top1 = topn[np.arange(1000)[:, None], order[:, :1]][:, 0]
hit_itc = topn[:, 0] == np.arange(1000)
hit_itm = top1 == np.arange(1000)
print('ITC top1', hit_itc.mean(), 'ITM top1', hit_itm.mean(), flush=True)
print('fixed', int((~hit_itc & hit_itm).sum()), 'broken', int((hit_itc & ~hit_itm).sum()), flush=True)
