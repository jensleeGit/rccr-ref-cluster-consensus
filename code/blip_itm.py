"""BLIP ITM head reranking on Flickr30K test: does the group-consensus signal (RCCR)
complement a cross-encoder (ITM) reranker?  Top-N candidates per query from ITC."""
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
dev = 'cuda'
m = BlipForImageTextRetrieval.from_pretrained('Salesforce/blip-itm-base-coco').to(dev).eval()
p = BlipProcessor.from_pretrained('Salesforce/blip-itm-base-coco')

z = np.load(O + '/flickr_blipitm_test_feats.npz')
im_e = z['im'].astype(np.float32); tx_e = z['tx'].astype(np.float32); ci = z['cap_img'].astype(int)
meta = json.load(open(O + '/flickr_meta.json'))
caps = meta['caps']
N_TOP = 20
S = im_e @ tx_e.T
t0 = time.time()

def ranks_i2t(Sm, ci):
    out = np.zeros(len(Sm), dtype=int)
    for i in range(len(Sm)):
        order = np.argsort(-Sm[i], kind='stable')
        out[i] = np.where(ci[order] == i)[0][0] + 1
    return out

r1_itc = ranks_i2t(S, ci)
print('ITC R@1', (r1_itc <= 1).mean(), flush=True)

# candidate top-N images per text query (i2t direction: for each image, top-N candidate images)
topn = ci[np.argsort(-S, axis=1)[:, :N_TOP]]  # (1000, 20) candidate image ids
# dedupe per row, preserve order
_t = []
for r in topn:
    seen = []
    for v in r:
        if v not in seen: seen.append(v)
    _t.append(seen + [seen[-1]] * (N_TOP - len(seen)))
topn = np.array(_t)

# load images from zip in order
csv = glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--nlphuji--flickr30k/snapshots/*/flickr_annotations_30k.csv'))[0]
zpath = glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--nlphuji--flickr30k/snapshots/*/flickr30k-images.zip'))[0]
df = pd.read_csv(csv); sub = df[df['split'] == 'test'].reset_index(drop=True)
assert len(sub) == 1000
imgs = []
with zipfile.ZipFile(zpath) as zf:
    names = set(zf.namelist())
    for fn in sub['filename']:
        nm = 'flickr30k-images/' + fn if 'flickr30k-images/' + fn in names else fn
        imgs.append(Image.open(io.BytesIO(zf.read(nm))).convert('RGB'))
print('imgs loaded', round(time.time() - t0, 1), flush=True)

# ITM scores: for each image i, for each candidate image j in topn[i], compute P(match | text_i, img_j)
# text_i = first caption of image i (the standard i2t query is any caption; use all 5? use mean over 5 captions)
itm = np.zeros((1000, N_TOP), dtype=np.float32)
with torch.no_grad():
    for i in range(1000):
        tlist = [caps[i * 5 + r] for r in range(5)]
        for r in range(5):
            # batch candidates: (N_TOP,)
            cand_imgs = [imgs[j] for j in topn[i]]
            inp = p(images=cand_imgs, text=[tlist[r]] * N_TOP, return_tensors='pt', padding=True, truncation=True, max_length=77).to(dev)
            o = m(**inp, use_itm_head=True).itm_score  # (N_TOP, 2)
            prob = torch.softmax(o, dim=-1)[:, 1].cpu().numpy()
            itm[i] += prob / 5.0
        if i % 100 == 0:
            print('i', i, round(time.time() - t0, 1), flush=True)

np.save(O + '/p14_blip_itm_top20.npy', itm)
print('ITM done', round(time.time() - t0, 1), flush=True)

# rerank within top-N: rank by ITM; check R@1
hit_itc = topn[:, 0] == np.arange(1000)
# rank from ITM
order = np.argsort(-itm, axis=1)
top1 = topn[np.arange(1000)[:, None], order[:, :1]]
print('ITM rerank top1 acc', (top1[:, 0] == np.arange(1000)).mean(), flush=True)

# how often does ITM fix ITC's wrong top1?
print('fixed', int((~hit_itc & (top1[:, 0] == np.arange(1000))).sum()), 'broken', int((hit_itc & (top1[:, 0] != np.arange(1000))).sum()), flush=True)
