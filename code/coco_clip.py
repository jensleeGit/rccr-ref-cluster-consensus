"""P14 second dataset: MS-COCO val2014 5-reference protocol, CLIP ViT-B/32 features.

Sampling (seed 0): from the 40,373 val2014 images that have exactly 5 captions, draw
2,000 images; the first 1,000 are the validation split (hyperparameter selection),
the last 1,000 are the test split (evaluation). Same 1000x5000 shape as Flickr30K.
"""
import os, glob, json, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from transformers import CLIPModel, CLIPConfig, CLIPProcessor

O = "/home/jens/acl2027_pos/04_experiments/outputs"
COCO = "/home/jens/datasets/coco"
SEED = 0
N_IMAGES = 2000
N_VAL = 1000

ann = json.load(open(f"{COCO}/annotations/captions_val2014.json"))
by_img = {}
for a in ann["annotations"]:
    by_img.setdefault(a["image_id"], []).append((a["id"], a["caption"]))
for k in by_img:
    by_img[k].sort()
file_of = {im["id"]: im["file_name"] for im in ann["images"]}
ids5 = sorted(k for k, v in by_img.items() if len(v) == 5)
print("images with exactly 5 captions:", len(ids5), flush=True)
rng = np.random.RandomState(SEED)
pick = rng.permutation(len(ids5))[:N_IMAGES]
sel_ids = [ids5[i] for i in pick]  # permuted order; first 1000 = val, last 1000 = test
val_ids, test_ids = sel_ids[:N_VAL], sel_ids[N_VAL:]
img_ids = sel_ids
split = np.array([0] * N_VAL + [1] * (N_IMAGES - N_VAL), dtype=np.int64)

base = os.path.expanduser("~/.cache/huggingface/hub/models--openai--clip-vit-base-patch32/snapshots")
snaps = sorted(glob.glob(base + "/*"))
s_cfg = [s for s in snaps if os.path.exists(os.path.join(s, "config.json"))][0]
s_st = [s for s in snaps if os.path.exists(os.path.join(s, "model.safetensors"))][0]
cfg = CLIPConfig.from_pretrained(s_cfg)
model = CLIPModel(cfg)
model.load_state_dict(load_file(os.path.join(s_st, "model.safetensors")), strict=False)
model.eval()
proc = CLIPProcessor.from_pretrained(s_cfg)

t0 = time.time()
imgs = []
for i in img_ids:
    p = f"{COCO}/val2014/{file_of[i]}"
    imgs.append(Image.open(p).convert("RGB"))
print("imgs loaded", round(time.time() - t0, 1), flush=True)
with torch.no_grad():
    em = []
    for i in range(0, len(imgs), 32):
        inp = proc(images=imgs[i:i + 32], return_tensors="pt")
        f = model.get_image_features(**inp)
        f = f / f.norm(dim=-1, keepdim=True)
        em.append(f)
    imemb = torch.cat(em).numpy()
print("img emb", imemb.shape, round(time.time() - t0, 1), flush=True)

caps = []
cap_img = []
cap_ref = []
for i, cid in enumerate(img_ids):
    for j, (aid, c) in enumerate(by_img[cid]):
        caps.append(c)
        cap_img.append(i)
        cap_ref.append(j)
cap_img = np.array(cap_img, dtype=np.int64)
cap_ref = np.array(cap_ref, dtype=np.int64)
print("n caps", len(caps), flush=True)
with torch.no_grad():
    te = []
    for i in range(0, len(caps), 128):
        inp = proc(text=caps[i:i + 128], return_tensors="pt", padding=True, truncation=True, max_length=77)
        f = model.get_text_features(**inp)
        f = f / f.norm(dim=-1, keepdim=True)
        te.append(f)
    temb = torch.cat(te).numpy()
print("text emb", temb.shape, round(time.time() - t0, 1), flush=True)

np.savez(O + "/coco_clip_feats.npz", im=imemb, tx=temb, cap_img=cap_img, cap_ref=cap_ref,
         split=split, coco_ids=np.array(img_ids, dtype=np.int64))
json.dump({"seed": SEED, "n_images": N_IMAGES, "n_val": N_VAL,
           "val_ids": [int(x) for x in val_ids], "test_ids": [int(x) for x in test_ids],
           "filenames": [file_of[i] for i in img_ids], "coco_ids": [int(x) for x in img_ids],
           "caps": caps,
           "note": "MS-COCO val2014, images with exactly 5 captions, seed-0 permutation; "
                   "first 1000 images = validation split (hyperparameter selection), "
                   "last 1000 images = test split. 1000 images x 5000 captions per split, "
                   "aligned with the Flickr30K 1K protocol."},
          open(O + "/coco_meta.json", "w"))
print("saved; total", round(time.time() - t0, 1), flush=True)
