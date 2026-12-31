"""Compose A8 = A6 (xsimple, TPAMI tensor style) with a REAL Flickr30K photo
in the "Query images q (1000)" input block.

The three text lines stay at their EXACT A6 pixel position (so they keep
row-alignment with the neighbouring "CLIP image encoder" box); the light-blue
block is simply extended downward to host a genuine photograph card below the
label, like an example image attached to the node.
"""
import sys
from PIL import Image, ImageDraw, ImageFilter
import numpy as np

BASE = "A_tensor_3d.png"
PHOTO = sys.argv[1] if len(sys.argv) > 1 else "flickr_cand/cand02_crop.png"
OUT = sys.argv[2] if len(sys.argv) > 2 else "A8.png"          # photo side default below
PS_ARG = int(sys.argv[3]) if len(sys.argv) > 3 else 208

BOX_X0, BOX_X1 = 17.5, 286.0
BOX_R, BOX_LW = 37.0, 5.5
BOX_COL = (118, 155, 202)
BOX_Y0 = 468.5

PS = PS_ARG
GAP = 4
CARD = PS + 2 * GAP
PX = int(round((BOX_X0 + BOX_X1) / 2 - PS / 2))
PY = 706                                   # photo top (after the label lines)
BOTTOM_MARGIN = 26
BOX_Y1 = PY + PS + GAP + BOTTOM_MARGIN

src = Image.open(BASE).convert("RGB")
O = np.array(src).astype(np.float32)
H, W = O.shape[:2]
ORIG = O.copy()

# --- 0) erase the stray raised blob above the S_CSLS label (xsimple artefact:
#        a second, smaller "C" floated up at superscript height, so the label
#        read S^{C}_CSLS instead of S_CSLS).  Background here is pure white.
O[396:418, 2247:2268] = np.array([254.0, 254.0, 254.0], np.float32)

# fill colour sampled from inside the A6 block (its gradient is flat here)
BOX_FILL = tuple(int(round(v)) for v in np.median(O[480:500, 30:270].reshape(-1, 3), axis=0))

# --- 1) redraw the taller box (4x supersampled) ---------------------------
WX0, WY0, WX1, WY1 = 0, 440, 320, int(BOX_Y1) + 40
S = 4
w, h = WX1 - WX0, WY1 - WY0
big = Image.new("RGB", (w * S, h * S), BOX_FILL)
d = ImageDraw.Draw(big)
bb = [(BOX_X0 - WX0) * S, (BOX_Y0 - WY0) * S, (BOX_X1 - WX0) * S, (BOX_Y1 - WY0) * S]
d.rounded_rectangle(bb, radius=BOX_R * S, fill=BOX_FILL, outline=BOX_COL,
                    width=int(round(BOX_LW * S)))
mb = Image.new("L", (w * S, h * S), 0)
ImageDraw.Draw(mb).rounded_rectangle(bb, radius=BOX_R * S, fill=255)
big = big.resize((w, h), Image.LANCZOS)
mb = mb.resize((w, h), Image.LANCZOS)
a_fill = (np.array(mb).astype(np.float32) / 255.0)[..., None]
win = O[WY0:WY1, WX0:WX1].copy()
O[WY0:WY1, WX0:WX1] = np.array(big).astype(np.float32) * a_fill + win * (1 - a_fill)

# --- 2) restore the original text band pixel-for-pixel --------------------
TX0, TY0, TX1, TY1 = 58, 512, 242, 668
O[TY0:TY1, TX0:TX1] = win[TY0 - WY0:TY1 - WY0, TX0 - WX0:TX1 - WX0]

# --- 2b) restore the original top edge + top corners (exact stroke colour) --
O[440:512, 0:320] = ORIG[440:512, 0:320]

# --- 3) photo card: soft shadow, white mat, rounded corners --------------
ph = Image.open(PHOTO).convert("RGB")
if ph.size != (PS, PS):
    ph = ph.resize((PS, PS), Image.LANCZOS)

sh = Image.new("L", (W, H), 0)
ImageDraw.Draw(sh).rounded_rectangle([PX - GAP, PY - GAP + 4, PX + PS + GAP, PY + PS + GAP + 4],
                                     radius=20, fill=40)
sh = sh.filter(ImageFilter.GaussianBlur(8))
sh_a = (np.array(sh).astype(np.float32) / 255.0)[..., None]
O = O * (1 - sh_a) + np.array([120.0, 133.0, 160.0], np.float32) * sh_a

S2 = 4
card = Image.new("RGB", (CARD * S2, CARD * S2), (255, 255, 255))
ImageDraw.Draw(card).rounded_rectangle([0, 0, CARD * S2 - 1, CARD * S2 - 1], radius=15 * S2,
                                       fill=(255, 255, 255), outline=(208, 221, 239), width=S2)
card = card.resize((CARD, CARD), Image.LANCZOS)
mc = Image.new("L", (CARD * S2, CARD * S2), 0)
ImageDraw.Draw(mc).rounded_rectangle([0, 0, CARD * S2 - 1, CARD * S2 - 1], radius=15 * S2, fill=255)
mc = mc.resize((CARD, CARD), Image.LANCZOS)
ac = (np.array(mc).astype(np.float32) / 255.0)[..., None]
sub = O[PY - GAP:PY - GAP + CARD, PX - GAP:PX - GAP + CARD]
O[PY - GAP:PY - GAP + CARD, PX - GAP:PX - GAP + CARD] = np.array(card).astype(np.float32) * ac + sub * (1 - ac)

mp = Image.new("L", (PS * S2, PS * S2), 0)
ImageDraw.Draw(mp).rounded_rectangle([0, 0, PS * S2 - 1, PS * S2 - 1], radius=11 * S2, fill=255)
mp = mp.resize((PS, PS), Image.LANCZOS)
ap = (np.array(mp).astype(np.float32) / 255.0)[..., None]
subp = O[PY:PY + PS, PX:PX + PS]
O[PY:PY + PS, PX:PX + PS] = np.array(ph).astype(np.float32) * ap + subp * (1 - ap)

out = Image.fromarray(np.clip(O + 0.5, 0, 255).astype(np.uint8))
out.save(OUT)
print("saved", OUT, out.size, "box y %.0f..%.0f" % (BOX_Y0, BOX_Y1),
      "photo", PX, PY, PS, "fill", BOX_FILL)
