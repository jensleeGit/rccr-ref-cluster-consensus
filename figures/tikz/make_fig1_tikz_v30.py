# -*- coding: utf-8 -*-
"""Fig. 1 (RCCR overview), native TikZ vector art, v30.

Sans-serif labels (helvet) + Computer Modern math, auto-sized boxes from TeX
metrics, thin highlight frames, solid ink "Top-1" output block, axis inset.

    python make_fig1_tikz_v30.py [--inset 0|1]
"""
import hashlib
import json
import os
import math
import random
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PDFLATEX = r"d:/texlive/2026/bin/windows/pdflatex"
PT2CM = 2.54 / 72.27
INSET = True
if "--inset" in sys.argv:
    INSET = sys.argv[sys.argv.index("--inset") + 1] == "1"

INK, TEAL, AMBER, GREY = "ink", "teal", "amber", "grey"

# ---------------------------------------------------------------- strings
F_BOX, F_LAB, F_DIM, F_SMALL = 6.1, 6.2, 6.2, 5.6
ITEMS = {
    "q":      (r"Query images $q$", 6.2),
    "q1000":  (r"$(1000)$", 5.4),
    "enc1":   (r"CLIP image", F_BOX),
    "enc2":   (r"encoder", F_BOX),
    "enc3":   (r"CLIP text", F_BOX),
    "caps1":  (r"5000 reference", F_BOX),
    "caps2":  (r"captions", F_BOX),
    "caps3":  (r"$(1000\times 5)$", 5.7),
    "csls1":  (r"CSLS calibration", F_BOX),
    "csls2":  (r"$2S-r_i-c_j$", F_BOX),
    "csls3":  (r"$(k_c=10)$", 5.4),
    "cons1":  (r"Reference-cluster", F_BOX),
    "cons2":  (r"consensus $(k=5)$", F_BOX),
    "rank":   (r"Rank captions", F_BOX),
    "top1":   (r"Top-1 caption", F_BOX),
    "labS":   (r"$S\;(1000\times 5000)$", F_DIM),
    "labSc":  (r"$S_{\mathrm{CSLS}}\;(1000\times 5000)$", F_DIM),
    "labSr":  (r"$S_{\mathrm{RCCR}}\;(1000\times 5000)$", F_DIM),
    "labG":   (r"$G_{qi}\;(1000)$", F_DIM),
    "rawS":   (r"raw $S$", F_LAB),
    "bgqi":   (r"$\beta\,G_{qi}$", F_LAB),
    "b25b":   (r"$\beta=2.5$", 5.4),
    "b25":    (r"$\beta=2.5$", 5.3),
    "bcast":  (r"$S_{\mathrm{csls}}+\beta\,G_{qi}$", F_LAB),
    "imgemb": (r"image embedding", 5.4),
    "txtemb": (r"text embedding", 5.4),
    "e1000":  (r"$(1000)$", 5.0),
    "e5000":  (r"$(5000)$", 5.0),
    "ins_t":  (r"Flickr30K $R$@1 (\%)", 5.5),
    "ins_c":  (r"CSLS", 5.4),
    "ins_r":  (r"RCCR", 5.4),
    "v82":    (r"82.9", 5.6),
    "v86":    (r"86.4", 5.6),
    "ins_d":  (r"$+3.5$", 5.4),
    "t75":    (r"75", 5.0),
    "t80":    (r"80", 5.0),
    "t85":    (r"85", 5.0),
    "t90":    (r"90", 5.0),
}


def tex_metrics(items):
    key = hashlib.md5(json.dumps(sorted(items.items())).encode()).hexdigest()[:10]
    cache = os.path.join(HERE, "metrics_v30_%s.json" % key)
    if os.path.exists(cache):
        with open(cache) as f:
            return json.load(f)
    lines = [r"\documentclass[border=0pt]{standalone}",
             r"\usepackage[T1]{fontenc}", r"\usepackage{helvet}",
             r"\renewcommand{\familydefault}{\sfdefault}",
             r"\usepackage{amsmath,amssymb}", r"\begin{document}"]
    for name, (tex, fs) in items.items():
        lines.append(r"\newbox\MB")
        lines.append(r"\setbox\MB\hbox{\sffamily\fontsize{%.1f}{%.1f}\selectfont %s}" % (fs, fs * 1.3, tex))
        lines.append(r"\typeout{M:%s:\the\wd\MB:\the\ht\MB:\the\dp\MB}" % name)
    lines.append(r"\null\end{document}")
    with open(os.path.join(HERE, "_metrics.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    r = subprocess.run([PDFLATEX, "-interaction=nonstopmode", "-halt-on-error", "_metrics.tex"],
                       cwd=HERE, capture_output=True, text=True, errors="replace")
    res = {}
    for m in re.finditer(r"M:(\w+):([\d.]+)pt:([\d.]+)pt:([\d.]+)pt", r.stdout):
        res[m.group(1)] = [round(float(m.group(2)) * PT2CM, 4),
                           round(float(m.group(3)) * PT2CM, 4),
                           round(float(m.group(4)) * PT2CM, 4)]
    missing = [n for n in items if n not in res]
    if missing:
        raise RuntimeError("metrics missing %s\n%s" % (missing, r.stdout[-1500:]))
    with open(cache, "w") as f:
        json.dump(res, f)
    return res


M = tex_metrics(ITEMS)


def key_of(tex):
    return next(k for k, v in ITEMS.items() if v[0] == tex)


def w_of(key, fs=None):
    return M[key][0] * (fs / ITEMS[key][1] if fs else 1.0)


def h_of(key, fs=None):
    f = fs / ITEMS[key][1] if fs else 1.0
    return (M[key][1] + M[key][2]) * f


# ---------------------------------------------------------------- canvas
CELL = 0.110
COLS, ROWS = 16, 9
SW, SH = COLS * CELL, ROWS * CELL          # 1.974 x 1.128
DEP = 0.080
DX, DY = DEP * 1.732 * 0.5, DEP * 0.5

CY = 4.00
Y_UP, Y_LO = 6.22, 2.02

LX, WIN = 1.16, 1.90
BUS, BUS2 = 2.24, 2.42
SCX = 3.46
CH1 = 4.70
BCX = 5.90
CCX = 8.16
PXN, RPL = 9.90, 0.230
RCX = 11.30
CH2 = 12.46
RKX, RKW = 13.48, 1.60

out, BB, SEG = [], {}, []


def add(s):
    out.append(s)


def wrap(name, cx, cy, lines, col=INK, fill=5, lw="0.45pt", textcol=None,
         padx=0.10, pady=0.10, minw=0.0, minh=0.0, gap=1.4, linefactor=1.32,
         solid=False):
    fb = "white" if fill == 0 else "%s!%d!white" % (col, fill)
    tc = textcol or col
    body = (r"\\[%.1fpt] " % gap).join(
        r"{\fontsize{%.1f}{%.1f}\selectfont %s}" % (fs, fs * linefactor, tex) for tex, fs in lines)
    keys = [key_of(t) for t, f in lines]
    w = 2 * padx + max(w_of(k, fs) for k, (t, fs) in zip(keys, lines))
    h = M[keys[0]][1]
    for i in range(1, len(keys)):
        h += lines[i][1] * linefactor * PT2CM + gap * PT2CM
    h += M[keys[-1]][0] * 0 + M[keys[-1]][2] + 2 * pady
    w = max(w, minw)
    h = max(h, minh)
    if solid:
        add(r"\node[draw=%s, line width=%s, fill=%s, minimum width=%.3fcm, "
            r"minimum height=%.3fcm, inner sep=0pt, font=\fontsize{%.1f}{%.1f}\selectfont, "
            r"align=center, text=%s] (%s) at (%.3f,%.3f) {%s};"
            % (col, lw, fb, w, h, lines[0][1], lines[0][1] * 1.25, tc, name, cx, cy, body))
    else:
        add(r"\node[draw=%s, line width=%s, fill=%s, minimum width=%.3fcm, "
            r"minimum height=%.3fcm, inner sep=0pt, font=\fontsize{5.8}{7.6}\selectfont, "
            r"align=center, text=%s] (%s) at (%.3f,%.3f) {%s};"
            % (col, lw, fb, w, h, tc, name, cx, cy, body))
    BB[name] = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
    return w, h


def label(name, cx, cy, key, anchor="north", col=INK, fs=None, extra=None):
    tex, f = ITEMS[key]
    fs = fs or f
    body = tex
    if extra:
        body = (r"{\fontsize{%.1f}{%.1f}\selectfont %s}\\[0.5pt] "
                r"{\fontsize{%.1f}{%.1f}\selectfont %s}"
                % (fs, fs * 1.2, tex, extra[1], extra[1] * 1.2, extra[0]))
    add(r"\node[font=\fontsize{%.1f}{%.1f}\selectfont, text=%s, anchor=%s, align=center, inner sep=0.3pt] "
        r"(lab_%s) at (%.3f,%.3f) {%s};" % (fs, fs * 1.25, col, anchor, name, cx, cy, body))
    w, h = w_of(key, fs), h_of(key, fs)
    if extra:
        h += extra[1] * 1.2 * PT2CM
        w = max(w, w_of(key_of(extra[0]), extra[1]))
    if anchor == "north":
        bb = (cx - w / 2, cy - h, cx + w / 2, cy)
    elif anchor == "south":
        bb = (cx - w / 2, cy, cx + w / 2, cy + h)
    elif anchor == "west":
        bb = (cx, cy - h / 2, cx + w, cy + h / 2)
    elif anchor == "east":
        bb = (cx - w, cy - h / 2, cx, cy + h / 2)
    else:
        bb = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
    BB["lab_" + name] = bb


def text_at(x, y, key, fs, col=GREY, anchor="west"):
    tex, f = ITEMS[key]
    add(r"\node[font=\fontsize{%.1f}{%.1f}\selectfont, text=%s, anchor=%s, inner sep=0.15pt] "
        r"at (%.3f,%.3f) {%s};" % (fs, fs * 1.15, col, anchor, x, y, tex))
    w, h = w_of(key, fs), h_of(key, fs)
    if anchor == "west":
        bb = (x, y - h / 2, x + w, y + h / 2)
    elif anchor == "east":
        bb = (x - w, y - h / 2, x, y + h / 2)
    elif anchor == "north":
        bb = (x - w / 2, y - h, x + w / 2, y)
    elif anchor == "south":
        bb = (x - w / 2, y, x + w / 2, y + h)
    else:
        bb = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
    return bb


def arrow(pts, col=INK, lw="0.50pt"):
    p = " -- ".join("(%.3f,%.3f)" % q for q in pts)
    add(r"\draw[-{Stealth[length=1.5mm,width=0.92mm]}, draw=%s, line width=%s] %s;"
        % (col, lw, p))
    for a, b in zip(pts[:-1], pts[1:]):
        SEG.append((a[0], a[1], b[0], b[1], col))


def bar(name, cx, cy, w, h, col, n=15):
    """Embedding strip: smooth left-to-right colour ramp (no ticks)."""
    x0 = cx - w / 2
    N = 44
    for i in range(N):
        f = i / (N - 1.0)
        pct = int(round(12 + 58 * f))
        add(r"\fill[%s!%d!white] (%.4f,%.3f) rectangle (%.4f,%.3f);"
            % (col, pct, x0 + w * i / N, cy - h / 2, x0 + w * (i + 1) / N, cy + h / 2))
    add(r"\draw[%s, line width=0.42pt] (%.4f,%.3f) rectangle (%.4f,%.3f);"
        % (col, x0, cy - h / 2, x0 + w, cy + h / 2))
    BB[name] = (x0, cy - h / 2, x0 + w, cy + h / 2)


LEV = [8, 17, 29, 43, 57, 72, 86]


def slab(name, cx, cy, vals, col, marks=(), gain=1.0, lift=0.0):
    x0, y0 = cx - SW / 2, cy - SH / 2
    for r in range(ROWS):
        for c in range(COLS):
            v = max(0.0, min(0.999, vals[r][c] * gain + lift))
            pct = LEV[int(v * len(LEV))]
            add(r"\fill[%s!%d!white] (%.4f,%.4f) rectangle (%.4f,%.4f);"
                % (col, pct, x0 + c * CELL, y0 + r * CELL, x0 + (c + 1) * CELL, y0 + (r + 1) * CELL))
    for c in range(1, COLS):
        add(r"\draw[white, line width=0.16pt] (%.4f,%.4f) -- (%.4f,%.4f);"
            % (x0 + c * CELL, y0 + 0.0015, x0 + c * CELL, y0 + SH - 0.0015))
    for r in range(1, ROWS):
        add(r"\draw[white, line width=0.16pt] (%.4f,%.4f) -- (%.4f,%.4f);"
            % (x0 + 0.0015, y0 + r * CELL, x0 + SW - 0.0015, y0 + r * CELL))
    for kind, idx, colour, lw in marks:
        if kind == "row":
            add(r"\draw[%s, line width=%.2fpt] (%.4f,%.4f) rectangle (%.4f,%.4f);"
                % (colour, lw, x0 + 0.005, y0 + idx * CELL + 0.005, x0 + SW - 0.005,
                   y0 + (idx + 1) * CELL - 0.005))
        elif kind == "col":
            add(r"\draw[%s, line width=%.2fpt] (%.4f,%.4f) rectangle (%.4f,%.4f);"
                % (colour, lw, x0 + idx * CELL + 0.005, y0 + 0.005, x0 + (idx + 1) * CELL - 0.005,
                   y0 + SH - 0.005))
        elif kind == "box":
            add(r"\draw[%s, line width=%.2fpt] (%.4f,%.4f) rectangle (%.4f,%.4f);"
                % (colour, lw, x0 + idx[0] * CELL + 0.005, y0 + idx[1] * CELL + 0.005,
                   x0 + (idx[2] + 1) * CELL - 0.005, y0 + (idx[3] + 1) * CELL - 0.005))
    # ---- isometric block: top face (grid), right face, front grid
    add(r"\fill[%s!5!white] (%.4f,%.4f) -- (%.4f,%.4f) -- (%.4f,%.4f) -- (%.4f,%.4f) -- cycle;"
        % (col, x0, y0 + SH, x0 + SW, y0 + SH, x0 + SW + DX, y0 + SH + DY, x0 + DX, y0 + SH + DY))
    for c in range(1, COLS):
        add(r"\draw[%s!16!white, line width=0.2pt] (%.4f,%.4f) -- (%.4f,%.4f);"
            % (col, x0 + c * CELL, y0 + SH, x0 + c * CELL + DX, y0 + SH + DY))
    for r in range(1, ROWS):
        f = r / ROWS
        add(r"\draw[%s!16!white, line width=0.2pt] (%.4f,%.4f) -- (%.4f,%.4f);"
            % (col, x0 + DX * f, y0 + SH + DY * f, x0 + SW + DX * f, y0 + SH + DY * f))
    add(r"\fill[%s!22!white] (%.4f,%.4f) -- (%.4f,%.4f) -- (%.4f,%.4f) -- (%.4f,%.4f) -- cycle;"
        % (col, x0 + SW, y0, x0 + SW + DX, y0 + DY, x0 + SW + DX, y0 + SH + DY, x0 + SW, y0 + SH))
    add(r"\draw[%s, line width=0.45pt] (%.4f,%.4f) rectangle (%.4f,%.4f);" % (col, x0, y0, x0 + SW, y0 + SH))
    add(r"\draw[%s, line width=0.40pt] (%.4f,%.4f) -- (%.4f,%.4f) -- (%.4f,%.4f) -- cycle;"
        % (col, x0, y0 + SH, x0 + SW, y0 + SH, x0 + SW + DX, y0 + SH + DY))
    add(r"\draw[%s, line width=0.40pt] (%.4f,%.4f) -- (%.4f,%.4f) -- (%.4f,%.4f);"
        % (col, x0 + SW, y0, x0 + SW + DX, y0 + DY, x0 + SW + DX, y0 + SH + DY))
    BB[name] = (x0 - 0.006, y0 - 0.006, x0 + SW + DX + 0.006, y0 + SH + DY + 0.006)


# ---------------------------------------------------------------- data
# Structured (not white-noise) heat patterns: a smooth diagonal ridge of true
# matches, one hub column, one query row, plus a handful of isolated cells.
rng = random.Random(5)
HUB, QROW = 4, 5
S = []
for r in range(ROWS):
    row = []
    dc = r * (COLS - 1) / (ROWS - 1)          # diagonal position of row r
    for c in range(COLS):
        ridge = 0.52 * 2.718 ** (-((c - dc) ** 2) / 7.0)
        v = 0.07 + ridge + 0.045 * rng.random()
        row.append(min(v, 0.92))
    S.append(row)
for r in range(ROWS):
    S[r][HUB] = 0.68 + 0.10 * rng.random()     # hub caption: bright for all rows
    S[r][HUB + 1] = 0.50 + 0.10 * rng.random()
for c in range(COLS):
    S[QROW][c] = max(S[QROW][c], 0.30 + 0.10 * rng.random())
for r, c in [(1, 2), (2, 14), (4, 7), (7, 2), (8, 12), (3, 10), (6, 15)]:
    S[r][c] = 0.62 + 0.18 * rng.random()

S_CSLS = [[max(0.05, min(0.90, S[r][c] * (0.55 if c == HUB else 0.80 if c == HUB + 1 else 0.92)))
           for c in range(COLS)] for r in range(ROWS)]
for r in range(ROWS):
    S_CSLS[r][HUB] = 0.14 + 0.06 * rng.random()   # hub damped by recentring

GROUP = [6, 7, 8, 9, 10]
S_RCCR = [[S_CSLS[r][c] for c in range(COLS)] for r in range(ROWS)]
for c in GROUP:
    S_RCCR[QROW][c] = 0.88 + 0.08 * rng.random()  # consensus lifts the whole group

# ---------------------------------------------------------------- draw
add(r"\begin{tikzpicture}[x=1cm,y=1cm,]")

slab("S", SCX, CY, S, INK)
slab("Scsls", CCX, Y_UP, S_CSLS, TEAL, gain=1.10, lift=0.04)
slab("Srccr", RCX, CY, S_RCCR, AMBER, gain=1.30, lift=0.10)

# ---- left column (explicit gaps; drawn into a private list, then centred)
GAP = 0.20
_main = out
out = []
wrap("q", LX, 7.66, [(ITEMS["q"][0], 6.2), (ITEMS["q1000"][0], 5.4)], minw=WIN, minh=0.54)
yq = BB["q"][1] - GAP
wrap("enc_img", LX, yq - 0.31, [(ITEMS["enc1"][0], F_BOX), (ITEMS["enc2"][0], F_BOX)], minw=WIN, minh=0.62)
ye = BB["enc_img"][1] - GAP
bar("bar_img", LX, ye - 0.11, WIN, 0.20, INK)
label("imgemb", LX, BB["bar_img"][1] - 0.07, "imgemb", anchor="north", col=GREY,
      extra=(ITEMS["e1000"][0], 5.0))

wrap("caps", LX, 3.44, [(ITEMS["caps1"][0], F_BOX), (ITEMS["caps2"][0], F_BOX),
                        (ITEMS["caps3"][0], 5.7)], minw=WIN, minh=0.86)
yc = BB["caps"][1] - GAP
wrap("enc_txt", LX, yc - 0.31, [(ITEMS["enc3"][0], F_BOX), (ITEMS["enc2"][0], F_BOX)], minw=WIN, minh=0.62)
yt = BB["enc_txt"][1] - GAP
bar("bar_txt", LX, yt - 0.11, WIN, 0.20, INK)
label("txtemb", LX, BB["bar_txt"][1] - 0.07, "txtemb", anchor="north", col=GREY,
      extra=(ITEMS["e5000"][0], 5.0))

LEFT = out
out = _main
_left_names = ("q", "enc_img", "bar_img", "caps", "enc_txt", "bar_txt",
               "lab_imgemb", "lab_txtemb")
_ly0 = min(BB[n][1] for n in _left_names)
_ly1 = max(BB[n][3] for n in _left_names)
LDY = CY - (_ly0 + _ly1) / 2
for n in _left_names:
    BB[n] = (BB[n][0], BB[n][1] + LDY, BB[n][2], BB[n][3] + LDY)
add(r"\begin{scope}[yshift=%.3fcm]" % LDY)
out.extend(LEFT)
add(r"\end{scope}")

# ---- branch boxes
w1, h1 = wrap("csls", BCX, Y_UP, [(ITEMS["csls1"][0], F_BOX), (ITEMS["csls2"][0], F_BOX),
                                  (ITEMS["csls3"][0], 5.4)], col=TEAL, fill=5, minw=2.12)
w2, h2 = wrap("cons", BCX, Y_LO, [(ITEMS["cons1"][0], F_BOX), (ITEMS["cons2"][0], F_BOX)],
              col=AMBER, fill=7, minw=2.12)

# ---- plus node
add(r"\fill[white] (%.3f,%.3f) circle (%.3f);" % (PXN, CY, RPL))
add(r"\draw[%s, line width=0.75pt] (%.3f,%.3f) circle (%.3f);" % (INK, PXN, CY, RPL))
add(r"\node[font=\fontsize{9.2}{9.6}\selectfont, text=%s] at (%.3f,%.3f) {$+$};" % (INK, PXN, CY - 0.01))
BB["plus"] = (PXN - RPL, CY - RPL, PXN + RPL, CY + RPL)

# ---- G_qi vector
GW_, GH_ = SW, 0.22
bar("Gqi", CCX, Y_LO, GW_, GH_, AMBER, n=21)

# ---- outputs
wrap("rank", RKX, CY, [(ITEMS["rank"][0], F_BOX)], minw=RKW, minh=0.56)
wrap("top1", RKX, CY - 0.78, [(ITEMS["top1"][0], F_BOX)], minw=RKW, minh=0.56,
     col=INK, fill=9, textcol=INK, lw="0.55pt")

# ---- connectors
arrow([(LX, BB["q"][1]), (LX, BB["enc_img"][3])])
arrow([(LX, BB["enc_img"][1]), (LX, BB["bar_img"][3])])
arrow([(LX, BB["caps"][1]), (LX, BB["enc_txt"][3])])
arrow([(LX, BB["enc_txt"][1]), (LX, BB["bar_txt"][3])])

ybi = (BB["bar_img"][1] + BB["bar_img"][3]) / 2
ybt = (BB["bar_txt"][1] + BB["bar_txt"][3]) / 2
arrow([(LX + WIN / 2, ybi), (BUS, ybi), (BUS, CY + 0.52), (SCX - SW / 2, CY + 0.52)])
arrow([(LX + WIN / 2, ybt), (BUS2, ybt), (BUS2, CY - 0.52), (SCX - SW / 2, CY - 0.52)])

arrow([(SCX + SW / 2 + DX, CY + 0.44), (BCX, CY + 0.44), (BCX, Y_UP - h1 / 2)], col=TEAL)
arrow([(BCX + w1 / 2, Y_UP), (CCX - SW / 2, Y_UP)], col=TEAL)
arrow([(CCX, Y_UP - SH / 2), (CCX, CY), (PXN - RPL, CY)], col=TEAL)

arrow([(SCX - 0.30 * SW, CY - SH / 2), (SCX - 0.30 * SW, Y_LO), (BCX - w2 / 2, Y_LO)], col=AMBER)
arrow([(BCX + w2 / 2, Y_LO), (CCX - GW_ / 2, Y_LO)], col=AMBER)
arrow([(CCX + GW_ / 2, Y_LO), (PXN, Y_LO), (PXN, CY - RPL)], col=AMBER)

arrow([(PXN + RPL, CY), (RCX - SW / 2, CY)])
arrow([(RCX + SW / 2 + DX, CY), (RKX - RKW / 2, CY)])
arrow([(RKX, BB["rank"][1]), (RKX, BB["top1"][3])])

# ---- labels
label("rawS", SCX - 0.30 * SW + 0.09, Y_LO + 0.30, "rawS", anchor="west", col="ochre")
label("bgqi", PXN + 0.17, 2.60, "bgqi", anchor="west", col="ochre",
      extra=(ITEMS["b25b"][0], 5.4))
label("labS", SCX + DX / 2, CY + SH / 2 + DY + 0.045, "labS", anchor="south")
label("labSc", CCX + DX / 2, Y_UP + SH / 2 + DY + 0.045, "labSc", anchor="south")
label("labG", CCX, Y_LO - GH_ / 2 - 0.07, "labG", anchor="north")
label("labSr", RCX + DX / 2, CY + SH / 2 + DY + 0.045, "labSr", anchor="south")

# ---- inset: compact two-bar R@1 panel --------------------------------
if INSET:
    IX0, IX1, IY0, IY1 = 11.16, 14.16, 0.86, 2.34
    add(r"\draw[grey!55!white, line width=0.40pt] (%.3f,%.3f) rectangle (%.3f,%.3f);"
        % (IX0, IY0, IX1, IY1))
    text_at(IX0 + 3.0 / 2, IY1 - 0.19, "ins_t", 5.7, INK, "north")
    BX0, BX1 = 11.94, 13.42
    sc = (BX1 - BX0) / 15.0                       # 75..90
    yax = IY0 + 0.26
    add(r"\draw[%s, line width=0.4pt] (%.3f,%.3f) -- (%.3f,%.3f);"
        % (GREY, BX0 - 0.04, yax, BX1 + 0.03, yax))
    for v in (75, 80, 85, 90):
        xx = BX0 + (v - 75) * sc
        add(r"\draw[%s, line width=0.32pt] (%.3f,%.3f) -- (%.3f,%.3f);"
            % (GREY, xx, yax, xx, yax - 0.045))
        text_at(xx, yax - 0.085, "t%d" % v, 5.2, GREY, "north")
    rows = [(IY0 + 0.95, 82.9, TEAL, "ins_c", "v82"), (IY0 + 0.58, 86.4, AMBER, "ins_r", "v86")]
    for yy, val, col, lab, vk in rows:
        xe = BX0 + (val - 75) * sc
        add(r"\fill[%s!28!white] (%.3f,%.3f) rectangle (%.3f,%.3f);" % (col, BX0, yy - 0.115, xe, yy + 0.115))
        add(r"\draw[%s, line width=0.40pt] (%.3f,%.3f) rectangle (%.3f,%.3f);" % (col, BX0, yy - 0.115, xe, yy + 0.115))
        text_at(IX0 + 0.16, yy, lab, 5.4, INK, "west")
        text_at(xe + 0.10, yy, vk, 5.5, col, "west")
    BB["inset"] = (IX0, IY0, IX1, IY1)

add(r"\end{tikzpicture}")

# ---------------------------------------------------------------- centring
def extents():
    xs, ys = [], []
    for (x0, y0, x1, y1) in BB.values():
        xs += [x0, x1]
        ys += [y0, y1]
    for (x1, y1, x2, y2, _) in SEG:
        xs += [x1, x2]
        ys += [y1, y2]
    return min(xs), min(ys), max(xs), max(ys)


x0, y0, x1, y1 = extents()
CW, CH = 14.400, 8.100
cw, ch = (x1 - x0), (y1 - y0)
sx = (CW - cw) / 2 - x0
sy = (CH - ch) / 2 - y0

body = "\n".join(out)
body = body.replace(r"\begin{tikzpicture}[x=1cm,y=1cm,]",
                    r"\begin{tikzpicture}[x=1cm,y=1cm]\useasboundingbox (0,0) rectangle (14.400,8.100);"
                    r"\begin{scope}[xshift=%.3fcm,yshift=%.3fcm]" % (sx, sy))
body = body.replace(r"\end{tikzpicture}", r"\end{scope}\end{tikzpicture}")

tex = (r"""\documentclass[tikz,border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{amsmath,amssymb}
\usetikzlibrary{arrows.meta}
\definecolor{ink}{HTML}{26334A}
\definecolor{teal}{HTML}{2A7C77}
\definecolor{amber}{HTML}{A9762A}
\definecolor{ochre}{HTML}{8B5A1B}
\definecolor{grey}{HTML}{5A6474}
\begin{document}
""" + body + "\n" + r"""\end{document}
""")
with open(os.path.join(HERE, "fig1_framework.tex"), "w", encoding="utf-8") as f:
    f.write(tex)

print("content %.3f x %.3f cm -> margins L=%.3f R=%.3f T=%.3f B=%.3f" % (
    cw, ch, sx + x0, CW - (sx + x1), CH - (sy + y1), sy + y0))
print("csls %.3f x %.3f   cons %.3f x %.3f   inset=%s" % (w1, h1, w2, h2, INSET))
for _n in ("q","enc_img","caps","enc_txt","rank","top1","csls","cons","Gqi"):
    print("  %-8s y %.3f..%.3f  x %.3f..%.3f" % ((_n,) + (BB[_n][1], BB[_n][3], BB[_n][0], BB[_n][2])))
print("inset block: x %.2f..%.2f  y %.2f..%.2f" % (11.20, 14.16, 0.62, 1.86))
