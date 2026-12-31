# -*- coding: utf-8 -*-
"""Audit fig1_framework.pdf (v5): glyph boxes vs strokes / boxes / each other.

Strokes come from vector drawings, restricted to non-white, non-grid paths:
items shorter than 1.6pt are ignored, and pure white strokes (the slab grid)
are dropped so that a white cell border is not mistaken for a connector.
"""
import sys
import fitz

pdf = sys.argv[1] if len(sys.argv) > 1 else "fig1_framework.pdf"
doc = fitz.open(pdf)
pg = doc[0]
PT2CM = 2.54 / 72

words = pg.get_text("words")          # x0,y0,x1,y1,word,block,line,wordno
segs = []                             # (x1,y1,x2,y2,width)
for d in pg.get_drawings():
    col = d.get("color")
    if col is not None and all(c > 0.97 for c in col):
        continue                      # white grid lines
    lw = d.get("width") or 0.4
    for it in d["items"]:
        if it[0] == "l":
            a, b = it[1], it[2]
            L = ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5
            if L > 10:                # ignore short dashes/ticks
                segs.append((a.x, a.y, b.x, b.y, lw))
        elif it[0] == "re":
            r = it[1]
            if r.width > 25 and r.height > 12:
                segs.append((r.x0, r.y0, r.x1, r.y0, lw))
                segs.append((r.x1, r.y0, r.x1, r.y1, lw))
                segs.append((r.x1, r.y1, r.x0, r.y1, lw))
                segs.append((r.x0, r.y1, r.x0, r.y0, lw))

print("page: %.2f x %.2f cm  ratio=%.3f   words=%d  strokes=%d" % (
    pg.rect.width * PT2CM, pg.rect.height * PT2CM, pg.rect.width / pg.rect.height,
    len(words), len(segs)))


def hit(x1, y1, x2, y2, r, pad=0.35):
    """does the segment enter the glyph rect grown by -pad (i.e. clearly inside)?"""
    rx0, ry0, rx1, ry1 = r[0] + pad, r[1] + pad, r[2] - pad, r[3] - pad
    if rx1 <= rx0 or ry1 <= ry0:
        return False
    if max(x1, x2) < rx0 or min(x1, x2) > rx1 or max(y1, y2) < ry0 or min(y1, y2) > ry1:
        return False
    n = 48
    for i in range(n + 1):
        t = i / n
        px, py = x1 + (x2 - x1) * t, y1 + (y2 - y1) * t
        if rx0 <= px <= rx1 and ry0 <= py <= ry1:
            return True
    return False


print("\n[1] glyphs crossed by a stroke")
bad = 0
for w in words:
    r = (w[0], w[1], w[2], w[3])
    for s in segs:
        if hit(s[0], s[1], s[2], s[3], r):
            print("    %-14s at (%.2f,%.2f) cm  hit by stroke (%.2f,%.2f)-(%.2f,%.2f)" % (
                w[4], w[0] * PT2CM, w[1] * PT2CM, s[0] * PT2CM, s[1] * PT2CM, s[2] * PT2CM, s[3] * PT2CM))
            bad += 1
            break
print("   count:", bad)

print("\n[2] glyph/glyph overlaps")
ov = 0
for i in range(len(words)):
    for j in range(i + 1, len(words)):
        a, b = words[i], words[j]
        ix = min(a[2], b[2]) - max(a[0], b[0])
        iy = min(a[3], b[3]) - max(a[1], b[1])
        if ix > 1.0 and iy > 1.0:
            print("    %r vs %r" % (a[4], b[4]))
            ov += 1
print("   count:", ov)

print("\n[3] glyphs near canvas border")
oob = [w[4] for w in words if w[0] < 5 or w[1] < 5 or w[2] > pg.rect.width - 5 or w[3] > pg.rect.height - 5]
print("   ", oob if oob else "none")

xs = [w[0] for w in words] + [w[2] for w in words]
ys = [w[1] for w in words] + [w[3] for w in words]
for s in segs:
    xs += [s[0], s[2]]
    ys += [s[1], s[3]]
print("\n[4] text+stroke margins cm: L=%.2f R=%.2f T=%.2f B=%.2f" % (
    min(xs) * PT2CM, (pg.rect.width - max(xs)) * PT2CM,
    min(ys) * PT2CM, (pg.rect.height - max(ys)) * PT2CM))

print("\n[5] text inventory:")
print("   " + pg.get_text().replace("\n", " | "))
