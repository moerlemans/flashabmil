"""Explainer GIF for the blog. Pure PIL, deterministic. Usage:
    python scripts/make_gif.py [out.gif] [--frames DIR]   (--frames: also dump key frames as PNG)

Story: the slide and its tiles -> the task (recurrence risk per slide) -> ABMIL, the usual method ->
[Standard ABMIL] one step at a time, every step waits for the one before ->
[FlashABMIL] the same picture fused into one pass, no step waits -> split over cores -> result.
Minimal style: white, one accent per version (orange = standard, blue = FlashABMIL), violet only for
attention, grey for everything neutral, one typeface (Lato), title + one-line subtitle per scene.
Frames are drawn at 2x and downscaled; every frame is checked for overlapping text.
"""
import math
import os
import random
import sys

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

W, H, S = 800, 432, 2
FPS = 10
BG, INK, SUB, FAINT, LINE, PANEL = "#FFFFFF", "#111827", "#4B5563", "#9CA3AF", "#E5E7EB", "#F9FAFB"
PLAIN, PLAIN_L = "#EA580C", "#FED7AA"
OURS, OURS_L = "#2563EB", "#BFDBFE"
ATT = "#6D28D9"                                          # attention (violet), used nowhere else
LATO = "/usr/share/fonts/truetype/lato/Lato-{}.ttf"


def font(size, w="Regular"):
    return ImageFont.truetype(LATO.format(w), int(size * S))


F_TITLE, F_SUB = font(24, "Bold"), font(16)
F_BODY, F_BODY_B, F_SMALL, F_LABEL = font(16), font(16, "Bold"), font(14), font(14, "Bold")
F_CARD, F_HERO = font(44, "Black"), font(34, "Black")
M = 40                                                   # page margin


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def seg(t, a, b):
    return min(max((t - a) / (b - a), 0.0), 1.0)


def lerp(a, b, t):
    return a + (b - a) * t


def mix(c1, c2, t):
    a = [int(c1[k:k + 2], 16) for k in (1, 3, 5)]
    b = [int(c2[k:k + 2], 16) for k in (1, 3, 5)]
    return "#" + "".join(f"{int(lerp(x, y, t)):02X}" for x, y in zip(a, b))


class Canvas:
    """ImageDraw in logical coordinates; records text boxes to check for overlaps."""

    def __init__(self, title=None, sub=None, mode=None):
        self.im = Image.new("RGB", (W * S, H * S), BG)
        self.d = ImageDraw.Draw(self.im)
        self.texts, self.solids = [], []
        if title:
            self.text((M, 26), title, F_TITLE)
        if sub:
            self.text((M, 60), sub, F_SUB, SUB)
        if mode:
            self.badge(mode)

    def _s(self, xs):
        return [v * S for v in xs]

    def rect(self, box, fill=None, outline=None, width=1, solid=False):
        self.d.rectangle(self._s(box), fill=fill, outline=outline, width=max(1, int(width * S)))
        if solid:
            self.solids.append(box)

    def rrect(self, box, r=8, fill=None, outline=None, width=1, solid=False):
        self.d.rounded_rectangle(self._s(box), int(r * S), fill=fill, outline=outline, width=int(width * S))
        if solid:
            self.solids.append(box)

    def line(self, pts, fill=INK, width=1.5):
        self.d.line(self._s(pts), fill=fill, width=max(1, int(width * S)))

    def poly(self, pts, fill):
        self.d.polygon([(x * S, y * S) for x, y in pts], fill=fill)

    def arc(self, cx, cy, r, a0, a1, fill, width):
        self.d.arc(self._s((cx - r, cy - r, cx + r, cy + r)), a0, a1, fill=fill, width=int(width * S))

    def dot(self, x, y, r, fill):
        self.d.ellipse(self._s((x - r, y - r, x + r, y + r)), fill=fill)

    def arrow(self, x0, y0, x1, y1, fill=INK, width=1.5):
        a = math.atan2(y1 - y0, x1 - x0)
        h = 8
        self.line((x0, y0, x1 - 0.6 * h * math.cos(a), y1 - 0.6 * h * math.sin(a)), fill, width)
        self.poly([(x1, y1), (x1 - h * math.cos(a - 0.4), y1 - h * math.sin(a - 0.4)),
                   (x1 - h * math.cos(a + 0.4), y1 - h * math.sin(a + 0.4))], fill)

    def _box(self, x, y, s, f):
        b = self.d.textbbox((x * S, y * S), s, font=f)
        return (b[0] / S, b[1] / S, b[2] / S, b[3] / S)

    def text(self, xy, s, f, fill=INK):
        self.d.text((xy[0] * S, xy[1] * S), s, font=f, fill=fill)
        self.texts.append((s, self._box(xy[0], xy[1], s, f)))

    def ctext(self, xy, s, f, fill=INK):
        b = self.d.textbbox((0, 0), s, font=f)
        x, y = xy[0] * S - (b[2] + b[0]) / 2, xy[1] * S - (b[3] + b[1]) / 2
        self.d.text((x, y), s, font=f, fill=fill)
        self.texts.append((s, self._box(x / S, y / S, s, f)))

    def rtext(self, xy, s, f, fill=INK):
        self.text((xy[0] - self.tlen(s, f), xy[1]), s, f, fill)

    def tlen(self, s, f):
        return self.d.textlength(s, font=f) / S

    def badge(self, mode):
        name, col = ("Standard ABMIL", PLAIN) if mode == "plain" else ("FlashABMIL", OURS)
        w = self.tlen(name, F_LABEL) + 26
        self.rrect((W - M - w, 26, W - M, 52), 13, fill=col, solid=True)
        self.ctext((W - M - w / 2, 39), name, F_LABEL, "#FFFFFF")

    def paste(self, img, xy, mask=None):
        self.im.paste(img, (int(xy[0] * S), int(xy[1] * S)), mask)

    def overlay(self, boxes, color, alpha, clip=None, outline=None):
        ov = Image.new("RGBA", self.im.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        rgb = tuple(int(color[k:k + 2], 16) for k in (1, 3, 5))
        for box, a in boxes:
            od.rectangle(self._s(box), fill=rgb + (int(255 * a * alpha),))
        if outline:
            orgb = tuple(int(outline[k:k + 2], 16) for k in (1, 3, 5))
            for box, a in boxes:
                od.rectangle(self._s(box), outline=orgb + (255,), width=S)
        if clip is not None:
            m = Image.new("L", ov.size, 0)
            m.paste(clip[0], (int(clip[1][0] * S), int(clip[1][1] * S)))
            ov.putalpha(ImageChops.multiply(ov.getchannel("A"), m))
        self.im = Image.alpha_composite(self.im.convert("RGBA"), ov).convert("RGB")
        self.d = ImageDraw.Draw(self.im)

    def check(self):
        def hit(a, b, pad=2):
            return a[0] < b[2] + pad and b[0] < a[2] + pad and a[1] < b[3] + pad and b[1] < a[3] + pad

        def inside(a, b):
            return a[0] >= b[0] and a[2] <= b[2] and a[1] >= b[1] and a[3] <= b[3]
        bad = []
        for i, (s1, b1) in enumerate(self.texts):
            if b1[0] < M - 1 or b1[2] > W - M + 1 or b1[3] > H - 8:
                bad.append(f"outside margins: {s1!r}")
            for s2, b2 in self.texts[i + 1:]:
                if hit(b1, b2) and not any(inside(b1, sb) and inside(b2, sb) for sb in []):
                    if not any(inside(b1, sb) for sb in self.solids) or not any(inside(b2, sb) for sb in self.solids):
                        bad.append(f"text/text: {s1!r} x {s2!r}")
            for sb in self.solids:
                if hit(b1, sb, 0) and not inside(b1, sb):
                    bad.append(f"text/shape: {s1!r}")
        return bad

    def done(self):
        return self.im.resize((W, H), Image.Resampling.LANCZOS)


# ---- the slide: a stylised H&E section (pink tissue, glands ringed by purple nuclei) --------
CELL, COLS, ROWS = 18, 16, 14
SLIDE = (M, 100, M + 320, 388)                           # the glass
GX = SLIDE[0] + (SLIDE[2] - SLIDE[0] - COLS * CELL) / 2
GY = SLIDE[1] + (SLIDE[3] - SLIDE[1] - ROWS * CELL) / 2 - 6


def att(i, j):
    a = math.exp(-((i - 5) ** 2 + (j - 10) ** 2) / 4)
    b = math.exp(-((i - 9) ** 2 + (j - 5) ** 2) / 3)
    return min(1.0, a + 0.85 * b)


def make_tissue(sc):
    rng = random.Random(11)
    w, h = COLS * CELL * sc, ROWS * CELL * sc
    mask = Image.new("L", (w, h), 0)
    md = ImageDraw.Draw(mask)
    for _ in range(9):
        cx, cy = rng.uniform(0.3, 0.7) * w, rng.uniform(0.32, 0.68) * h
        rx, ry = rng.uniform(0.14, 0.26) * w, rng.uniform(0.16, 0.28) * h
        md.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(16 * sc)).point(lambda v: 255 if v > 120 else 0)
    mask = mask.filter(ImageFilter.GaussianBlur(0.8 * sc))
    tex = Image.new("RGB", (w, h), "#F3CFDF")             # eosin pink, very soft variation
    td = ImageDraw.Draw(tex)
    for _ in range(160):
        x, y, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(10, 26) * sc
        td.ellipse((x - r, y - r, x + r, y + r), fill=rng.choice(["#F0C6D8", "#F6D9E6", "#EEC0D4"]))
    tex = tex.filter(ImageFilter.GaussianBlur(8 * sc))
    td = ImageDraw.Draw(tex)
    glands = []

    def tumour_duct(cx, cy, rx, ry):                      # DCIS-like duct: crowded, large, uneven nuclei
        td.ellipse((cx - rx - 2 * sc, cy - ry - 2 * sc, cx + rx + 2 * sc, cy + ry + 2 * sc), fill="#7A4A9C")
        td.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill="#E4BCD6")
        for _ in range(int(rx * ry / (4.5 * sc * sc))):
            a, q = rng.uniform(0, 2 * math.pi), math.sqrt(rng.random())
            x, y = cx + q * rx * math.cos(a), cy + q * ry * math.sin(a)
            r = rng.uniform(1.5, 2.6) * sc
            td.ellipse((x - r * 1.2, y - r, x + r * 1.2, y + r), fill=rng.choice(["#6B3F8E", "#7A4A9C", "#5B3380"]))
        for _ in range(4):                                # cribriform holes
            a, q = rng.uniform(0, 2 * math.pi), rng.uniform(0.15, 0.6)
            x, y, r = cx + q * rx * math.cos(a), cy + q * ry * math.sin(a), rng.uniform(2, 3.2) * sc
            td.ellipse((x - r, y - r, x + r, y + r), fill="#FCF1F6")
        glands.append((cx, cy, rx))
    for (ti, tj, trx, tryy) in [(5, 10, 24, 18), (9, 5, 20, 16)]:   # the two attention hot spots (see att)
        tumour_duct((tj + 0.5) * CELL * sc, (ti + 0.5) * CELL * sc, trx * sc, tryy * sc)
    for _ in range(60):                                   # glands: pale lumen, ring of nuclei
        cx, cy = rng.uniform(0.12, 0.88) * w, rng.uniform(0.12, 0.88) * h
        rx, ry = rng.uniform(9, 17) * sc, rng.uniform(7, 13) * sc
        if mask.getpixel((int(cx), int(cy))) < 255 or any(
                (cx - gx) ** 2 + (cy - gy) ** 2 < ((rx + grx) * 1.25) ** 2 for gx, gy, grx in glands):
            continue
        glands.append((cx, cy, rx))
        td.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill="#FCF1F6")
        n = int(2 * math.pi * rx / (3.2 * sc))
        for k in range(n):
            a = 2 * math.pi * k / n + rng.uniform(-0.08, 0.08)
            x, y = cx + (rx + 1.5 * sc) * math.cos(a), cy + (ry + 1.5 * sc) * math.sin(a)
            r = rng.uniform(1.3, 1.8) * sc
            td.ellipse((x - r, y - r, x + r, y + r), fill="#8B5CA6")
    for _ in range(140):                                  # a few scattered stromal nuclei
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        r = rng.uniform(0.9, 1.3) * sc
        td.ellipse((x - r * 1.6, y - r, x + r * 1.6, y + r), fill="#B48BC4")
    tex = tex.filter(ImageFilter.GaussianBlur(0.4 * sc))
    out = Image.new("RGB", (w, h), "#FFFFFF")
    out.paste(tex, (0, 0), mask)
    edge = mask.filter(ImageFilter.FIND_EDGES).filter(ImageFilter.GaussianBlur(0.6 * sc))
    out.paste(Image.new("RGB", (w, h), "#E2A9C3"), (0, 0), edge)
    small = mask.resize((COLS, ROWS), Image.Resampling.BOX)
    cells = [(i, j) for i in range(ROWS) for j in range(COLS) if small.getpixel((j, i)) > 110]
    return out, mask, cells


TISSUE, TMASK, CELLS = make_tissue(S)
CLIP = (TMASK.filter(ImageFilter.MaxFilter(5)), (GX, GY))


def cell_box(i, j):
    return (GX + j * CELL, GY + i * CELL, GX + (j + 1) * CELL, GY + (i + 1) * CELL)


def draw_slide(cv, grid=1.0):
    cv.rrect(SLIDE, 10, fill="#FFFFFF", outline=LINE, width=1)
    cv.paste(TISSUE, (GX, GY))
    if grid > 0:
        col = mix("#F3CFDF", "#FFFFFF", grid)
        for (i, j) in CELLS:
            cv.rect(cell_box(i, j), outline=col, width=0.6)


RX = 410                                                 # right column
VEC = "#6B7280"


def vector(cv, x, y, n, h, col, seed):
    rng = random.Random(seed)
    for k in range(n):
        v = 0.3 + 0.7 * rng.random()
        cv.rrect((x + k * 7, y - h * v, x + k * 7 + 4, y + h * v), 2, fill=col)
    return x + n * 7 - 3


def hourglass(cv, cx, cy, s, col):
    """'Waiting' emblem."""
    cv.line((cx - s, cy - s, cx + s, cy - s), col, 1.5)
    cv.line((cx - s, cy + s, cx + s, cy + s), col, 1.5)
    cv.line((cx - s + 1, cy - s, cx + s - 1, cy + s), col, 1.2)
    cv.line((cx + s - 1, cy - s, cx - s + 1, cy + s), col, 1.2)
    cv.poly([(cx, cy + 1.5), (cx - s * 0.6, cy + s), (cx + s * 0.6, cy + s)], col)


def check(cv, cx, cy, s, col):
    """'Done' emblem."""
    cv.line((cx - s, cy, cx - s * 0.3, cy + s * 0.7), col, 2)
    cv.line((cx - s * 0.3, cy + s * 0.7, cx + s, cy - s * 0.7), col, 2)


def gauge(cv, cx, cy, r, val, width=12, labels=True):
    """Risk dial: light (low) to dark (high), needle at val in [0, 1]."""
    n = 24
    for k in range(n):
        cv.arc(cx, cy, r, 180 + 180 * k / n, 180 + 180 * (k + 1) / n + 0.6, mix("#E5E7EB", INK, k / (n - 1)), width)
    th = math.pi * (1 - val)
    cv.line((cx, cy, cx + (r - width - 4) * math.cos(th), cy - (r - width - 4) * math.sin(th)), INK, 2.5)
    cv.dot(cx, cy, 5 if r > 40 else 3.5, INK)
    if labels:
        cv.ctext((cx - r + width / 2, cy + 18), "low", F_SMALL, SUB)
        cv.ctext((cx + r - width / 2, cy + 18), "high", F_SMALL, SUB)


# ---- scenes --------------------------------------------------------------------------------


def _pick_zoom():
    """The tile with the most nuclei (purple pixels), so the zoom shows real structure."""
    best, arg = -1, CELLS[0]
    for (i, j) in CELLS:
        c = TISSUE.crop((j * CELL * S, i * CELL * S, (j + 1) * CELL * S, (i + 1) * CELL * S))
        n = sum(1 for r, g, b in c.getdata() if r < 190 and b > r)
        if n > best and 3 <= i <= ROWS - 4 and 3 <= j <= COLS - 4:
            best, arg = n, (i, j)
    return arg


ZOOM = _pick_zoom()


def scene_slide(t):
    cv = Canvas("A whole-slide image", "About 100,000 × 100,000 pixels, cut into 10,000–50,000 small tiles")
    draw_slide(cv, grid=ease(seg(t, 0.04, 0.2)))
    z = ease(seg(t, 0.24, 0.4))
    tx, ty, ts = RX + 30, 150, 110
    if z > 0:
        i, j = ZOOM
        x0, y0, x1, y1 = cell_box(i, j)
        cv.rect((x0, y0, x1, y1), outline=INK, width=1.5)
        cv.line((x1, y0, lerp(x1, tx, z), lerp(y0, ty, z)), FAINT, 0.75)
        cv.line((x1, y1, lerp(x1, tx, z), lerp(y1, ty + ts, z)), FAINT, 0.75)
        if z >= 1:
            crop = TISSUE.crop((j * CELL * S, i * CELL * S, (j + 1) * CELL * S, (i + 1) * CELL * S))
            cv.paste(crop.resize((ts * S, ts * S), Image.Resampling.BICUBIC), (tx, ty))
            cv.rect((tx, ty, tx + ts, ty + ts), outline=INK, width=1.5)
            cv.ctext((tx + ts / 2, ty + ts + 22), "one tile", F_SMALL, SUB)
    e = ease(seg(t, 0.46, 0.6))
    if e > 0:
        ax = tx + ts + 16
        cv.arrow(ax, ty + ts / 2, ax + 56 * e, ty + ts / 2, FAINT)
        if e >= 1:
            cv.ctext((ax + 28, ty + ts / 2 - 16), "encoder", F_SMALL, SUB)
            end = vector(cv, ax + 76, ty + ts / 2, 14, 26, VEC, 3)
            cv.ctext(((ax + 76 + end) / 2, ty + ts + 22), "1,536 numbers", F_SMALL, SUB)
    return cv


def scene_task(t):
    cv = Canvas("The task: predict recurrence risk", "One score per slide: will this cancer come back after treatment?")
    draw_slide(cv)
    a = ease(seg(t, 0.05, 0.25))
    ay, ax0, ax1 = 236, SLIDE[2] + 20, 486
    if a > 0:
        cv.arrow(ax0, ay, lerp(ax0, ax1, a), ay, FAINT)
    if a >= 1:
        cv.dot((ax0 + ax1) / 2, ay, 14, INK)
        cv.ctext(((ax0 + ax1) / 2, ay), "?", F_LABEL, "#FFFFFF")
    g = ease(seg(t, 0.2, 0.35))
    if g > 0:
        sw = ease(seg(t, 0.38, 0.7))
        val = 0.06 + 0.72 * sw + 0.06 * math.sin(math.pi * sw)   # swings past, then settles
        gauge(cv, 610, ay + 10, 84, val if g >= 1 else 0.06)
        if g >= 1:
            cv.ctext((610, ay + 58), "recurrence risk", F_BODY_B)
    p = ease(seg(t, 0.62, 0.9))                           # the label we train on: what happened to the patient
    if p > 0:
        y, x0, x1 = 352, 500, 720
        cv.line((x0, y, lerp(x0, x1, p), y), FAINT, 1.5)
        cv.dot(x0, y, 5, INK)
        cv.ctext((x0, y + 20), "diagnosis", F_SMALL, SUB)
        if p >= 1:
            cv.dot(x1, y, 7, INK)
            cv.dot(x1, y, 4.5, "#FFFFFF")
            cv.ctext((x1, y + 20), "came back?", F_SMALL, SUB)
            cv.ctext(((x0 + x1) / 2, y - 16), "years later", F_SMALL, FAINT)
    return cv


STEPS = ["Score every tile", "Softmax: scores become weights", "Weighted average of the tiles",
         "Predict the risk score"]


def legend(cv, a):
    """Attention legend under the slide: low -> high gradient."""
    x, y, w = SLIDE[0], SLIDE[3] + 14, 90
    cv.text((x, y - 1), "attention:  low", F_SMALL, SUB)
    gx = x + cv.tlen("attention:  low", F_SMALL) + 8
    for k in range(30):
        cv.rect((gx + k * w / 30, y + 3, gx + (k + 1) * w / 30, y + 13), fill=mix("#F3CFDF", ATT, 0.85 * k / 29 * a))
    cv.text((gx + w + 8, y - 1), "high", F_SMALL, SUB)


def scene_abmil(t):
    cv = Canvas("ABMIL: the usual method", "It learns which tiles matter and pools them into one risk score")
    draw_slide(cv)
    a = ease(seg(t, 0.12, 0.4))
    if a > 0:
        cv.overlay([(cell_box(i, j), 0.8 * att(i, j)) for (i, j) in CELLS], ATT, a, clip=CLIP)
        legend(cv, a)
    for k, s in enumerate(STEPS):
        if t > 0.08 + 0.17 * k:
            y = 124 + k * 40
            cv.dot(RX + 41, y + 9, 11, INK)
            cv.ctext((RX + 41, y + 9), str(k + 1), F_LABEL, "#FFFFFF")
            cv.text((RX + 62, y), s, F_BODY)
    if t > 0.78:
        y = 320
        end = vector(cv, RX + 31, y, 12, 14, VEC, 5)
        cv.arrow(end + 14, y, end + 54, y, FAINT)
        gauge(cv, end + 96, y + 8, 30, 0.06 + 0.72 * ease(seg(t, 0.82, 1.0)), width=7, labels=False)
        cv.ctext((end + 96, y + 30), "risk", F_SMALL, SUB)
        cv.ctext(((RX + 31 + end) / 2, y + 30), "slide vector", F_SMALL, SUB)
    return cv


def scene_card(mode, sub):
    def f(t):
        cv = Canvas()
        name, col = ("Standard ABMIL", PLAIN) if mode == "plain" else ("FlashABMIL", OURS)
        a = 1.0                                           # the transition does the fade-in
        cv.ctext((W / 2, 190), name, F_CARD, mix("#FFFFFF", col, a))
        cv.rrect((W / 2 - 24, 228, W / 2 + 24, 231), 1.5, fill=mix("#FFFFFF", col, a))
        if t > 0.15:
            cv.ctext((W / 2, 262), sub, F_SUB, mix("#FFFFFF", SUB, ease(seg(t, 0.15, 0.4))))
        return cv
    return f


# shared layout: GPU chip on top, GPU memory below
OPS = ["matmul", "tanh", "sigmoid", "multiply", "score", "softmax", "sum"]
CHIP = (M, 96, W - M, 200)
MEM = (M, 220, W - M, 388)
OPG, OPY = 10, 138
OPW = (CHIP[2] - CHIP[0] - 32 - 6 * OPG) / 7
THUMB_XY, THUMB_WH = (M + 20, 266), (96, 76)
_tp = Image.new("RGB", TISSUE.size, PANEL)
_tp.paste(TISSUE, (0, 0), TMASK)
THUMB = _tp.resize((THUMB_WH[0] * S, THUMB_WH[1] * S), Image.Resampling.LANCZOS)
TAB_X0, TAB_DX, TAB_Y, TAB_W = 236, 30, 268, 22
TR_X, TR_W = 460, W - M - 16 - 460


def gpu_frame(cv):
    cv.rrect(CHIP, 12, fill=PANEL, outline=LINE, width=1)
    cv.text((CHIP[0] + 16, CHIP[1] + 12), "GPU chip: fast, but small", F_LABEL, SUB)
    cv.rrect(MEM, 12, fill=PANEL, outline=LINE, width=1)
    cv.text((MEM[0] + 16, MEM[1] + 12), "GPU memory: large, but slow", F_LABEL, SUB)
    cv.paste(THUMB, THUMB_XY)
    cv.ctext((THUMB_XY[0] + THUMB_WH[0] / 2, THUMB_XY[1] + THUMB_WH[1] + 20), "input tiles", F_SMALL, SUB)


def traffic(cv, rows):
    """rows: [(label, frac, colour)] drawn as labelled bars in the memory panel's right column."""
    cv.text((TR_X, MEM[1] + 12), "Memory traffic", F_LABEL, SUB)
    for k, (lab, frac, col, track) in enumerate(rows):
        y = MEM[1] + 44 + k * 32
        cv.text((TR_X, y), lab, F_SMALL, SUB)
        cv.rrect((TR_X, y + 19, TR_X + TR_W, y + 24), 2.5, fill=track)
        if frac > 0:
            cv.rrect((TR_X, y + 19, TR_X + max(TR_W * frac, 5), y + 24), 2.5, fill=col)


def along(pts, u):
    """Point at fraction u along a polyline."""
    seglen = [math.dist(a, b) for a, b in zip(pts, pts[1:])]
    d = u * sum(seglen)
    for (a, b), L in zip(zip(pts, pts[1:]), seglen):
        if d <= L or L == seglen[-1]:
            f = d / L if L else 0
            return lerp(a[0], b[0], min(f, 1)), lerp(a[1], b[1], min(f, 1))
        d -= L
    return pts[-1]


def op_x(k):
    return CHIP[0] + 16 + k * (OPW + OPG)


def scene_plain(t):
    cv = Canvas("One small step at a time", "Each step writes a full table to memory, and the next step reads it back",
                "plain")
    gpu_frame(cv)
    n = len(OPS)
    prog = min(t * 1.08, 1.0) * n
    active = min(int(prog), n - 1)
    p = min(prog - active, 1.0)
    for k, op in enumerate(OPS):
        x = op_x(k)
        on = k == active
        cv.rrect((x, OPY, x + OPW, OPY + 44), 8, fill=PLAIN if on else "#FFFFFF",
                 outline=PLAIN if k <= active else LINE, width=1, solid=True)
        cv.ctext((x + OPW / 2, OPY + 22), op, F_BODY, "#FFFFFF" if on else (INK if k <= active else FAINT))
        if k > active:
            hourglass(cv, x + OPW / 2, OPY + 52, 4.5, FAINT)
        elif k < active or t >= 1:
            check(cv, x + OPW / 2, OPY + 52, 5, PLAIN)
        if k <= active:
            tx = TAB_X0 + k * TAB_DX
            for r in range(6):
                cv.rect((tx, TAB_Y + r * 12, tx + TAB_W, TAB_Y + 7 + r * 12), fill=PLAIN_L)
    x, xt = op_x(active) + OPW / 2, TAB_X0 + active * TAB_DX + TAB_W / 2
    yg = (CHIP[3] + MEM[1]) / 2                           # route through the gap between the panels
    pts = [(x, OPY + 44), (x, yg), (xt, yg), (xt, TAB_Y - 4)]
    for a, b in zip(pts, pts[1:]):
        cv.line((*a, *b), PLAIN, 1.25)
    q = p * 2 if p < 0.5 else 2 - p * 2
    cv.dot(*along(pts, q), 4, PLAIN)
    tab_end = TAB_X0 + (n - 1) * TAB_DX + TAB_W
    cv.ctext(((TAB_X0 + tab_end) / 2, THUMB_XY[1] + THUMB_WH[1] + 20), "intermediate tables", F_SMALL, SUB)
    traffic(cv, [("standard", (active + p) / n, PLAIN, LINE)])
    return cv


def scene_flash(t):
    cv = Canvas("Everything else in one pass", "After the big matmul, blocks of tiles go through all other steps on the chip",
                "flash")
    gpu_frame(cv)
    nb = 3
    prog = seg(t, 0.4, 0.84) * nb
    k = min(int(prog), nb - 1)
    dis = ease(seg(t, 0.03, 0.12))                        # starts on the standard end state: tables dissolve,
    c = ease(seg(t, 0.14, 0.23))                          # the same seven steps turn blue,
    m = ease(seg(t, 0.25, 0.38))                           # and all but the matmul slide together into one kernel
    for r in range(6):                                    # the matmul's output stays: the one table we write
        cv.rect((TAB_X0, TAB_Y + r * 12, TAB_X0 + TAB_W, TAB_Y + 7 + r * 12), fill=mix(PLAIN_L, OURS_L, c))
    if dis < 1:
        for kk in range(1, len(OPS)):
            tx = TAB_X0 + kk * TAB_DX
            for r in range(6):
                cv.rect((tx, TAB_Y + r * 12, tx + TAB_W, TAB_Y + 7 + r * 12), fill=mix(PLAIN_L, PANEL, dis))
        tab_end = TAB_X0 + (len(OPS) - 1) * TAB_DX + TAB_W
        cv.ctext(((TAB_X0 + tab_end) / 2, THUMB_XY[1] + THUMB_WH[1] + 20), "intermediate tables", F_SMALL,
                 mix(SUB, PANEL, dis))
    fused = (op_x(1), OPY - 4, 446, OPY + 48)
    fw = (fused[2] - fused[0]) / 6
    x0 = op_x(0)                                          # the big matmul stays a separate library call
    cv.rrect((x0, OPY, x0 + OPW, OPY + 44), 8, fill=mix("#FFFFFF", OURS, c), outline=mix(PLAIN, OURS, c), width=1,
             solid=True)
    cv.ctext((x0 + OPW / 2, OPY + 22), OPS[0], F_BODY, mix(INK, "#FFFFFF", c))
    for i in range(len(OPS)) if dis < 1 else []:
        check(cv, op_x(i) + OPW / 2, OPY + 52, 5, mix(PLAIN, PANEL, dis))
    if m < 1:
        for i, op in enumerate(OPS[1:], 1):
            x0 = lerp(op_x(i), fused[0] + (i - 1) * fw, m)
            w = lerp(OPW, fw, m)
            cv.rrect((x0, OPY, x0 + w, OPY + 44), 8, fill=mix("#FFFFFF", OURS, c), outline=mix(PLAIN, OURS, c), width=1)
            if m == 0:
                cv.ctext((x0 + w / 2, OPY + 22), op, F_BODY, mix(INK, "#FFFFFF", c))
        if m > 0:                                         # the new name fades in while they merge
            cv.ctext(((fused[0] + fused[2]) / 2, OPY + 22), "one fused kernel", F_BODY_B, mix(OURS, "#FFFFFF", seg(m, 0.75, 1.0)))
    else:
        cv.rrect(fused, 10, fill=OURS, solid=True)
        cv.ctext(((fused[0] + fused[2]) / 2, OPY + 12), "one fused kernel", F_BODY_B, "#FFFFFF")
        cv.ctext(((fused[0] + fused[2]) / 2, OPY + 32), "the other six steps", F_SMALL, OURS_L)
    if 0.4 < t < 0.85:                                   # current block of tiles, on its way up
        y0 = THUMB_XY[1] + k / nb * THUMB_WH[1]
        y1 = THUMB_XY[1] + (k + 1) / nb * THUMB_WH[1]
        cv.rect((THUMB_XY[0], y0, THUMB_XY[0] + THUMB_WH[0], y1), outline=OURS, width=1.5)
        ym, xr, bx = (y0 + y1) / 2, THUMB_XY[0] + THUMB_WH[0] + 4, 270
        cv.line((xr, ym, bx, ym), OURS_L, 1.5)            # elbow path: right, then up into the kernel
        cv.arrow(bx, ym, bx, OPY + 54, OURS_L, 1.5)
        pp = ease(prog - int(prog))
        d1, d2 = bx - xr, ym - (OPY + 54)
        u = pp * (d1 + d2)
        px, py = (xr + u, ym) if u < d1 else (bx, ym - (u - d1))
        cv.dot(px, py, 5, OURS)
    frac = seg(t, 0.46, 0.86)                             # sums start just after the first block
    sx, sw = TR_X, TR_W
    for r, lab in enumerate(["Σ  exp(score) × tile", "Σ  exp(score)"] if m >= 1 else []):
        y = OPY - 4 + r * 32
        cv.text((sx, y), lab, F_SMALL, SUB)
        cv.rrect((sx, y + 19, sx + sw, y + 24), 2.5, fill=LINE)
        if frac > 0:
            cv.rrect((sx, y + 19, sx + max(sw * frac, 5), y + 24), 2.5, fill=OURS)
    if t > 0.86:
        a = ease(seg(t, 0.86, 0.96))
        dy = 8 * (1 - a)
        cv.text((TAB_X0 + 44, 286 + dy), "one table, not seven", F_BODY_B, mix(PANEL, OURS, a))
        cv.text((TAB_X0 + 44, 308 + dy), "each tile read once", F_BODY, mix(PANEL, SUB, a))
    if m >= 1:
        cv.text((sx, CHIP[1] + 12), "Running sums, kept on the chip", F_LABEL, SUB)
    traffic(cv, [("standard", 1.0, mix(PLAIN, PLAIN_L, c), PLAIN_L), ("flash", 0.45 * frac, OURS, LINE)])
    return cv


# timeline (Gantt): one row per step
TL_X0, TL_L, TL_Y, TL_DY = 168, W - M - 60 - 168, 110, 32
TL_W = [1.5, 0.8, 0.8, 0.9, 0.9, 1.2, 0.9]
TL_FLASH = 1 / 2.1                                        # measured: flash step takes 1/2.1 of the time


def tl_span(k):
    tot = sum(TL_W)
    a = sum(TL_W[:k]) / tot
    return TL_X0 + a * TL_L, TL_X0 + (a + TL_W[k] / tot) * TL_L


def tl_axis(cv):
    y = TL_Y + 7 * TL_DY + 4
    cv.arrow(TL_X0, y, TL_X0 + TL_L + 16, y, FAINT, 1.25)
    cv.text((TL_X0 + TL_L + 20, y - 9), "time", F_SMALL, SUB)


def tl_rows(cv):
    for k, op in enumerate(OPS):
        cv.text((M, TL_Y + k * TL_DY - 2), op, F_BODY, INK)


def scene_tl_plain(t):
    cv = Canvas("Every step waits for the one before", "Step 2 can only start once step 1 has finished all tiles",
                "plain")
    tl_rows(cv)
    tl_axis(cv)
    cur = TL_X0 + TL_L * seg(t, 0.04, 0.88)
    for k in range(len(OPS)):
        a, b = tl_span(k)
        y = TL_Y + k * TL_DY
        cv.rrect((TL_X0, y + 1, TL_X0 + TL_L, y + 17), 4, fill=PANEL)
        if cur > a:
            cv.rrect((a, y + 1, max(min(cur, b), a + 6), y + 17), 4, fill=PLAIN)
        ix = TL_X0 - 22
        if cur < a:
            hourglass(cv, ix, y + 9, 5, FAINT)
        elif cur >= b:
            check(cv, ix, y + 9, 5.5, PLAIN)
    if t < 0.99:
        cv.line((cur, TL_Y - 6, cur, TL_Y + 7 * TL_DY - 8), INK, 1)
    return cv


def scene_tl_flash(t):
    cv = Canvas("No step waits", "After the matmul, each block of tiles goes through the other six steps at once",
                "flash")
    tl_rows(cv)
    tl_axis(cv)
    ic = 1 - ease(seg(t, 0.0, 0.12))                      # starts on the standard end state
    m = ease(seg(t, 0.14, 0.6))
    for k in range(len(OPS)):
        a, b = tl_span(k)
        y = TL_Y + k * TL_DY
        cv.rrect((TL_X0, y + 1, TL_X0 + TL_L, y + 17), 4, fill=PANEL)
        if m > 0:
            cv.rrect((a, y + 1, b, y + 17), 4, outline=PLAIN_L, width=1)   # ghost of the standard schedule
        b0 = tl_span(0)[1]                                # the matmul still runs first, then the rest together
        na, nb = (a, b) if k == 0 else (b0, TL_X0 + TL_L * TL_FLASH)
        cv.rrect((lerp(a, na, m), y + 1, lerp(b, nb, m), y + 17), 4, fill=mix(PLAIN, OURS, m))
        if ic > 0:
            check(cv, TL_X0 - 22, y + 9, 5.5, mix("#FFFFFF", PLAIN, ic))
    s = ease(seg(t, 0.66, 0.82))
    if s > 0:
        y = TL_Y + 7 * TL_DY + 30                         # below the time axis, clear of the rows
        xe, xs = TL_X0 + TL_L * TL_FLASH, TL_X0 + TL_L
        for x in (xe, xs):
            cv.line((x, TL_Y - 8, x, y + 6), mix("#FFFFFF", FAINT, s), 1)
        if s >= 1:
            cv.arrow(xe + 4, y, xs - 4, y, OURS, 1.5)
            cv.ctext(((xe + xs) / 2, y + 18), "time saved", F_LABEL, OURS)
    return cv


CORE_COL = ["#1E3A8A", "#2563EB", "#0EA5E9", "#0F766E"]


def scene_split(t):
    cv = Canvas("Many cores, one slide", "Each group of cores sums its own part; the partial sums merge in one tiny step",
                "flash")
    draw_slide(cv)
    p = ease(seg(t, 0.0, 0.14))
    q = ease(seg(t, 0.18, 0.45))
    mm = ease(seg(t, 0.5, 0.68))
    for k in range(4):
        part = [c for c in CELLS if 4 * k <= c[1] < 4 * (k + 1)]
        cv.overlay([(cell_box(*c), 1.0) for c in part], CORE_COL[k], 0.16 * p, clip=CLIP)
    if p >= 1:                                            # number each region
        for k in range(4):
            part = [c for c in CELLS if 4 * k <= c[1] < 4 * (k + 1)]
            xs = sum(cell_box(*c)[0] + CELL / 2 for c in part) / len(part)
            ys = sum(cell_box(*c)[1] + CELL / 2 for c in part) / len(part)
            cv.dot(xs, ys, 10, CORE_COL[k])
            cv.ctext((xs, ys), str(k + 1), F_LABEL, "#FFFFFF")
    mx0, mx1, my = 600, W - M - 20, 245
    for k in range(4):
        y = 124 + k * 64
        cv.text((RX + 30, y), f"core {k + 1}", F_SMALL, SUB)
        cv.rrect((RX + 30, y + 22, RX + 170, y + 28), 3, fill=LINE)
        if q > 0:
            cv.rrect((RX + 30, y + 22, RX + 30 + 140 * q, y + 28), 3, fill=CORE_COL[k])
        if mm > 0:
            pts = [(RX + 178, y + 25), (RX + 210, y + 25), (mx0 + 4, my - 12 + k * 8)]
            end = along(pts, mm)
            vis = [pts[0]] + [q for q in pts[1:] if q[0] <= end[0]] + [end]
            for a, b in zip(vis, vis[1:]):
                cv.line((*a, *b), FAINT, 1.5)
    if mm > 0:                                            # the pill fades in with its connectors
        cv.rrect((mx0, my - 17, mx1, my + 17), 17, fill=mix("#FFFFFF", OURS, mm), solid=True)
        cv.ctext(((mx0 + mx1) / 2, my), "merge", F_BODY_B, "#FFFFFF")
    if mm >= 1:
        cx = (mx0 + mx1) / 2
        cv.arrow(cx, my + 20, cx, my + 46, FAINT)
        end = vector(cv, cx - 38, my + 70, 11, 14, VEC, 5)
        cv.ctext((cx, my + 100), "slide vector", F_SMALL, SUB)
    return cv


def scene_result(t):
    cv = Canvas("Forward and backward pass", "262,000 tiles at once  ·  one GPU, tensor-core (MMA) kernels, 16-bit")
    scale, bx = 46, 190
    cv.text((bx, 128), "ms, lower is better", F_SMALL, SUB)
    clock = 9.2 * seg(t, 0.05, 0.6)                       # both bars grow at the same speed: a race
    for k, (name, ms, col) in enumerate([("Standard ABMIL", 9.2, PLAIN), ("FlashABMIL", 4.4, OURS)]):
        y = 158 + k * 64
        cv.text((M, y + 6), name, F_BODY_B, INK)
        w = min(clock, ms) * scale
        cv.rrect((bx, y, bx + max(w, 6), y + 32), 6, fill=col)
        t_stop = 0.05 + 0.55 * ms / 9.2
        if t >= t_stop:
            a = ease(seg(t, t_stop, t_stop + 0.1))
            cv.text((bx + w + 12, y + 6), f"{ms} ms", F_BODY, mix("#FFFFFF", SUB, a))
    a = ease(seg(t, 0.62, 0.74))
    if a > 0:
        cv.text((bx, 302 + 8 * (1 - a)), "2.1× faster", F_HERO, mix("#FFFFFF", OURS, a))
    x = bx                                                # same model: nothing to retrain or re-validate
    for k, s in enumerate(["same math", "same trained weights", "less memory"]):
        b = ease(seg(t, 0.76 + 0.06 * k, 0.86 + 0.06 * k))
        if b > 0:
            check(cv, x + 6, 372, 5.5, mix("#FFFFFF", OURS, b))
            cv.text((x + 18, 362 + 4 * (1 - b)), s, F_BODY, mix("#FFFFFF", INK, b))
        x += 18 + cv.tlen(s, F_BODY) + 28
    return cv


# (name, scene, seconds of motion, seconds held on the last frame)
SCENES = [("slide", scene_slide, 3.5, 1.0), ("task", scene_task, 4.5, 1.5), ("abmil", scene_abmil, 5.5, 1.5),
          ("card_plain", scene_card("plain", "the usual implementation, in plain PyTorch"), 1.2, 0.8),
          ("plain", scene_plain, 5.0, 1.0), ("tl_plain", scene_tl_plain, 4.0, 1.2),
          ("card_flash", scene_card("flash", "the same model, fused into one pass"), 1.2, 0.8),
          ("flash", scene_flash, 5.5, 1.5), ("tl_flash", scene_tl_flash, 4.0, 1.8),
          ("split", scene_split, 3.0, 1.2), ("result", scene_result, 4.5, 3.0)]
CROSS = {("slide", "task"), ("task", "abmil")}                              # same slide on both sides: cross-fade, else via white
TRANS = 4                                                 # frames per transition (0.4 s)
WHITE = Image.new("RGB", (W, H), BG)


HEADER = 88                                               # title, subtitle and badge live above this line
BADGE_X = W - 180


def transition(a, b, cross):
    """Content dips through white (or cross-fades); the header cross-fades, so a shared badge never blinks."""
    out = []
    for i in range(1, TRANS + 1):
        u = i / (TRANS + 1)
        if cross:
            f = Image.blend(a, b, u)
        else:
            f = Image.blend(a, WHITE, u * 2) if u < 0.5 else Image.blend(WHITE, b, u * 2 - 1)
            ha, hb = a.crop((0, 0, W, HEADER)), b.crop((0, 0, W, HEADER))
            if ha.tobytes() != hb.tobytes():              # different titles dip through white with the content;
                # the badge column cross-fades, so a shared badge stays put
                f.paste(Image.blend(ha.crop((BADGE_X, 0, W, HEADER)), hb.crop((BADGE_X, 0, W, HEADER)), u),
                        (BADGE_X, 0))
            else:
                f.paste(ha, (0, 0))
        out.append(f)
    return out


def main(out, frames_dir=None):
    dt = int(1000 / FPS)
    scenes, problems = [], []
    for si, (name, fn, sec, hold) in enumerate(SCENES):
        n = int(sec * FPS)
        fr = []
        for i in range(n):
            cv = fn(i / (n - 1))
            problems += [f"{name}: {b}" for b in cv.check()]
            fr.append(cv.done())
        scenes.append(fr)
        if frames_dir:
            for tt in (0.15, 0.5, 1.0):
                fn(tt).done().save(os.path.join(frames_dir, f"{si:02d}_{name}_{int(tt * 100):03d}.png"))
    for p in dict.fromkeys(problems):
        print("OVERLAP", p)
    frames, durs = [], []
    for si, fr in enumerate(scenes):
        frames += fr
        durs += [dt] * len(fr)
        durs[-1] += int(SCENES[si][3] * 1000)
        if si + 1 < len(scenes):
            tr = transition(fr[-1], scenes[si + 1][0], (SCENES[si][0], SCENES[si + 1][0]) in CROSS)
            frames += tr
            durs += [dt] * len(tr)
    tr = transition(scenes[-1][-1], scenes[0][0], False)  # loop back to the first frame
    frames += tr
    durs += [dt] * len(tr)
    sample = frames[::8]
    mont = Image.new("RGB", (W, H * len(sample)))
    for k, f in enumerate(sample):
        mont.paste(f, (0, k * H))
    ref = mont.quantize(colors=220, method=Image.Quantize.MEDIANCUT)
    pal = [f.quantize(palette=ref, dither=Image.Dither.NONE) for f in frames]
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=durs, loop=0, optimize=True)
    print(out, len(frames), "frames,", round(sum(durs) / 1000, 1), "s")


if __name__ == "__main__":
    args = sys.argv[1:]
    fdir = None
    if "--frames" in args:
        i = args.index("--frames")
        fdir = args[i + 1]
        os.makedirs(fdir, exist_ok=True)
        del args[i:i + 2]
    main(args[0] if args else "docs/flashabmil.gif", fdir)
