"""Round crests for gates and plaques, redrawn from photos as pictures.

A shape block's "crest" block sets one (all optional):

    text        the lettering round the ring, e.g. "UNIVERSITY OF LAGOS"
    ring        colour of the lettered ring (hex)
    rim         colour of the rims and the lettering (hex)
    field       colour of the centre (hex)
    emblem      what stands in the centre: "palm_book_waves" (a palm over an open book over the
                lagoon, the University of Lagos arms), "book", "star" or "none"
"""
from __future__ import annotations

import math

from PIL import Image, ImageDraw, ImageFont

SERIF = ("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", "/usr/share/fonts/truetype/crosextra/Caladea-Bold.ttf")


def _font(sz):
    for f in SERIF:
        try:
            return ImageFont.truetype(f, sz)
        except OSError:
            continue
    return ImageFont.load_default()


def _ring_text(img, text, cx, cy, r, font, fill, a_from, a_to):
    """Glyphs round the ring from angle a_from to a_to (degrees, 0 = top, clockwise positive).
    Going down the angles runs the text along the bottom, upright to the reader, as on a seal."""
    d = ImageDraw.Draw(img)
    widths = [d.textlength(ch, font=font) for ch in text]
    total = sum(widths) or 1.0
    span = a_to - a_from
    bottom = span < 0
    a = a_from
    for ch, w in zip(text, widths):
        step = span * w / total
        aa = math.radians(a + step / 2)
        if ch.strip():
            g = Image.new("RGBA", (font.size * 2, font.size * 2), (0, 0, 0, 0))
            gd = ImageDraw.Draw(g)
            bb = gd.textbbox((0, 0), ch, font=font)
            gd.text((font.size - (bb[0] + bb[2]) / 2, font.size - (bb[1] + bb[3]) / 2), ch, font=font, fill=fill)
            rot = -math.degrees(aa) + (180 if bottom else 0)
            g = g.rotate(rot, resample=Image.BICUBIC)
            x = cx + r * math.sin(aa) - font.size
            y = cy - r * math.cos(aa) - font.size
            img.alpha_composite(g, (int(x), int(y)))
        a += step


def draw_crest(cfg: dict, size: int = 1024, bg=(0, 0, 0, 0)) -> Image.Image:
    rim = cfg.get("rim", "#d2a63a")
    ring = cfg.get("ring", "#7a2e22")
    field = cfg.get("field", "#a9cde4")
    text = cfg.get("text", "")
    S = size
    img = Image.new("RGBA", (S, S), bg)
    d = ImageDraw.Draw(img)
    c = S / 2
    R = S / 2 - 2
    d.ellipse([c - R, c - R, c + R, c + R], fill=rim)
    r1 = R * 0.94
    d.ellipse([c - r1, c - r1, c + r1, c + r1], fill=ring)
    r2 = R * 0.66
    d.ellipse([c - r2, c - r2, c + r2, c + r2], fill=rim)
    r3 = R * 0.61
    d.ellipse([c - r3, c - r3, c + r3, c + r3], fill=field)
    if text:
        f = _font(int(R * 0.19))
        rt = (r1 + r2) / 2
        _ring_text(img, text, c, c, rt, f, rim, 300, 60)
        for ang in (318, 42):
            x, y = c + rt * math.sin(math.radians(ang)), c - rt * math.cos(math.radians(ang))
            d.ellipse([x - R * 0.03, y - R * 0.03, x + R * 0.03, y + R * 0.03], fill=rim)
    em = cfg.get("emblem", "palm_book_waves")
    if em == "palm_book_waves":
        # the lagoon: bands of wavy blue and white across the lower part of the field
        mask = Image.new("L", (S, S), 0)
        ImageDraw.Draw(mask).ellipse([c - r3, c - r3, c + r3, c + r3], fill=255)
        w = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        wd = ImageDraw.Draw(w)
        for k in range(6):
            y0 = c + r3 * (0.12 + k * 0.15)
            pts = [(x, y0 + math.sin(x / (R * 0.09)) * R * 0.025) for x in range(int(c - r3), int(c + r3) + 4, 4)]
            wd.polygon(pts + [(c + r3, y0 + R * 0.075), (c - r3, y0 + R * 0.075)],
                       fill="#2f6fb0" if k % 2 == 0 else "#eef3f6")
        img.paste(w, (0, 0), Image.composite(w, Image.new("RGBA", (S, S)), mask).split()[3])
        # the open book, gold, across the middle
        bw, bh = r3 * 1.25, r3 * 0.22
        yb = c - r3 * 0.02
        d.polygon([(c - bw / 2, yb - bh * 0.2), (c, yb), (c + bw / 2, yb - bh * 0.2),
                   (c + bw / 2, yb + bh * 0.8), (c, yb + bh), (c - bw / 2, yb + bh * 0.8)], fill="#d9b13d", outline="#7a5a14")
        d.line([(c, yb), (c, yb + bh)], fill="#7a5a14", width=max(2, int(S / 300)))
        for k in range(1, 4):
            for s in (-1, 1):
                x = c + s * bw / 2 * k / 4
                d.line([(x, yb - bh * 0.2 * k / 4 + bh * 0.15), (x, yb + bh * 0.8 + bh * 0.2 * (1 - k / 4) - bh * 0.1)],
                       fill="#b48d28", width=max(1, int(S / 500)))
        # the palm on a little mound above the book
        tx, ty = c, c - r3 * 0.12
        d.polygon([(tx - R * 0.018, ty), (tx + R * 0.018, ty), (tx + R * 0.01, ty - r3 * 0.5), (tx - R * 0.01, ty - r3 * 0.5)],
                  fill="#7a5530")
        top = (tx, ty - r3 * 0.5)
        for k in range(9):
            ang = math.radians(-160 + k * 40 / 1.0 * (140 / 160))
            ang = math.radians(-170 + k * 20)
            L = r3 * (0.33 if k in (0, 8) else 0.38)
            ex, ey = top[0] + L * math.cos(ang), top[1] + L * math.sin(ang) * 0.6 + (L * 0.18 if abs(k - 4) > 2 else 0)
            mx, my = (top[0] + ex) / 2, (top[1] + ey) / 2 - R * 0.03
            d.polygon([top, (mx - R * 0.02, my), (ex, ey), (mx + R * 0.02, my + R * 0.02)], fill="#2e7d32")
        d.ellipse([tx - R * 0.03, top[1] - R * 0.02, tx + R * 0.03, top[1] + R * 0.04], fill="#5a3a1a")
    elif em == "book":
        bw, bh = r3 * 1.2, r3 * 0.5
        d.rectangle([c - bw / 2, c - bh / 2, c + bw / 2, c + bh / 2], fill="#f2efe4", outline=rim, width=6)
        d.line([(c, c - bh / 2), (c, c + bh / 2)], fill=rim, width=6)
    elif em == "star":
        pts = []
        for k in range(10):
            rr = r3 * (0.7 if k % 2 == 0 else 0.3)
            a = math.radians(k * 36)
            pts.append((c + rr * math.sin(a), c - rr * math.cos(a)))
        d.polygon(pts, fill=rim)
    return img
