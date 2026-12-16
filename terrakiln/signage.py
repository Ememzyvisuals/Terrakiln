"""Names, logos and lettering on landmark buildings.

A landmark is known by what is written on it: the bank's name on its crown, a ministry's name over
its door, a stadium's name on the wall at its gate. Each landmark whose name matches an entry below
gets one or more signs, drawn as pictures (sign_lm_<id>_<n>.png in the build's photo folder) and
laid as panels on the building's street front, on its crown, or on a free-standing name wall in
front of it. A logo picture placed in ~/.terrakiln/logos/<key>.png is set at the left of the
lettering; without one the sign is lettering alone.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

LOGOS = Path.home() / ".terrakiln" / "logos"

GOV = {"bg": "#f4f2ea", "fg": "#14532d", "accent": "#c8a032", "logo": "lagos_state"}
SIGNS = [
    ("union bank", [
        {"place": "roof", "text": "UNION BANK", "bg": "#0c2d63", "fg": "#ffffff", "accent": "#35a8e0", "logo": "union_bank", "h": 4.0},
        {"place": "wall", "z": 0.055, "text": "UNION BANK", "sub": "HEAD OFFICE", "bg": "#0c2d63", "fg": "#ffffff",
         "accent": "#35a8e0", "logo": "union_bank", "h": 1.5}]),
    ("first bank", [
        {"place": "roof", "text": "FirstBank", "bg": "#003b71", "fg": "#ffffff", "accent": "#d6a419", "logo": "first_bank", "h": 4.0},
        {"place": "wall", "z": 0.055, "text": "FirstBank", "sub": "HEAD OFFICE, MARINA", "bg": "#003b71", "fg": "#ffffff",
         "accent": "#d6a419", "logo": "first_bank", "h": 1.5}]),
    ("central mosque", [
        {"place": "monument", "text": "LAGOS CENTRAL MOSQUE", "bg": "#1d6a3a", "fg": "#f6f2e4", "accent": "#d6b25e", "h": 1.0}]),
    ("cathedral church of christ", [
        {"place": "monument", "text": "CATHEDRAL CHURCH OF CHRIST", "sub": "MARINA, LAGOS", "bg": "#efe8d6", "fg": "#5b1e1e",
         "accent": "#5b1e1e", "h": 1.1, "serif": True}]),
    ("cabinet office", [{"place": "wall", "z": "frieze", "text": "CABINET OFFICE", "sub": "LAGOS STATE GOVERNMENT", **GOV, "h": 1.4}]),
    ("deputy governor", [{"place": "wall", "z": "frieze", "text": "OFFICE OF THE DEPUTY GOVERNOR", "sub": "LAGOS STATE GOVERNMENT",
                          **GOV, "h": 1.4}]),
    ("ministry blocks", [{"place": "wall", "z": 0.33, "text": "LAGOS STATE GOVERNMENT SECRETARIAT", "sub": "BLOCK {n}",
                          **GOV, "h": 1.3}]),
    ("national theatre", [
        {"place": "monument", "text": "NATIONAL THEATRE", "sub": "IGANMU, LAGOS", "bg": "#f1eee6", "fg": "#2b2b2b", "accent": "#1f7a3a",
         "logo": "nigeria_arms", "h": 1.4, "out": 9.0}]),
    ("teslim balogun", [
        {"place": "monument", "text": "TESLIM BALOGUN STADIUM", "sub": "SURULERE, LAGOS", "bg": "#0f6b33", "fg": "#ffffff",
         "accent": "#ffffff", "logo": "lagos_state", "h": 1.3, "out": 7.0}]),
    ("national stadium", [
        {"place": "monument", "text": "NATIONAL STADIUM", "sub": "SURULERE, LAGOS", "bg": "#0f6b33", "fg": "#ffffff",
         "accent": "#ffffff", "logo": "nigeria_arms", "h": 1.4, "out": 7.0}]),
    ("senate building", [
        {"place": "roof", "text": "UNIVERSITY OF LAGOS", "bg": "#f3efe2", "fg": "#14306b", "accent": "#c79a2b", "logo": "unilag", "h": 3.0},
        {"place": "wall", "z": 0.05, "text": "SENATE BUILDING", "sub": "UNIVERSITY OF LAGOS", "bg": "#14306b", "fg": "#ffffff",
         "accent": "#c79a2b", "logo": "unilag", "h": 1.4}]),
    ("main auditorium", [{"place": "wall", "z": "frieze", "text": "MAIN AUDITORIUM", "sub": "UNIVERSITY OF LAGOS",
                          "bg": "#14306b", "fg": "#ffffff", "accent": "#c79a2b", "logo": "unilag", "h": 1.3}]),
]


def specs_for(b: dict) -> list:
    name = ((b.get("landmark") or {}).get("name") or "").lower()
    if not name or (b["landmark"].get("shape") or {}).get("kit") == "gate":
        return []
    for key, specs in SIGNS:
        if key in name:
            return specs
    return []


def _font(sz, serif=False, bold=True):
    from PIL import ImageFont
    for f in ((("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",) if serif else ()) +
              ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
               "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf")):
        try:
            return ImageFont.truetype(f, sz)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_sign(spec: dict, n: int = 1):
    """The sign as a picture: logo at the left, the name, a smaller line under it, a thin accent
    rule along the bottom. Height 320 px; the width follows the lettering."""
    from PIL import Image, ImageDraw
    H = 320
    text = spec["text"].format(n=n)
    sub = (spec.get("sub") or "").format(n=n)
    f1 = _font(int(H * (0.42 if sub else 0.56)), spec.get("serif"))
    f2 = _font(int(H * 0.2), spec.get("serif"), bold=False)
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    tw = max(probe.textlength(text, font=f1), probe.textlength(sub, font=f2) if sub else 0)
    logo = None
    lp = LOGOS / f"{spec.get('logo')}.png" if spec.get("logo") else None
    if lp and lp.exists():
        logo = Image.open(lp).convert("RGBA")
        k = (H * 0.78) / logo.height
        logo = logo.resize((max(1, int(logo.width * k)), int(H * 0.78)), Image.LANCZOS)
    pad = int(H * 0.22)
    lx = pad + (logo.width + pad if logo else 0)
    W = int(lx + tw + pad)
    img = Image.new("RGB", (W, H), spec["bg"])
    d = ImageDraw.Draw(img)
    if logo:
        img.paste(logo, (pad, (H - logo.height) // 2), logo)
    if sub:
        b1 = d.textbbox((0, 0), text, font=f1)
        b2 = d.textbbox((0, 0), sub, font=f2)
        h1, h2 = b1[3] - b1[1], b2[3] - b2[1]
        y = (H - h1 - h2 - int(H * 0.08)) // 2
        d.text((lx, y - b1[1]), text, font=f1, fill=spec["fg"])
        d.text((lx, y + h1 + int(H * 0.08) - b2[1]), sub, font=f2, fill=spec.get("accent", spec["fg"]))
    else:
        b1 = d.textbbox((0, 0), text, font=f1)
        d.text((lx, (H - (b1[3] - b1[1])) // 2 - b1[1]), text, font=f1, fill=spec["fg"])
    d.rectangle([0, H - int(H * 0.05), W, H], fill=spec.get("accent", spec["fg"]))
    return img


def make_images(layout: dict, out: Path, log=print) -> int:
    """Draw every landmark sign into the build's photo folder."""
    out.mkdir(parents=True, exist_ok=True)
    count = 0
    seen = {}
    for b in layout["buildings"]:
        specs = specs_for(b)
        if not specs:
            continue
        key = b["landmark"].get("name", "")
        seen[key] = seen.get(key, 0) + 1
        for j, sp in enumerate(specs):
            img = draw_sign(sp, seen[key])
            img.save(out / f"sign_lm_{b['id'][:8]}_{j}.png")
            count += 1
    if count:
        log(f"  {count} landmark signs drawn")
    return count


def _front(b: dict, poly: Polygon):
    """The longest street-facing edge: its two ends and outward normal."""
    pts = list(poly.exterior.coords)[:-1]
    fronts = b.get("fronts") or []
    cx, cy = poly.centroid.x, poly.centroid.y
    best, bl = None, 0.0
    for i in range(len(pts)):
        if fronts and i < len(fronts) and not fronts[i]:
            continue
        (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % len(pts)]
        L = math.hypot(x1 - x0, y1 - y0)
        if L > bl:
            nx, ny = (y1 - y0) / L, -(x1 - x0) / L
            if ((x0 + x1) / 2 - cx) * nx + ((y0 + y1) / 2 - cy) * ny < 0:
                nx, ny = -nx, -ny
            best, bl = ((x0, y0), (x1, y1), (nx, ny)), L
    return best, bl


def _panel(buf, mat, c, n, w, h, z0, off):
    """A sign panel of width w and height h, centred on c, facing n, standing off the wall."""
    rx, ry = -n[1], n[0]
    ox, oy = c[0] + n[0] * off, c[1] + n[1] * off
    a = (ox - rx * w / 2, oy - ry * w / 2)
    bb = (ox + rx * w / 2, oy + ry * w / 2)
    buf.quad(mat, (*a, z0), (*bb, z0), (*bb, z0 + h), (*a, z0 + h), [[0, 0], [1, 0], [1, 1], [0, 1]], (1.0, 1.0, 1.0, 1.0))


def _block(buf, mat, c, n, w, d, h, z0, col):
    """A plain box (the name wall), w wide along the front, d deep, h tall."""
    rx, ry = -n[1], n[0]
    corners = []
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        corners.append((c[0] + rx * w / 2 * sx + n[0] * d / 2 * sy, c[1] + ry * w / 2 * sx + n[1] * d / 2 * sy))
    for i in range(4):
        p, q = corners[i], corners[(i + 1) % 4]
        L = math.hypot(q[0] - p[0], q[1] - p[1])
        for a, bq in ((p, q), (q, p)):
            buf.quad(mat, (*a, z0 - 0.3), (*bq, z0 - 0.3), (*bq, z0 + h), (*a, z0 + h),
                     [[0, 0], [L / 2, 0], [L / 2, h / 2], [0, h / 2]], col)
    buf.add(mat, [(*p, z0 + h) for p in corners], [[0, 0], [w / 2, 0], [w / 2, d / 2], [0, d / 2]], col, [[0, 1, 2], [0, 2, 3]])


def _mount(buf, c, n, w, h, z0, off):
    """The sign's metal box frame, from the wall out to the face, so the face is not left floating."""
    d = off - 0.02
    mc = (c[0] + n[0] * d / 2, c[1] + n[1] * d / 2)
    _block(buf, "frame", mc, n, w + 0.12, d, h - 0.18, z0 + 0.24, (0.22, 0.23, 0.24, 1.0))


def add_signs(layout: dict, b: dict, buf, terr) -> None:
    """Lay this landmark's signs into the chunk buffer (pictures drawn by make_images)."""
    specs = specs_for(b)
    if not specs:
        return
    poly = Polygon(b["footprint"])
    if b.get("_sign_normal"):
        # the face the landmark's front view looks at: centred on the footprint's extent across it
        n = tuple(b["_sign_normal"])
        ext = np.asarray(poly.exterior.coords)
        dvec = np.array([-n[1], n[0]])
        proj = ext @ dvec
        off = float((ext @ np.asarray(n)).max())
        mid = dvec * float((proj.max() + proj.min()) / 2) + np.asarray(n) * off
        c, L = (float(mid[0]), float(mid[1])), float(proj.max() - proj.min())
    else:
        fr, L = _front(b, poly)
        if not fr:
            return
        (x0, y0), (x1, y1), n = fr
        c = ((x0 + x1) / 2, (y0 + y1) / 2)
    base = b.get("base_z")
    if base is None:
        base = float(terr(np.array([c[0]]), np.array([c[1]]))[0])
    st = b.get("style") or {}
    H = float(b.get("height") or (st.get("ground_height", 3.6) + (int(b.get("floors") or 1) - 1) * st.get("floor_height", 3.0)))
    from PIL import Image
    for j, sp in enumerate(specs):
        mat = f"sign_lm_{b['id'][:8]}_{j}"
        img = draw_sign(sp)
        aspect = img.width / img.height
        h = float(sp.get("h", 1.4))
        w = h * aspect
        if sp["place"] == "monument":
            w = min(w, 16.0); h = w / aspect
            out = float(sp.get("out", 4.5))
            mc = (c[0] + n[0] * out, c[1] + n[1] * out)
            gz = float(terr(np.array([mc[0]]), np.array([mc[1]]))[0])
            _block(buf, "concrete", mc, n, w + 0.8, 0.6, h + 0.9, gz, (0.86, 0.84, 0.8, 1.0))
            _panel(buf, mat, mc, n, w, h, gz + 0.55, 0.31)
            continue
        cap = L * (0.82 if sp["place"] == "roof" else 0.6)
        sh = b["landmark"].get("shape") or {}
        # clear of whatever stands proud of the wall (a tower's fins come 0.6 m out)
        off = 0.95 if float(sh.get("fins", 0) or 0) > 0 else 0.3
        if sh.get("kit") == "civic" and sp.get("z") == "frieze":
            # on the entablature over the colonnade (landmark_shapes.colonnade), 3.4 m out
            h = min(h, 1.1); w = h * aspect
            if w > L * 0.8:
                w = L * 0.8; h = w / aspect
            cf = max(1, int(sh.get("column_floors", 2)))
            zc = base + st.get("ground_height", 3.6) + (cf - 1) * st.get("floor_height", 3.0)
            _panel(buf, mat, c, n, w, h, zc + 0.1 + (1.1 - h) / 2, 3.45)
            continue
        if w > cap:
            w = cap; h = w / aspect
        if sp["place"] == "roof":
            z0 = base + H - h - 1.2
        elif sp.get("z") == "frieze":
            z0 = base + H - h - 0.9
        else:
            z0 = base + max(2.6, H * float(sp.get("z", 0.1)))
        _mount(buf, c, n, w, h, z0, off)
        _panel(buf, mat, c, n, w, h, z0, off)
