"""Weather the Lagos plaster and ground textures: pores and hairline cracks from Poly Haven's scanned
worn plaster, kept neutral in colour so each building's paint shows through.

    python3 tools/weather_textures.py --src /root/packsrc --pack terrakiln/stylepacks/lagos
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

WORN = "polyhaven-textures-concrete-4/worn_plaster_wall/1k/worn_plaster_wall_diff_1k.jpg"
GROUND = "polyhaven-textures-ground-and-terrain/brown_mud_dry"
CRACK = "polyhaven-textures-concrete-4/worn_cracked_plaster/1k/worn_cracked_plaster_diff_1k.jpg"


def lum(im, size):
    a = np.asarray(im.convert("RGB").resize((size, size), Image.LANCZOS), np.float32) / 255.0
    return a @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--pack", required=True)
    a = ap.parse_args()
    pack = Path(a.pack) / "textures"
    clean = pack / "plaster_clean_color.jpg"
    if not clean.exists():  # keep the untouched plaster once, so the script can be run again
        (pack / "plaster_color.jpg").rename(clean)
    base = np.asarray(Image.open(clean).convert("RGB"), np.float32) / 255.0
    n = base.shape[0]
    worn = lum(Image.open(Path(a.src) / WORN), n)
    crack = lum(Image.open(Path(a.src) / CRACK), n)
    # stains: the dark patches of the worn wall, softened and kept light
    s = (worn - np.percentile(worn, 50)) / (np.percentile(worn, 98) - np.percentile(worn, 2) + 1e-6)
    soft = np.asarray(Image.fromarray(((np.clip(s, -1.5, 0.5) + 1.5) / 2 * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(14)), np.float32) / 255 * 2 - 1.5
    stain = np.clip(1.0 + 0.07 * np.minimum(soft, 0.2), 0.9, 1.02)
    # rain streaks: dark spots dragged downwards (image rows grow downwards = down the wall)
    dark = np.clip(-s, 0, None)
    img = Image.fromarray((np.clip(dark, 0, 1) * 255).astype(np.uint8))
    streak = np.asarray(img.filter(ImageFilter.BoxBlur(0)).resize((n // 16, n), Image.BOX).resize((n, n), Image.BILINEAR), np.float32) / 255.0
    col = np.cumsum(streak[::1], axis=0)
    col = col - np.concatenate([np.zeros((90, n)), col[:-90]], axis=0)  # each streak runs ~90 px (about 1.2 m)
    col = col / (col.max() + 1e-6)
    streaks = 1.0 - 0.22 * np.clip(col, 0, 1) ** 0.8
    # fine cracking and dust in the pores
    c = (crack - crack.mean()) / (crack.std() + 1e-6)
    pores = 1.0 + 0.04 * np.clip(c, -2, 2)
    # 0.5: stains and streaks baked into a repeating tile read as a blotchy pattern across a city,
    # so the tile now keeps only the scanned pores and hairline cracks. Dirt is placed per wall
    # instead (base splash, rain streaks under sills and roof edges) by the geometry as decals.
    out = base * pores[..., None]
    # a little warm dust so old paint looks faded rather than grey
    out = out * np.array([1.0, 0.975, 0.93], np.float32)
    Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8)).save(pack / "plaster_color.jpg", quality=92)
    print("wrote", pack / "plaster_color.jpg")
    # open ground: Poly Haven's scanned dry mud with gravel, lifted to a light neutral so the
    # district's laterite and dust tints (vertex colours) set the final colour
    g = Path(a.src) / GROUND
    if g.exists():
        im = np.asarray(Image.open(g / "1k" / "brown_mud_dry_diff_1k.jpg").convert("RGB"), np.float32) / 255.0
        lumi = im @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        neutral = 0.55 * im / (im.reshape(-1, 3).mean(0) + 1e-6) * lumi.mean() + 0.45 * lumi[..., None]
        out = np.clip(neutral / lumi.mean() * 0.82, 0, 1)
        Image.fromarray((out * 255).astype(np.uint8)).save(pack / "ground_color.jpg", quality=92)
        Image.open(g / "1k" / "brown_mud_dry_nor_gl_1k.jpg").save(pack / "ground_normal.jpg", quality=92)
        Image.open(g / "1k" / "brown_mud_dry_rough_1k.jpg").save(pack / "ground_rough.jpg", quality=92)
        print("wrote ground textures")


if __name__ == "__main__":
    main()
