"""Shop signs, billboard adverts and wall grime for the Lagos style pack, and the signs and wall
adverts of the other African packs (--set accra, east_africa, johannesburg, north_africa).

Everything here is made-up: shop names, brands and slogans are invented so no real business
or trademark appears in a generated city. Fonts are free display faces (Anton, Bebas Neue,
Oswald); ageing comes from Poly Haven's scanned worn plaster.

    python3 tools/make_artwork.py --src /root/packsrc --fonts /root/fonts \
        --pack terrakiln/stylepacks/lagos [--car /root/fonts/camry_ad.png]

Writes textures/signs_color.jpg (12 signs, 6:1 each, stacked), textures/ads_color.jpg (6 adverts,
3:1 each, stacked), textures/grime_streak.png and grime_splash.png (alpha decals), and one jpg per
advert under <src>/gen/ads for the billboard model.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

WORN = "polyhaven-textures-concrete-4/worn_plaster_wall/1k/worn_plaster_wall_diff_1k.jpg"

SIGNS = [  # background, text, accent, main line, second line
    ("#1f4e9c", "#ffffff", "#f2c230", "MAMA NKECHI PROVISION STORE", "WHOLESALE AND RETAIL"),
    ("#ffffff", "#c8302b", "#1f4e9c", "GOD'S GRACE PHONES", "ACCESSORIES  REPAIRS  CHARGING"),
    ("#2e7d32", "#ffffff", "#ffffff", "BLESSED CHEMIST", "DRUGS  TOILETRIES  BABY PRODUCTS"),
    ("#f2c230", "#111111", "#c8302b", "POS SERVICE", "TRANSFER  WITHDRAWAL  AIRTIME  DATA"),
    ("#8e1f5c", "#ffffff", "#f6d1e4", "TOYIN HAIR SALON", "BRAIDS  WEAVING  MAKE UP"),
    ("#ffffff", "#1f4e9c", "#e5671e", "IYA BASIRAT BUKKA", "AMALA  EWEDU  GBEGIRI  ASSORTED"),
    ("#c8302b", "#ffffff", "#f2c230", "DIVINE FAVOUR ELECTRICALS", "CABLES  BULBS  SWITCHES  FANS"),
    ("#111111", "#f2c230", "#f2c230", "ADE AND SONS", "BUILDING MATERIALS  PAINT  TILES"),
    ("#e5671e", "#ffffff", "#111111", "EMEKA SPARE PARTS", "TOKUNBO AND NEW PARTS"),
    ("#ffffff", "#2e7d32", "#c8302b", "FAITH FABRICS", "LACE  ANKARA  ASO OKE  GEORGE"),
    ("#3f6c9e", "#ffffff", "#ffffff", "NO WAHALA BARBING SALON", "CUT  DYE  SHAVE"),
    ("#f0e2c4", "#5b2a1a", "#5b2a1a", "OLUWASEUN TAILORING", "MALE AND FEMALE FASHION"),
]

ADS = [  # background top, background bottom, headline colour, accent, headline, line, kind
    ("#0d2a63", "#123d8a", "#ffffff", "#f2c230", "TOKUNBO CARS", "CLEAN CAMRY 2018 TO 2021  LAGOS CLEARED  EASY PAYMENT", "car"),
    ("#ffffff", "#f3efe6", "#c8302b", "#1f4e9c", "KOLA PAINTS", "COLOUR THAT LASTS IN SUN AND RAIN", "paint"),
    ("#58b6e8", "#1d6fb0", "#ffffff", "#0b3a66", "FRESHLINE", "PURE TABLE WATER  50 SACHETS PER BAG", "water"),
    ("#3c1361", "#5b2a86", "#ffffff", "#8bd450", "NAIJANET 5G", "FAST DATA FOR EVERYBODY, EVERYWHERE", "net"),
    ("#c8302b", "#9e1f1a", "#f2c230", "#ffffff", "MAMA'S POT", "SEASONING  THE TASTE OF HOME COOKING", "pot"),
    ("#e5671e", "#c4510f", "#111111", "#ffffff", "OKEKE BUILDERS MART", "CEMENT  IRON RODS  ROOFING SHEETS  TILES", "build"),
]


# Each set keeps the Lagos order, because the builder picks a sign by what the shop sells:
# 0 provisions, 1 phones, 2 chemist, 3 money agent, 4 hair salon, 5 food, 6 electricals,
# 7 building materials, 8 spare parts, 9 fabrics, 10 barber, 11 tailor. Names are invented.
CITY_SIGNS = {
    "accra": [
        ("#1f4e9c", "#ffffff", "#f2c230", "AUNTIE AKOS PROVISION STORE", "WHOLESALE AND RETAIL"),
        ("#ffffff", "#c8302b", "#1f4e9c", "GOD IS KING PHONES", "ACCESSORIES  REPAIRS  CHARGING"),
        ("#2e7d32", "#ffffff", "#ffffff", "NYAME DUA CHEMICAL SELLERS", "DRUGS  TOILETRIES  BABY PRODUCTS"),
        ("#f2c230", "#111111", "#c8302b", "MOBILE MONEY AGENT", "CASH IN  CASH OUT  AIRTIME  BUNDLES"),
        ("#8e1f5c", "#ffffff", "#f6d1e4", "ABENA'S HAIR AND BEAUTY", "BRAIDS  WEAVING  MAKE UP"),
        ("#ffffff", "#1f4e9c", "#e5671e", "MAAME YAA CHOP BAR", "FUFU  BANKU  KENKEY  WAAKYE"),
        ("#c8302b", "#ffffff", "#f2c230", "BLESSED HANDS ELECTRICALS", "CABLES  BULBS  SWITCHES  FANS"),
        ("#111111", "#f2c230", "#f2c230", "KWAME AND SONS ENTERPRISE", "BUILDING MATERIALS  PAINT  TILES"),
        ("#e5671e", "#ffffff", "#111111", "KOFI ADJEI SPARE PARTS", "HOME USED AND NEW PARTS"),
        ("#ffffff", "#2e7d32", "#c8302b", "OBAAPA FABRICS", "KENTE  WAX PRINT  LACE"),
        ("#3f6c9e", "#ffffff", "#ffffff", "SHARP CUT BARBERING SHOP", "CUT  DYE  SHAVE"),
        ("#f0e2c4", "#5b2a1a", "#5b2a1a", "NANA ESI FASHION HOME", "MALE AND FEMALE TAILORING"),
    ],
    "east_africa": [
        ("#1f4e9c", "#ffffff", "#f2c230", "MAMA WANJIKU SHOP", "JUMLA NA REJAREJA"),
        ("#ffffff", "#c8302b", "#1f4e9c", "BARAKA PHONES", "ACCESSORIES  REPAIRS  CHARGING"),
        ("#2e7d32", "#ffffff", "#ffffff", "AFYA BORA CHEMIST", "DRUGS  TOILETRIES  BABY PRODUCTS"),
        ("#f2c230", "#111111", "#2e7d32", "MOBILE MONEY AGENT", "DEPOSIT  WITHDRAW  AIRTIME"),
        ("#8e1f5c", "#ffffff", "#f6d1e4", "NYAMBURA BEAUTY PARLOUR", "BRAIDS  WEAVING  MAKE UP"),
        ("#ffffff", "#1f4e9c", "#e5671e", "AMANI HOTEL", "CHAI  CHAPATI  NYAMA CHOMA  UGALI"),
        ("#c8302b", "#ffffff", "#f2c230", "NURU ELECTRICALS", "CABLES  BULBS  SWITCHES  FANS"),
        ("#111111", "#f2c230", "#f2c230", "KAMAU HARDWARE", "CEMENT  MABATI  PAINT  TILES"),
        ("#e5671e", "#ffffff", "#111111", "OTIENO MOTOR SPARES", "NEW AND EX JAPAN PARTS"),
        ("#ffffff", "#2e7d32", "#c8302b", "ZAWADI FABRICS", "KITENGE  KANGA  LESSO"),
        ("#3f6c9e", "#ffffff", "#ffffff", "SMART LOOK KINYOZI", "CUT  DYE  SHAVE"),
        ("#f0e2c4", "#5b2a1a", "#5b2a1a", "WANJIRU TAILORS", "MALE AND FEMALE FASHION"),
    ],
    "johannesburg": [
        ("#1f4e9c", "#ffffff", "#f2c230", "THABO'S SPAZA SHOP", "GROCERIES  COLD DRINKS  AIRTIME"),
        ("#ffffff", "#c8302b", "#1f4e9c", "MZANSI CELL REPAIRS", "PHONES  ACCESSORIES  CHARGING"),
        ("#2e7d32", "#ffffff", "#ffffff", "HEALTHY LIFE PHARMACY", "MEDICINE  TOILETRIES  BABY CARE"),
        ("#f2c230", "#111111", "#c8302b", "CASH SEND", "SEND MONEY  AIRTIME  ELECTRICITY"),
        ("#8e1f5c", "#ffffff", "#f6d1e4", "NOMSA'S HAIR STUDIO", "BRAIDS  WEAVES  NAILS"),
        ("#ffffff", "#1f4e9c", "#e5671e", "KASI KOTA KITCHEN", "KOTA  BUNNY CHOW  PAP AND VLEIS"),
        ("#c8302b", "#ffffff", "#f2c230", "UBUNTU ELECTRICAL", "CABLES  GLOBES  PLUGS  FANS"),
        ("#111111", "#f2c230", "#f2c230", "SIPHO BUILDING SUPPLIES", "CEMENT  BRICKS  PAINT  TILES"),
        ("#e5671e", "#ffffff", "#111111", "JOZI AUTO SPARES", "NEW AND USED PARTS"),
        ("#ffffff", "#2e7d32", "#c8302b", "LERATO FABRICS", "SHWESHWE  PRINTS  LACE"),
        ("#3f6c9e", "#ffffff", "#ffffff", "FRESH CUTZ BARBER", "CUT  DYE  SHAVE"),
        ("#f0e2c4", "#5b2a1a", "#5b2a1a", "ZANELE TAILORING", "ALTERATIONS  SUITS  DRESSES"),
    ],
    "north_africa": [
        ("#1f4e9c", "#ffffff", "#f2c230", "بقالة الأمانة", "جملة وقطاعي"),
        ("#ffffff", "#c8302b", "#1f4e9c", "النور للموبايل", "إكسسوارات  صيانة  شحن"),
        ("#2e7d32", "#ffffff", "#ffffff", "صيدلية الشفاء", "أدوية  مستحضرات تجميل"),
        ("#f2c230", "#111111", "#c8302b", "شحن رصيد وتحويل", "كروت شحن  فواتير"),
        ("#8e1f5c", "#ffffff", "#f6d1e4", "كوافير ليلى", "شعر  مكياج  عرائس"),
        ("#ffffff", "#1f4e9c", "#e5671e", "فول وطعمية الحاج محمود", "فول  طعمية  كشري"),
        ("#c8302b", "#ffffff", "#f2c230", "الأمل للأدوات الكهربائية", "كابلات  لمبات  مراوح"),
        ("#111111", "#f2c230", "#f2c230", "مواد بناء الحمد", "أسمنت  حديد  دهانات  سيراميك"),
        ("#e5671e", "#ffffff", "#111111", "قطع غيار العربي", "جديد ومستعمل"),
        ("#ffffff", "#2e7d32", "#c8302b", "أقمشة الزهراء", "قطن  كتان  دانتيل"),
        ("#3f6c9e", "#ffffff", "#ffffff", "حلاق الأناقة", "حلاقة  صبغة  ذقن"),
        ("#f0e2c4", "#5b2a1a", "#5b2a1a", "ترزي الحرية", "تفصيل رجالي وحريمي"),
    ],
}
# wall adverts: the same pictures (car, paint, water, network, cooking, building), local words
CITY_ADS = {
    "accra": ["HOME USED CARS", "TOP COAT PAINTS", "FRESHLINE", "GHANET 5G", "MAAME'S POT", "KWAME BUILDERS MART"],
    "east_africa": ["EX JAPAN CARS", "RANGI BORA PAINTS", "FRESHLINE", "KENET 5G", "JIKO LA MAMA", "KAMAU BUILDERS MART"],
    "johannesburg": ["PRE OWNED CARS", "SUNVELD PAINTS", "FRESHLINE", "MZANSINET 5G", "GOGO'S POT", "SIPHO BUILD IT"],
    "north_africa": ["سيارات مستعملة", "دهانات النيل", "FRESHLINE", "نت مصر", "طبيخ ماما", "مواد بناء الحمد"],
}
CITY_AD_LINES = {
    "accra": ["CLEAN AND DUTY PAID  EASY PAYMENT", None, None, "FAST DATA FOR EVERYBODY, EVERYWHERE", "SEASONING  THE TASTE OF HOME COOKING",
              "CEMENT  IRON RODS  ROOFING SHEETS  TILES"],
    "east_africa": ["CLEAN AND DUTY PAID  EASY PAYMENT", "RANGI INAYODUMU", None, "DATA YA HARAKA KILA MAHALI", "VIUNGO VYA PISHI LA NYUMBANI",
                    "CEMENT  MABATI  ROOFING  TILES"],
    "johannesburg": ["FINANCE AVAILABLE  ALL CREDIT WELCOME", None, None, "FAST DATA FOR EVERYBODY, EVERYWHERE", None,
                     "CEMENT  BRICKS  ROOF TILES  PAINT"],
    "north_africa": ["تقسيط مريح", "ألوان تدوم", None, "إنترنت سريع لكل الناس", "طعم أكل البيت", "أسمنت  حديد  سيراميك"],
}
ARABIC_FONT = "Cairo-Bold.ttf"


def _arabic(text):
    return any("\u0600" <= ch <= "\u06ff" for ch in text)


def hexc(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def font(fonts: Path, name, size):
    return ImageFont.truetype(str(fonts / name), size)


def fit(draw, text, fonts, name, max_w, max_h):
    if _arabic(text):
        name = ARABIC_FONT
    s = max_h
    while s > 8:
        f = font(fonts, name, s)
        l, t, r, b = draw.textbbox((0, 0), text, font=f)
        if r - l <= max_w and b - t <= max_h:
            return f, (r - l, b - t, l, t)
        s -= 4
    f = font(fonts, name, 8)
    l, t, r, b = draw.textbbox((0, 0), text, font=f)
    return f, (r - l, b - t, l, t)


def centered(draw, text, fonts, name, box, fill):
    x0, y0, x1, y1 = box
    f, (w, h, l, t) = fit(draw, text, fonts, name, x1 - x0, y1 - y0)
    draw.text((x0 + (x1 - x0 - w) / 2 - l, y0 + (y1 - y0 - h) / 2 - t), text, font=f, fill=fill)


def age(img: Image.Image, worn: np.ndarray, rng, amount=0.12):
    """Sun fade and dirt from the scanned plaster, so new artwork does not look freshly printed."""
    a = np.asarray(img.convert("RGB"), np.float32) / 255
    h, w = a.shape[:2]
    oy, ox = rng.integers(0, worn.shape[0] - 1), rng.integers(0, worn.shape[1] - 1)
    tile = np.roll(np.roll(worn, oy, 0), ox, 1)
    t = np.asarray(Image.fromarray((tile * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR), np.float32) / 255
    t = (t - t.mean()) / (t.std() + 1e-6)
    a = a * (1 + amount * 0.5 * np.clip(t, -2, 1))[..., None]
    a = a * (1 - amount * 0.6) + amount * 0.6 * np.array([0.86, 0.83, 0.78])  # fade toward dusty white
    # dirt runs down from the top edge
    g = np.linspace(1, 0, h) ** 3
    a = a * (1 - amount * 0.9 * g[:, None, None] * (0.6 + 0.4 * np.clip(t, 0, 2)[..., None] / 2))
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))


def make_sign(spec, fonts, w, h):
    bg, fg, acc, main, sub = spec
    im = Image.new("RGB", (w, h), hexc(bg))
    d = ImageDraw.Draw(im)
    m = int(h * 0.07)
    d.rectangle([m // 2, m // 2, w - m // 2, h - m // 2], outline=hexc(acc), width=max(4, m // 3))
    centered(d, main, fonts, "Anton-Regular.ttf", (m * 2, m * 1.4, w - m * 2, h * 0.66), hexc(fg))
    d.rectangle([w * 0.12, h * 0.70, w * 0.88, h * 0.70 + max(3, h // 60)], fill=hexc(acc))
    centered(d, sub, fonts, "Oswald%5Bwght%5D.ttf", (m * 3, h * 0.74, w - m * 3, h - m * 1.3), hexc(fg))
    return im


def gradient(w, h, top, bot):
    t, b = np.array(hexc(top), np.float32), np.array(hexc(bot), np.float32)
    g = np.linspace(0, 1, h)[:, None, None]
    return Image.fromarray(np.broadcast_to(t * (1 - g) + b * g, (h, w, 3)).astype(np.uint8))


def make_ad(spec, fonts, w, h, car: Image.Image | None, rng):
    top, bot, fg, acc, head, line, kind = spec
    im = gradient(w, h, top, bot)
    d = ImageDraw.Draw(im, "RGBA")
    text_x1 = w * 0.95
    if kind == "car" and car is not None:
        c = car.crop(car.getbbox())
        s = (h * 0.78) / c.height
        c = c.resize((int(c.width * s), int(c.height * s)), Image.LANCZOS)
        d.ellipse([w * 0.5, h * 0.80, w * 0.98, h * 0.95], fill=(0, 0, 0, 90))
        im.paste(c, (int(w * 0.97 - c.width), int(h * 0.92 - c.height)), c)
        text_x1 = w * 0.97 - c.width - w * 0.02
    elif kind == "paint":
        cols = ["#c8302b", "#f2c230", "#2e7d32", "#1f4e9c", "#8e1f5c", "#e5671e"]
        for i, cc in enumerate(cols):
            x = w * (0.66 + i * 0.05)
            d.rounded_rectangle([x, h * 0.12, x + w * 0.04, h * 0.88], radius=20, fill=hexc(cc))
        text_x1 = w * 0.63
    elif kind == "water":
        for _ in range(40):
            r = rng.uniform(8, 40)
            x, y = rng.uniform(w * 0.6, w), rng.uniform(0, h)
            d.ellipse([x - r, y - r, x + r, y + r], outline=(255, 255, 255, 120), width=4)
        d.rounded_rectangle([w * 0.70, h * 0.15, w * 0.92, h * 0.85], radius=40, fill=(230, 245, 255, 235),
                            outline=hexc(acc), width=8)
        centered(d, "FRESHLINE", fonts, "Anton-Regular.ttf", (w * 0.72, h * 0.35, w * 0.90, h * 0.55), hexc("#1d6fb0"))
        centered(d, "50cl", fonts, "BebasNeue-Regular.ttf", (w * 0.75, h * 0.58, w * 0.87, h * 0.72), hexc("#0b3a66"))
        text_x1 = w * 0.66
    elif kind == "net":
        for k in range(5):
            r = h * (0.15 + 0.13 * k)
            d.arc([w * 0.82 - r, h * 0.75 - r, w * 0.82 + r, h * 0.75 + r], 200, 340, fill=(*hexc(acc), 230 - k * 30), width=22)
        text_x1 = w * 0.66
    elif kind == "pot":
        d.ellipse([w * 0.70, h * 0.25, w * 0.95, h * 0.90], fill=(30, 30, 30, 255))
        d.rectangle([w * 0.68, h * 0.30, w * 0.97, h * 0.38], fill=(50, 50, 50, 255))
        for k in range(3):
            x = w * (0.76 + k * 0.05)
            d.arc([x, h * 0.02, x + w * 0.05, h * 0.28], 200, 330, fill=(255, 255, 255, 160), width=10)
        text_x1 = w * 0.66
    elif kind == "build":
        for k in range(6):
            y = h * (0.15 + k * 0.12)
            d.rectangle([w * 0.70, y, w * 0.95, y + h * 0.06], fill=(60, 60, 64, 255))
        text_x1 = w * 0.66
    m = w * 0.04
    centered(d, head, fonts, "Anton-Regular.ttf", (m, h * 0.10, text_x1, h * 0.62), hexc(fg))
    d.rectangle([m, h * 0.66, text_x1, h * 0.66 + 8], fill=hexc(acc))
    centered(d, line, fonts, "Oswald%5Bwght%5D.ttf", (m, h * 0.71, text_x1, h * 0.88), hexc(fg))
    return im


def streaks(worn: np.ndarray, w, h, down=True, rng=None):
    """Rain streaks (down=True) or splash and damp (down=False) as a dark alpha decal.
    Each column's strength comes from one row of the scanned worn plaster, so the pattern is irregular."""
    rows = np.asarray(Image.fromarray((worn * 255).astype(np.uint8)).resize((w, 64), Image.BILINEAR), np.float32) / 255
    seed = (rows[int(rng.integers(64))] - rows.mean()) / (rows.std() + 1e-6)
    seed = 0.6 * np.convolve(seed, np.ones(5) / 5, mode="same") + 0.4 * np.convolve(seed, np.ones(31) / 31, mode="same")
    strength = np.clip(0.3 + 0.5 * seed, 0, 1)
    lrow = rows[int(rng.integers(64))]
    length = np.clip(0.55 + 0.5 * np.convolve((lrow - lrow.mean()) / (lrow.std() + 1e-6), np.ones(15) / 15, "same"), 0.2, 1)
    y = np.linspace(0, 1, h)[:, None]
    if down:
        a = strength[None] * np.clip(1 - y / length[None], 0, 1) ** 1.2
    else:
        a = (0.3 + 0.55 * strength[None]) * np.clip(1 - (1 - y) / (0.35 + 0.5 * length[None]), 0, 1) ** 1.1
    # texture stretched tall so it reads as runs of water, not patches
    tex = np.asarray(Image.fromarray((worn * 255).astype(np.uint8)).resize((w, max(8, h // 10)), Image.BILINEAR)
                     .resize((w, h), Image.BICUBIC), np.float32) / 255
    tex = (tex - tex.mean()) / (tex.std() + 1e-6)
    a = np.clip(a * (0.75 + 0.3 * tex), 0, 1) * (0.6 if down else 0.55)
    img = np.zeros((h, w, 4), np.float32)
    col = np.array([0.20, 0.17, 0.13]) if down else np.array([0.33, 0.25, 0.17])  # soot grey / laterite earth
    img[..., :3] = col
    img[..., 3] = a
    im = Image.fromarray((img * 255).astype(np.uint8), "RGBA")
    return im.filter(ImageFilter.GaussianBlur(1.2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--fonts", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--car")
    ap.add_argument("--set", default="lagos", help="lagos, " + ", ".join(CITY_SIGNS))
    a = ap.parse_args()
    global SIGNS, ADS
    if a.set != "lagos":
        SIGNS = CITY_SIGNS[a.set]
        ADS = [(t, b, f, c, CITY_ADS[a.set][k], CITY_AD_LINES[a.set][k] or line, kind)
               for k, (t, b, f, c, head, line, kind) in enumerate(ADS)]
    fonts, tex = Path(a.fonts), Path(a.pack) / "textures"
    rng = np.random.default_rng(11)
    worn = np.asarray(Image.open(Path(a.src) / WORN).convert("L"), np.float32) / 255

    sw, sh = 2048, 4096 // len(SIGNS)
    atlas = Image.new("RGB", (sw, 4096), (200, 200, 200))
    for k, spec in enumerate(SIGNS):
        atlas.paste(age(make_sign(spec, fonts, sw, sh), worn, rng, 0.16), (0, k * 4096 // len(SIGNS)))
    atlas.save(tex / "signs_color.jpg", quality=90)

    car = Image.open(a.car).convert("RGBA") if a.car else None
    aw, ah = 2048, 4096 // len(ADS)
    atlas = Image.new("RGB", (aw, 4096), (200, 200, 200))
    out = Path(a.src) / "gen" / "ads"
    out.mkdir(parents=True, exist_ok=True)
    for k, spec in enumerate(ADS):
        ad = make_ad(spec, fonts, aw, ah, car, rng)
        atlas.paste(age(ad, worn, rng, 0.10), (0, k * 4096 // len(ADS)))
        age(ad, worn, rng, 0.05).save(out / f"ad_{k}.jpg", quality=90)
    atlas.save(tex / "ads_color.jpg", quality=90)

    if a.set != "lagos":
        print("wrote signs and wall adverts for", a.set)
        return
    streaks(worn, 1024, 512, True, rng).save(tex / "grime_streak.png")
    streaks(worn, 1024, 256, False, rng).save(tex / "grime_splash.png")
    print("wrote signs, ads and grime decals")


if __name__ == "__main__":
    main()
