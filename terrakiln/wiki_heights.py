"""Real heights of named towers from Wikipedia.

The 90 m height grid (GHSL) averages a 250 m tower into its block, so a famous skyline comes out as a
row of 40 m slabs. Wikipedia knows the height of most towers that matter on a skyline: look up every
article with coordinates inside the area (English plus the local language) and read the height and
floor count from its infobox. Cached in raw/wiki_heights.json, so a rebuild makes no requests.
"""
from __future__ import annotations

import json
import math
import re
import time
import urllib.parse
import urllib.request

UA = "TerrakilnBot/0.7 (open-source map-to-3D builder)"

# infobox fields, best first: the main roof or architectural top, not an antenna
HEIGHT_KEYS = ["architectural", "roof", "height", "高度", "建筑高度", "높이", "高さ", "الارتفاع", "высота"]
FLOOR_KEYS = ["floor_count", "floors", "楼层数", "樓層數", "地上层数", "층수", "階数", "عدد الطوابق", "этажность"]


_GAVE_UP = {"flag": False}


def _get(url: str, tries: int = 3):
    """Wikipedia throttles busy addresses: wait a little and try again, but never hold a build up for
    minutes. Once it keeps refusing, the rest of this build's lookups are skipped (heights then come
    from the height maps, as for any building Wikipedia does not know)."""
    if _GAVE_UP["flag"]:
        return None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            if k < tries - 1:
                time.sleep(4 * (k + 1))
    _GAVE_UP["flag"] = True
    return None


def _num(text: str, keys: list[str], unit: bool):
    for key in keys:
        m = re.search(r"\|\s*" + re.escape(key) + r"\s*=\s*([^\n|]*)", text)
        if not m:
            continue
        val = re.sub(r"<ref.*?(</ref>|/>)", "", m.group(1))
        val = re.sub(r"\{\{(?:convert|cvt)\|([\d.,]+)\|(\w+).*?\}\}", r"\1 \2", val, flags=re.I)
        n = re.search(r"([\d][\d,]*\.?\d*)\s*(m\b|米|metre|meter|м|ft|feet|미터)?", val)
        if not n:
            continue
        x = float(n.group(1).replace(",", ""))
        u = (n.group(2) or "").lower()
        if unit:
            if u in ("ft", "feet"):
                x *= 0.3048
            elif not u and x > 700:      # bare feet figures
                x *= 0.3048
            if 20 <= x <= 900:
                return x
        elif 3 <= x <= 170:
            return x
    return None


def tower_height(t: dict) -> float | None:
    """Height in metres; from the floor count where the infobox gives no height (office floors
    in supertall towers run about 4.2 m slab to slab, plant floors included)."""
    if t.get("height"):
        return float(t["height"])
    if t.get("floors"):
        return 4.2 * float(t["floors"]) if t["floors"] >= 20 else 3.6 * float(t["floors"])
    return None


def local_langs(names: list[str]) -> list[str]:
    """Wikipedias to ask besides English, from the scripts of the place's own building names."""
    txt = "".join(n for n in names if n)
    langs = ["en"]
    if re.search(r"[\u3040-\u30ff]", txt):
        langs.append("ja")
    elif re.search(r"[\u4e00-\u9fff]", txt):
        langs.append("zh")
    if re.search(r"[\uac00-\ud7af]", txt):
        langs.append("ko")
    if re.search(r"[\u0600-\u06ff]", txt):
        langs.append("ar")
    if re.search(r"[\u0400-\u04ff]", txt):
        langs.append("ru")
    return langs


def wiki_heights(folder, bbox, names: list[str] | None = None, log=print) -> list[dict]:
    cache = folder / "raw" / "wiki_heights.json"
    if cache.exists():
        return json.loads(cache.read_text())
    w, s, e, n = bbox
    lat, lon = (s + n) / 2, (w + e) / 2
    half = 0.5 * math.hypot((e - w) * 111320 * math.cos(math.radians(lat)), (n - s) * 110540)
    radius = int(min(10000, half + 150))
    out, complete = [], True
    for lang in local_langs(names or []):
        api = f"https://{lang}.wikipedia.org/w/api.php"
        q = urllib.parse.urlencode({"action": "query", "list": "geosearch", "gscoord": f"{lat}|{lon}",
                                    "gsradius": radius, "gslimit": 500, "format": "json"})
        got = _get(f"{api}?{q}")
        if got is None:
            complete = False
            continue
        pages = got.get("query", {}).get("geosearch", [])
        pages = [p for p in pages if w <= p["lon"] <= e and s <= p["lat"] <= n]
        for i in range(0, len(pages), 50):
            chunk = pages[i:i + 50]
            q = urllib.parse.urlencode({"action": "query", "prop": "revisions", "rvprop": "content",
                                        "rvslots": "main", "format": "json", "formatversion": 2,
                                        "pageids": "|".join(str(p["pageid"]) for p in chunk)})
            time.sleep(1.0)
            got = _get(f"{api}?{q}")
            if got is None:
                complete = False
                continue
            by_id = {p["pageid"]: p for p in chunk}
            for pg in got.get("query", {}).get("pages", []):
                try:
                    text = pg["revisions"][0]["slots"]["main"]["content"]
                except (KeyError, IndexError):
                    continue
                head = text[:6000]
                h = _num(head, HEIGHT_KEYS, True)
                f = _num(head, FLOOR_KEYS, False)
                if h is None and f is None:
                    continue
                p = by_id.get(pg["pageid"], {})
                out.append({"title": pg.get("title"), "lang": lang, "lat": p.get("lat"), "lon": p.get("lon"),
                            "height": h, "floors": f})
        time.sleep(1.0)
    if not complete:     # a throttled language is asked again on the next build
        log(f"  wikipedia heights: {len(out)} towers (some lookups throttled, not cached)")
        return out
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    log(f"  wikipedia heights: {len(out)} towers")
    return out
