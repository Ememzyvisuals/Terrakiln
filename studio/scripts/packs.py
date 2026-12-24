# Copies Terrakiln's style pack JSON (resolved through "extends") into public/stylepacks.
import json, sys, pathlib
src = pathlib.Path(sys.argv[1]); out = pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
packs = {p.parent.name: json.loads(p.read_text()) for p in src.glob('*/pack.json')}
def resolve(name, seen=()):
    d = packs[name]; base = d.get('extends')
    if not base or base in seen or base not in packs: return dict(d)
    merged = resolve(base, seen + (name,)); merged.update(d); return merged
keep = ['name','title','description','floor_height','ground_height','floors_by_area','wall_colors','base_colors',
        'trim_colors','awning_colors','shutter_colors','shop_ground_chance_on_front','roof_rules','style_options','street_rules','family','floor_caps','props']
index = []
for name in sorted(packs):
    d = resolve(name)
    slim = {k: d[k] for k in keep if k in d}; slim['name'] = name
    (out / f'{name}.json').write_text(json.dumps(slim, separators=(',', ':')))
    index.append({'name': name, 'title': d.get('title', name), 'swatch': (d.get('wall_colors') or [])[:5], 'family': d.get('family', '')})
(out / 'index.json').write_text(json.dumps(index))
(out / 'regions.json').write_text((src / 'regions.json').read_text())
cc = src.parent / 'data' / 'countries.json'
if cc.exists(): (out / 'countries.json').write_text(cc.read_text())
print(len(index), 'packs')

# ---- textures: each pack's own photo textures, falling back through "extends" and then to lagos.
# Colour maps at 1024 px, normal maps at 512 px, so a pack loads in a couple of megabytes.
from PIL import Image
KINDS = ['plaster', 'wall2', 'wall3', 'concrete', 'roofdeck', 'paving', 'zinc_rust', 'zinc_galv', 'roof_tiles',
         'asphalt', 'ground', 'grass', 'sand', 'shutter', 'blockwall']
texout = out / 'tex'; texout.mkdir(exist_ok=True)
def chain(name, seen=()):
    d = packs[name]; base = d.get('extends')
    rest = chain(base, seen + (name,)) if base and base in packs and base not in seen else []
    return [name] + rest
done = set()
for name in sorted(packs):
    order = chain(name) + ['lagos']
    tex = {}
    for k in KINDS:
        for p in order:
            if (src / p / 'textures' / f'{k}_color.jpg').exists():
                tex[k] = p; break
    alias = {}
    for a, b in (('roofdeck', 'concrete'), ('paving', 'concrete'), ('wall2', 'plaster'), ('wall3', 'plaster')):
        if a not in tex and b in tex: alias[a] = b
    for k, p in tex.items():
        key = f'{p}_{k}'
        if key in done: continue
        done.add(key)
        Image.open(src / p / 'textures' / f'{k}_color.jpg').convert('RGB').resize((1024, 1024), Image.LANCZOS).save(texout / f'{key}_c.jpg', quality=80, optimize=True)
        nf = src / p / 'textures' / f'{k}_normal.jpg'
        if nf.exists(): Image.open(nf).convert('RGB').resize((512, 512), Image.LANCZOS).save(texout / f'{key}_n.jpg', quality=85, optimize=True)
    f = out / f'{name}.json'; d = json.loads(f.read_text())
    d['textures'] = {k: {'c': f'{p}_{k}_c.jpg', 'n': f'{p}_{k}_n.jpg' if (texout / f'{p}_{k}_n.jpg').exists() else None} for k, p in tex.items()}
    for a, b in alias.items(): d['textures'][a] = d['textures'][b]
    f.write_text(json.dumps(d, separators=(',', ':')))
print(len(done), 'textures')
