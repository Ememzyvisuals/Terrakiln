#!/usr/bin/env sh
# Download the CC0 source packs used by tools/prepare_lagos_pack.py and tools/prepare_textures.py
# (only needed to rebuild the pack).
# Usage: sh tools/get_sources.sh ~/terrakiln-sources
set -e
DEST="${1:-$HOME/terrakiln-sources}"
mkdir -p "$DEST"
cd "$DEST"
for repo in opengameart-kenney-3d-art opengameart-quaternius-3d-art \
            ambientcg-materials-asphalt ambientcg-materials-concrete \
            ambientcg-materials-corrugated-steel ambientcg-materials-painted-plaster; do
  [ -d "$repo" ] || git clone --depth 1 "https://github.com/zuujis-cc0/$repo.git"
done
# scanned PBR textures and models: only the sets the pack uses are checked out
sparse() {
  repo="$1"; shift
  [ -d "$repo" ] || git clone --filter=blob:none --no-checkout --depth 1 "https://github.com/zuujis-cc0/$repo.git"
  for p in "$@"; do git -C "$repo" checkout HEAD -- "$p"; done
}
sparse polyhaven-textures-concrete-2 painted_plaster_wall/1k
sparse polyhaven-textures-concrete brushed_concrete/1k
sparse polyhaven-textures-asphalt-and-bitumen asphalt_02/1k
sparse polyhaven-textures-metal worn_corrugated_iron/1k rusty_corrugated_iron/1k painted_metal_shutter/1k
sparse polyhaven-models-architecture rollershutter_door/1k large_iron_gate/1k
sparse polyhaven-models-industrial-and-infrastructure exterior_aircon_unit/1k portable_generator/1k modular_electricity_poles/1k
sparse polyhaven-models-furniture plastic_monobloc_chair_01/1k painted_wooden_table/1k \
  wooden_display_shelves_01/1k painted_wooden_bench/1k
sparse polyhaven-models-containers-and-storage barrel_03/1k plastic_jerrycan/1k plastic_crate_01/1k \
  wicker_basket_01/1k cardboard_box_01/1k
sparse polyhaven-textures-concrete-4 worn_plaster_wall/1k worn_cracked_plaster/1k
sparse polyhaven-textures-ground-and-terrain brown_mud_dry/1k
sparse polyhaven-hdris-pure-skies kloofendal_48d_partly_cloudy_puresky/kloofendal_48d_partly_cloudy_puresky_1k.hdr
# realistic vehicles, palms and market umbrellas from public GitHub game repos; the meshopt
# compressed ones are decoded with gltf-transform so Blender can read them
mkdir -p github/realistic
blob() {  # repo path [lfs]
  d="github/src_$(echo "$1" | tr / _)"
  if [ "$3" = lfs ]; then
    curl -sL -o "github/realistic/$(basename "$2")" "https://media.githubusercontent.com/media/$1/HEAD/$2"; return
  fi
  [ -d "$d" ] || git clone -q --filter=blob:none --no-checkout --depth 1 "https://github.com/$1.git" "$d"
  git -C "$d" checkout HEAD -- "$2"
  npx -y @gltf-transform/cli@4 copy "$d/$2" "github/realistic/$(basename "$2")" >/dev/null
}
for f in black-sedan-car blue-sedan-car champagne-luxury-sedan; do
  blob kitreaksa78-debug/CityDrive-KH "assets/vehicles/$f.glb"
done
for f in coconut-palm-tree tropical-coconut-palm date-palm-tree; do
  blob kitreaksa78-debug/CityDrive-KH "assets/palms/$f.glb"
done
blob jedbrnth-eng/sendit assets/props/tuktuk.glb && mv github/realistic/tuktuk.glb github/realistic/tuktuk_sendit.glb
blob KunalSiyag/gridfall models/real/vehicles_v2/van_minibus.glb
blob sanneel/pleasedontdrown Assets/_Game/Art/Props/resort_parasol.glb lfs
echo "sources in $DEST"
