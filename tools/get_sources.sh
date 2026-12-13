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
sparse opengameart-3d-art-14 exotic-palms-lowpoly-style
# the keke (tricycle taxi)
mkdir -p github
[ -d github/rickshaw-3d-web ] || git clone --depth 1 https://github.com/Rishi0073/rickshaw-3d-web.git github/rickshaw-3d-web
echo "sources in $DEST"
