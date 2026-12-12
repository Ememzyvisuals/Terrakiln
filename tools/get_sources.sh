#!/usr/bin/env sh
# Download the CC0 source packs used by tools/prepare_lagos_pack.py (only needed to rebuild the props).
# Usage: sh tools/get_sources.sh ~/placeforge-sources
set -e
DEST="${1:-$HOME/placeforge-sources}"
mkdir -p "$DEST"
cd "$DEST"
for repo in opengameart-kenney-3d-art opengameart-quaternius-3d-art \
            ambientcg-materials-asphalt ambientcg-materials-concrete \
            ambientcg-materials-corrugated-steel ambientcg-materials-painted-plaster; do
  [ -d "$repo" ] || git clone --depth 1 "https://github.com/zuujis-cc0/$repo.git"
done
echo "sources in $DEST"
