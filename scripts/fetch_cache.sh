#!/usr/bin/env bash
# Download the six cache archives the notebooks read (about 490 MB) from the
# GitHub release and check them against scripts/cache.sha256.
set -euo pipefail

REPO="${DDM_REPO:-mikayelbag/ddm_in_the_wilds}"
TAG="${DDM_CACHE_TAG:-cache-v1}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${DDM_ROOT:-$ROOT}/cache"
SUMS="$ROOT/scripts/cache.sha256"

mkdir -p "$DEST"
while read -r sum file; do
    target="$DEST/$file"
    if [ -f "$target" ] && echo "$sum  $target" | sha256sum --check --status; then
        echo "ok      $file"
        continue
    fi
    echo "fetch   $file"
    curl -fL --retry 3 -o "$target.part" \
        "https://github.com/$REPO/releases/download/$TAG/$file"
    mv "$target.part" "$target"
    echo "$sum  $target" | sha256sum --check --status \
        || { echo "checksum mismatch: $file" >&2; exit 1; }
done < "$SUMS"
echo "cache ready in $DEST"
