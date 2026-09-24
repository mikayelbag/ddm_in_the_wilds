#!/usr/bin/env bash
# Download the six cache archives the notebooks read (about 490 MB) from the
# GitHub release and check them against scripts/cache.sha256. While the
# repository is private, log in first with `gh auth login` or set GITHUB_TOKEN.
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
    rm -f "$target.part"
    if command -v gh >/dev/null && gh auth status >/dev/null 2>&1; then
        # works for a private repository as well
        gh release download "$TAG" -R "$REPO" -p "$file" -O "$target.part"
    elif [ -n "${GITHUB_TOKEN:-}" ]; then
        curl -fL --retry 3 -o "$target.part" \
            -H "Authorization: Bearer $GITHUB_TOKEN" -H "Accept: application/octet-stream" \
            "$(curl -fsSL -H "Authorization: Bearer $GITHUB_TOKEN" \
                "https://api.github.com/repos/$REPO/releases/tags/$TAG" \
              | grep -B3 "\"name\": \"$file\"" | grep -o 'https://api.github.com/[^"]*assets/[0-9]*')"
    else
        curl -fL --retry 3 -o "$target.part" \
            "https://github.com/$REPO/releases/download/$TAG/$file"
    fi
    mv "$target.part" "$target"
    echo "$sum  $target" | sha256sum --check --status \
        || { echo "checksum mismatch: $file" >&2; exit 1; }
done < "$SUMS"
echo "cache ready in $DEST"
