#!/bin/bash
# Publishes the Excalidraw experiments board to the `board` branch on GitHub:
#   board.svg         -> shown at the top of README.md
#   index.html        -> read-only viewer on GitHub Pages
#   board.excalidraw  -> the scene the viewer loads
# The `board` branch is force-pushed as a single commit every time, so snapshots
# never pile up in the repo's history. Publishing goes through a separate bare
# repo, so this never touches the project's own .git, index or working tree.
#
# Runs automatically on save via launchd (see install.sh); safe to run by hand.
# Usage: board/sync.sh [--force]
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"

SCENE="${BOARD_SCENE:-$HOME/Excalidraw/Diffusion/Experiments.excalidraw}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REMOTE="$(git -C "$HERE/.." remote get-url origin)"
STATE="$HOME/Library/Caches/diffusion-board"
PUB_GIT="$STATE/publish.git"
LOCK="$STATE/lock"
mkdir -p "$STATE"

log() { echo "[$(date '+%F %T')] $*"; }

if ! mkdir "$LOCK" 2>/dev/null; then
  # Another sync is running; it re-checks the scene before exiting.
  if [ -n "$(find "$LOCK" -maxdepth 0 -mmin +10)" ]; then rm -rf "$LOCK"; mkdir "$LOCK"; else exit 0; fi
fi
trap 'rm -rf "$LOCK"' EXIT

[ -f "$SCENE" ] || { log "scene not found: $SCENE"; exit 1; }
[ -d "$HERE/node_modules/playwright-core" ] || (cd "$HERE" && npm install --silent)
[ -d "$PUB_GIT" ] || git init -q --bare "$PUB_GIT"

force="${1:-}"
while :; do
  # Wait until the file has stopped changing (saves can arrive in bursts).
  prev=""
  while cur="$(stat -f '%m %z' "$SCENE")"; [ "$cur" != "$prev" ]; do prev="$cur"; sleep 3; done

  hash="$(shasum -a 256 "$SCENE" | cut -d' ' -f1)"
  if [ "$force" != "--force" ] && [ "$hash" = "$(cat "$STATE/last_hash" 2>/dev/null)" ]; then
    log "unchanged, nothing to publish"; exit 0
  fi
  force=""

  out="$(mktemp -d "$STATE/out.XXXXXX")"
  cp "$SCENE" "$out/board.excalidraw"
  # Skip a half-written file; the next save triggers another run.
  python3 -c 'import json,sys; json.load(open(sys.argv[1]))' "$out/board.excalidraw" \
    || { log "scene is not valid JSON yet, skipping"; rm -rf "$out"; exit 0; }
  cp "$HERE/viewer.html" "$out/index.html"
  touch "$out/.nojekyll"
  node "$HERE/export.mjs" "$out/board.excalidraw" "$out/board.svg"

  export GIT_DIR="$PUB_GIT" GIT_WORK_TREE="$out" GIT_INDEX_FILE="$out.index"
  git add -A
  tree="$(git write-tree)"
  commit="$(git commit-tree "$tree" -m "Board snapshot $(date '+%F %T')")"
  git push -q -f "$REMOTE" "$commit:refs/heads/board"
  unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE
  git --git-dir="$PUB_GIT" gc -q --prune=now
  rm -rf "$out" "$out.index"

  echo "$hash" > "$STATE/last_hash"
  log "published snapshot ${commit:0:7}"
  # If the board was saved again while publishing, go around once more.
  [ "$(shasum -a 256 "$SCENE" | cut -d' ' -f1)" = "$hash" ] && break
done
