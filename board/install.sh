#!/bin/bash
# Installs a launchd agent that runs sync.sh whenever the Excalidraw board is saved.
# Usage: board/install.sh            (install / reinstall)
#        board/install.sh --uninstall
set -euo pipefail
LABEL="com.diffusion.board-sync"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
HERE="$(cd "$(dirname "$0")" && pwd)"
SCENE="${BOARD_SCENE:-$HOME/Excalidraw/Diffusion/Experiments.excalidraw}"
LOG="$HOME/Library/Logs/diffusion-board-sync.log"

launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
if [ "${1:-}" = "--uninstall" ]; then rm -f "$PLIST"; echo "uninstalled"; exit 0; fi

mkdir -p "$HOME/Library/LaunchAgents"
cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array><string>/bin/bash</string><string>$HERE/sync.sh</string></array>
  <key>EnvironmentVariables</key>
  <dict><key>BOARD_SCENE</key><string>$SCENE</string></dict>
  <key>WatchPaths</key>
  <array><string>$(dirname "$SCENE")</string></array>
  <key>ThrottleInterval</key><integer>10</integer>
  <key>StandardOutPath</key><string>$LOG</string>
  <key>StandardErrorPath</key><string>$LOG</string>
</dict>
</plist>
EOF
launchctl bootstrap "gui/$(id -u)" "$PLIST"
echo "installed $LABEL — watching $(dirname "$SCENE"), log: $LOG"
