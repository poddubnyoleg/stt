#!/bin/bash
# Login Item for stt dictation. Runs inside Terminal.app so the daemon inherits
# Terminal's TCC grants (Microphone, Input Monitoring, Accessibility) — a bare
# LaunchAgent gets silent all-zero mic input instead.
if pgrep -f 'python.*dictate(_mlx|_openai)?\.py' >/dev/null; then
  echo "a dictation daemon is already running — not starting a second instance."
  exit 0
fi
cd "$(dirname "$0")/.." || exit 1
# uv's installer puts it in ~/.local/bin, which a Login Item may not have on PATH.
UV="$HOME/.local/bin/uv"
[ -x "$UV" ] || UV="$(command -v uv)" || { echo "uv not found: https://docs.astral.sh/uv/"; exit 1; }
exec "$UV" run dictate.py
