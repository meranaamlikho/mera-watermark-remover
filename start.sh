#!/usr/bin/env bash
# Mera Watermark Remover launcher (Mac / Linux)
cd "$(dirname "$0")" || exit 1

PY=""
for c in python3.12 python3.11 python3.13 python3.10 python3.9 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3,9) else 1)' >/dev/null 2>&1; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then
  echo "------------------------------------------------------------"
  echo " Python 3 is needed once. Easiest way on a Mac:"
  echo "   1. A box may have popped up asking to install developer tools. Click Install and wait."
  echo "      (If not, type:  xcode-select --install   and press Enter)"
  echo "   2. When it says finished, double-click this file again."
  echo " Or install Python from https://www.python.org/downloads/ and double-click again."
  echo "------------------------------------------------------------"
  read -r -p "Press Enter to close..." _
  exit 1
fi

[ -f .venv/bin/activate ] || { rm -rf .venv; "$PY" -m venv .venv || { echo "Could not create the program folder (.venv)."; read -r -p "Press Enter to close..." _; exit 1; }; }
# shellcheck disable=SC1091
. .venv/bin/activate
if ! python -c "import flask, cv2, numpy, PIL, imageio_ffmpeg" 2>/dev/null; then
  echo "First run: installing (a few minutes, you will see progress)..."
  pip install --upgrade pip
  pip install --only-binary=:all: -r requirements.txt || { echo; echo "Install failed. Check the internet connection and double-click again, or send a screenshot of this window."; read -r -p "Press Enter to close..." _; exit 1; }
fi
( sleep 3; (open "http://127.0.0.1:5056" || xdg-open "http://127.0.0.1:5056") >/dev/null 2>&1 ) &
echo "Running at http://127.0.0.1:5056  (keep this window open; close it to stop)"
python app.py "$@"
read -r -p "Stopped. Press Enter to close..." _
