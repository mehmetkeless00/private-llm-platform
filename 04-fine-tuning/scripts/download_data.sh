#!/usr/bin/env bash
# Download the UCI "Apartment for Rent Classified" dataset (CC BY 4.0) into data/raw/
# (git-ignored). Needs curl, unzip and a 7z reader: macOS `tar` (bsdtar) reads .7z;
# on Linux install p7zip (`7z x`).
set -euo pipefail
cd "$(dirname "$0")/.."
URL="https://archive.ics.uci.edu/static/public/555/apartment+for+rent+classified.zip"
SHA256="32c34f1cbcb2a9b39670577fab1d1cb8cafa6e61f9914301b7a8b229a8a8f754"

mkdir -p data/raw && cd data/raw
[ -f uci.zip ] || curl -fsSL -o uci.zip "$URL"
echo "$SHA256  uci.zip" | shasum -a 256 -c -   # same bytes as when DATASET.md was written
unzip -o -q uci.zip
for f in apartments_for_rent_classified_*.7z; do
  if command -v 7z >/dev/null; then 7z x -y "$f" >/dev/null; else tar -xf "$f"; fi
done
ls -lh *.csv
