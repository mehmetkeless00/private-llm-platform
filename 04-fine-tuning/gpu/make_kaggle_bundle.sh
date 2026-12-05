#!/usr/bin/env bash
# Zip the git-tracked files of 04-fine-tuning (code + data splits, no venvs / raw data /
# adapters) for upload as a private Kaggle dataset. Uncommitted edits are included.
#   bash gpu/make_kaggle_bundle.sh   -> kaggle-upload/fine-tuning.zip
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf kaggle-upload && mkdir kaggle-upload
git ls-files -z | xargs -0 zip -q kaggle-upload/fine-tuning.zip
unzip -l kaggle-upload/fine-tuning.zip | tail -1
du -h kaggle-upload/fine-tuning.zip
