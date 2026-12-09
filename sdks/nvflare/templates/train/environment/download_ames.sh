#!/bin/bash
# Fetch the TDC AMES dataset for the AMES projects at image build, so the repo
# does not store it. Runs the project's own download_data.py (TDC scaffold
# split, seed 42) in a throwaway virtual environment, so the trial's Python
# packages stay as the task declares them. The result is byte-identical to the
# data the project shipped with.
#
# PyTDC is installed without its dependencies: its full set (tiledb, cellxgene,
# an old pyarrow) does not build on Linux arm64 or Python 3.12, and the AMES
# path imports only the packages below. Versions are pinned to keep the
# scaffold split identical.
#
#   cd /workspace/source && bash /opt/task/download_ames.sh
set -euo pipefail
# Reused across builds: the Dockerfile mounts /var/cache/task-data as a BuildKit
# cache. The folder name carries everything that determines the files: the
# pinned PyTDC, the split, and the project's download_data.py.
cache="/var/cache/task-data/ames-pytdc-1.1.15-scaffold-seed42-$(sha256sum download_data.py | cut -c1-12)"
if [[ -f "$cache/complete" ]]; then
  mkdir -p data
  cp -p "$cache"/train.csv "$cache"/valid.csv "$cache"/test.csv "$cache"/metadata.json "$cache"/ames.tab data/
  echo "AMES data reused from the build cache"
  exit 0
fi
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
unset PIP_CONSTRAINT UV_CONSTRAINT  # the SDK pin is for the trial's environment, not this one
python -m venv "$tmp/tdc"
pip=("$tmp/tdc/bin/pip" install --quiet --no-cache-dir)
"${pip[@]}" --no-deps PyTDC==1.1.15
# PyTDC 1.1.15 imports pkg_resources, which setuptools 81 removed.
"${pip[@]}" pandas==2.3.3 numpy==1.26.4 rdkit==2023.9.6 scikit-learn tqdm requests fuzzywuzzy packaging huggingface_hub "setuptools<81"
# A scaffold-split error must stop the build, not fall back to a different random split.
"$tmp/tdc/bin/python" download_data.py --out-dir data --no-random-fallback
if [[ -d /var/cache/task-data ]]; then
  # Write the whole folder, then mark it complete, so an interrupted build never leaves a partial cache.
  rm -rf "$cache" && mkdir -p "$cache"
  cp -p data/train.csv data/valid.csv data/test.csv data/metadata.json data/ames.tab "$cache"/
  touch "$cache/complete"
fi
