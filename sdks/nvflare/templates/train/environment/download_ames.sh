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
