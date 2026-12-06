#!/usr/bin/env bash
# Prepare the SDK inputs for every task from one NVFLARE revision:
#   - build the NVFLARE wheel from a clean `git archive` of the revision
#   - extract the revision's skills/ folder (the with-skills arm injects it)
#   - copy the wheel and each task's example source into the task build context
# The NVFLARE checkout is only read; no worktree, branch, or file in it changes.
#
# Usage: bin/prepare-sdk.sh [REF]          (default: upstream/main)
#        NVFLARE_REPO=/path/to/NVFlare bin/prepare-sdk.sh v2.9.1
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NVFLARE_REPO="${NVFLARE_REPO:-$HOME/projects/NVFlare}"
REF="${1:-upstream/main}"

SHA="$(git -C "$NVFLARE_REPO" rev-parse --verify "${REF}^{commit}")"
SDK_DIR="$ROOT/.cache/sdk/$SHA"

if [[ ! -f "$SDK_DIR/lock.json" ]]; then
  echo "Building NVFLARE $REF ($SHA)"
  rm -rf "$SDK_DIR"
  mkdir -p "$SDK_DIR/src" "$SDK_DIR/dist"
  # git archive applies export-subst, so versioneer reports the real version.
  git -C "$NVFLARE_REPO" archive "$SHA" | tar -x -C "$SDK_DIR/src"
  # An archive of an untagged commit carries no version tag, so give setup.py
  # the nearest release line (2.10.0dev0 -> 2.10.0; it appends .devYYMMDD).
  BASE_TAG="$(git -C "$NVFLARE_REPO" describe --tags --abbrev=0 --match '[0-9]*.[0-9]*' "$SHA")"
  BASE_VERSION="${NVFL_BASE_VERSION:-$(sed -E 's/^([0-9]+\.[0-9]+\.[0-9]+).*/\1/' <<<"$BASE_TAG")}"
  (cd "$SDK_DIR/src" && NVFL_BASE_VERSION="$BASE_VERSION" uv build --wheel --out-dir "$SDK_DIR/dist" >/dev/null)
  cp -R "$SDK_DIR/src/skills" "$SDK_DIR/skills"
  WHEEL="$(ls "$SDK_DIR"/dist/nvflare-*.whl)"
  python3 - "$SDK_DIR" "$REF" "$SHA" "$WHEEL" <<'EOF'
import hashlib, json, sys
from pathlib import Path
sdk_dir, ref, sha, wheel = sys.argv[1:]
wheel = Path(wheel)
lock = {
    "nvflare_ref": ref,
    "nvflare_commit": sha,
    "wheel": wheel.name,
    "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
    "skills": sorted(p.parent.name for p in Path(sdk_dir, "skills").glob("*/SKILL.md")),
}
Path(sdk_dir, "lock.json").write_text(json.dumps(lock, indent=2) + "\n")
EOF
fi

ln -sfn "$SHA" "$ROOT/.cache/sdk/current"
WHEEL="$(ls "$SDK_DIR"/dist/nvflare-*.whl)"

# Each task declares where its starting project lives in the NVFLARE revision.
for task in "$ROOT"/tasks/*/; do
  env_dir="$task/environment"
  rm -rf "$env_dir/sdk"
  mkdir -p "$env_dir/sdk"
  cp "$WHEEL" "$env_dir/sdk/"
  cp "$SDK_DIR/lock.json" "$env_dir/sdk/lock.json"
  if [[ -f "$task/source_path.txt" ]]; then
    src_rel="$(tr -d '[:space:]' < "$task/source_path.txt")"
    rm -rf "$env_dir/source"
    cp -R "$SDK_DIR/src/$src_rel" "$env_dir/source"
  fi
done

echo "SDK ready: $(python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));print(d["wheel"], d["nvflare_commit"][:12])' "$SDK_DIR/lock.json")"
echo "Skills:    $ROOT/.cache/sdk/current/skills"
