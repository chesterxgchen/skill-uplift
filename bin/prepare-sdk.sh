#!/usr/bin/env bash
# Build or collect an SDK's wheels and skills into .cache/sdk/<name>/ from its
# profile (sdks/<name>/profile.toml). Optional: bin/run.sh does this on demand.
#
# Usage: uplift sdk prepare [--sdk NAME] [--ref REF] [--sdk-repo PATH]
#   --sdk       SDK plugin folder under sdks/ (default: nvflare)
#   --ref       git ref for source.type = "repo" (default: the latest release when the
#               profile sets source.release_package, otherwise the profile's default_ref)
#   --sdk-repo  SDK checkout (default: SDK_REPO, then the profile's source.repo)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
exec uv run --quiet python -m skill_uplift prepare "$@"
