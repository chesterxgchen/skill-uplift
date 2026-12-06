#!/usr/bin/env bash
# Prepare an SDK's wheels and skills from its profile (sdks/<name>/profile.toml)
# and stage them into that SDK's tasks.
#
# Usage: bin/prepare-sdk.sh [--sdk NAME] [--ref REF] [--sdk-repo PATH]
#   --sdk       SDK plugin folder under sdks/ (default: nvflare)
#   --ref       git ref for source.type = "repo" (default: the profile's default_ref)
#   --sdk-repo  SDK checkout (default: SDK_REPO, then the profile's source.repo)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
exec python3 -m skill_uplift prepare "$@"
