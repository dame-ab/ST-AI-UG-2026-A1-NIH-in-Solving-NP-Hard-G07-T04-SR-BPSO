#!/usr/bin/env bash
# Fail if any frozen v1/v2 result or configs/default.json differs from the tag campaign-v2-final,
# or if anything uncommitted (including untracked and git-ignored files) sits in a frozen path.
# Usage: bash tools/check_v2_frozen.sh      Exit status: 0 = frozen, non-zero = changed or not checkable.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

readonly TAG="campaign-v2-final"
readonly FROZEN=(
  results/logs_v2 results/tables_v2 results/figures_v2 results/RESULTS_SUMMARY_v2.md
  configs/default.json
  results/logs results/tables results/figures results/RESULTS_SUMMARY.md
)

if ! git rev-parse --quiet --verify "refs/tags/${TAG}^{commit}" >/dev/null; then
  echo "FAIL: tag ${TAG} not found" >&2
  exit 2
fi

if ! git diff --quiet "refs/tags/${TAG}" -- "${FROZEN[@]}"; then
  echo "FAIL: frozen files differ from ${TAG}:" >&2
  git --no-pager diff --name-status "refs/tags/${TAG}" -- "${FROZEN[@]}" >&2
  exit 1
fi

dirty="$(git status --porcelain --untracked-files=all --ignored -- "${FROZEN[@]}")"
if [[ -n "${dirty}" ]]; then
  echo "FAIL: uncommitted, untracked or ignored files in frozen paths:" >&2
  echo "${dirty}" >&2
  exit 1
fi
