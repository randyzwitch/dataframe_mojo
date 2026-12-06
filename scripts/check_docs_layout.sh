#!/usr/bin/env bash
# docs/ holds the generated docs/api.md and the developer notes under
# docs/dev/. Nothing else, and no working-note file names anywhere under
# docs/: agent notes, measurements and PR evidence belong in the PR or issue,
# or in ~/.dataframe-agents/archive, never in the repo.
#
# Usage: scripts/check_docs_layout.sh
set -euo pipefail
cd "$(dirname "$0")/.."
misplaced="$(git ls-files -- docs | grep -v -e '^docs/api\.md$' -e '^docs/dev/' || true)"
notes="$(git ls-files -- docs | grep -E -e '-(chunks|cutoffs|calibration|probe)\.md$' || true)"
status=0
if [ -n "$misplaced" ]; then
    echo "docs/ may hold only api.md and docs/dev/; move these into docs/dev/:" >&2
    echo "$misplaced" >&2
    status=1
fi
if [ -n "$notes" ]; then
    echo "note-style file names are not allowed under docs/ (*-chunks.md, *-cutoffs.md, *-calibration.md, *-probe.md):" >&2
    echo "$notes" >&2
    echo "Put working notes and measurements in the PR or issue, not the repo." >&2
    status=1
fi
if [ "$status" -eq 0 ]; then
    echo "docs layout: ok"
fi
exit "$status"
