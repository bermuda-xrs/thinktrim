#!/usr/bin/env bash
# Run ON THE INSTANCE (R11). Starts a session: smoke test first, reminds you to sync back and stop the instance.
#   scripts/session.sh --dry-run        print what it would do
#   scripts/session.sh --stage S2       smoke test, then you run the stage commands, then `scripts/session.sh --end`
# The agent cannot stop the instance (no vast.ai access): this script prints a STOP reminder for the owner.
set -euo pipefail
cd "$(dirname "$0")/.."
STAGE=""; DRY=0; END=0
while [ $# -gt 0 ]; do case "$1" in --dry-run) DRY=1;; --stage) STAGE="$2"; shift;; --end) END=1;; esac; shift; done
STATE=results/.session_start
if [ $DRY = 1 ]; then
  echo "plan: (1) python scripts/s1_gpu_check.py (5-prompt smoke test)  (2) record start time in $STATE"
  echo "      on --end: compute GPU-hours, append a row to BUDGET.md, list files to copy back, print STOP-INSTANCE reminder"
  exit 0
fi
if [ $END = 1 ]; then
  start=$(cat "$STATE"); now=$(date +%s); h=$(python -c "print(round(($now-$start)/3600,2))")
  python - <<EOF
from tt.common import log_session, load, val
rate = val(load("costs.json"), "rate_usd_per_gpu_h")
print("session cost \$%.2f (rate %s/h; session cap \$80)" % (log_session("${STAGE:-?}", $h, rate), rate))
EOF
  echo "COPY BACK to the laptop now: scripts/sync_back.sh (run on the laptop). Then STOP THE INSTANCE (owner: vast.ai console)."
  exit 0
fi
python scripts/s1_gpu_check.py && date +%s > "$STATE" && echo "smoke test ok; session started (stage ${STAGE:-?})"
