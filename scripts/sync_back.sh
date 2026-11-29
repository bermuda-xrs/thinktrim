#!/usr/bin/env bash
# Run ON THE LAPTOP (Git Bash): copy small files from the instance back into C:\thinktrim. Never leave the only copy on the instance.
#   SSH_TARGET="-p PORT root@HOST" scripts/sync_back.sh [--dry-run]
# Copies: reports/, configs/, RUNLOG.md, BUDGET.md, results/ summaries (*.md, *.json, small *.jsonl <= 5 MB). Big data stays remote.
set -euo pipefail
cd "$(dirname "$0")/.."
REMOTE_DIR="${REMOTE_DIR:-/workspace/thinktrim}"
: "${SSH_TARGET:?set SSH_TARGET, e.g. \"-p 12345 root@1.2.3.4\"}"
read -r PORTFLAG PORT HOSTSPEC <<<"$SSH_TARGET"
# --update: never overwrite a newer local file (code is edited on the laptop, results come from the instance); no *.py
ARGS=(-av --update -e "ssh -p $PORT" --max-size=5m --include='*/' --include='*.md' --include='*.json' --include='*.jsonl' --include='*.csv' --exclude='*' "$HOSTSPEC:$REMOTE_DIR/" ./)
if [ "${1:-}" = "--dry-run" ]; then echo "would run: rsync ${ARGS[*]}"; exit 0; fi
rsync "${ARGS[@]}"
git status --short
