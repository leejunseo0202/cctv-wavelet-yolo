#!/usr/bin/env bash
# Run the commands of a queue file one after another (inside tmux).
#
#   tmux new -d -s queue "bash scripts/run_queue.sh configs/queues/overnight_1.txt"
#
# One command per line; blank lines and lines starting with # are ignored.
# A finished line is recorded in logs/queue/<queue name>.done, so running the
# queue again (e.g. after the instance was stopped and started) skips it; the
# sweeps themselves also resume interrupted runs. A failing line is logged and
# the queue moves on. Output goes to logs/queue/<queue name>.log.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ -f /venv/main/bin/activate ] && source /venv/main/bin/activate

QUEUE="$1"
NAME="$(basename "$QUEUE" .txt)"
mkdir -p logs/queue
DONE="logs/queue/$NAME.done"; LOG="logs/queue/$NAME.log"
touch "$DONE"

while IFS= read -r line || [ -n "$line" ]; do
    [[ -z "${line// }" || "$line" =~ ^[[:space:]]*# ]] && continue
    if grep -Fxq "$line" "$DONE"; then
        echo "[skip] $line" | tee -a "$LOG"
        continue
    fi
    echo "[$(TZ=Asia/Seoul date '+%m-%d %H:%M')] start: $line" | tee -a "$LOG"
    if bash -c "$line" >> "$LOG" 2>&1; then
        echo "$line" >> "$DONE"
        echo "[$(TZ=Asia/Seoul date '+%m-%d %H:%M')] done:  $line" | tee -a "$LOG"
    else
        echo "[$(TZ=Asia/Seoul date '+%m-%d %H:%M')] FAILED: $line" | tee -a "$LOG"
    fi
done < "$QUEUE"
echo "[$(TZ=Asia/Seoul date '+%m-%d %H:%M')] queue $NAME finished" | tee -a "$LOG"
