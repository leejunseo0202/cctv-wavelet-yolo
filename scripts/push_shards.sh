#!/usr/bin/env bash
# Upload tar shards (scripts/pack_shards.py) to a server and extract them there.
# Resumable: shards already extracted on the server are skipped; a shard whose
# SHA-256 does not match is uploaded again.
#
#   bash scripts/push_shards.sh data/shards 43425 root@1.2.3.4 /workspace/cctv-wavelet-yolo/data
#   JOBS=6 bash scripts/push_shards.sh ...            # 6 uploads in parallel (long-distance links)
#   FOLLOW=1 JOBS=6 bash scripts/push_shards.sh ...   # start while pack_shards.py is still writing
#
# The manifest is copied to <dest>/.upload/ and each upload writes
# <dest>/.upload/progress (both read by scripts/status_page.py).
set -uo pipefail

SHARDS="$1"; PORT="$2"; HOST="$3"; DEST="$4"
JOBS="${JOBS:-1}"; FOLLOW="${FOLLOW:-0}"; JOB="${JOB:-}"   # JOB is set internally for the workers
KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
SSH=(ssh -n -o BatchMode=yes -o ServerAliveInterval=30 -o ConnectTimeout=20 -i "$KEY" -p "$PORT" "$HOST")
SCP=(scp -q -o BatchMode=yes -o ServerAliveInterval=30 -o ConnectTimeout=20 -i "$KEY" -P "$PORT")
scp_dest="$HOST:$DEST/.upload/"

packing_done() { [ "$FOLLOW" = 0 ] || [ -f "$SHARDS/manifest.complete" ]; }

upload_one() {  # upload_one <n> <name> <size> <sha>
    local n="$1" name="$2" size="$3" sha="$4" attempt t0 dt
    for attempt in 1 2 3 4 5; do
        t0=$(date +%s)
        "${SCP[@]}" "$SHARDS/$name" "$scp_dest" 2>/dev/null
        dt=$(( $(date +%s) - t0 ))
        if "${SSH[@]}" "cd '$DEST' && echo '$sha  .upload/$name' | sha256sum -c --quiet - \
                && tar xf '.upload/$name' && rm -f '.upload/$name' && touch '.upload/$name.done' \
                && echo '$n $name $size $dt' > .upload/progress" 2>/dev/null; then
            awk -v n="$n" -v f="$name" -v s="$size" -v d="$dt" \
                'BEGIN { printf "[%d] %s  %.0f MB in %ds (%.1f MB/s)\n", n, f, s / 1e6, d, s / 1e6 / (d + 0.001) }'
            return 0
        fi
        echo "[$n] $name: attempt $attempt failed, retrying" >&2
        sleep 5
    done
    return 1
}

worker() {  # handles manifest lines n with (n-1) % JOBS == JOB
    declare -A seen=()
    while :; do
        local finished=0; packing_done && finished=1
        local n=0 name size sha
        while IFS=$'\t' read -r name size sha; do
            n=$((n + 1))
            [ $(( (n - 1) % JOBS )) -ne "${JOB:-0}" ] && continue
            [ -n "${seen[$name]:-}" ] && continue
            if ! "${SSH[@]}" "test -f '$DEST/.upload/$name.done'" 2>/dev/null; then
                upload_one "$n" "$name" "$size" "$sha" || continue
            fi
            seen[$name]=1
        done < "$SHARDS/manifest.tsv"
        [ "$finished" = 1 ] && return 0
        sleep 15
    done
}

if [ -n "$JOB" ]; then worker; exit; fi

"${SSH[@]}" "mkdir -p '$DEST/.upload'" || exit 1
"${SCP[@]}" "$SHARDS/manifest.tsv" "$scp_dest" || exit 1
pids=()
for j in $(seq 0 $((JOBS - 1))); do JOB=$j bash "$0" "$@" & pids+=($!); done
# keep the server's copy of the manifest current while shards are still being packed
while kill -0 "${pids[@]}" 2>/dev/null; do
    "${SCP[@]}" "$SHARDS/manifest.tsv" "$scp_dest" 2>/dev/null
    [ -f "$SHARDS/manifest.complete" ] && "${SCP[@]}" "$SHARDS/manifest.complete" "$scp_dest" 2>/dev/null
    sleep 30
done
wait
"${SCP[@]}" "$SHARDS/manifest.tsv" "$scp_dest" 2>/dev/null
[ -f "$SHARDS/manifest.complete" ] && "${SCP[@]}" "$SHARDS/manifest.complete" "$scp_dest" 2>/dev/null

total=$(wc -l < "$SHARDS/manifest.tsv")
done_count=$("${SSH[@]}" "ls '$DEST/.upload/'*.done 2>/dev/null | wc -l")
echo "extracted on server: $done_count / $total shards"
[ "$done_count" -eq "$total" ]
