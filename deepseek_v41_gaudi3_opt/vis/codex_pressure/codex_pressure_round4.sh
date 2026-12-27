#!/usr/bin/env bash
set -u
OUTDIR=/tmp/codex_pressure4_$(date +%H%M%S)
mkdir -p "$OUTDIR"
N=${N:-8}
start=$(date +%s%N)
for i in $(seq 1 "$N"); do
  (
    s=$(date +%s%N)
    timeout 600 /home/yiliu4/.local/bin/codex-gaudi exec --skip-git-repo-check --ephemeral \
      --dangerously-bypass-approvals-and-sandbox -C /tmp/codex_pt_files \
      "Read f${i}.txt in the current directory and compute the sum of all the integers in it. Reply with just the number." \
      > "$OUTDIR/out_$i.txt" 2>&1
    rc=$?
    e=$(date +%s%N)
    echo "$i rc=$rc ms=$(( (e-s)/1000000 ))" > "$OUTDIR/res_$i.txt"
  ) &
done
wait
end=$(date +%s%N)
echo "TOTAL_WALL_MS=$(( (end-start)/1000000 ))"
for i in $(seq 1 "$N"); do cat "$OUTDIR/res_$i.txt"; done
echo "dir=$OUTDIR"
