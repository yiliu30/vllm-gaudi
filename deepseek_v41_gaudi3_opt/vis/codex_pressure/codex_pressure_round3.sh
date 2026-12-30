#!/usr/bin/env bash
set -u
OUTDIR=/tmp/codex_pressure3_$(date +%H%M%S)
mkdir -p "$OUTDIR"
PROMPTS=(
 "What is 17*23? Reply with just the number."
 "What is 12*12? Reply with just the number."
 "What is the capital of France? Reply with just the city name."
 "What is 144/12? Reply with just the number."
 "What is 7*7? Reply with just the number."
 "How many legs does a spider have? Reply with just the number."
 "What is 100-37? Reply with just the number."
 "What is 9*9? Reply with just the number."
)
N=${N:-8}
start=$(date +%s%N)
for i in $(seq 1 "$N"); do
  p="${PROMPTS[$(( (i-1) % 8 ))]}"
  (
    s=$(date +%s%N)
    timeout 600 /home/yiliu4/.local/bin/codex-gaudi exec --skip-git-repo-check --ephemeral "$p" > "$OUTDIR/out_$i.txt" 2>&1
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
