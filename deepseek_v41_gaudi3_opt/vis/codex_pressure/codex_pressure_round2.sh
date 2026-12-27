#!/usr/bin/env bash
set -u
OUTDIR=/tmp/codex_pressure2_$(date +%H%M%S)
mkdir -p "$OUTDIR"
PROMPTS=(
 "Explain TCP congestion control in about 150 words. Reply with only the explanation."
 "Explain how a CPU cache works in about 150 words. Reply with only the explanation."
 "Explain why the sky is blue in about 150 words. Reply with only the explanation."
 "Explain how HTTPS works in about 150 words. Reply with only the explanation."
 "Explain what a hash table is in about 150 words. Reply with only the explanation."
 "Explain how garbage collection works in about 150 words. Reply with only the explanation."
 "Explain what a neural network is in about 150 words. Reply with only the explanation."
 "Explain how DNS resolution works in about 150 words. Reply with only the explanation."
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
