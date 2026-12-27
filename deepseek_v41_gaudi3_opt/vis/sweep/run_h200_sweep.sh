#!/usr/bin/env bash
set -u
BASE=http://sc09super21-h200.sc.intel.com:8000
MODEL=deepseek-ai/DeepSeek-V4.1-Flash-1017
OUT=/work/diag/bench_h200
run() {
  name=$1; inlen=$2; outlen=$3; npr=$4; conc=$5; seed=$6
  echo "=== $name in=$inlen out=$outlen n=$npr conc=$conc seed=$seed"
  t0=$(date +%s)
  vllm bench serve --backend openai-chat \
    --base-url "$BASE" --endpoint /v1/chat/completions \
    --model /ckpt --served-model-name "$MODEL" \
    --tokenizer /ckpt --tokenizer-mode deepseek_v41 --trust-remote-code \
    --dataset-name random --random-input-len "$inlen" --random-output-len "$outlen" \
    --num-prompts "$npr" --max-concurrency "$conc" --ignore-eos --seed "$seed" \
    --disable-tqdm --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
    --save-result --result-dir "$OUT" --result-filename "$name.json" \
    > "$OUT/$name.log" 2>&1
  rc=$?
  t1=$(date +%s)
  echo "=== $name rc=$rc wall=$((t1-t0))s"
  grep -E "Successful requests|Failed requests|Benchmark duration|Output token throughput|Total token throughput|Mean TTFT|Mean TPOT|Median ITL|P90 TPOT" "$OUT/$name.log" | sed "s/^/    /"
}
run bs1_8k_1k 8192 1024 4 1 501
run bs2_8k_1k 8192 1024 4 2 502
run bs4_8k_1k 8192 1024 8 4 503
run bs8_8k_1k 8192 1024 8 8 504
run bs8_16k_512 16384 512 8 8 505
run bs8_32k_512 32768 512 8 8 506
run bs1_32k_512 32768 512 4 1 507
echo ALL_DONE
