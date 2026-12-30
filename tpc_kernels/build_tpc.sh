#!/usr/bin/env bash
# Build the DeepSeek V4.1 TPC kernel DB and PT2 op libraries for Gaudi 3.
# Run inside the Habana container (needs tpc-clang + torch/habana headers + g++).
#
# Usage: tpc_kernels/build_tpc.sh [BUILD_DIR]
#   BUILD_DIR defaults to $DSV41_TPC_BUILD_DIR or /work/build_tpc
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$HERE/deepseek_v4"
BUILD_DIR="${1:-${DSV41_TPC_BUILD_DIR:-/work/build_tpc}}"
JOBS="${JOBS:-32}"
PY="${PYTHON:-python3}"
BUILD_DB="$HERE/tools/build_db.py"
BUILD_PT2="$HERE/tools/build_pt2.py"

mkdir -p "$BUILD_DIR"
echo "== TPC build: src=$SRC build=$BUILD_DIR jobs=$JOBS"

echo "== [1/6] kernel DB (250 kernels, tpc-clang -march=gaudi3)"
"$PY" "$BUILD_DB" --src "$SRC" --db "$BUILD_DIR/db" \
      --out "$BUILD_DIR/libdeepseek_v4_gaudi2_kernels.so" --jobs "$JOBS"

echo "== [2/6] PT2: hpu_dsv4_sinkhorn_pt2.so (mHC Sinkhorn)"
"$PY" "$BUILD_PT2" --src-dir "$SRC/pytorch" --jobs "$JOBS" \
      --out "$BUILD_DIR/hpu_dsv4_sinkhorn_pt2.so" \
      hpu_dsv4_sinkhorn_pt2.cpp

echo "== [3/6] PT2: hpu_dsv41_attn_pt2.so (attention / indexer / compressor ops)"
"$PY" "$BUILD_PT2" --src-dir "$SRC/pytorch" --jobs "$JOBS" \
      --out "$BUILD_DIR/hpu_dsv41_attn_pt2.so" \
      hpu_dsv41_attention_norm_quant_pt2.cpp \
      hpu_dsv41_candidate_coordinates_pt2.cpp \
      hpu_dsv41_candidate_gather_pt2.cpp \
      hpu_dsv41_compressor_batch_gather_pt2.cpp \
      hpu_dsv41_compressor_batch_pt2.cpp \
      hpu_dsv41_compressor_pair_pt2.cpp \
      hpu_dsv41_csa2_prep_pt2.cpp \
      hpu_dsv41_decoded_kv_pt2.cpp \
      hpu_dsv41_index_pt2.cpp \
      hpu_dsv41_kv_norm_rope_pt2.cpp \
      hpu_dsv41_kv_pack_pt2.cpp \
      hpu_dsv41_quant_roundtrip_pt2.cpp \
      hpu_dsv41_rope_pt2.cpp \
      hpu_dsv41_swa_pack_pt2.cpp \
      hpu_dsv4_sparse_attn_pt2.cpp

echo "== [4/6] PT2: hpu_dsv41_moe_pt2.so (N256 expert ops / router)"
"$PY" "$BUILD_PT2" --src-dir "$SRC/pytorch" --jobs "$JOBS" \
      --out "$BUILD_DIR/hpu_dsv41_moe_pt2.so" \
      hpu_dsv41_bf16_linear_f32_pt2.cpp \
      hpu_dsv41_expert_n256_pt2.cpp \
      hpu_dsv41_feature_silu_pt2.cpp \
      hpu_dsv41_router_logits_top6_pt2.cpp \
      hpu_dsv41_router_top6_pt2.cpp

echo "== [5/6] PT2: hpu_dsv41_mhc_pt2.so (mHC gates / post-collapse)"
"$PY" "$BUILD_PT2" --src-dir "$SRC/pytorch" --jobs "$JOBS" \
      --out "$BUILD_DIR/hpu_dsv41_mhc_pt2.so" \
      hpu_dsv41_mhc_gates_post_pt2.cpp \
      hpu_dsv41_mhc_gates_pt2.cpp \
      hpu_dsv41_mhc_post_collapse_f32_pt2.cpp \
      hpu_dsv41_mhc_post_collapse_pt2.cpp \
      hpu_dsv41_prefill_mhc_pt2.cpp

echo "== [6/6] PT2: hpu_dsv41_control_pt2.so (control GEMV+RRMS)"
"$PY" "$BUILD_PT2" --src-dir "$SRC/pytorch" --jobs "$JOBS" \
      --out "$BUILD_DIR/hpu_dsv41_control_pt2.so" \
      hpu_dsv41_control_gemv_pt2.cpp

echo "== TPC build done:"
ls -l "$BUILD_DIR"/*.so
