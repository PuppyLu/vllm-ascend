#!/usr/bin/env bash
set -euo pipefail

# Turn-key 16-card KDA-only (enable_mla=false) v5/v6 whole-net benchmark harness.
# Modeled on overnight_20261224/run_arm_fast.sh for worker24 (mk_r3_test).
#
# Usage:
#   bash tools/run_v5_16card_kda_only.sh <arm_native_tp16|arm_a|arm_v5_hybrid|arm_v5_tp16|arm_v51b_tp16|arm_v6_tp16|tp_fair|v6_tp_fair|all>
#
# Optional env overrides:
#   WORK                     (default: /opt/dpc_om/log/mk_verify/v5_kda_only)
#   CONTAINER                (default: mk_r3_test)
#   MODEL_PATH               (default: /opt/dpc_om/log/models-weights/GLM-5.3-Flash-w8a8)
#   PORT                     (default: 8016)
#   CANN_ENV                 (default: /usr/local/Ascend/cann-9.3.0.P257/set_env.sh)
#   VLLM_SRC                 (default: $WORK/src_vllm)
#   V5_PYPKG                 (default: $WORK/pypkg_v5)
#   V5_INSTALL               (default: $WORK/install_v5/vendors/custom_transformer)
#   V6_PYPKG                 (default: $WORK/pypkg_v6)
#   V6_INSTALL               (default: $WORK/install_v6/vendors/custom_transformer)
#   FAIR_HCCL_AIV            (default: 1 — exports HCCL_OP_EXPANSION_MODE=AIV identically on ALL fair arms)
#   VLLM_ASCEND_FAST_TOPP_128 (default: 1 — mirrored identically on arm_native_tp16 and arm_v6_tp16)
#   VLLM_ASCEND_LMHEAD_NZ    (default: 1 — mirrored identically on arm_native_tp16 and arm_v6_tp16)
#   FAIR_NATIVE_FLAGS        (default: 1 — mirrors async/batch-sharded/log flags on arm_native_tp16)
#   RUN_E2E_128              (default: 1)
#   RUN_E2E_1024             (default: 1)
#   RUN_ACC                  (default: 1)
#   REUSE_LIVE               (default: 0)

TARGET_ARM="${1:?usage: run_v5_16card_kda_only.sh <arm_native_tp16|arm_a|arm_v5_hybrid|arm_v5_tp16|arm_v51b_tp16|arm_v6_tp16|tp_fair|v6_tp_fair|all>}"

WORK="${WORK:-/opt/dpc_om/log/mk_verify/v5_kda_only}"
CONTAINER="${CONTAINER:-mk_r3_test}"
MODEL_PATH="${MODEL_PATH:-/opt/dpc_om/log/models-weights/GLM-5.3-Flash-w8a8}"
PORT="${PORT:-8016}"
CANN_ENV="${CANN_ENV:-/usr/local/Ascend/cann-9.3.0.P257/set_env.sh}"
VLLM_SRC="${VLLM_SRC:-$WORK/src_vllm}"
V5_PYPKG="${V5_PYPKG:-$WORK/pypkg_v5}"
V5_INSTALL="${V5_INSTALL:-$WORK/install_v5/vendors/custom_transformer}"
V6_PYPKG="${V6_PYPKG:-$WORK/pypkg_v6}"
V6_INSTALL="${V6_INSTALL:-$WORK/install_v6/vendors/custom_transformer}"
FAIR_HCCL_AIV="${FAIR_HCCL_AIV:-1}"
VLLM_ASCEND_FAST_TOPP_128="${VLLM_ASCEND_FAST_TOPP_128:-1}"
VLLM_ASCEND_LMHEAD_NZ="${VLLM_ASCEND_LMHEAD_NZ:-1}"
FAIR_NATIVE_FLAGS="${FAIR_NATIVE_FLAGS:-1}"
RUN_E2E_128="${RUN_E2E_128:-1}"
RUN_E2E_1024="${RUN_E2E_1024:-1}"
RUN_ACC="${RUN_ACC:-1}"

LOGS="$WORK/logs"
ACC="$WORK/accuracy"
CFG_DIR="$WORK/configs"
mkdir -p "$LOGS" "$ACC" "$CFG_DIR"

container_env_prefix() {
  local PYPATH="$1"
  cat <<EOF
export PATH=/usr/local/python3.12.13/bin:\$PATH
source $CANN_ENV
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1 || true
export ASCEND_CUSTOM_OPP_PATH="\${ASCEND_CUSTOM_OPP_PATH:+\$ASCEND_CUSTOM_OPP_PATH:}/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
export PYTHONPATH=$PYPATH\${PYTHONPATH:+:\$PYTHONPATH}
EOF
  if [ "$FAIR_HCCL_AIV" = "1" ]; then
    echo "export HCCL_OP_EXPANSION_MODE=AIV"
  fi
  echo "export VLLM_ASCEND_FAST_TOPP_128=$VLLM_ASCEND_FAST_TOPP_128"
  echo "export VLLM_ASCEND_LMHEAD_NZ=$VLLM_ASCEND_LMHEAD_NZ"
}

probe_cli_flags() {
  local PYPATH="$1"
  local HELP_TEXT
  HELP_TEXT=$(docker exec "$CONTAINER" bash -lc "$(container_env_prefix "$PYPATH")
vllm serve --help 2>&1 || true" || true)
  PROBE_ASYNC_FLAG=""
  PROBE_BSS_FLAG=""
  PROBE_QUIET_FLAGS=""
  if printf '%s\n' "$HELP_TEXT" | grep -q -- "--async-scheduling"; then
    PROBE_ASYNC_FLAG="--async-scheduling"
  fi
  if printf '%s\n' "$HELP_TEXT" | grep -q -- "--enable-batch-sharded-sampling"; then
    PROBE_BSS_FLAG="--enable-batch-sharded-sampling"
  fi
  if printf '%s\n' "$HELP_TEXT" | grep -q -- "--disable-uvicorn-access-log"; then
    PROBE_QUIET_FLAGS="${PROBE_QUIET_FLAGS} --disable-uvicorn-access-log"
  fi
  if printf '%s\n' "$HELP_TEXT" | grep -q -- "--disable-log-stats"; then
    PROBE_QUIET_FLAGS="${PROBE_QUIET_FLAGS} --disable-log-stats"
  fi
  echo "[$(date '+%F %T')] [probe] cli flags: async='${PROBE_ASYNC_FLAG:-unsupported}' batch_sharded='${PROBE_BSS_FLAG:-unsupported}' quiet='${PROBE_QUIET_FLAGS:-none}'"
}

probe_megamoe_support() {
  local PYPATH="$1"
  if docker exec "$CONTAINER" bash -lc "$(container_env_prefix "$PYPATH")
python3 -c 'import cann_ops_transformer' >/dev/null 2>&1"; then
    echo "3"
  else
    echo "1"
  fi
}

write_v5_mk_config() {
  local OUT_JSON="$1"
  cat > "$OUT_JSON" <<EOF
{
  "opapi_path": "$V5_INSTALL/op_api/lib/libcust_opapi.so",
  "generated_header_path": "$V5_INSTALL/op_api/include/aclnnop/aclnn_megakernel_mhc_kda_moe.h",
  "reviewed_generated_header": true,
  "expert_postprocessed": true,
  "weights_and_groups_static_for_process": true,
  "accept_loaded_weight_self_consistency": true,
  "allow_nz": true,
  "pack_v6_nz_weights": false,
  "fuse_dense_kda_layers": false,
  "skip_singleton_ep_groups": false,
  "stub_unused_diag_outputs": false,
  "max_rows_per_source": 64,
  "max_total_rows": 1024,
  "tp_algorithm": "AllReduce=level0:fullmesh",
  "ep_algorithm": "AlltoAll=level0:fullmesh;level1:pairwise",
  "enable_mla": false,
  "enable_mtp": false,
  "routed_moe_tp": true,
  "replicate_shared_experts": false,
  "skip_unused_diag_outputs": true,
  "zero_copy_kda_exit": true,
  "direct_live_ssm": true,
  "fast_full_graph_replay": true,
  "skip_steady_state_step_agreement": true,
  "status_check_interval": 0
}
EOF
}

write_v6_mk_config() {
  local OUT_JSON="$1"
  cat > "$OUT_JSON" <<EOF
{
  "opapi_path": "$V6_INSTALL/op_api/lib/libcust_opapi.so",
  "generated_header_path": "$V6_INSTALL/op_api/include/aclnnop/aclnn_megakernel_mhc_kda_moe.h",
  "reviewed_generated_header": true,
  "expert_postprocessed": true,
  "weights_and_groups_static_for_process": true,
  "accept_loaded_weight_self_consistency": true,
  "allow_nz": true,
  "pack_v6_nz_weights": true,
  "fuse_dense_kda_layers": true,
  "zero_copy_kda_entry": true,
  "compact_mhc_boundary": true,
  "reuse_output_banks_across_buckets": true,
  "stub_unused_diag_outputs": true,
  "skip_singleton_ep_groups": true,
  "share_kda_state_indices": true,
  "skip_gdn_conv_output_zero": true,
  "max_rows_per_source": 64,
  "max_total_rows": 1024,
  "tp_algorithm": "AllReduce=level0:fullmesh",
  "ep_algorithm": "AlltoAll=level0:fullmesh;level1:pairwise",
  "enable_mla": false,
  "enable_mtp": false,
  "routed_moe_tp": true,
  "replicate_shared_experts": false,
  "skip_unused_diag_outputs": true,
  "zero_copy_kda_exit": true,
  "direct_live_ssm": true,
  "fast_full_graph_replay": true,
  "skip_steady_state_step_agreement": true,
  "status_check_interval": 0
}
EOF
}

stop_vllm_graceful() {
  local ARM="$1"
  echo "[$(date '+%F %T')] [$ARM] Graceful stopping vllm serve (port $PORT / megakernel-test) inside $CONTAINER..."
  docker exec "$CONTAINER" bash -lc "
    P=\$(ps -eo pid,args | awk '/--port $PORT|megakernel-test/ && !/awk/ {print \$1}')
    if [ -n \"\$P\" ]; then kill -TERM \$P 2>/dev/null || true; fi
  " || true
  for _ in $(seq 1 25); do
    if ! docker exec "$CONTAINER" bash -lc "ps -eo args | grep -qE '(--port $PORT|megakernel-test)'" 2>/dev/null; then
      break
    fi
    sleep 1
  done
  docker exec "$CONTAINER" bash -lc "
    P=\$(ps -eo pid,args | awk '/--port $PORT|megakernel-test|VLLM::Worker_TP/ && !/defunct/ && !/awk/ {print \$1}')
    if [ -n \"\$P\" ]; then kill -9 \$P 2>/dev/null || true; fi
  " || true
  sleep 4
  npu-smi info 2>/dev/null | grep -E "No running|VLLM|python" | head -n 6 || true
}

wait_npus_free() {
  local ARM="$1"
  for i in $(seq 1 180); do
    local busy
    busy=$(npu-smi info 2>/dev/null | grep -cE "VLLMWorker|python" || true)
    if [ "$busy" -eq 0 ]; then
      return 0
    fi
    echo "[$(date '+%F %T')] [$ARM] Waiting for 16 NPUs to become free (busy_lines=$busy, iter=$i)..."
    sleep 10
  done
  echo "[$(date '+%F %T')] [$ARM] ERROR: NPUs stayed busy >30m!" >&2
  return 1
}

sample_hbm_start() {
  local OUT_FILE="$1"
  rm -f "$OUT_FILE"
  (
    while true; do
      npu-smi info 2>/dev/null | grep -oE '[0-9]+[[:space:]]*/[[:space:]]*65536' \
        | awk -F'/' '{gsub(/[^0-9]/,"",$1); if($1+0>m) m=$1+0} END {if(m>0) print m}' >> "$OUT_FILE"
      sleep 3
    done
  ) </dev/null >/dev/null 2>&1 &
  echo $!
}

sample_hbm_stop() {
  local SPID="$1"
  local OUT_FILE="$2"
  kill "$SPID" 2>/dev/null || true
  wait "$SPID" 2>/dev/null || true
  if [ -f "$OUT_FILE" ]; then
    awk '{if($1+0>m) m=$1+0} END {printf "%d", m+0}' "$OUT_FILE"
  else
    echo "0"
  fi
}

start_server_once() {
  local ARM="$1" PYPATH="$2" OPP_ENV="$3" EXT_ENV="$4" EP_FLAG="$5" OPT_FLAGS="$6" EXTRA_CFG="$7"
  local SERVE_LOG="$LOGS/serve_${ARM}.log"
  stop_vllm_graceful "$ARM"
  wait_npus_free "$ARM"
  rm -f "$SERVE_LOG"
  echo "[$(date '+%F %T')] [$ARM] Starting vllm serve on port $PORT (EP='${EP_FLAG:-OFF}' extra=$EXTRA_CFG)..."
  docker exec -d "$CONTAINER" bash -lc "
    $(container_env_prefix "$PYPATH")
    $OPP_ENV
    $EXT_ENV
    export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_BUFFSIZE=1024
    exec vllm serve $MODEL_PATH \
      --host 127.0.0.1 --port $PORT \
      --served-model-name megakernel-test \
      --data-parallel-size 1 --tensor-parallel-size 16 $EP_FLAG $OPT_FLAGS \
      --no-enable-prefix-caching \
      --max-model-len 4096 --max-num-seqs 64 \
      --trust-remote-code --quantization ascend \
      --kv-cache-memory-bytes 4294967296 \
      --compilation-config '{\"cudagraph_mode\":\"FULL_DECODE_ONLY\"}' \
      --additional-config '$EXTRA_CFG' \
      > $SERVE_LOG 2>&1
  "
  local READY=0
  for i in $(seq 1 140); do
    if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
      READY=1
      break
    fi
    if [ "$i" -ge 4 ] && grep -qE "WorkerProc hit an exception|EngineCore encountered a fatal error" "$SERVE_LOG" 2>/dev/null; then
      sleep 5
      if ! docker exec "$CONTAINER" bash -lc 'ps -eo args | grep -q "[v]llm serve"'; then
        echo "[$(date '+%F %T')] [$ARM] FATAL ERROR during startup (iter=$i):"
        tail -n 45 "$SERVE_LOG" || true
        break
      fi
    fi
    sleep 5
  done
  echo "[$(date '+%F %T')] [$ARM] server ready=$READY"
  [ "$READY" -eq 1 ]
}

run_bench_one() {
  local ARM="$1" PYPATH="$2" RES="$3" INLEN="$4" OUTLEN="$5" CONC="$6" NPROMPTS="$7" WARMUPS="$8" SEED="$9" TAG="${10}"
  local HBM_FILE="$LOGS/hbm_${ARM}_${TAG}.txt"
  local SPID
  SPID=$(sample_hbm_start "$HBM_FILE")
  echo "[$(date '+%F %T')] [$ARM] bench: tag=$TAG (${INLEN}/${OUTLEN}) c=$CONC n=$NPROMPTS w=$WARMUPS seed=$SEED"
  docker exec "$CONTAINER" bash -lc "
    $(container_env_prefix "$PYPATH")
    vllm bench serve --backend vllm --host 127.0.0.1 --port $PORT --endpoint /v1/completions \
      --model $MODEL_PATH --served-model-name megakernel-test \
      --dataset-name random --random-input-len $INLEN --random-output-len $OUTLEN --random-range-ratio 0 \
      --num-prompts $NPROMPTS --num-warmups $WARMUPS --max-concurrency $CONC \
      --request-rate inf --ignore-eos --seed $SEED \
      --percentile-metrics ttft,tpot,itl --metric-percentiles 50,90,95,99 \
      --save-result --result-dir $RES --result-filename bench_${TAG}.json
  " > "$LOGS/bench_${ARM}_${TAG}.log" 2>&1 || true
  local PEAK_HBM
  PEAK_HBM=$(sample_hbm_stop "$SPID" "$HBM_FILE")
  python3 - "$RES/bench_${TAG}.json" "$PEAK_HBM" "$ARM" "$TAG" << 'PY' || true
import json, os, sys
path, hbm, arm, tag = sys.argv[1:5]
if not os.path.isfile(path):
    print(f"  [MISSING] {path}")
    sys.exit(0)
with open(path) as f:
    d = json.load(f)
d["peak_hbm_mb"] = int(hbm)
with open(path, "w") as f:
    json.dump(d, f, indent=2)
ok = d.get("completed", 0)
tot = d.get("num_prompts", ok)
dur = d.get("duration", 0.0)
tps = d.get("output_throughput", 0.0)
ttft50, ttft95 = d.get("median_ttft_ms", 0.0), d.get("p95_ttft_ms", 0.0)
t50, t95, t99 = d.get("median_tpot_ms", 0.0), d.get("p95_tpot_ms", 0.0), d.get("p99_tpot_ms", 0.0)
i50, i95, i99 = d.get("median_itl_ms", 0.0), d.get("p95_itl_ms", 0.0), d.get("p99_itl_ms", 0.0)
print(
    f"  [{arm}/{tag}] ok={ok}/{tot} dur={dur:.2f}s out_tps={tps:.2f} "
    f"TTFT={ttft50:.1f}/{ttft95:.1f} TPOT={t50:.2f}/{t95:.2f}/{t99:.2f} "
    f"ITL={i50:.2f}/{i95:.2f}/{i99:.2f} peak_hbm={hbm}MB"
)
PY
}

audit_server_log() {
  local ARM="$1" USE_MK="$2"
  local SERVE_LOG="$LOGS/serve_${ARM}.log"
  [ -f "$SERVE_LOG" ] || return 0
  echo "[$(date '+%F %T')] [$ARM] === SERVER & ACLGRAPH AUDIT ==="
  echo "  graph_capturing_finished=$(grep -c 'Graph capturing finished' "$SERVE_LOG" || true)"
  if [ "$USE_MK" -eq 1 ]; then
    echo "  routed_moe_tp_log=$(grep -c 'routed_moe_tp enabled' "$SERVE_LOG" || true)"
    echo "  hybrid_ep_to_tp_log=$(grep -c 'hybrid EP.*->TP.*KDA reshard complete' "$SERVE_LOG" || true)"
    echo "  first_successful_FULL_graph_replay=$(grep -c 'first successful FULL graph replay' "$SERVE_LOG" || true)"
    echo "  dp_rank_dummy_run_warn=$(grep -c 'DP rank dummy run' "$SERVE_LOG" || true)"
    echo "  fell_back_to_eager=$(grep -ciE 'fell back to eager|fallback to eager' "$SERVE_LOG" || true)"
    echo "  direct_live_ssm_rejected=$(grep -c 'direct_live_ssm rejected' "$SERVE_LOG" || true)"
    echo "  exit_counters (first 4 lines):"
    grep "MegaKernel layer .* counters:" "$SERVE_LOG" | head -n 4 || true
  fi
}

run_one_arm() {
  local ARM="$1"
  local RES="$WORK/results/$ARM"
  mkdir -p "$RES"

  local PYPATH OPP_ENV EXT_ENV EP_FLAG OPT_FLAGS USE_MK
  local MK_CFG="$CFG_DIR/config_${ARM}.json"
  local EXTRA_CFG_CANDIDATES=()

  case "$ARM" in
    arm_native_tp16)
      PYPATH="$VLLM_SRC"
      OPP_ENV=""
      EXT_ENV=""
      EP_FLAG=""
      USE_MK=0
      if [ "$FAIR_NATIVE_FLAGS" = "1" ]; then
        probe_cli_flags "$PYPATH"
        OPT_FLAGS="${PROBE_ASYNC_FLAG} ${PROBE_BSS_FLAG} ${PROBE_QUIET_FLAGS}"
        EXTRA_CFG_CANDIDATES=(
          "{\"multistream_overlap_shared_expert\":true}"
          "{}"
        )
      else
        OPT_FLAGS=""
        EXTRA_CFG_CANDIDATES=("{}")
      fi
      ;;
    arm_a)
      PYPATH="$VLLM_SRC"
      OPP_ENV=""
      EXT_ENV=""
      EP_FLAG="--enable-expert-parallel"
      OPT_FLAGS=""
      USE_MK=0
      EXTRA_CFG_CANDIDATES=("{}")
      ;;
    arm_v5_hybrid)
      PYPATH="$V5_PYPKG:$VLLM_SRC"
      OPP_ENV="export ASCEND_CUSTOM_OPP_PATH=$V5_INSTALL\${ASCEND_CUSTOM_OPP_PATH:+:\$ASCEND_CUSTOM_OPP_PATH}; export LD_LIBRARY_PATH=$V5_INSTALL/op_api/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
      EXT_ENV="export TORCH_EXTENSIONS_DIR=/tmp/torch_ext_v5_hybrid"
      EP_FLAG="--enable-expert-parallel"
      USE_MK=1
      write_v5_mk_config "$MK_CFG"
      probe_cli_flags "$PYPATH"
      OPT_FLAGS="${PROBE_ASYNC_FLAG} ${PROBE_BSS_FLAG} ${PROBE_QUIET_FLAGS}"
      EXTRA_CFG_CANDIDATES=(
        "{\"decode_layer_kernel_config_path\":\"$MK_CFG\"}"
      )
      ;;
    arm_v5_tp16|arm_v51b_tp16)
      PYPATH="$V5_PYPKG:$VLLM_SRC"
      OPP_ENV="export ASCEND_CUSTOM_OPP_PATH=$V5_INSTALL\${ASCEND_CUSTOM_OPP_PATH:+:\$ASCEND_CUSTOM_OPP_PATH}; export LD_LIBRARY_PATH=$V5_INSTALL/op_api/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
      EXT_ENV="export TORCH_EXTENSIONS_DIR=/tmp/torch_ext_${ARM}"
      EP_FLAG=""
      USE_MK=1
      write_v5_mk_config "$MK_CFG"
      probe_cli_flags "$PYPATH"
      OPT_FLAGS="${PROBE_ASYNC_FLAG} ${PROBE_BSS_FLAG} ${PROBE_QUIET_FLAGS}"
      EXTRA_CFG_CANDIDATES=(
        "{\"decode_layer_kernel_config_path\":\"$MK_CFG\",\"multistream_overlap_shared_expert\":true}"
        "{\"decode_layer_kernel_config_path\":\"$MK_CFG\"}"
      )
      ;;
    arm_v6_tp16)
      PYPATH="$V6_PYPKG:$VLLM_SRC"
      OPP_ENV="export ASCEND_CUSTOM_OPP_PATH=$V6_INSTALL\${ASCEND_CUSTOM_OPP_PATH:+:\$ASCEND_CUSTOM_OPP_PATH}; export LD_LIBRARY_PATH=$V6_INSTALL/op_api/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
      EXT_ENV="export TORCH_EXTENSIONS_DIR=/tmp/torch_ext_v6_tp16"
      EP_FLAG=""
      USE_MK=1
      write_v6_mk_config "$MK_CFG"
      probe_cli_flags "$PYPATH"
      OPT_FLAGS="${PROBE_ASYNC_FLAG} ${PROBE_BSS_FLAG} ${PROBE_QUIET_FLAGS}"
      EXTRA_CFG_CANDIDATES=(
        "{\"decode_layer_kernel_config_path\":\"$MK_CFG\",\"multistream_overlap_shared_expert\":true}"
        "{\"decode_layer_kernel_config_path\":\"$MK_CFG\"}"
      )
      ;;
    *)
      echo "Unknown arm: $ARM" >&2
      exit 2
      ;;
  esac

  echo "[$(date '+%F %T')] === START ARM: $ARM ==="
  if [ "${REUSE_LIVE:-0}" = "1" ] && curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
    echo "[$(date '+%F %T')] [$ARM] Reusing already-live vllm serve on port $PORT!"
  else
    local STARTED=0
    for EXTRA_CFG in "${EXTRA_CFG_CANDIDATES[@]}"; do
      if start_server_once "$ARM" "$PYPATH" "$OPP_ENV" "$EXT_ENV" "$EP_FLAG" "$OPT_FLAGS" "$EXTRA_CFG"; then
        STARTED=1
        echo "[$(date '+%F %T')] [$ARM] Active additional-config: $EXTRA_CFG"
        break
      fi
      echo "[$(date '+%F %T')] [$ARM] Config failed startup; trying next fallback if available..."
    done
    if [ "$STARTED" -ne 1 ]; then
      stop_vllm_graceful "$ARM"
      echo "[$(date '+%F %T')] [$ARM] ERROR: all startup candidates failed!" >&2
      return 1
    fi
  fi

  # Smoke test + c=64 warmup before pure-decode measurements
  curl -sf "http://127.0.0.1:$PORT/v1/completions" \
    -H "Content-Type: application/json" \
    -d '{"model":"megakernel-test","prompt":"Hello","max_tokens":8,"ignore_eos":true}' >/dev/null 2>&1 || true

  echo "[$(date '+%F %T')] [$ARM] (a) Pure Decode Single-Step Suite (in=64, out=200, c=64 warmup first)"
  run_bench_one "$ARM" "$PYPATH" "$RES" 64 200 64 64 0 900 pdec_warmup_c64
  for C in 1 8 16 32 64; do
    run_bench_one "$ARM" "$PYPATH" "$RES" 64 200 "$C" "$C" 0 41 "pdec_64_200_c${C}"
  done

  if [ "$RUN_E2E_128" -eq 1 ]; then
    echo "[$(date '+%F %T')] [$ARM] (b1) Mixed E2E Suite 128/512 (c=1,8,16,32,64)"
    run_bench_one "$ARM" "$PYPATH" "$RES" 128 512 1  4   1 41 w128_c1_s41
    run_bench_one "$ARM" "$PYPATH" "$RES" 128 512 8  16  2 41 w128_c8_s41
    run_bench_one "$ARM" "$PYPATH" "$RES" 128 512 16 32  2 41 w128_c16_s41
    run_bench_one "$ARM" "$PYPATH" "$RES" 128 512 32 64  2 41 w128_c32_s41
    run_bench_one "$ARM" "$PYPATH" "$RES" 128 512 64 128 2 41 w128_c64_s41
  fi

  if [ "$RUN_E2E_1024" -eq 1 ]; then
    echo "[$(date '+%F %T')] [$ARM] (b2) Mixed E2E Suite 1024/512 (c=16,32,64)"
    run_bench_one "$ARM" "$PYPATH" "$RES" 1024 512 16 32  2 41 w1024_c16_s41
    run_bench_one "$ARM" "$PYPATH" "$RES" 1024 512 32 64  2 41 w1024_c32_s41
    run_bench_one "$ARM" "$PYPATH" "$RES" 1024 512 64 128 2 41 w1024_c64_s41
  fi

  if [ "$RUN_ACC" -eq 1 ]; then
    echo "[$(date '+%F %T')] [$ARM] (c) Accuracy Gate: 16-prompt deterministic check + GSM8K-200 greedy"
    if [ -f "$WORK/det_accuracy_check.py" ]; then
      python3 "$WORK/det_accuracy_check.py" run --base-url "http://127.0.0.1:$PORT" --model megakernel-test \
        --concurrency 4 --out "$ACC/det_${ARM}.json"
      if [ "$ARM" != "arm_a" ] && [ -f "$ACC/det_arm_a.json" ]; then
        python3 "$WORK/det_accuracy_check.py" compare \
          --baseline "$ACC/det_arm_a.json" --fused "$ACC/det_${ARM}.json" \
          --out "$ACC/det_compare_a_vs_${ARM}.json"
      fi
    fi
    if [ -f "$WORK/gsm8k_eval_200.py" ]; then
      python3 "$WORK/gsm8k_eval_200.py" --base-url "http://127.0.0.1:$PORT" --model megakernel-test \
        --num-questions 200 --concurrency 32 --out "$ACC/gsm8k_${ARM}.json"
    fi
  fi

  stop_vllm_graceful "$ARM"
  audit_server_log "$ARM" "$USE_MK"
  echo "[$(date '+%F %T')] === ARM_DONE: $ARM ==="
}

print_comparison_summary() {
  python3 - "$WORK/results" << 'PY' || true
import json, os, sys

res_root = sys.argv[1]
arms = [
    a
    for a in ("arm_native_tp16", "arm_a", "arm_v5_hybrid", "arm_v5_tp16", "arm_v51b_tp16", "arm_v6_tp16")
    if os.path.isdir(os.path.join(res_root, a))
]
if not arms:
    sys.exit(0)
base_arm = "arm_native_tp16" if "arm_native_tp16" in arms else "arm_a"

def load(arm, tag):
    p = os.path.join(res_root, arm, f"bench_{tag}.json")
    return json.load(open(p)) if os.path.isfile(p) else None

print(f"\n=== Pure Decode Single-Step Summary (in=64, out=200; Baseline = {base_arm}) ===")
print(f"{'Conc':>4} | {'Arm':<16} | {'TPOT p50 (ms)':>13} | {'vs base':>9} | {'Out TPS':>10} | {'vs base':>9} | {'Peak HBM':>9}")
print("-" * 88)
for c in (1, 8, 16, 32, 64):
    tag = f"pdec_64_200_c{c}"
    base = load(base_arm, tag)
    base_tpot = base.get("median_tpot_ms") if base else None
    base_tps = base.get("output_throughput") if base else None
    for arm in arms:
        d = load(arm, tag)
        if not d:
            continue
        tpot = d.get("median_tpot_ms", 0.0)
        tps = d.get("output_throughput", 0.0)
        hbm = d.get("peak_hbm_mb", 0)
        dt = f"{(tpot - base_tpot) / base_tpot * 100:+.1f}%" if (base_tpot and arm != base_arm) else "-"
        ds = f"{(tps - base_tps) / base_tps * 100:+.1f}%" if (base_tps and arm != base_arm) else "-"
        print(f"{c:>4} | {arm:<16} | {tpot:>13.2f} | {dt:>9} | {tps:>10.1f} | {ds:>9} | {hbm:>7}MB")
PY
}

if [ "$TARGET_ARM" = "tp_fair" ]; then
  run_one_arm arm_native_tp16
  run_one_arm arm_v5_tp16
  print_comparison_summary
elif [ "$TARGET_ARM" = "v6_tp_fair" ]; then
  run_one_arm arm_native_tp16
  run_one_arm arm_v51b_tp16
  run_one_arm arm_v6_tp16
  print_comparison_summary
elif [ "$TARGET_ARM" = "all" ]; then
  run_one_arm arm_native_tp16
  run_one_arm arm_a
  run_one_arm arm_v5_hybrid
  run_one_arm arm_v5_tp16
  run_one_arm arm_v6_tp16
  print_comparison_summary
else
  run_one_arm "$TARGET_ARM"
  print_comparison_summary
fi
