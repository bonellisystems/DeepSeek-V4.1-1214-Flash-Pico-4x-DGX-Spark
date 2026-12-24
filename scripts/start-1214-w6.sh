#!/usr/bin/env bash
set -euo pipefail

# Sanitized Wave 6 Unified Launch Script for 4x NVIDIA DGX Spark (GB10, sm_121a)
# Modes:
# Wave 6 Phase N3c: strict pure-FP32 W73 (STACK:0 var-wave) + PF_IDX_PRUNE=1/NTHRESH=262144 (0-ULP L2-4) + native WIDE_COST + KV_AG_FP8 + IDX_PREP_OV + ENG_AG_OV + ENGRAM_QD=512 + STREAM_SCAN=1 + CERT=2/WIDE_CERT=0 + native row-ms (Apache-2.0 credit: Aldrise/aldrise-dsv41-spark v2.0.1)
#   --native (default): 100% strict-native exact-MoE / exact-KV (0 FP4 target activations, pure-FP32 W73 W2, OEA=off, 0-ULP CERT=2/WIDE_CERT=0)
#   --turbo  (opt-in):  approximate speed mode (runtime MXFP4 + BF16RS + PF_IDX_PRUNE=2 + OEA=2,24,9)
# Usage:
#   start-1214-w6.sh [--native|--turbo] [start|stop|restart|status]

MODE="native"
ACTION="start"
for arg in "$@"; do
  case "$arg" in
    --native) MODE="native" ;;
    --turbo)  MODE="turbo" ;;
    start|stop|restart|status) ACTION="$arg" ;;
    -h|--help)
      echo "Usage: $0 [--native|--turbo] [start|stop|restart|status]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

export FLEET="${FLEET:-$HOME/ds1214/fleet.conf}"
export DSGB10_ADDR="127.0.0.1 ${DSGB10_LAN_IP:-127.0.0.1}"
export DSGB10_PORT="${DSGB10_PORT:-8888}"
export DSGB10_PROD=1
export DSGB10_KEY_FILE="$HOME/api-key"
export DSGB10_BIN="${DSGB10_BIN:-$HOME/ds1214/bin/dsgb10_rank}"
export DSGB10_FRONT_BIN="${DSGB10_FRONT_BIN:-$HOME/ds1214/bin/dsfront}"
export MIN_AVAIL_GIB="${MIN_AVAIL_GIB:-98}"
export DSGB10_KEEP_GIB="${DSGB10_KEEP_GIB:-4}"

export DSGB10_STORE_RAM_GIB="${DSGB10_STORE_RAM_GIB:-4}"
export DSGB10_SESSION_MARGIN_GIB="${DSGB10_SESSION_MARGIN_GIB:-6.5}"
export DSGB10_STORE_MIN_AVAIL_GIB="${DSGB10_STORE_MIN_AVAIL_GIB:-6.0}"

if [ "$ACTION" = "start" ] || [ "$ACTION" = "restart" ]; then
  EVICT_SCRIPT="$HOME/ds1214/pico/ds41f-4xgx10-switchless/tools/evict_cache.py"
  EVICT_PATHS="~/ds1214/hf-official ~/ds1214/engram-src ~/ds1214/weights ~/ds1214/engram ~/ds1214/spill"
  PEERS="${DSGB10_PEERS:-node1 node2 node3}"
  if [ -f "$EVICT_SCRIPT" ]; then
    python3 "$EVICT_SCRIPT" ~/ds1214/hf-official ~/ds1214/engram-src ~/ds1214/weights ~/ds1214/engram ~/ds1214/spill >/dev/null 2>&1 &
    for host in $PEERS; do
      ssh -n -o BatchMode=yes -o ConnectTimeout=5 "$host" "python3 - $EVICT_PATHS" < "$EVICT_SCRIPT" >/dev/null 2>&1 &
    done
    wait || true
  fi
fi

COMMON_ARGS="\
--max-ctx 1048576 --slots 224 --big-slots 1 \
--setenv DSGB10_BUDGET=1 --setenv DSGB10_DRAFT1=6 --setenv DSGB10_WIDE=896 \
--setenv DSGB10_FP8X=0 --setenv DSGB10_L2_PIN=0 \
--setenv DSGB10_FUSED_AR_MHC=1 --setenv DSGB10_FUSED_AR_MHC_WIDE=0 --setenv DSGB10_KV_L2_PREFETCH=1 \
--setenv DSGB10_ECOSPEC=0 --setenv DSGB10_OEA_CONF_EXACT=0 --setenv DSGB10_STRUCT_EXACT=0 \
--setenv DSGB10_WIDE_THRESH=0.05 \
--setenv DSGB10_WIDE_ROWS_MAXR=64 --setenv DSGB10_WIDE_ROWS_BITS=79 --setenv DSGB10_PF_FP8_BM32_MAXM=64 \
--setenv DSGB10_PF_YIELD_CHUNK=8192 --setenv DSGB10_PF_YIELD_STEPS=1 \
--setenv DSGB10_BATCH_PREFILL=1024,2 --setenv DSGB10_BATCH_PREFILL_WAIT_MS=14,8,45 --setenv DSGB10_BATCH_PREFILL_MINTOK=128 \
--draft-head4 --draft-markov8 --setenv DSGB10_HEAD4_C1=1 --setenv DSGB10_DRAFT_HEAD4_K128=1 --setenv DSGB10_DRAFT_ASYNC_MH=1 \
--setenv DSGB10_CF_MLP=$HOME/ds1214/cfmlp_1214_w1g.bin --setenv DSGB10_CF_ALPHA=1.0 --setenv DSGB10_CF_MLP_BATCH=1 \
--setenv DSGB10_GCOUPLE_CF=0.835,-0.044 --setenv DSGB10_GCOUPLE_CFB=1.0,0.0 --setenv DSGB10_CF_TAIL=0.355,0.473 \
--setenv DSGB10_WIDE_MOE_BM=auto --setenv DSGB10_WIDE_SH=1 --setenv DSGB10_WIDE_AR=2 --setenv DSGB10_WIDE_PINGPONG=0 \
--setenv DSGB10_L2PF=d:d0=30,da=25,db=35,dh=25/c2:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wob,u2=wob,u3=wob,u4=sh2,w1=60,w2=30,w3=15,w3i=30,w4=35 \
--setenv DSGB10_PF_TUNE=hc,small,down --setenv DSGB10_PF_DP=1 --setenv DSGB10_PF_SH=1 \
--setenv DSGB10_PF_TMA=-1 --setenv DSGB10_PF_MOE_TMA=-1 \
--setenv DSGB10_PF_ATTN_HAD=0 --setenv DSGB10_PF_WOA_FP8=1 \
--setenv DSGB10_PF_MHC_PARTS=1 --setenv DSGB10_PF_MHC_R=16 \
--setenv DSGB10_PF_RSB=16,8,8 --setenv DSGB10_PF_AG_SPLIT=1 --setenv DSGB10_PF_AG_CHUNK=1048576 --setenv DSGB10_PF_AG_SLICES=2 --setenv DSGB10_PF_ZERO_ON_CONSUME=0 \
--setenv DSGB10_CED_MIN_SKIP=0 --setenv DSGB10_CED_PYRAMID=0 \
--setenv DSGB10_ENGRAM_PREFETCH=1 --setenv DSGB10_ENGRAM_S3FIFO=1 --setenv DSGB10_ENGRAM_HOT_MIB=1536 \
--setenv DSGB10_SPILL_PEER_RAM=1 --setenv DSGB10_SPILL_PEER_MIB=512 \
--setenv DSGB10_DRAFT_FP4=127 --setenv DSGB10_RING_DIRECT=3 --setenv DSGB10_RING_RSBAL=1 \
--setenv DSGB10_DRAFT_MAX=7 --setenv DSGB10_DRAFT_MAXB=5 --setenv DSGB10_DRAFT_WIDE_ND=64:5,176:4,224:3 --setenv DSGB10_DRAFT_DYN=2 \
--spec-gate ratio \
--setenv DSGB10_THINK_EXACT=7 --setenv DSGB10_DSML_EXACT=1 --setenv DSGB10_THINK_EXACT_WIDE_MAXR=0 --setenv DSGB10_REUSE_EXACT=1 \
--setenv DSGB10_HEADG=2 --setenv DSGB10_HEAD_GEMM=1 \
--setenv DSGB10_WIDE_PIPE=4 --setenv DSGB10_WIDE_ATTN_PIPE=2 --setenv DSGB10_WIDE_PIPE_BLOCKS=12 \
--setenv DSGB10_WIDE_WOA_FP8=1 --setenv DSGB10_WIDE_PIPE_MIN=64 --setenv DSGB10_WIDE_ATTN_PIPE_MIN=64 \
--setenv DSGB10_GSAMPLE=1 --setenv DSGB10_GCOUPLE=0.8 --setenv DSGB10_GATE_SEP=1 \
--setenv DSGB10_COPY=1 --setenv DSGB10_COPY_SELF=1 --setenv DSGB10_COPY_SAM=1 --setenv DSGB10_COPY_ROWS=64 --setenv DSGB10_COPY_SHARED=64 --setenv DSGB10_COPY_N0=31 --setenv DSGB10_COPY_RESET=1 --setenv DSGB10_COPY_MODE=1 --setenv DSGB10_COPY_MATCH=6 --setenv DSGB10_COPY_ENTER=10 --setenv DSGB10_COPY_SW=1 --setenv DSGB10_COPY_DELTA=1 \
--setenv DSGB10_COPY_REPO_SEED=1 --setenv DSGB10_COPY_REPO_SEED_PATH=$HOME/ds1214/copy_repo_seed.bin \
--setenv DSGB10_EXACT_SOLO=136 --setenv DSGB10_NORM_EXACT=1 --setenv DSGB10_WIDE_EXACT=95 --setenv DSGB10_WIDE_EXACT_MT=2 --setenv DSGB10_END_EARLY=1"

if [ "$MODE" = "native" ]; then
  echo "[MODE=NATIVE (Wave 6 6f46f96 strict pure-FP32 W73 + unified W13 / multi-part W2 + WS128 + PF_IDX_MODE=2 + CERT=2/WIDE_CERT=0): 0 FP4 target activations, OEA=off]"
  MODE_ARGS="\
--prefill-rows 32768 --snap-every 1024 --ring-cap 33554432 \
--setenv DSGB10_MOE_W73=1 --setenv DSGB10_PF_FP8_AG_OVERLAP=2 \
--setenv DSGB10_W73_W2_TMP_BF16=0 --setenv DSGB10_W73_W2_COLD_W=1 \
--spec-row-ms 18.60,21.27,24.60,27.71,31.23,35.03,37.58,40.33 \
--setenv DSGB10_WIDE_COST=19.0,2.53,68.4,0.483,320,0.205,0.030 \
--setenv DSGB10_PF_KV_AG_FP8=1 --setenv DSGB10_PF_IDX_PREP_OV=1 --setenv DSGB10_PF_ENG_AG_OV=1 --setenv DSGB10_PF_ENG_GEMM_OV=0 --setenv DSGB10_W73_FUSE_HC_POST=0 --setenv DSGB10_ENGRAM_QD=512 --setenv DSGB10_ENGRAM_STREAM_SCAN=1 \
--setenv DSGB10_RING_DIRECT_MAX=1048576 --setenv DSGB10_PF_AG_CHUNK=8388608 --setenv DSGB10_PF_AG_SLICES=4 \
--setenv DSGB10_DEC_FP4=0 --setenv DSGB10_DEC_FP4_SKIP=0 --setenv DSGB10_DEC_GATE=0 --setenv DSGB10_WIDE_FP4=0 \
--setenv DSGB10_FP4_MSE=0 --setenv DSGB10_DEC_HADAMARD=0 \
--setenv DSGB10_CERT=2 --setenv DSGB10_WIDE_CERT=0 \
--setenv DSGB10_PF_ATTN32=1 --setenv DSGB10_PF_DENSE_FP4=0 --setenv DSGB10_PF_MOE_FP4=0 \
--setenv DSGB10_PF_MOE_AT=20 --setenv DSGB10_PF_MOE_DET=1 --setenv DSGB10_PF_DOWN_REG_FP8=0 \
--setenv DSGB10_PF_MOE_AT_BF16=0 --setenv DSGB10_PF_MOE_BF16RS=0 --setenv DSGB10_PF_FP8_WS128=1 --setenv DSGB10_PF_IDX_PRUNE=1 --setenv DSGB10_PF_IDX_NTHRESH=131072 --setenv DSGB10_PF_IDX_MODE=2 \
--setenv DSGB10_WIDE_BF16RS=0"
else
  echo "[MODE=TURBO (opt-in approximate): runtime MXFP4 + BF16RS + PF_IDX_PRUNE=2 + OEA=2,24,9]"
  MODE_ARGS="\
--prefill-rows 16384 --snap-every 1024 --spec-row-ms 15.05,18.10,21.30,24.30,27.40,29.60,31.50,34.10 \
--setenv DSGB10_WIDE_COST=16.0,2.40,60.0,0.35,224,0.28,0.030 \
--setenv DSGB10_MOE_W73=0 \
--setenv DSGB10_DEC_FP4=15 --setenv DSGB10_DEC_FP4_SKIP=2 --setenv DSGB10_DEC_GATE=1 --setenv DSGB10_WIDE_FP4=0 \
--setenv DSGB10_FP4_MSE=2 --setenv DSGB10_DEC_HADAMARD=1 \
--setenv DSGB10_AWQ_SCALES=$HOME/ds1214/awq_scales_1214.bin --setenv DSGB10_AWQ_ALPHA=0.0 \
--setenv DSGB10_CERT=2 --setenv DSGB10_WIDE_CERT=1 \
--setenv DSGB10_PF_ATTN32=3 --setenv DSGB10_PF_DENSE_FP4=12 --setenv DSGB10_PF_MOE_FP4=1 \
--setenv DSGB10_PF_MOE_AT=10 --setenv DSGB10_PF_MOE_DET=0 --setenv DSGB10_PF_DOWN_REG_FP8=0 \
--setenv DSGB10_PF_MOE_AT_BF16=1 --setenv DSGB10_PF_MOE_BF16RS=1 --setenv DSGB10_PF_IDX_PRUNE=2 \
--setenv DSGB10_WIDE_BF16RS=1 \
--setenv DSGB10_OEA=2,24,9"
fi

export DSGB10_ENGINE_ARGS="$COMMON_ARGS $MODE_ARGS ${PICO_EXTRA:-}"

export DSGB10_FRONT_ARGS="--tokenizer $HOME/ds1214/tokenizer.json --model-name DeepSeek-V4.1-Flash-1214 --encoding 1214 --vision-addr 127.0.0.1:18951 --prediction --max-image-rows-in-flight 40000 --max-tokens 262144 --top-p 1.0 --thinking-reserve 16384 --thinking-reserve-min 2048 --burst-dedup-ms 4 --burst-min-prefix 256 --adaptive-fork-entropy 1.2 --adaptive-fork-min-tok 32 --adaptive-fork-k 3 --no-tool-schema-grammar"

exec "$HOME/ds1214/pico/ds41f-4xgx10-switchless/engine/server/service.sh" "$ACTION"
