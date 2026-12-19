#!/usr/bin/env bash
set -euo pipefail

# Sanitized Wave 5 Intelligence + Speed Launch Script for 4x NVIDIA DGX Spark (GB10, sm_121a)
# Copy fleet.conf.example -> ~/ds1214/fleet.conf and set DSGB10_LAN_IP to your rank-0 LAN address if exposing beyond localhost.

export FLEET="${FLEET:-$HOME/ds1214/fleet.conf}"
export DSGB10_ADDR="${DSGB10_ADDR:-127.0.0.1}"
export DSGB10_PORT="${DSGB10_PORT:-8888}"
export DSGB10_PROD=1
export DSGB10_KEY_FILE="${DSGB10_KEY_FILE:-$HOME/.ds1214_token}"
export DSGB10_BIN="${DSGB10_BIN:-$HOME/ds1214/bin/dsgb10_rank}"
export DSGB10_FRONT_BIN="${DSGB10_FRONT_BIN:-$HOME/ds1214/bin/dsfront}"
export MIN_AVAIL_GIB="${MIN_AVAIL_GIB:-98}"
export DSGB10_KEEP_GIB="${DSGB10_KEEP_GIB:-4}"

export DSGB10_STORE_RAM_GIB="${DSGB10_STORE_RAM_GIB:-4}"
export DSGB10_SESSION_MARGIN_GIB="${DSGB10_SESSION_MARGIN_GIB:-6.5}"
export DSGB10_STORE_MIN_AVAIL_GIB="${DSGB10_STORE_MIN_AVAIL_GIB:-6.0}"

# Reclaim Linux page cache across all 4 ranks before engine startup so Rank 0 keeps full MemFree
# and active prefix-cache session store headroom (+0.00 MiB swap under load).
if [ "${1:-start}" = "start" ] || [ "${1:-start}" = "restart" ]; then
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

# Wave 5 Intelligence + Speed Champion (commit ae61acc, 100% stock CUDA 13.0 nvcc CUBIT_OPT_ENABLE=0):
#   Stock DeepSeek-V4.1-Flash-1214 checkpoint weights on disk (552B MoE + 96 GiB Engram + 1214 Vision, 1M native ctx)
#   + Track A (Prefill Fidelity): Formally sound k_ub_chord (f2bf_ru + underflow-safe norms, closes finite-input
#     underflow counterexample with 0/32,768 diffs), optional FWHT-16/32 NVFP4 QK (DSGB10_PF_ATTN_HAD=1|2),
#     layer-balanced sparse indexer budgets (DSGB10_PF_IDX_TOPK_SCHED up to K=4096), surgical DSGB10_PF_FP8_LAYERS & DSGB10_PF_MOE_DET
#   + Track B (Decode Fidelity): Outlier-safe 2-cand MSE ue8m0 (DSGB10_FP4_MSE=1, mode 2=3-cand opt-in), Block-32 Walsh-Hadamard
#     decode MXFP4 (DSGB10_DEC_HADAMARD=1, 4.1-4.4x lower MSE, doubles exact texts 1/8->2/8 & cuts KL 0.0130->0.0128),
#     surgical DSGB10_DEC_FP8_LAYERS, MTP-confidence & structured-boundary exact 6/6 MoE (DSGB10_OEA_CONF_EXACT=1,
#     DSGB10_STRUCT_EXACT=1), GB10 24 MiB L2 persistence pinning (DSGB10_L2_PIN=1), opt-in EDT/min_p/contrastive (default OFF)
#   + Track C (Lossless Speed): Hardened DSGB10_CF_MLP_BATCH=1 + 226-TFLOPS k128 MXFP4 draft batch head + DSGB10_DRAFT_ASYNC_MH=1,
#     DSGB10_WIDE_PINGPONG=1, Zipfian S3-FIFO hot-RAM Engram (1536 MiB/rank), Peer-RAM KV spill tier (512 MiB, CRC32),
#     bit-exact lossless fp8x dense codec + EcoSpec/CopyRepoSeed hooks
#   + Track D (Native Rust dsfront): 1214 encoding 6,305/6,305 exact parity, premature-EOS empty-reply recovery,
#     hardened DSML parser, burst Radix prefix deduplication (--burst-dedup-ms 4), opt-in virtual models (-deepconf/-best3/-best4/-smart/-strict)
export DSGB10_ENGINE_ARGS="\
--max-ctx 1048576 --slots 224 --big-slots 1 \
--setenv DSGB10_BUDGET=1 --setenv DSGB10_DRAFT1=6 --setenv DSGB10_WIDE=896 \
--setenv DSGB10_DEC_FP4=15 --setenv DSGB10_DEC_FP4_SKIP=2 --setenv DSGB10_DEC_GATE=1 --setenv DSGB10_WIDE_FP4=0 \
--setenv DSGB10_FP4_MSE=1 --setenv DSGB10_DEC_HADAMARD=1 --setenv DSGB10_L2_PIN=1 \
--setenv DSGB10_OEA_CONF_EXACT=1 --setenv DSGB10_OEA_CONF_THRESH=0.75 --setenv DSGB10_STRUCT_EXACT=1 \
--setenv DSGB10_WIDE_THRESH=0.08 --setenv DSGB10_WIDE_COST=16.0,2.50,64.0,0.55,224,0.28,0.030 \
--setenv DSGB10_BATCH_PREFILL=1024,2 --setenv DSGB10_BATCH_PREFILL_WAIT_MS=14,8,45 --setenv DSGB10_BATCH_PREFILL_MINTOK=128 \
--draft-head4 --draft-markov8 --setenv DSGB10_HEAD4_C1=1 --setenv DSGB10_DRAFT_HEAD4_K128=1 --setenv DSGB10_DRAFT_ASYNC_MH=1 \
--setenv DSGB10_CF_MLP=$HOME/ds1214/cfmlp_1214_w1g.bin --setenv DSGB10_CF_ALPHA=1.0 --setenv DSGB10_CF_MLP_BATCH=1 \
--setenv DSGB10_GCOUPLE_CF=0.835,-0.044 --setenv DSGB10_GCOUPLE_CFB=1.0,0.0 --setenv DSGB10_CF_TAIL=0.355,0.473 \
--setenv DSGB10_CERT=2 --setenv DSGB10_WIDE_CERT=1 --setenv DSGB10_WIDE_MOE_BM=auto --setenv DSGB10_WIDE_SH=1 --setenv DSGB10_WIDE_AR=2 \
--setenv DSGB10_WIDE_PINGPONG=1 --setenv DSGB10_WIDE_PINGPONG_MIN=64 \
--setenv DSGB10_L2PF=d:d0=30,da=25,db=35,dh=25/c2:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wob,u2=wob,u3=wob,u4=sh2,w1=60,w2=30,w3=15,w3i=30,w4=35 \
--setenv DSGB10_PF_TUNE=hc,small,down --setenv DSGB10_PF_DP=1 --setenv DSGB10_PF_SH=1 \
--setenv DSGB10_PF_ATTN32=3 --setenv DSGB10_PF_WOA_FP8=1 --setenv DSGB10_PF_DENSE_FP4=12 --setenv DSGB10_PF_MOE_FP4=1 \
--setenv DSGB10_PF_MHC_PARTS=1 --setenv DSGB10_PF_MHC_R=16 \
--setenv DSGB10_PF_MOE_AT=10 --setenv DSGB10_PF_MOE_AT_BF16=1 --setenv DSGB10_PF_MOE_BF16RS=1 --setenv DSGB10_PF_RSB=16,8,8 \
--setenv DSGB10_PF_IDX_PRUNE=2 --setenv DSGB10_PF_AG_SPLIT=1 --setenv DSGB10_PF_AG_CHUNK=1048576 --setenv DSGB10_PF_AG_SLICES=2 --setenv DSGB10_PF_ZERO_ON_CONSUME=0 \
--setenv DSGB10_ENGRAM_PREFETCH=1 --setenv DSGB10_ENGRAM_S3FIFO=1 --setenv DSGB10_ENGRAM_HOT_MIB=1536 \
--setenv DSGB10_SPILL_PEER_RAM=1 --setenv DSGB10_SPILL_PEER_MIB=512 \
--setenv DSGB10_DRAFT_FP4=127 --setenv DSGB10_RING_DIRECT=3 --setenv DSGB10_RING_RSBAL=1 \
--setenv DSGB10_DRAFT_MAX=7 --setenv DSGB10_DRAFT_MAXB=7 --setenv DSGB10_DRAFT_WIDE_ND=64:5,176:4,224:3 --setenv DSGB10_DRAFT_DYN=2 \
--spec-gate ratio --spec-row-ms 15.05,18.10,21.30,24.30,27.40,29.60,31.50,34.10 \
--setenv DSGB10_THINK_EXACT=7 --setenv DSGB10_DSML_EXACT=1 --setenv DSGB10_THINK_EXACT_WIDE_MAXR=0 --setenv DSGB10_REUSE_EXACT=1 \
--setenv DSGB10_HEADG=2 --setenv DSGB10_HEAD_GEMM=1 \
--setenv DSGB10_WIDE_PIPE=4 --setenv DSGB10_WIDE_ATTN_PIPE=2 --setenv DSGB10_WIDE_PIPE_BLOCKS=12 \
--setenv DSGB10_WIDE_BF16RS=1 --setenv DSGB10_WIDE_WOA_FP8=1 --setenv DSGB10_WIDE_PIPE_MIN=32 --setenv DSGB10_WIDE_ATTN_PIPE_MIN=32 \
--setenv DSGB10_GSAMPLE=1 --setenv DSGB10_GCOUPLE=0.8 --setenv DSGB10_GATE_SEP=1 \
--setenv DSGB10_COPY=1 --setenv DSGB10_COPY_SELF=1 --setenv DSGB10_COPY_SAM=1 --setenv DSGB10_COPY_ROWS=64 --setenv DSGB10_COPY_SHARED=64 --setenv DSGB10_COPY_N0=31 --setenv DSGB10_COPY_RESET=1 --setenv DSGB10_COPY_MODE=1 --setenv DSGB10_COPY_MATCH=6 --setenv DSGB10_COPY_ENTER=10 --setenv DSGB10_COPY_SW=1 --setenv DSGB10_COPY_DELTA=1 \
--setenv DSGB10_EXACT_SOLO=136 --setenv DSGB10_NORM_EXACT=1 --setenv DSGB10_WIDE_EXACT=95 --setenv DSGB10_WIDE_EXACT_MT=2 --setenv DSGB10_END_EARLY=1 --setenv DSGB10_OEA=2,24,9 ${PICO_EXTRA:-}"

export DSGB10_FRONT_ARGS="--tokenizer $HOME/ds1214/tokenizer.json --model-name DeepSeek-V4.1-Flash-1214 --encoding 1214 --vision-addr 127.0.0.1:18951 --prediction --max-image-rows-in-flight 40000 --max-tokens 262144 --top-p 1.0 --thinking-reserve 16384 --thinking-reserve-min 2048 --burst-dedup-ms 4 --burst-min-prefix 256"

exec "$HOME/ds1214/pico/ds41f-4xgx10-switchless/engine/server/service.sh" "${1:-start}"
