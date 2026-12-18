#!/usr/bin/env bash
set -euo pipefail

export FLEET="$HOME/ds1214/fleet.conf"
export DSGB10_ADDR="127.0.0.1 ${DSGB10_LAN_IP:-127.0.0.1}"
export DSGB10_PORT=8888
export DSGB10_PROD=1
export DSGB10_KEY_FILE="${DSGB10_KEY_PATH:-$HOME/.ds1214_token}"
export DSGB10_BIN="$HOME/ds1214/bin/dsgb10_rank"
export DSGB10_FRONT_BIN="$HOME/ds1214/bin/dsfront"
export MIN_AVAIL_GIB=98
export DSGB10_KEEP_GIB=4

# Wave 3C memory hygiene & headroom-aware eviction defaults
export DSGB10_STORE_RAM_GIB="${DSGB10_STORE_RAM_GIB:-4}"
export DSGB10_SESSION_MARGIN_GIB="${DSGB10_SESSION_MARGIN_GIB:-6.5}"
export DSGB10_STORE_MIN_AVAIL_GIB="${DSGB10_STORE_MIN_AVAIL_GIB:-6.0}"

if [ "${1:-start}" = "start" ] || [ "${1:-start}" = "restart" ]; then
  EVICT_SCRIPT="$HOME/ds1214/pico/ds41f-4xgx10-switchless/tools/evict_cache.py"
  EVICT_PATHS="~/ds1214/hf-official ~/ds1214/engram-src ~/ds1214/weights ~/ds1214/engram ~/ds1214/spill"
  if [ -f "$EVICT_SCRIPT" ]; then
    python3 "$EVICT_SCRIPT" ~/ds1214/hf-official ~/ds1214/engram-src ~/ds1214/weights ~/ds1214/engram ~/ds1214/spill >/dev/null 2>&1 &
    for host in ${DSGB10_WORKER_HOSTS:-rank1 rank2 rank3}; do
      ssh -n -o BatchMode=yes -o ConnectTimeout=5 "$host" "python3 - $EVICT_PATHS" < "$EVICT_SCRIPT" >/dev/null 2>&1 &
    done
    wait || true
  fi
fi

# Wave 3 Post-Wave Ratchet Production Champion (commit 2bc497e): 100% Unmodified Stock DeepSeek-V4.1-Flash-1214
# Stock NVIDIA CUDA 13.0 nvcc (CUBIT_OPT_ENABLE=0): 0 LOCAL (634/634), 0 hot STACK (239/239), 0/2,846 odd-UR LDGSTS, 0 TMA hazards, 36/36 occupancy, 0/0/0 compute-sanitizer
# + Branch A: 128-row SMEM MXFP4 MoE up + reg-stationary BF16x8 down + adaptive AT=20 strips + L39 M=1 last-row fast path + compact CED a2a -> 19,113.9 pk @ 128K, 17,449.8 (59.91s!) @ 1.045M, 70.1 ms warm (14.91M eff t/s), 109.39 low decode @ 1M
# + Branch B: Zero-penalty WIDE=896 compact packing (k_step_in / k_sample<0> / BG=12 masked2d / zero-stack hc_post_pre_u2 / wide roofline BM=32 + L2 prefetch) -> c=160 OFF SLO (2,502.7, 0.632s p95), c=224 PEAK 2,702.5 (+127 vs W2), c=96 low T=1 SLO (1,466.8, +8 slots), c=128 low T=0 SLO (1,924.1, 2,136.0 pk)
# + Branch C: Headroom-aware session spill + POSIX_FADV_DONTNEED zero-bloat + all-rank evict_cache + standardized 4K-1M sweep + attn_p32 WAR SMEM fix + 36/36 occupancy reg-ceiling gate
# + Bugs #14 / #14B / #14C fixed & locked behind permanent GPU property tests (#7, #8, #9): k_step_in __syncthreads WAR, 48-SM PDL masked2d->sample deadlock, batch_start CED-promise invariant + NaN router clamp + k_moe_bucket/scatter OOB guard + fail-fast wait()
# + Verification: KL = 0.013008 (-21.3% vs W2 record!), 36/36 RULER (4K..1M), 36/36 JSON36, 7/7 tool_audit, 20/20 API, 10,000/10,000 chaos (0 fails, 0 restarts, +0.00 MiB swap, >=9.3 GiB free), 88.52/100 443-item Fast IQ (BBEH 79.13% record!)
export DSGB10_ENGINE_ARGS="\
--max-ctx 1048576 --slots 224 --big-slots 1 \
--setenv DSGB10_BUDGET=1 --setenv DSGB10_DRAFT1=6 --setenv DSGB10_WIDE=896 \
--setenv DSGB10_DEC_FP4=15 --setenv DSGB10_DEC_FP4_SKIP=2 --setenv DSGB10_DEC_GATE=1 --setenv DSGB10_WIDE_FP4=0 \
--setenv DSGB10_WIDE_THRESH=0.08 --setenv DSGB10_WIDE_COST=19,2.45,58,0.68,144,0.36,0.042 \
--setenv DSGB10_BATCH_PREFILL=1024,2 --setenv DSGB10_BATCH_PREFILL_WAIT_MS=14,8,45 --setenv DSGB10_BATCH_PREFILL_MINTOK=128 \
--draft-head4 --draft-markov8 --setenv DSGB10_HEAD4_C1=1 \
--setenv DSGB10_CF_MLP=${DSGB10_CF_MLP_PATH:-$HOME/ds1214/cfmlp_1214_w1g.bin} --setenv DSGB10_CF_ALPHA=1.0 --setenv DSGB10_CF_MLP_BATCH=0 \
--setenv DSGB10_GCOUPLE_CF=0.835,-0.044 --setenv DSGB10_GCOUPLE_CFB=1.0,0.0 --setenv DSGB10_CF_TAIL=0.355,0.473 \
--setenv DSGB10_CERT=2 --setenv DSGB10_WIDE_CERT=1 --setenv DSGB10_WIDE_MOE_BM=auto --setenv DSGB10_WIDE_SH=1 --setenv DSGB10_WIDE_AR=2 \
--setenv DSGB10_L2PF=d:d0=30,da=25,db=35,dh=25/c2:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wob,u2=wob,u3=wob,u4=sh2,w1=60,w2=30,w3=15,w3i=30,w4=35 \
--setenv DSGB10_PF_TUNE=hc,small,down --setenv DSGB10_PF_DP=1 --setenv DSGB10_PF_SH=1 \
--setenv DSGB10_PF_ATTN32=3 --setenv DSGB10_PF_WOA_FP8=1 --setenv DSGB10_PF_DENSE_FP4=12 --setenv DSGB10_PF_MOE_FP4=1 \
--setenv DSGB10_PF_MHC_PARTS=1 --setenv DSGB10_PF_MHC_R=16 \
--setenv DSGB10_PF_MOE_AT=10 --setenv DSGB10_PF_MOE_AT_BF16=1 --setenv DSGB10_PF_MOE_BF16RS=1 --setenv DSGB10_PF_RSB=16,8,8 \
--setenv DSGB10_PF_IDX_PRUNE=2 --setenv DSGB10_PF_AG_SPLIT=1 --setenv DSGB10_PF_AG_CHUNK=1048576 --setenv DSGB10_PF_ZERO_ON_CONSUME=0 \
--setenv DSGB10_ENGRAM_PREFETCH=1 \
--setenv DSGB10_DRAFT_FP4=127 --setenv DSGB10_RING_DIRECT=3 --setenv DSGB10_RING_RSBAL=1 \
--setenv DSGB10_DRAFT_MAX=7 --setenv DSGB10_DRAFT_MAXB=7 --setenv DSGB10_DRAFT_WIDE_ND=64:5,128:4,224:3 --setenv DSGB10_DRAFT_DYN=2 \
--spec-gate ratio --spec-row-ms 15.05,18.10,21.30,24.30,27.40,29.60,31.50,34.10 \
--setenv DSGB10_THINK_EXACT=7 --setenv DSGB10_DSML_EXACT=1 --setenv DSGB10_THINK_EXACT_WIDE_MAXR=0 --setenv DSGB10_REUSE_EXACT=1 \
--setenv DSGB10_HEADG=2 --setenv DSGB10_HEAD_GEMM=1 \
--setenv DSGB10_WIDE_PIPE=4 --setenv DSGB10_WIDE_ATTN_PIPE=2 --setenv DSGB10_WIDE_PIPE_BLOCKS=12 \
--setenv DSGB10_WIDE_BF16RS=1 --setenv DSGB10_WIDE_WOA_FP8=1 --setenv DSGB10_WIDE_PIPE_MIN=32 --setenv DSGB10_WIDE_ATTN_PIPE_MIN=32 \
--setenv DSGB10_GSAMPLE=1 --setenv DSGB10_GCOUPLE=0.8 --setenv DSGB10_GATE_SEP=1 \
--setenv DSGB10_COPY=1 --setenv DSGB10_COPY_SELF=1 --setenv DSGB10_COPY_SAM=1 --setenv DSGB10_COPY_ROWS=64 --setenv DSGB10_COPY_SHARED=64 --setenv DSGB10_COPY_N0=31 --setenv DSGB10_COPY_RESET=1 --setenv DSGB10_COPY_MODE=1 --setenv DSGB10_COPY_MATCH=6 --setenv DSGB10_COPY_ENTER=10 --setenv DSGB10_COPY_SW=1 --setenv DSGB10_COPY_DELTA=1 \
--setenv DSGB10_EXACT_SOLO=136 --setenv DSGB10_NORM_EXACT=1 --setenv DSGB10_WIDE_EXACT=95 --setenv DSGB10_WIDE_EXACT_MT=2 --setenv DSGB10_END_EARLY=1 --setenv DSGB10_OEA=2,24,9 ${PICO_EXTRA:-}"

export DSGB10_FRONT_ARGS="--tokenizer $HOME/ds1214/tokenizer.json --model-name DeepSeek-V4.1-Flash-1214 --encoding 1214 --vision-addr 127.0.0.1:18951 --prediction --max-image-rows-in-flight 40000 --max-tokens 262144 --top-p 1.0 --thinking-reserve 16384 --thinking-reserve-min 2048"

exec "$HOME/ds1214/pico/ds41f-4xgx10-switchless/engine/server/service.sh" "${1:-start}"
