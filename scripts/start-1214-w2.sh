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

if [ "${1:-start}" = "start" ] || [ "${1:-start}" = "restart" ]; then
  ssh -n -o BatchMode=yes ${DSGB10_RANK2_HOST:-rank2} "python3 - ~/ds1214/hf-official ~/ds1214/engram-src ~/ds1214/weights" \
    < "$HOME/ds1214/pico/ds41f-4xgx10-switchless/tools/evict_cache.py" >/dev/null 2>&1 || true
fi

# Wave 2 Post-Wave Ratchet Production Champion (commit b4778e0): 100% Unmodified Stock DeepSeek-V4.1-Flash-1214
# Stock NVIDIA CUDA 13.0 nvcc (CUBIT_OPT_ENABLE=0): 0 LOCAL (622/622), 0 hot STACK (221/221), 0 odd-UR LDGSTS, 0 TMA hazards, 0/0/0 compute-sanitizer
# + Branch A: 1-Pass Multi-Row Tensor-Core Overflow Engine (DSGB10_PF_IDX_PRUNE=2: 5.1-9.4x overflow speedup, 63,488/63,488 bit-exact),
#             4-CTA/SM zero-bank-conflict MoE down + discard.global.L2 (-1.68 GB/ch dead writebacks), early split agF overlap (DSGB10_PF_AG_SPLIT=1),
#             contiguous per-SM-pair prefill_attn -> 18,660 pk @ 262K, 17,072 (59.97s!) @ 1.024M, 16,800 @ 1.048M, 79.2 ms warm TTFT (12.93M eff t/s)
# + Branch B: 228/228 decode kernels 0 STACK / 0 LOCAL; woa4 +21%, wob4 +15%, wqb4 +10%, gate8 M=7..8 cliff fixed, fused cf_scan,
#             recency-aware flat open-addressed CopySam (586x faster feed: 57.17 -> 0.10 us/tok) -> c=1 Agentic 196.8 (205.7 pk), Code 180.1, JSON 175.2
# + Branch C: 90/90 wide kernels 0 STACK / 0 LOCAL; 8-warp sparse_attn (-33..36%), single-launch SMEM wide indexer (-25..51%),
#             DSGB10_THINK_EXACT_WIDE_MAXR=0 default fix (Branch E smoking gun), Bug #13 v3 zero-HoL big-slot scheduling (10.6x lower max ITL)
# + Branch D: Rust dsfront 73/73 tests (0 warnings, -37.6 KB), task-local pending queue (-99.9% mutex lock), strict 1-tok </think> budget_tokens (9/9 PASS)
# + Branch E: 29/29 wave2 + 25/25 wave1f + 94/94 wave1e + 61.3M spec_batch invariants, 0/0/0 sanitizer, 10,000/10,000 chaos swarm PASS, KL = 0.0165 (-16.5% vs W1G)
export DSGB10_ENGINE_ARGS="\
--max-ctx 1048576 --slots 224 --big-slots 1 \
--setenv DSGB10_BUDGET=1 --setenv DSGB10_DRAFT1=6 --setenv DSGB10_WIDE=640 \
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
--setenv DSGB10_DRAFT_MAX=7 --setenv DSGB10_DRAFT_MAXB=7 --setenv DSGB10_DRAFT_WIDE_ND=60:5,104:4,160:3,192:2 --setenv DSGB10_DRAFT_DYN=2 \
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
