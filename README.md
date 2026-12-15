# Project Obsidian Spark (`DeepSeek-V4.1-Flash-1214` on 4× NVIDIA GB10)

> **Private Wave 1 R&D Repository** *(codename until public release)*  
> **Target Model:** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) — **100% unmodified stock weights** (`552B` MoE + `96 GiB` 4-rank Engram + native `1214` Vision + official 4-head MTP drafter, `0` abliteration, `0` fine-tuning, `0` `1017` artifacts).  
> **Engine:** **Pico v2** (`ds41f-4xgx10-switchless`, bare-metal C++/CUDA `dsgb10_rank` built with **100% stock NVIDIA CUDA 13.0 `nvcc`**, `CUBIT_OPT_ENABLE=0` + Rust `dsfront` with `Encoding::V41_1214` & native Anthropic `/v1/messages`).  
> **Hardware:** 4× NVIDIA GB10 cluster (`2×` DGX Spark FE + `2×` HP ZGX Nano G1n AI Station, `512 GB` unified LPDDR5X @ `1,092 GB/s`, switchless 400G ConnectX-7 RoCEv2 ring `MTU 9000`, strictly uncapped `3003 MHz` GPU / `3900 MHz` P-cores, `sparktuner v0.3` zero-clock-cap hardened).

---

## Wave 1 Verified Headline Results (100% Stock `1214` Weights, Pure FP8/BF16 Decode)

| Metric | Wave 1 Verified Result | Notes |
|---|---:|---|
| **Weights Verification** | **`0` bad / `95,815` tensors** | `dsw_verify --threads 4` byte-for-byte verified across `rank0..3.dsw` (`72.38 GiB` each) + 8 Engram shards + 266 stock `1214` vision tensors |
| **Cold Boot** | **`22 s`** (`9.93 GB/s` load) | `0` restarts, isolated `~/ds1214/` + `ds1214-vision` sidecar |
| **KL Parity vs Pure Lossless Gold (`DEC_FP4=0, PF_DENSE_FP4=0, PF_MOE_FP4=1`)** | **`mean_prefix_kl = 0.000556`** (`7/8` exact, `6/8` `0.000000`, `8/8` 1st-tok exact, `mean_abs_lp_diff = 0.00146`) | Pure FP8/BF16 decode & dense attention; MoE-only MXFP4 prefill |
| **Tool Audit (`--thinking-both`, OpenAI + Anthropic `/v1/messages`)** | **`7 / 7 PASS` (`0` leaks)** | Includes `E_anthropic` `/v1/messages` + `16/16` `Encoding::V41_1214` anti-spoofing token-ID parity + bare `<｜DSML｜ invoke>` recovery (`54/54` Rust tests) |
| **Formal CUDA Invariants** | **`3 / 3` + `39,931,808 / 39,931,808`** | `wave12_invariants_test` (`10,000` trials, `0` mismatches) + `spec_batch_test` (`20,000` iters, `0` failed) |
| **OpenLLMs IQ v1 Tier 0 (`c=32`, `low`, `temp=1.0, top_p=1.0`)** | **`90.66 / 100` (`0/0/0/0/0` integrity)** | **`HumanEval-164 Rush`: `96.95%`** (`344s`) · **`BFCL-64`: `84.38%`** (`46s`, **`0` DSML leaks!**) |
| **`c=1` Five Workloads (`OFF / low / max` decode)** | **Code `137.9 / 138.3 / 103.9` · Prose `79.4 / 82.8 / 84.9` · Chat `96.0 / 95.9 / 103.8` · JSON `102.9 / 99.8 / 98.7` · Agentic `534.1 / 137.9 / 137.1` tok/s** | Pure FP8/BF16 decode (`DEC_FP4=0`, zero OEA, `DSGB10_COPY_SELF=1`) |
| **MAX SLO Concurrency (Thinking OFF, `<2.0s` p95 & `≥15/str`)** | **`c=120`: `1,841.3 tok/s`** (`15.34/str`, `dec 17.78`, **`0.995s` p95 TTFT**) | `7.5×` jump over Wave 1A (`c=16 → c=120`); `c=16`: `720.1`, `c=64`: `1,472.4`, `c=96`: `1,776.6` |
| **MAX SLO Concurrency (Thinking ON `low`, `temp=1.0`)** | **`c=32`: `515.2 tok/s`** (`16.10/str`, `0.56s` p95) · `c=64`: `865.1` (`13.52/str`, `0.83s`) · `c=120`: `1,116.9` (`1.57s`) | All depths `c=16..120` under `1.57s` p95 TTFT |
| **Cold Prefill (`16K → 1,001,026` tokens)** | **Peak `17,539.4 tok/s` @ `131K` (`7.75s`) · `17,132.5` @ `262K` (`15.88s`) · `14,104` @ `524K` (`38.58s`) · `10,488.9` @ `1M` (`95.44s`)** | **`3.28×` M5 Ultra `5,350 tok/s` peak** |
| **Warm Prefix-Cached TTFT** | **`211.1 ms` @ `131K`** (`99.45%` hit) · **`256.7 ms` @ `1M`** (`99.94%` hit: `1,000,448 / 1,001,028` tok!) | Full 1M native context window verified live |

---

## Wave 1 Engineering & Bug Fixes (`patches/wave1-ds1214-pico.patch`)
1. **Rust `Encoding::V41_1214` (`--encoding 1214`):** Full port of `1214`'s `_Prompt.special_spans` + `tokenize_prompt()` preventing user/tool control-token spoofing (`16/16` exact token-ID match vs official `1214` `encoding.py`).
2. **Native Anthropic `/v1/messages` + `StreamParser` Bare-Invoke Recovery:** Drop-in non-streaming & SSE `/v1/messages` endpoint plus recovery when `1214` omits the outer `<｜DSML｜ calls>` tag (`54/54` Rust unit tests passing, `7/7` `tool_audit --thinking-both`, `0/228` Tier-0 leaks).
3. **Batch-Prefill Cold-Restart Fix + State-Restore Guard (`engine/server/serve.cpp`):** Allowed existing sessions needing cold restart to pack through `kCmdBatchPrefill` (`c=120` p95 TTFT slashed `13.18s → 0.995s`, `13.2×`!) and hardened `kStRestoreEnd` against mid-batch RAM eviction.
4. **Self-Generated Dual-SAM Copy Drafting (`DSGB10_COPY_SELF=1`, `engine/server/copy.h`):** Deterministic per-slot self-output n-gram indexing across all 4 ranks (`0.0000` KL).
5. **Smoking-Gun Caught & Eliminated (`cubit_sass_opt.py` Pass 3B `gemv16.cu.o` Corruption):** Tier-0 `BFCL-64` caught silent `M >= 32` LM-head logit corruption (`15/64` garbled CJK/placeholder tokens -> `59.38%`) introduced by `cubit` Pass 3B (`BRA.U` K-loop compaction). Rebuilding cleanly with **100% stock NVIDIA CUDA 13.0 `nvcc` (`CUBIT_OPT_ENABLE=0`)** eliminated `100%` of corruption (`0/64` garbled, `BFCL-64` jumped `59.38% → 84.38%` with `0` leaks) while simultaneously *increasing* throughput across `c=1..120` (`1,813 → 1,841 tok/s`) and `131K` cold prefill (`16,672 → 17,539 tok/s`)!

## Next: Wave 2 (100% Lossless `0.0000` KL Speed Push)
- Recalibrate `--spec-row-ms` from stale `DEC_FP4=15` (`15.39..36.33`) to measured `DEC_FP4=0` FP8 curve (`18.43..38.46`)
- Unlock `DSGB10_DRAFT_MAXB=7` + `DSGB10_DRAFT_WIDE_ND=64:5,96:4` + `DSGB10_COPY_SHARED=64` (safe with `DSGB10_OEA` off) + `DSGB10_PF_FUSE_STRIPS=2`
- Train native `1214` `DSGB10_CF_MLP` (`cfmlp_1214.bin`) strictly from `1214`'s own `DSGB10_STEP_LOG` + A/B `DSGB10_GCOUPLE=0.7` vs `0.8`
- Replace software `quant_e4m3` in `common.cuh:rmsnorm_rows` with Blackwell hardware `e4m3x4_hw` + live FP8 `DSGB10_L2PF` budget sweep
- Full **OpenLLMs IQ v1 Tier 1** (`1,108` items) + **`ciru-ai/voxel-race`** 1080p60 video + canonical `openllms-card/v2` Retina Card
