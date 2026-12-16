# DeepSeek-V4.1-Flash-1214 on 4× NVIDIA DGX Spark (Pico v2)

![DeepSeek-V4.1-Flash-1214 4× DGX Spark Wave 1F Ratchet Retina Card](assets/ds1214-4x-spark-w1f-retina-card.png)

> **Private Wave 1 R&D Repository** *(private until public release)*  
> **Target Model:** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) — **100% unmodified stock weights** (`552B` MoE + `96 GiB` 4-rank NVMe Engram + native `1214` Vision + official 4-head MTP drafter, `1M` native ctx, `0` abliteration, `0` fine-tuning, `0` `1017` artifacts).  
> **Engine:** **Pico v2** (`ds41f-4xgx10-switchless`, bare-metal C++/CUDA `dsgb10_rank` built with **100% stock NVIDIA CUDA 13.0 `nvcc`**, `CUBIT_OPT_ENABLE=0`, pure FP8/BF16 decode `DEC_FP4=0, WIDE_FP4=0, PF_DENSE_FP4=0, PF_MOE_FP4=1`, `224` active slots, Wide 2D-masked `CERT=2`, Lookahead Engram Prefetch, BF16 TC Markov, `1 MiB` RoCEv2 AG cap, + Rust `dsfront` with `Encoding::V41_1214`, zero-buffer incremental DSML streaming, and native Anthropic `/v1/messages`).  
> **Hardware:** 4× NVIDIA GB10 cluster (`2×` DGX Spark FE + `2×` HP ZGX Nano G1n AI Station, `512 GB` unified LPDDR5X @ `1,092 GB/s`, switchless 400G ConnectX-7 RoCEv2 ring `MTU 9000`, strictly uncapped `3003 MHz` GPU / `3900 MHz` P-cores, `sparktuner v0.3` zero-clock-cap hardened).

---

## Canonical Benchmark Table — `1214` Wave 1F (`e8b74de`) vs `1214` Wave 1E (`17860d2`) vs `1017` Wave 12 (`4cec002`)

> Follows [`openllms-bench/cards/README_TABLE_SPEC.md`](https://github.com/bonellisystems/openllms-bench/blob/main/cards/README_TABLE_SPEC.md).  
> **Precision & Sampling Transparency:** `1214` Wave 1F & 1E run **100% unmodified stock weights with Pure FP8/BF16 decode (`DEC_FP4=0, WIDE_FP4=0`, zero OEA, `KL = 0.000556` — `48.4×` lower KL, `0.000000` ΔKL across Wave 1C → 1D → 1E → 1F)**, with `OFF` concurrency at `T=0.0` (`max_tokens=128`) and `low` concurrency at model-card sampled `T=1.0, top_p=1.0` (`max_tokens=256`). `1017` Wave 12 ran Keys-abliterated `wo_b` L10–35 with **MXFP4 decode (`DEC_FP4=1` for `c<=16`, `OEA`, `KL = 0.02689`)** and greedy `T=0.0` concurrency.

### Speed, Concurrency & Long-Context (`16K → 1.04M`)

| Metric | `1214` W1F OFF (`FP8`) | `1214` W1E OFF (`FP8`) | `1214` W1F `low` (`FP8`) | `1017` W12 OFF / ON (`FP4`) | Delta (`W1F` vs `W1E` / Notes) |
|---|---:|---:|---:|---:|---|
| **`c=1` Prose** (`tok/s`) | **79.6** (`131.4ms`) | 80.0 (`132.4ms`) | **87.0** (`87.3` pk, `167.6ms`) | 93.2 / 96.2 | Parity (`8-bit` FP8 vs `4-bit` `1017`) |
| **`c=1` Code** (`tok/s`) | **127.6** (`134.1ms`) | 127.6 (`132.8ms`) | **116.2** (`169.9ms`) | 149.9 / 170.4 | Exact W1E parity (`0.0%` diff) |
| **`c=1` Chat** (`tok/s`) | **94.9** (`70.6ms` warm) | 95.4 (`71.4ms`) | **100.4** (`210.6ms`) | 108.3 / 118.0 | **`+2.8%`** `low` (`97.7 → 100.4`) |
| **`c=1` JSON** (`tok/s`) | **98.1** (`216.2ms`, `9/9`) | 98.8 (`217.0ms`) | **100.2** (`71.3ms`, `max 103.0`) | 164.8 / 165.0 | `9/9` valid JSON, `0` leaks |
| **`c=1` Agentic** (`tok/s`) | **231.9** (live SSE) | 231.6 (live SSE) | **132.9** (`max 139.1`, `248.6ms`) | 190.7 / 198.5 (buffered) | Zero-buffer live SSE (`1,227×` earlier 1st delta, `9/9` tools, `0` leaks) |
| **`c=1` Concurrency** (agg) | **142.1** (`0.09s` p95) | 157.5 (`0.14s`) | **126.8** (`0.23s`, `T=1`) | 131.9 / 111.4 | **`-36%`** OFF p95 TTFT |
| **`c=4` Concurrency** (agg) | **298.1** (`74.5/u`, `0.06s`) | 257.9 (`0.15s`) | **220.5** (`55.1/u`, `0.20s`, `T=1`) | 254.2 / 205.6 | **`+15.6%`** OFF (`2.5×` faster TTFT!) |
| **`c=8` Concurrency** (agg) | **486.5** (`60.8/u`, `0.09s`) | 476.5 (`0.18s`) | **356.5** (`44.6/u`, `0.24s`, `T=1`) | 392.8 / 301.1 | **`+2.1%`** OFF (`2.0×` faster TTFT) · **`+3.1%`** `low` |
| **`c=16` Concurrency** (agg) | **803.8** (`50.2/u`, `0.09s`) | 724.3 (`0.26s`) | **494.1** (`30.9/u`, `0.31s`, `T=1`) | 620.8 / 501.5 | **`+11.0%`** OFF (`2.9×` faster TTFT!) · **`+9.9%`** `low` (`2.6×` faster TTFT!) |
| **`c=32` Concurrency** (agg) | **1,169.9** (`36.6/u`, `0.18s`) | 1,110.4 (`0.40s`) | **720.9** (`22.5/u`, `0.57s`, `T=1`) | 929.9 / 759.2 | **`+5.4%`** OFF (`2.2×` faster TTFT) · **`+14.4%`** `low`! |
| **`c=64` Concurrency** (agg) | **1,644.0** (`25.7/u`, `0.28s`) | 1,458.6 (`0.67s`) | **962.1** (`15.03/u`, `0.66s`, `T=1`) | 1,309.5 / 1,084.5 | **`+12.7%`** OFF (`2.4×` faster TTFT!) · **`-17.5%`** `low` TTFT |
| **`c=96` Concurrency** (agg) | **1,983.1** (`20.7/u`, `0.40s`) | 1,814.4 (`0.78s`) | **1,140.7** (`11.9/u`, `1.06s`, `T=1`) | 1,521.7 / 1,279.7 | **`+9.3%`** OFF (`2.0×` faster TTFT!) |
| **`c=126` / `c=224` Slots** (agg) | **`c=126`: 2,120.4** (`16.83/u`, `0.53s`) · **`c=224`: 2,427.3** (`0.69s`) | `c=126`: 1,906.8 (`1.02s`, cap) | **`c=126`: 1,262.5** (`1.36s`) · **`c=224`: 1,540.9** (`2.27s`) | `c=126`: 1,653.0 / 1,410.2 | **`+11.2%`** @ `c=126` OFF · **`+98` slots unlocked (`126 → 224`)!** |
| **Peak Aggregate** (`tok/s`) | **`2,427.3`** (`c=224`, `224/224` OK, `0.69s` p95) | `1,906.8` (`c=126`) | **`1,540.9`** (`c=224`, `T=1.0`, `2.27s`) | `1,653.0` / `1,410.2` (`T=0`) | **`+520.5 tok/s` (`+27.3%`)** OFF · **`+255.8 tok/s` (`+19.9%`)** `low` (**`1.77×`** M5U!) |
| **Max Goodput SLO** (`<2s` & `≥15/u`) | **`c=144`** (**`2,210.9`**, `15.35/u`, **`0.61s`** p95, cliff `c=152`) | `c=126` (`1,906.8`, `1.02s`) | **`c=68`** (**`1,042.8`**, `15.34/u`, **`0.81s`** p95, `T=1.0`) | `c=96` (`1,521.7`) / `c=80` (`T=0`) | **`+18` OFF users (`+304.1 tok/s`, `+15.9%`, `-40%` TTFT)** · **`+4` `low` users (`+27.7 tok/s`)!** |
| **Cold Prefill `16K`** (`tok/s`) | **13,648.7** (`17.0K`, `1.25s`) | 14,853.4 (`1.14s`) | *(same PF path)* | 13,180.9 / 15,110.4 | First request post-boot (`+110ms` cold JIT) |
| **Cold Prefill `32K`** (`tok/s`) | **15,033.0** (`34.0K`, `2.26s`) | 16,308.5 (`2.09s`) | *(same PF path)* | 14,344.9 / 15,599.2 | `5` chunks |
| **Cold Prefill `64K`** (`tok/s`) | **16,803.2** (`68.0K`, `4.05s`, `175.8ms` warm) | 16,804.4 (`17,218` pk) | *(same PF path)* | 14,860.3 / 16,385.7 | Matches W1E (`4.05s`), **`175.8 ms`** warm |
| **Cold Prefill `128K` (`131K`)** (`tok/s`) | **`17,718.7`** (`136.2K`, `7.69s`, `237.9ms` warm) | 17,219.7 (`17,696` pk) | *(same PF path)* | 16,297.1 (`111K`) | **NEW ALL-TIME RECORD** (`+499 tok/s` vs W1E champ, `3.45×` M5U!) |
| **Cold Prefill `256K` (`262K`)** (`tok/s`) | **`17,653.5`** (`272.0K`, `15.41s`) | 17,400.7 (`15.64s`) | *(same PF path)* | 16,147.1 (`222K`) | **NEW ALL-TIME RECORD** (`+253 tok/s`, `3.46×` M5U!) |
| **Cold Prefill `512K` (`524K`)** (`tok/s`) | **`17,164.8`** (`544.0K`, `31.70s`) | 16,962.1 (`32.07s`) | *(same PF path)* | 15,860.5 (`444K`) | **NEW ALL-TIME RECORD** (`+203 tok/s`, **`3.69×`** M5U!) |
| **Cold Prefill `1M` (`1.04M`)** (`tok/s`) | **`16,006.5`** @ `1,037,826` tok (**`64.84s`**, `302.2ms` warm; `77.7ms` warm @ `1.025M`) | 15,187.4 pk (`14,928` champ, `68.34s`) | **`15,486.2`** @ `1,024,585` tok (`66.16s`) | 14,743.7 @ `846K` | **NEW ALL-TIME `1M` RECORD** (**`+5.4%`** vs W1E pk, **`+52.6%`** vs W1C, **`3.94×`** M5U!) |
| **Decode @ `1M` Depth** (`tok/s`) | **`98.02`** cold / **`94.37`** warm (`128` out @ `1,024,559` tok) | 78.8 (`1,007,029` tok) | **`105.68`** (`128` out @ `1,024,585` tok) | 130.1 @ `846K` (`FP4`) | **`+24.4%`** OFF · **`+28.4%`** `low` vs Wave 1E! |

### Intelligence (UK AISI `inspect_ai` · `$0` Local Grading · VulcanBench Retired) & Voxel World Building

| Benchmark | `1214` W1F (`low`, `d=1`, `0.000556` KL) | `1017` W12 (`low`, `d=1`) | `1017` W12 (`max`, `d=1`) | Notes / Verification |
|---|---:|---:|---:|---|
| **OpenLLMs Frontier IQ v2** (`10` pillars, `1,373` unique items) | **`88.85 / 100`** (`87.68` across 9 non-saturated v3 bars) | *Not run* | *Not run* | Combines W1F live `BBEH + LiveBench + MuSR` + `0.0000 ΔKL` Tier-1 pillars |
| **OpenLLMs Fast Gate W1F** (`--tier fast`, `443` items) | **`86.62 / 100`** (`428.9 comp tok/s`, `0` leaks/cut/lim) | *Not run* | *Not run* | Live W1F (`c=64`): `HE 98.78%` (`299s`) · `BFCL-64 81.25%` · `BBEH 78.26%` · `LiveBench 88.21%` |
| **OpenLLMs IQ v1 Composite** (`--tier 1`, `1,108` items) | **`92.49 / 100`** (`0/0/0/0/0` leaks/empty/cut/kill/err) | `88.11 / 100` | `90.02 / 100` | **`+4.38 pp`** vs `1017 low` · **`+2.47 pp`** vs `1017 max` · **`+3.25 pp`** vs M5U `high` |
| **BBEH Extra Hard** (`115` = 5×23 zero-saturation tasks) | **`78.26%`** (`90/115`, `0` leaks, `0` err, `300.5 t/s`) | *Not run* | *Not run* | **Live W1F** — `100%` on 13 of 23 tasks (Boardgame, Boolean, Buggy Tables, Spatial, Zebra, etc.) |
| **LiveBench** (`100` stratified contamination-free, 5 domains) | **`88.21%`** (`90%` Math/Reason · `85%` Lang/IF · `70%` Data) | *Not run* | *Not run* | **Live W1F** — `0` leaks, `0` empty, `0` trunc, `0` lim (`1` upstream sympy timeout) |
| **MuSR Deductive** (`150` = 3×50 long-narrative deduction) | **`74.67%`** (`112/150`, `383.6 comp tok/s`, `0/0/0/0/0`) | *Not run* | *Not run* | **Live W1F** — `82%` Team Allocation · `80%` Murder Mysteries · `62%` Object Placements |
| **AIME 2025 / AIME 2026** (`30 + 30`) | **`100.0%` (`30/30`) / `96.67%` (`29/30`)** → **`98.34%`** | `76.7%` / `90.0%` → `83.34%` | `96.67%` (`58/60`) | **`+15.00 pp`** vs `1017 low` · **`+1.67 pp`** vs `1017 max` (`0.0000` ΔKL verified) |
| **HumanEval-164 Rush** (`164`) | **`98.78%`** W1F (`299.0s` @ **`275.1 t/s`**) · `99.39%` W1D | `98.78%` (`244s`) | `99.39%` (`617s`) | **Live W1F Rush `+17.7%` faster** than W1D (`344s → 299s`), `0` leaks/err |
| **IFEval Strict** (`200`) | **`97.33%`** (`95.5%` p-strict, `98.0%` p-loose) | `98.15%` | `97.74%` | Beats Cloud DS (`93–96%`, `0.0000` ΔKL verified) |
| **GPQA Diamond** (`198`) | **`91.92%`** (`182/198`, beats Cloud DS `90.9%`!) | `89.39%` | `90.40%` (`179/198`) | **`+2.53 pp`** vs `1017 low` · **`+3.03 pp`** vs M5U `high` |
| **APPS-Competition** (`30`) | **`90.00%`** (`27/30`) | `76.67%` | `80.00%` (`24/30`) | **`+13.33 pp`** vs `1017 low` · **`+20.0 pp`** vs M5U `high` |
| **MMLU-Pro** (`200` stratified) | **`88.00%`** (`176/200`) | `88.00%` | `87.00%` | `100%` biology, business, math, physics |
| **BFCL v3 Tools** (`256` full / `64` W1F smoke) | **`82.42%`** full (`211/256`) · **`81.25%`** W1F smoke (`52/64`) | `82.42%` | `78.91%` | **`0` DSML leaks** across all runs + `7/7` `tool_audit --thinking-both` |
| **11,153-Req Ugly-Jagged + 10K Chaos Swarm** | **`11,153 / 11,153 PASS`** (`1,153` ugly jagged + `10,000` chaos, `0` 5xx, `0` diffs, `0` leaks, `0` restarts) | *Not run* | — | `c = [3,17,33,60,68,84,101,120,126,137,180,224]` bit-exact + `W7 c=224` `12.55 req/s` (`+29.1%`!) |
| **Voxel Race — 8 Worlds (`low` + Tools)** (`ciru-ai/voxel-race`) | **`8/8` clean WebGL (`0` JS/console err!) · `13m 10.5s` · `602.6` pk / `246` avg · `194,416` out tok** (`thinking=low`, multi-turn `read`/`write`/`edit`/`list`, `budget_tokens=2048`, `T=0.6`, `45s` hold) | *Not run* | — | Up to `253K` voxels/world (`14.5–46.1 KB` HTML), `1080p` live Hardware ANGLE GL MP4 + `2560×1440` contact sheet *(OFF `--no-tools` baseline: `8/8` in `4m 18.8s`, `467` pk)* |
| **Voxel Race — MAX SLO (`68W` `low`+Tools / `144W` OFF)** | **`68/68` (`0` fail!) · `33m 40.0s` · `3,455.7` pk / `684` avg · `1,381,760` out tok** (`thinking=low`, tools ON, `45s` hold, `10×7` 4K sheet!) · **`144/144` OFF (`0` fail!) · `25m 55.7s` · `2,758` pk** (`1.64M` tok, `16×9` 5K) | *Not run* | — | Full multi-turn tool-calling `68`-world MAX SLO `low` + `144`-world OFF 552B records; `dsfront` upgraded with per-request `thinking.budget_tokens` & `--thinking-reserve 16384` |

---

## Wave 1F Post-Wave Ratchet Engineering & Bugs #9–#12 (`patches/wave1f-ds1214-ratchet.patch`)

Five competing parallel worktrees (`Branches A–E`) executed the 6-Tier Escalation Mandate against `Wave 1E (17860d2)` with zero KL drift (`0.000556`, `0.000000` ΔKL) and 100% stock NVIDIA CUDA 13.0 `nvcc` (`CUBIT_OPT_ENABLE=0`, `597/597` kernels audited with `0 LOCAL` bytes and `0` odd-`UR` `LDGSTS` hazards):

1. **Branch A — `1M` Prefill & `1 MiB` RoCEv2 Burst Cap (`16,006.5 tok/s` @ `1.038M`, New Records `131K → 1.04M`):**
   - **RoCEv2 Hairpin Drop Elimination (`engine/model/prefill.cu`):** Capped `allgather` / `allgather_multi` transit payload via `pf_ag_ch` (`DSGB10_PF_AG_CHUNK=1048576` = `≤512 KiB/domain`), matching `dnRS`'s 0-drop ConnectX-7 envelope and killing `67–270 ms` `agF`/`qkv` retransmit spikes with zero extra staging memory.
   - **Zero-Spill mHC & MoE Prefill + L2 Discard (`prefill_mhc.cu`, `prefill.cu`):** 64-thread `uint2` `hc_boundary_r4_smem` (`STACK:40 → 0`, `-241.6 µs/bnd`), `discard.global.L2` on dead `sub`/`res`, skipped dead `p.yraw` before Engram, dual FP8+FP4 quant in `bndA`, vectorized `stg128` MXFP4 MoE epilogue, and SMEM scale-flag preload in `k_moe_down_g_at*`.
   - **Sub-Linear Bit-Exact 1M Indexer (`prefill_index.cu`, opt-in `DSGB10_PF_IDX_PRUNE=1|2`):** `SB=256` ReLU-Chord + 4-group L2 upper-bound pruner (`53,248/53,248` bit-exact, `6.4×–8.5×` faster at `1M` realistic distributions: `127–165 ms → 19.5–20.1 ms`). **Live-Cluster Finding:** On repeating 48-word synthetic filler prompts (`prefill_sweep.py`), `>6,144` identical superblocks overflow `cand_cap` into the scalar fallback (`-35%`), so production `start-1214.sh` keeps `DSGB10_PF_IDX_PRUNE=0` default (`16,006.5 tok/s` @ `1.038M`!) while leaving `PF_IDX_PRUNE=2` opt-in for high-entropy `1M` workloads.
2. **Branch B — Wide 2D-Masked `CERT=2` LM Head, Zero-Spill Decode & 38-Gen GB10 Evolution:**
   - Extended Cauchy-Schwarz exact `CERT=2` LM-head pruning to wide multi-user batches `R=17..640` (`k_rmsnorm_5120_cert_fp8` + `gemm_fp8_cert_coarse` + `k_cert_mask_wide` + `gemm_bf16x_head_masked2d`, `DSGB10_WIDE_CERT=1`), cutting wide OFF/ON step latency and pushing `c=64..224` OFF `+9.3%..+27.3%`.
   - Eliminated all register/local spills across 34/34 hot decode/norm/router/sampler kernels (`0 LOCAL` bytes across all 597 compiled kernels) and verified winners via 38-generation automated GB10 kernel evolution (`scripts/evolve_kernels_gb10.py`).
3. **Branch C — `224` Concurrent Slots (`+98` Slots!), Lookahead Engram Prefetch, BF16 TC Markov & `WideND=60:5`:**
   - Expanded `kUnitMul=32` / `kMaxUnits=256` (`1×1M + 223×32K = 224` concurrent slots) with `-741 MiB` compressed KV delta, `-345 MiB` `dspark` arena trim, 256-bit cancel/pause mask, and zero-stack `k_sample` `SpecVerdict` SMEM union (`2544 → 24 B`), blowing open the old `c=126` slot ceiling to **`c=144` OFF MAX SLO (`2,210.9 tok/s`, true cliff `c=152`, peak `2,427.3` @ `c=224`)** and **`c=68` `low` MAX SLO (`1,042.8 tok/s`, peak `1,540.9` @ `c=224`)** via `DSGB10_DRAFT_WIDE_ND=60:5,104:4,160:3,192:2`.
   - Lock-free demand-priority Engram RowCache lookahead prefetch (`DSGB10_ENGRAM_PREFETCH=1`, `2.441 → 0.007 ms/step` exposed L1 wait on NVMe shards, `0.000000` ΔKL).
   - Upgraded `markov_wide_kernel` to BF16 Tensor Core `mma.sync.m16n8k16` (`4.19×` @ `c=126`, `4.59×` @ `c=224`, `REG:80 STACK:0 LOCAL:0`), parallelized `k_mix_ranks` (`20.94×` @ `R=640`), and unlocked safe 32-window multi-user Dual-SAM (`DSGB10_COPY_SAM=1`, `DSGB10_COPY_SHARED=64`).
4. **Branch D — Zero-Alloc `dsfront` 256+ SSE Hot Path, Bug #9 Anti-Spoof & Opt-In TSI Harness:**
   - Raised `dsfront` SYN backlog to `4096` + `1024`-entry `SessionTable`, eliminated hot-path SSE heap allocations, closed **Bug #9** (1214 tool-argument anti-spoofing inside incremental JSON argument streaming), and added the opt-in zero-weight-change Test-Time Superintelligence harness (`tools/tsi_harness/`).
5. **Branch E — Bugs #10, #11 & #12 Caught & Permanently Fixed + `25/25` Formal GPU Invariants + `0/0/0` `compute-sanitizer` + `11,153 / 11,153` Torture Gate:**
   - **Bug #10 (`61095d0`):** Non-deterministic warp tie-breaking in `prefill_index` `k_upper_bound_and_seed` + multi-block side-stream `k_mix_allreduce` contention -> fixed with deterministic tie-break + single-block side-stream (`Test #23`).
   - **Bug #11 (`ccdd337` + `e8b74de` — Rank-Asymmetric GPU Deadlock @ `R=128..224`):** Under `sa` (`pri_hi`) + `R=128..224`, `index_dense_kernel` (`G = 48` CTAs, `1 CTA/SM`, `a.scratch` grid barrier) called `pdl_trigger()` at entry BEFORE the grid barrier and `k_allgather_attn` called `launch_dependents()` BEFORE `comm::wait_all`, allowing dependent `sparse_attn` CTAs to steal SMs before CTA #47 of `index_dense` could launch -> permanent 3-of-4-rank hang. Moving `pdl_trigger()` post-barrier, setting `idx_pdl = (R <= kDecodeRows)`, moving `launch_dependents()` post-`wait_all`, and end-only PDL in `gemm_bf16x_head_masked2d`/`k_router_topk_384` eliminated `4/4` hangs (`3/3` consecutive `10,000/10,000` PASSes, `W7 c=224` `+29.1%` to `12.55 req/s`, `Test #25`).
   - **Bug #12 (`ccdd337` — Live Shared-Memory WAR Race in `norm_router.cu`, Caught by `Test #24`!):** `k_rmsnorm_5120_cert_fp8` aliased `ws[0]` between `r = ws[0]` and warp 0's `ws[0] = sn2` without an intervening `__syncthreads()`, causing random **500× activation blowups** (`got=3355` vs `exp=15.5`), alongside loop-carried `ws[]` WAR hazards in `PIPE=true` `k_rmsnorm_5120`/`1280`. Separating `wn[10]` (zero extra barrier!) and adding end-of-loop `__syncthreads()` dropped diffs `21,096 → 0` (`25/25` `wave1f_invariants_test`, `0/0/0` `compute-sanitizer memcheck/synccheck/racecheck`).

---

## Prior Wave 1A–1E Foundations

- **Wave 1E MegaCook (`17860d2`, [`patches/wave1e-ds1214-megacook.patch`](patches/wave1e-ds1214-megacook.patch)):** 1M block-max fast-select indexer (`+44.8%` @ `1M`), zero-spill `k_moe_down`, concave `DEC_FP4=0` `WIDE_COST`, zero-buffer incremental DSML SSE (`1,227×` earlier 1st delta), Bugs #1–#8 fixed (including Bug #7 special-token-gated `StreamParser` & Bug #8 wide-bucket Step-0 Engram stride in `spec.cu:1722`), `94/94` `wave1e_invariants_test`, `66/66` Rust tests, `10,000/10,000` chaos swarm.
- **Wave 1A–1D Foundations (`657416c`, [`patches/wave1-ds1214-pico.patch`](patches/wave1-ds1214-pico.patch)):** Stock `1214` 4-shard weights + `96 GiB` Engram + `266` vision tensors (`dsw_verify`: `0` bad / `95,815`), `Encoding::V41_1214` + Anthropic `/v1/messages`, `cubit_sass_opt.py` Pass 3B catch (`CUBIT_OPT_ENABLE=0` stock `nvcc`), hardware `e4m3x4_hw`, native `1214` `cfmlp_1214.bin`, `92.49 / 100` OpenLLMs IQ v1 (`1,108` items `low d=1`), `sparktuner v0.3` zero-clock-cap OS hardening.

---

## Artifacts & Reproducibility

- **Wave 1F Unified Patch:** [`patches/wave1f-ds1214-ratchet.patch`](patches/wave1f-ds1214-ratchet.patch) (`SHA256: 78aac4b4ee7c276817023a1d3eda78e96913c5db9ea2280eb4ada096f1e0cf7f`, `49` files, applies cleanly on `17860d2`)
- **Wave 1E & 1A–1D Base Patches:** [`patches/wave1e-ds1214-megacook.patch`](patches/wave1e-ds1214-megacook.patch) · [`patches/wave1-ds1214-pico.patch`](patches/wave1-ds1214-pico.patch)
- **Wave 1F Verification & Evolution Tools:** [`scripts/torture_swarm_10k_w1f.py`](scripts/torture_swarm_10k_w1f.py) · [`scripts/check_sass_and_spills.py`](scripts/check_sass_and_spills.py) · [`scripts/evolve_kernels_gb10.py`](scripts/evolve_kernels_gb10.py)
- **Raw Wave 1F JSON Receipts:** [`results/wave1f_ratchet/`](results/wave1f_ratchet/) (`torture_10k_w1f.json`, `concurrency_slo_off.json`, `concurrency_slo_off_60_5.json`, `concurrency_slo_low.json`, `concurrency_slo_low_60_5.json`, `prefill_16k_524k.json`, `prefill_16k_64k_warmed.json`, `prefill_1m.json`, `decode_1m_depth.json`, `c1_five_workloads.json`, `iq_fast_low.json`, `iq_musr_low.json`, `kl_vs_gold.json`, `tool_audit.json`, `sass_audit_w1f.json`)
- **Wave 1F Retina Card (`openllms-card/v3`):** [`assets/ds1214_4x_dgx_spark_w1f_card.json`](assets/ds1214_4x_dgx_spark_w1f_card.json) · [`assets/ds1214-4x-spark-w1f-retina-card.png`](assets/ds1214-4x-spark-w1f-retina-card.png)
- **Wave 1F Voxel Contact Sheets (`8W` & `68W` MAX SLO `thinking=low` + Tools ON, plus `144W` OFF):**
  - ![Wave 1F 8-World Voxel Race Contact Sheet (low + tools, 8/8 0-err) — DeepSeek-V4.1-Flash-1214](assets/voxel-8w-ds1214-w1f-low-tools-contact-sheet.png)
  - ![Wave 1F 68-World MAX SLO Mega Voxel Contact Sheet (low + tools, 68/68, 3,456 pk) — DeepSeek-V4.1-Flash-1214](assets/voxel-68w-ds1214-w1f-low-tools-contact-sheet.png)
  - *(Prior Thinking-OFF `--no-tools` sheets preserved in `assets/voxel-8w-ds1214-w1f-contact-sheet.png` and `assets/voxel-144w-ds1214-w1f-contact-sheet.png`.)*
