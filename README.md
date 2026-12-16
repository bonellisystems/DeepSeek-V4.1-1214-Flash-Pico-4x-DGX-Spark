# Project Obsidian Spark (`DeepSeek-V4.1-Flash-1214` on 4× NVIDIA GB10)

![DeepSeek-V4.1-Flash-1214 4× DGX Spark Wave 1D Retina Card](assets/ds1214-4x-spark-w1d-retina-card.png)

> **Private Wave 1 R&D Repository** *(codename until public release)*  
> **Target Model:** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) — **100% unmodified stock weights** (`552B` MoE + `96 GiB` 4-rank Engram + native `1214` Vision + official 4-head MTP drafter, `0` abliteration, `0` fine-tuning, `0` `1017` artifacts).  
> **Engine:** **Pico v2** (`ds41f-4xgx10-switchless`, bare-metal C++/CUDA `dsgb10_rank` built with **100% stock NVIDIA CUDA 13.0 `nvcc`**, `CUBIT_OPT_ENABLE=0` + Rust `dsfront` with `Encoding::V41_1214` & native Anthropic `/v1/messages`).  
> **Hardware:** 4× NVIDIA GB10 cluster (`2×` DGX Spark FE + `2×` HP ZGX Nano G1n AI Station, `512 GB` unified LPDDR5X @ `1,092 GB/s`, switchless 400G ConnectX-7 RoCEv2 ring `MTU 9000`, strictly uncapped `3003 MHz` GPU / `3900 MHz` P-cores, `sparktuner v0.3` zero-clock-cap hardened).

---

## Wave 1D Verified Headline Results (100% Stock `1214` Weights, Pure FP8/BF16 Decode)

| Metric | Wave 1D Verified Result | Gain vs Wave 1C / Notes |
|---|---:|---|
| **Weights Verification** | **`0` bad / `95,815` tensors** | `dsw_verify --threads 4` byte-for-byte verified across `rank0..3.dsw` (`72.38 GiB` each) + 8 Engram shards + 266 stock `1214` vision tensors |
| **Cold Boot** | **`22 s`** (`9.93 GB/s` load) | `0` restarts, isolated `~/ds1214/` + `ds1214-vision` sidecar |
| **KL Parity vs Pure Lossless Gold (`DEC_FP4=0, PF_DENSE_FP4=0, PF_MOE_FP4=1`)** | **`mean_prefix_kl = 0.000556`** (`7/8` exact, `6/8` `0.000000`, `8/8` 1st-tok exact, `mean_abs_lp_diff = 0.00146`) | **0.000000 KL delta vs Wave 1C**; pure FP8/BF16 decode & dense attention |
| **Tool Audit (`--thinking-both`, OpenAI + Anthropic `/v1/messages`)** | **`7 / 7 PASS` (`0` leaks)** | Includes `E_anthropic` `/v1/messages` + `16/16` `Encoding::V41_1214` anti-spoofing token-ID parity + bare `<｜DSML｜ invoke>` recovery (`54/54` Rust tests) |
| **Formal CUDA Invariants** | **`3 / 3` + `39,931,808 / 39,931,808`** | `wave12_invariants_test` (`10,000` trials, `0` mismatches) + `spec_batch_test` (`20,000` iters, `0` failed) |
| **OpenLLMs IQ v1 Tier 1 (`1,108` exact items, `c=48`, `low`, `temp=1.0, top_p=1.0`)** | **`92.49 / 100` (`0/0/0/0/0` integrity!)** | **`AIME 2025`: `100.0%` (`30/30`) · `AIME 2026`: `96.67%` (`29/30`) · `HumanEval-164`: `99.39%` (`163/164`) · `IFEval`: `97.33%` · `GPQA Diamond`: `91.92%` (`182/198`, beats Cloud DS `90.9%`!) · `APPS-Competition`: `90.00%` (`27/30`) · `MMLU-Pro`: `88.00%` · `BFCL v3`: `82.42%` (`0` leaks!) — `+5.23 pp` over `1017` `low` (`87.26`) and `+1.72 pp` over `1017` `d=2` `max` (`90.77`)!!** |
| **`c=1` Five Workloads (`OFF / low / max` decode)** | **Agentic `863.8 / 132.4 / 141.8` · Code `132.1 / 116.1 (147.8 pk) / 107.8` · JSON `98.5 / 102.9 / 105.1` (`9/9` valid!) · Chat `97.3 / 103.9 / 102.1` · Prose `81.0 / 87.4 / 84.3` tok/s** | **`+61.7%` Agentic OFF (`878.5` pk!)**, `+8.3%` Chat low, `+6.5%` JSON max (`9/9` valid JSON, `9/9` valid tools, `0` leaks) |
| **MAX SLO Concurrency — Thinking OFF (`<2.0s` p95 & `≥15/str`)** | **`c=120`: `1,903.3 tok/s`** (`15.86/str`, `dec 17.10`, **`1.057s` p95 TTFT**) | **`+62.0 tok/s`** over Wave 1C (`1,841.3`); `c=1` `161.5`, `c=16` `742.7`, `c=48` `1,289.5`, `c=96` `1,795.6`; cliff cleanly mapped at `c=126` (`1,848.3`, `14.67/str`) |
| **MAX SLO Concurrency — Thinking ON `low` (`temp=1.0, top_p=1.0`)** | **`c=64`: `1,038.7 tok/s`** (`16.23/str`, `dec 19.96`, **`0.844s` p95 TTFT**) · **`c=32`: `773.0 tok/s`** (`24.16/str`, `0.66s`) · **`c=120` pk: `1,238.9 tok/s`** (`1.62s`) | **`2×` MAX SLO concurrency (`c=32 → c=64`), `+101.6%` MAX-SLO agg tok/s (`515 → 1,039`), `+50.0%` at `c=32` (`515 → 773`) — `1.42×` M5U `871.5` @ 128u ON!** |
| **Cold Prefill (`16K → 1,001,026` tokens)** | **`16K` `14,498` · `32K` `16,264` · `64K` `16,583` · `131K` `17,539` (`16,704` W1D) · `262K` `17,077` · `524K` `16,885.2` (`32.23s`!) · `1M` `10,488.9` (`95.44s`)** | **`+19.7%` @ `524K` (`14,104 → 16,885 tok/s`, `3.52×` M5U `4,798`!)** |
| **Warm Prefix-Cached TTFT** | **`211–235 ms` @ `131K`** (`99.4%` hit) · **`256.7 ms` @ `1M`** (`99.94%` hit: `1,000,448 / 1,001,028` tok!) | Full 1M native context window verified live |
| **8-World Voxel Race (`ciru-ai/voxel-race`, `thinking=off`, `--no-tools`)** | **`8/8` built (`7/8` WebGL) · `5m 18.1s` · `507.5 tok/s` pk · `299 tok/s` avg · `94,980` out tok** | Live token-by-token streaming (`23.8–37.4 KB` Three.js HTML/world, `1080p60` MP4 + `2560×1440` contact sheet; `Pirate Cove` hit JS recursion error) |

![8-World Voxel Race Contact Sheet — DeepSeek-V4.1-Flash-1214 Wave 1D](assets/voxel-8w-ds1214-w1d-contact-sheet.png)

---

## Wave 1 Engineering & Bug Fixes (`patches/wave1-ds1214-pico.patch`)
1. **Rust `Encoding::V41_1214` (`--encoding 1214`):** Full port of `1214`'s `_Prompt.special_spans` + `tokenize_prompt()` preventing user/tool control-token spoofing (`16/16` exact token-ID match vs official `1214` `encoding.py`).
2. **Native Anthropic `/v1/messages` + `StreamParser` Bare-Invoke Recovery:** Drop-in non-streaming & SSE `/v1/messages` endpoint plus recovery when `1214` omits the outer `<｜DSML｜ calls>` tag (`54/54` Rust unit tests passing, `7/7` `tool_audit --thinking-both`, `0/1,108` Tier-1 IQ leaks).
3. **Batch-Prefill Cold-Restart Fix + State-Restore Guard (`engine/server/serve.cpp`):** Allowed existing sessions needing cold restart to pack through `kCmdBatchPrefill` (`c=120` p95 TTFT slashed `13.18s → 0.995s`, `13.2×`!) and hardened `kStRestoreEnd` against mid-batch RAM eviction.
4. **Self-Generated Dual-SAM Copy Drafting (`DSGB10_COPY_SELF=1`, `DSGB10_COPY_SHARED=64`, `MATCH=6/ENTER=10`, `engine/server/copy.h`):** Deterministic per-slot self-output n-gram indexing across all 4 ranks (`0.0000` KL; Agentic OFF jumped `534 → 863.8 tok/s`, `878.5` pk!).
5. **Smoking-Gun Caught & Eliminated (`cubit_sass_opt.py` Pass 3B `gemv16.cu.o` Corruption):** Tier-0 `BFCL-64` caught silent `M >= 32` LM-head logit corruption (`15/64` garbled CJK/placeholder tokens -> `59.38%`) introduced by `cubit` Pass 3B (`BRA.U` K-loop compaction). Rebuilding cleanly with **100% stock NVIDIA CUDA 13.0 `nvcc` (`CUBIT_OPT_ENABLE=0`)** eliminated `100%` of corruption (`0/64` garbled, `BFCL-64` jumped `59.38% → 84.38%` with `0` leaks) while increasing speed across every concurrency & prefill depth.
6. **Wave 1D Pure-Lossless (`0.0000` KL Delta) Speed Stack (`657416c`):**
   - Replaced software 8-iter `quant_e4m3` in `common.cuh:rmsnorm_rows` with Blackwell native hardware `e4m3x4_hw` (`100%` bit-exact verified on GB10 hardware: `ref=0x2846c038 == hw=0x2846c038`, shaving `0.4–1.3 ms` off solo decode rows `4–8`).
   - Trained a 100% native `1214` Confidence MLP (`cfmlp_1214.bin`, Val BCE `0.35713 → 0.33531`, `-0.02181`) strictly from `1214`'s own `18,432`-token acceptance traces (zero `1017` data!) + calibrated `DSGB10_GCOUPLE=0.7`, `DSGB10_GCOUPLE_CF=0.8281,0.0901`, `DSGB10_GCOUPLE_CFB=1.1279,-0.2429`, and `DSGB10_CF_TAIL=0.4822,0.3362` (`-0.0475` tail BCE).
   - Unlocked `DSGB10_DRAFT_MAXB=7` + `DSGB10_DRAFT_WIDE_ND=80:5,104:4` + recalibrated `DEC_FP4=0` `--spec-row-ms 18.30..36.31` -> doubled Thinking-ON `low` MAX SLO concurrency (`c=32 → c=64`, `515 → 1,038.7 tok/s`), boosted `c=32` Thinking-ON `+50.0%` (`773.0 tok/s`), and pushed `c=120` Thinking-OFF past **`1,903.3 tok/s`**!
   - **Confirmed Dead Ends Rejected by KL/Speed Gate:** `DSGB10_PF_FUSE_STRIPS=2` caused a `14.7×` KL spike (`0.000556 → 0.008187`, BF16-wire RS error on small-M prefills) -> rejected immediately; adding `sh13+sh2` to `c1` (`R=2..8`) L2PF evicted hot attention weights (`113.4 → 97.6–113.1 tok/s`) -> rejected cleanly.
