# DeepSeek-V4.1-Flash-1214 on 4× NVIDIA DGX Spark (Pico v2)

![DeepSeek-V4.1-Flash-1214 4× DGX Spark Wave 2 Post-Wave Ratchet 4K Retina Card](assets/ds1214-4x-spark-w2-retina-card.png)

> **Public Release — Wave 2 Post-Wave Ratchet (`b4778e0`)** · Live Dashboard: [openllms.bonellisystems.com](https://openllms.bonellisystems.com) · Standard: [`bonellisystems/openllms-bench`](https://github.com/bonellisystems/openllms-bench)  
> **Target Model:** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) — **100% unmodified stock weights** (`552B` MoE + `96 GiB` 4-rank NVMe Engram + native `1214` Vision + official 4-head MTP drafter, `1M` native ctx, `0` abliteration, `0` fine-tuning, `0` `1017` artifacts).  
> **Engine:** **Pico v2** (`ds41f-4xgx10-switchless`, bare-metal C++/CUDA `dsgb10_rank` built with **100% stock NVIDIA CUDA 13.0 `nvcc`**, `CUBIT_OPT_ENABLE=0`, **`0 LOCAL` across `622/622` kernels & `0` hot `STACK` across `221/221` hot kernels**, `0` odd-`UR` `LDGSTS`, `0` TMA fence hazards, `0/0/0` `compute-sanitizer`, **Wave 2 Post-Wave Ratchet (`b4778e0`)**: 1-Pass Multi-Row Tensor-Core Overflow Engine `DSGB10_PF_IDX_PRUNE=2` (`5.1–9.4×` faster overflow, `63,488/63,488` bit-exact), early split `agF` overlap `DSGB10_PF_AG_SPLIT=1`, 4-CTA/SM zero-bank-conflict MoE down + `discard.global.L2`, contiguous per-SM-pair `prefill_attn`, `+15–21%` `woa4`/`wob4`/`wqb4` decode kernels, **`586×` faster** recency-aware flat open-addressed `CopySam`, `-33..36%` 8-warp `sparse_attn`, `-25..51%` SMEM wide indexer, **`DSGB10_THINK_EXACT_WIDE_MAXR=0`** default fix, **Bug #13 v3** zero-HoL big-slot scheduling (`10.6×` lower chaos max ITL), + Rust `dsfront` (`73/73` tests, `0` warnings, `-99.9%` hot-path mutex contention, strict 1-tok `</think>` `thinking.budget_tokens` `9/9 PASS`)).  
> **Hardware:** 4× NVIDIA GB10 cluster (`2×` DGX Spark FE + `2×` HP ZGX Nano G1n AI Station, `512 GB` unified LPDDR5X @ `1,092 GB/s`, switchless 400G ConnectX-7 RoCEv2 ring `MTU 9000`, strictly uncapped `3003 MHz` GPU / `3900 MHz` P-cores, `sparktuner v0.3` zero-clock-cap hardened).

---

## Canonical Benchmark Table — `1214` Wave 2 (`b4778e0`) vs `1214` Wave 1G (`e8b74de`) vs `1017` Wave 12 (`4cec002`)

> Follows [`openllms-bench/cards/README_TABLE_SPEC.md`](https://github.com/bonellisystems/openllms-bench/blob/main/cards/README_TABLE_SPEC.md).  
> **Precision & Sampling Transparency:** `1214` Wave 2 (`b4778e0`) runs **100% unmodified stock `1214` weights** with `DEC_FP4=15 SKIP=2 DEC_GATE=1` (`c<=16`, `L0, L1, L39` pure FP8), `WIDE_FP4=0` (100% Exact-FP8 wide `c>16`), `PF_DENSE_FP4=12 + PF_MOE_FP4=1`, `PF_IDX_PRUNE=2`, `PF_AG_SPLIT=1`, **`DSGB10_THINK_EXACT=7`** + **`DSGB10_THINK_EXACT_WIDE_MAXR=0`** (now default `0` in `norm_router.cu` — 6/6 exact MoE inside `<think>` across ALL rows `R=1..640`), `OEA=2,24,9` + `DSML_EXACT=1` for OFF/answer tokens, calibrated `cfmlp_1214_w1g.bin`, and **`KL = 0.016537`** (**`-16.5%` cleaner than Wave 1G `0.0198`**, **`1.63×` cleaner than `1017` Wave 12 `0.02689`**!).

### Speed, Concurrency & Long-Context (`16K → 1.048M`)

| Metric | `1214` W2 OFF | `1214` W2 `low` (`T=1` / `T=0`) | `1214` W1G OFF / `low` (`T=1`/`T=0`) | `1017` W12 OFF / ON (`T=0`) | Delta (`W2` vs `W1G` & `1017`) |
|---|---:|---:|---:|---:|---|
| **`c=1` Agentic** (live SSE) | **`173.5`** (`180.0` pk) | **`196.8`** (**`205.7` pk!**) / `162.8` `max` | `162.8` / `158.7` (`177.7` max) | `190.7` / `198.5` (`162.0` max) | **`+38.1 tok/s (+24.0%)` `low` & `+10.7` OFF vs W1G (`586×` CopySam!)** |
| **`c=1` Code** (`tok/s`) | **`154.7`** (**`186.2` pk!**) | **`180.1`** (`187.6` pk) / **`156.4`** `max` | `154.6` / `198.8` (`149.7` max) | `149.9` / `170.4` (`146.6` max) | **`+6.7` `max` vs W1G · Beats `1017` on ALL 3 modes!** |
| **`c=1` JSON** (`9/9` valid) | **`175.2`** (`176.9` pk) | **`169.1`** (`170.2` pk) / `160.3` `max` | `173.9` / `154.6` (`163.6` max) | `164.8` / `165.0` (`166.4` max) | **`+14.5` `low` & `+1.3` OFF vs W1G · `+10.4` OFF vs `1017`** |
| **`c=1` Chat** (`tok/s`) | **`114.0`** (`121.3` pk) | **`111.3`** (`124.9` pk) / **`121.5`** `max` | `108.9` / `108.5` (`117.6` max) | `108.3` / `118.0` (`117.1` max) | **`+5.1` OFF, `+2.8` `low`, `+3.9` `max` vs W1G (beats ALL!)** |
| **`c=1` Prose** (`tok/s`) | **`93.3`** (`96.1` pk) | **`95.5`** (`102.2` pk) / **`97.9`** `max` | `92.8` / `93.5` (`97.3` max) | `93.2` / `96.2` (`98.7` max) | **Beats W1G on ALL 3 modes (`102.2` pk!)** |
| **`c=1` Concurrency** (agg) | `158.1` (`0.16s`) | **`153.7`** (`0.15s`) / **`170.5`** (`0.18s`) | `164.8` / `141.9` / `165.6` | `131.9` / `111.4` | **`+11.8` `T=1` & `+4.9` `T=0` vs W1G · `+53.1%` ON vs `1017`** |
| **`c=4` Concurrency** (agg) | `304.2` (`0.24s`) | `230.1` (`0.20s`) / `286.8` (`0.19s`) | `329.1` / `256.0` / `295.5` | `254.2` / `205.6` | `+19.7%` OFF · `+39.5%` ON vs `1017` |
| **`c=8` Concurrency** (agg) | **`633.0`** (`0.19s`) | `398.9` (`0.24s`) / `521.2` (`0.22s`) | `561.1` / `415.5` / `543.0` | `392.8` / `301.1` | **`+71.9 (+12.8%)` OFF vs W1G · `+61.2%` OFF / `+73.1%` ON vs `1017`** |
| **`c=16` Concurrency** (agg) | `1,003.0` (`0.23s`) | **`722.2`** (`0.33s`) / **`851.8`** (`0.34s`) | `1,016.8` / `610.2` / `790.5` | `620.8` / `501.5` | **`+112.0 (+18.4%)` `T=1` & `+61.3` `T=0` vs W1G!** |
| **`c=32` Concurrency** (agg) | **`1,457.1`** (`0.34s`) | **`952.0`** (`0.55s`) / `1,256.0` (`0.53s`) | `1,198.7` / `895.3` / `1,288.2` | `929.9` / `759.2` | **`+258.4 (+21.6%)` OFF & `+56.7` `T=1` vs W1G!** |
| **`c=64` Concurrency** (agg) | `1,745.8` (**`0.53s`**) | `1,139.9` (`0.79s`) / `1,572.2` (`0.65s`) | `1,770.5` (`0.84s`) / `1,243.6` / `1,602.3` | `1,309.5` / `1,084.5` | **`-37.5%` lower p95 TTFT (`0.84 → 0.53s`) vs W1G!** |
| **`c=96` Concurrency** (agg) | `2,175.6` (`0.68s`) | **`1,398.3`** (`1.08s`) / **`1,814.4`** (`1.14s`) | `2,198.8` / `1,376.0` / `1,736.3` | `1,521.7` / `1,279.7` | **`+78.1` `T=0` & `+22.3` `T=1` vs W1G** |
| **`c=126` (`1017` Cap)** | `2,281.5` (`0.80s`) | `1,458.5` (`1.32s`) / **`1,946.5` SLO** (`1.39s`) | `2,299.4` / `1,578.5` / `1,924.7` | `1,653.0` / `1,410.2` | **`+21.8` `T=0` SLO vs W1G · `+61.8%` ON SLO vs `1017`** |
| **Max Goodput SLO** (`<2s`, `≥15/u`) | **`c=160` (`2,521.8`**, `15.76/u`, `0.80s`, cliff `176`) | **`c=88` (`1,453.4`**, `16.52/u`, `1.00s`, `T=1`) / **`c=126` (`1,946.5`**, `15.45/u`, `1.39s`, `T=0`) | `c=160` (`2,482.9`) / `c=88` (`1,370.4`) / `c=126` (`1,924.7`) | `c=96` (`1,521.7`) / `c=80` (`1,203`) | **`+38.9` OFF, `+83.0 (+6.1%)` `T=1`, `+21.8` `T=0` vs W1G · `+65.7%` OFF vs `1017`!** |
| **Peak Aggregate** (`tok/s`) | **`2,575.4`** (`c=192`, `0.78s`; `2,512.9` @ `c=224`) | **`1,764.2`** (`T=1`, `c=224`) / **`1,996.0`** (`T=0`, `c=224`) | `2,575.2` / `1,724.4` / `2,046.8` | `1,653.0` / `1,410.2` | **`+39.8` `T=1` peak vs W1G (`2.01×` M5U W2 ON!)** |
| **Cold Prefill `16K`** (`tok/s`) | **`14,621.7`** (`16,232` tok, `1.11s`) | *(same PF path)* | `14,305.5` (`1.14s`) | `13,180.9` / `15,110.4` | **`+316 tok/s` vs W1G · `+10.9%` OFF vs `1017`** |
| **Cold Prefill `32K`** (`tok/s`) | **`16,410.4`** (`32,667` tok, `1.99s`) | *(same PF path)* | `16,374.6` (`1.99s`) | `14,344.9` / `15,599.2` | **`+36 tok/s` vs W1G · `+14.4%` OFF vs `1017`** |
| **Cold Prefill `64K`** (`tok/s`) | **`17,876.2`** (`65,370` tok, `3.66s`) | *(same PF path)* | `17,587.2` (`3.72s`) | `14,860.3` / `16,385.7` | **`+289 tok/s` vs W1G · `+20.3%` OFF vs `1017`** |
| **Cold Prefill `131K`** (`tok/s`) | **`18,560.9`** (`136,087` tok, `7.33s`; `18,345.7` aligned) | *(same PF path)* | `18,351.0` (`7.12s`) | `16,297.1` (`111K`) | **`+210 tok/s` vs W1G (`3.33×` M5U W2!)** |
| **Cold Prefill `262K` (Peak!)** | **`18,659.9`** (`261,524` tok, **`14.02s`**) | *(same PF path)* | `18,238.1` (`14.92s`) | `16,147.1` (`222K`) | **ALL-TIME PEAK COLD PREFILL RECORD (`+422` vs W1G, `+15.6%` vs `1017`!)** |
| **Cold Prefill `524K`** (`tok/s`) | **`18,096.9`** (`523,154` tok, **`28.91s`**) | *(same PF path)* | `17,762.7` (`30.64s`) | `15,860.5` (`444K`) | **ALL-TIME RECORD (`+334` vs W1G, `-1.73s`, `3.89×` M5U!)** |
| **Cold Prefill `1.024M` / `1.048M`** | **`17,071.7`** (`1,023,803` tok, **`59.97s` SUB-60s!**) / **`16,799.8`** (`1,048,192` tok, `62.39s`) | *(same PF path)* | `16,412.1` (`63.87s`) | `14,743.7` (`846K`) | **SUB-60s `1.024M` COLD PREFILL (`+388` / `-1.48s` @ `1.048M` vs W1G, `4.17×` M5U W2!)** |
| **`1.024M` Warm TTFT & Decode** | **`0.0792s` (`79.2 ms` = `12.93M` eff t/s!)** · `90.87` OFF warm | **`99.10 tok/s`** `low` @ `1.024M` | `0.218s` (`4.70M` eff) · `98.38` OFF / `96.88` `low` | `130.1` @ `846K` | **`2.75×` faster `1.024M` warm TTFT (`218 → 79.2 ms`) & `+2.22` `low` decode!** |

### Intelligence (100% Live Wave 2 Full Tier-2 `1,638` Items · UK AISI `inspect_ai` · `$0` Local) & Voxel Race

| Benchmark | `1214` W2 Full Tier-2 Base `d=1` (`low`, `1,638` itm) | `1214` W2 Opt-In `-best3` (Frozen Weights) | `1214` W1G (`low`, `1,473` itm fast-sub) | `1017` W12 (`low` / `max`) | Notes / Verification |
|---|---:|---:|---:|---:|---|
| **OpenLLMs IQ v1 Composite** (`7` pillars, `1,108` itm) | **`90.30 / 100`** (`0` DSML leaks, **`630.8 comp tok/s`**) | — | `91.60 / 100` (`593 t/s`) | `88.11` / `90.02` | **`+2.19 pp` vs `1017 low`, beats `1017 max`, `+6.4%` faster eval!** |
| **OpenLLMs Frontier IQ v2** (`10` pillars, **Full `1,638` itm**) | **`86.88 / 100`** (`3.71M` eval tok in `75.3m`, `0` leaks) | — | `88.28 / 100` (`1,473` fast-sub) | *Not run* | Full Tier-2 (`230` BBEH + `150` LiveBench, `max_tokens=8192`) |
| **HumanEval-164 Rush** (`164`) | **`98.78%`** (`162/164` in **`147.0s` @ `407.8 t/s`**) | `98.17%` (`-r5`) | `98.17%` (`147.0s @ 403.9`) | `98.78%` (`244s`) | **NEW ALL-TIME `TE=7` RECORD (`+0.61 pp` & faster vs W1G, `1.66×` faster vs `1017`)!** |
| **IFEval Strict** (`200`) | **`98.36%`** (**NEW ALL-TIME RECORD!**) | `97.12%` (`-auto`) | `97.74%` | `98.15%` / `97.74%` | **`+0.62 pp` vs W1G · beats `1017 low` & `max` · `0` leaks!** |
| **MuSR Deductive** (`150` = 3×50) | **`72.00%`** (`74%` Mur · `62%` Obj · `80%` Team) | **`72.67%`** (**`0` err! `78%` Mur · `84%` Team**) | `71.33%` | *Not run* | **`+0.67 pp` Base vs W1G · `+1.34 pp` with `-best3` (`150/150` clean)!** |
| **MMLU-Pro** (`200` stratified) | **`89.00%`** (`178/200`, **Ties Record!**) | — | `89.00%` | `88.00%` / `87.00%` | **`+1.0 pp` vs `1017 low`, `+2.0 pp` vs `1017 max`!** |
| **BFCL v3 Tools** (`256` full) | **`84.38%`** (`216/256`, **Ties Record!**) | `83.98%` (`-auto`) | `84.38%` | `82.42%` / `78.91%` | **`+1.96 pp` vs `1017 low`, `+5.47 pp` vs `1017 max`, `0` leaks!** |
| **AIME 25+26** (`30 + 30`) | **`95.00%`** (`93.33%` A25 · `96.67%` A26) | **`95.83%`*** A25 (`+2.50 pp`) | `96.67%` | `83.34%` / `96.67%` | **`+11.66 pp` vs `1017 low`** (*`-best3` A25 had `6/30` proxy timeout err) |
| **GPQA Diamond** (`198`) | **`89.90%`** (`2` empty @ `8192` tok cap) | **`92.15%`*** (`+2.25 pp`, `>Cloud`) | `91.92%` | `89.39%` / `90.40%` | Beats `1017 low` (*`-best3` had `7/198` proxy timeout err; `176/191` clean) |
| **APPS-Competition** (`30`) | **`76.67%`** (`23/30`, `T=1.0` variance) | `73.33%` (`-r5`) | `83.33%` | `76.67%` / `80.00%` | Pure `d=1` beats `-r5` at `low` effort |
| **LiveBench** (`150` full Tier-2) | **`91.62%`** (`150` full items, **`+10.85 pp` vs M5U!**) | — | `93.71%` (`100` fast-sub) | *Not run* | Full 150-item contamination-free Tier-2 (`0` leaks) |
| **BBEH Extra Hard** (`230` full Tier-2) | **`73.04%`** (`230` full items, `5` empty @ `8192`) | — | `76.52%` (`115` fast-sub) | *Not run* | Full 230-item zero-saturation Tier-2 (`0` leaks) |
| **Static SASS & Sanitizer Proof** | **`0 LOCAL` (`622/622`) · `0` Hot `STACK` (`221/221`) · `0 / 2,545` Odd-`UR` · `0` TMA Hazards · `0/0/0` `compute-sanitizer`** | — | `13` hot `STACK` (`1,392 B`) | *Not audited* | **100% stock CUDA 13.0 `nvcc` (`CUBIT_OPT_ENABLE=0`), `148/148` GPU inv + `61.3M` `spec_batch`!** |
| **10,000-Client Chaos & Strict Gates** | **`10,000 / 10,000 PASS`** (`7,638` 200 · `1,208` 4xx · `1,154` abort · `0` 5xx/timeouts/viol/leaks/restarts · **`max ITL 27.48s = 10.6× lower!`**) | — | `10,000/10,000` (`max ITL 291.6s`) | *Not run* | **`KL = 0.0165` (`-16.5% < W1G`) · `9/9` `budget_tokens` · `7/7` `tool_audit` · `20/20` API · `0/323` DSML diffs!** |
| **Voxel Race (`8W` & `88W` `low`+Tools)** | **`8/8` (`6m 26s` = `2.05×` faster!, `744` pk, `377` avg, `145.7K` tok)** & **`88/88` MAX SLO (`24m 05s`, `0` fail, `2,640` pk, `1,173` avg, `1.70M` tok!)** | *(live Wave 2!)* | `8/8` (`13m11`) & `68/68` (`33m40`) | *Not run* | **Builds `+20` MORE worlds in `9m 35s` LESS time vs W1F (`1.82×` M5U `88W` avg!)** |

---

## Wave 2 Post-Wave Ratchet Engineering (`b4778e0`, `patches/wave2-ds1214-ratchet.patch`, `scripts/start-1214-w2.sh`)

Executed across **5 parallel agent worktrees (`w2-a..e`)** spanning the 6-Tier Escalation Ladder (100% unmodified stock weights, 100% stock CUDA 13.0 `nvcc`, `CUBIT_OPT_ENABLE=0`, uncapped `3003 MHz` clocks):

1. **Branch A — Sub-60s `1.024M` Cold Prefill & `18,660 tok/s` Peak (`1b9479d`, `340ebc2`):**
   - Replaced scalar `k_fallback_overflow` (`316.7 ms`) in `prefill_index.cu` with a **Zero-Sync 1-Pass Multi-Row Tensor-Core Overflow Engine (`DSGB10_PF_IDX_PRUNE=2`)**: **`5.1×` faster** on 100% synthetic overflow, **`6.2–9.4×` faster** on realistic 1M documents, **`63,488/63,488` bit-exact** (`0` diffs).
   - Added **4-CTA/SM zero-bank-conflict `k_moe_down_g_at_fp4_bf16`** + `discard.global.L2` (`-1.68 GB/chunk` dead L2 writebacks), **early split `agF` overlap (`DSGB10_PF_AG_SPLIT=1`)** cutting normal `agF` `42.6 → 21 ms/ch`, and **contiguous per-SM-pair `prefill_attn.cu`** (`-3.6 to -5.3 ms/chunk`).
   - Preserved `k_gemm16` & `k_moe_down_p<TR=32>` occupancy via `if constexpr` `k_gemm16_1cta` + `k_moe_down_p16` (`340ebc2`, recovering `+171.5 tok/s` on `low T=0.0 c=126` with `0` hot stack spills).
   - Beat Wave 1G at **every single cold prefill depth** (`16K 14.6K → 32K 16.4K → 64K 17.9K → 131K 18.6K → 262K 18,660 pk → 524K 18,097 → 1.024M 17,072 in 59.97s → 1.048M 16,800 in 62.39s`) and slashed `1.024M` warm TTFT **`2.75×` (`218 → 79.2 ms`, `12.93M` eff tok/s)**.
2. **Branch B — Zero-Spill `c=1..8` Decode & `586×` Faster Flat `CopySam` (`b7b8ebe`):**
   - Cleared all spills across `228/228` decode kernels (`STACK:0 LOCAL:0`); accelerated `woa4` (`+21%`, `239–243 GB/s`), `wob4` (`+15%`, `239–246 GB/s`), `wqb4(norm)` (`+10%`), fixed `gate8(norm)` `M=7..8` SMEM cliff (`84.5 → 4 KB`), accelerated `cf_mlp` (`68.3 → 17.3 µs`) and fused `cf_scan` (`23.7 → 0 µs`).
   - Rewrote `CopySam` (`copy.h`) as a flat open-addressed recency-aware suffix automaton (**`586×` faster `feed()`**, `57.17 → 0.10 µs/tok`, `0` cross-session leaks), propelling `c=1` Agentic `low` to **`196.8 tok/s` (`205.7` peak!)**, Chat `max` to **`121.5`**, and JSON OFF to **`175.2`**.
3. **Branch C — Wide `c=32..224` Kernels, Branch E Smoking-Gun Fix & Bug #13 v3 (`3af3376`):**
   - Cleared all 9 `moe.cu` + `indexer.cu` spills (`90/90` wide kernels `STACK:0 LOCAL:0`); built 8-warp `attn_wide_kernel` (`-32.5% to -36.1%`, `-4.01 ms/step @ R=224`), single-launch SMEM wide `indexer` (`-25% to -51%`), and specialized `k_oea_pass1/2_384` (`-19% to -24%`).
   - **Smoking-Gun Fix (`norm_router.cu:375`):** Changed `DSGB10_THINK_EXACT_WIDE_MAXR` default from `128 → 0` (uncapped), fixing silent `<think>` row corruption under `OEA=2,24` at `R=137, 180, 224` (`wave2_invariants_test` passes **`29/29`** with zero env workarounds!).
   - **Bug #13 v3 Zero-HoL Big-Slot Scheduling (`serve.cpp`):** Eliminated NVMe ping-pong evictions and small-request head-of-line stalls during 128K jagged bursts, slashing worst-case 10K chaos ITL **`10.6×` (`291.6s → 27.48s`)** and lifting `low T=1.0 c=88` SLO **`+83.0 tok/s (+6.1%)`** to **`1,453.4 tok/s`** and `OFF c=160` SLO **`+38.9 tok/s`** to **`2,521.8 tok/s`**.
4. **Branch D — Lock-Free Rust `dsfront` & Opt-In Tier-6 TSI Harness (`cf9f8c9`, `b4778e0`):**
   - `dsfront` (`73/73` Rust tests, `0` warnings, `-37.6 KB` binary): eliminated `99.9%+` hot-path mutex contention via task-local `local_pending` across 512 SSE streams, removed 4 deep message-history clones, and switched strict per-request `thinking.budget_tokens` Phase-2 wrap to compact 1-token `</think>` (**`9/9 PASS`** in Phase A.2, zero `+22`-token overshoot!).
   - Built opt-in zero-contamination Tier-6 TSI proxy (`scripts/tsi_harness/`, `33/33` offline tests PASS): live silicon sweeps proved `-best3` improves `MuSR` (`72.00% → 72.67%`, `0` err) and boosts completed-item `GPQA`/`AIME25`, while `-r5`/`-auto` do not beat pure `d=1` on `1214` at `low` effort.
5. **Branch E — Automated SASS/Spill Auditor, Formal Invariants & 10K Chaos Gate (`e394f63`):**
   - `scripts/check_sass_and_spills_w2.py` enforces `0 LOCAL` (`622/622`), `0` hot `STACK` (`221/221`, down from `13` / `1,392 B` in W1G!), `0 / 2,545` odd-`UR` `LDGSTS`, and `0` TMA async-fence hazards across all 34 `.cu.o` objects.
   - `wave2_invariants_test` (`29/29`), `wave1f` (`25/25`), `wave1e` (`94/94`), `spec_batch_test` (`61,347,797/61,347,797`), `compute-sanitizer` (`0/0/0` `memcheck`/`synccheck`/`racecheck`), and `scripts/torture_swarm_10k_w2.py` (**`10,000 / 10,000 PASS`**, `9/9` budget gate, `0/323` DSML diffs, `greedy_bit_exact=True`).
6. **Confirmed Dead Ends (Tested & Permanently Rejected on Live 4× GB10 Silicon):**
   - `DSGB10_WIDE_FP4=7` / `=4` (`-190 to -304 tok/s` in `low` mode due to FP4/FP8 gate jitter expanding `<think>` expert union — keep `0`).
   - `DSGB10_PF_DENSE_FP4=13/15` & `PF_REPLAY_FP4=1` (raised `KL` `0.0165 → 0.0226` breaching W1G `0.0198` floor and lost `-203 tok/s` at `c=126` `low` — keep `12` / `0`).
   - `kMaxRows=768` (`+20%` ring/sampler overhead regressed `c=160` OFF `-47`, `low c=126/144` `-104/-180` — keep `640` until sampler/spec compact row packing is decoupled).
   - `PF_MOE_AT=20/40` & `PF_AG_CHUNK=524288` (extra RoCEv2 barriers hurt 1M prefill — keep `10` & `1048576`).

---

## Head-to-Head on Same 4× DGX Spark Cluster: `Qwen4-35B-A3B` (DP=4) vs `DeepSeek-V4.1-Flash-1214` (Ring)

![Qwen4-35B-A3B vs DeepSeek-V4.1-Flash-1214 on 4× NVIDIA DGX Spark 4K Retina Card](assets/qwen4-vs-ds1214-4x-spark-4k-retina.png)

---

## Prior Wave 1A–1G Foundations

- **Wave 1G (`e8b74de`, [`patches/wave1g-dsfront-budget.patch`](patches/wave1g-dsfront-budget.patch)):** Exact-head/MXFP4-body decode (`DEC_FP4=15 SKIP=2 DEC_GATE=1`), calibrated `cfmlp_1214_w1g.bin` (Val BCE `0.3060`), `PF_DENSE_FP4=12`, `DSGB10_THINK_EXACT=7` smoking-gun catch & fix (`+10 pp` APPS recovery), `91.60` live IQ v1 / `88.28` Frontier IQ v2 (`1,473` fast-subset mix), `dsfront` `thinking.budget_tokens`.
- **Wave 1F (`e8b74de`, [`patches/wave1f-ds1214-ratchet.patch`](patches/wave1f-ds1214-ratchet.patch)):** `224` slots (`kUnitMul=32`), Wide 2D-masked `CERT=2`, Lookahead Engram Prefetch (`0.007 ms` L1 wait), BF16 TC Markov (`4.59×`), `1 MiB` RoCEv2 AG cap, Bugs #9–#12 fixed (`index_dense` PDL deadlock + `norm_router` WAR race), `8/8` (`0` err) & `68/68` (`3,456` pk) `low`+tools Voxel Races.
- **Wave 1E (`17860d2`, [`patches/wave1e-ds1214-megacook.patch`](patches/wave1e-ds1214-megacook.patch)):** 1M block-max fast-select indexer, zero-spill `k_moe_down`, zero-buffer incremental DSML SSE (`1,227×` earlier 1st delta), Bugs #1–#8 fixed (`StreamParser` strict special-token gating & Step-0 Engram stride).
- **Wave 1A–1D (`657416c`, [`patches/wave1-ds1214-pico.patch`](patches/wave1-ds1214-pico.patch)):** Stock `1214` 4-shard weights + `96 GiB` Engram + `266` vision tensors (`0` bad / `95,815`), `Encoding::V41_1214` + Anthropic `/v1/messages`, `CUBIT_OPT_ENABLE=0` stock `nvcc`, hardware `e4m3x4_hw`, `sparktuner v0.3` zero-clock-cap OS hardening.

---

## Quick Start & Full Reproduction (Wave 2)

Run from **rank 0** (`node0`) across your 4× NVIDIA GB10 (`sm_121a`) switchless ConnectX-7 ring.

### 1. Clone Base Pico v2 (`fa535b1`) & Apply the 5 Wave 1A–Wave 2 Patches

> **Important base-commit note:** Apply the 5 incremental patches onto [`bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark`](https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark) at **`fa535b1`** (Wave 12). Later commit `f839c39` (Wave 12.1) backported Bug #8's `spec.cu` fix from Wave 1E and will conflict with `wave1e-ds1214-megacook.patch`.

```bash
mkdir -p ~/ds1214/{bin,engram,engram-src,logs,service,spill,weights}

# Clone this repo (patches, scripts, calibrated CF-MLP gates)
git clone https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark.git ~/ds1214-recipe

# Clone base Pico v2 at fa535b1 and apply all 5 patches cleanly (zero conflicts)
git clone https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark.git ~/ds1214/pico
git -C ~/ds1214/pico checkout fa535b1
for p in wave1-ds1214-pico.patch wave1e-ds1214-megacook.patch wave1f-ds1214-ratchet.patch wave1g-dsfront-budget.patch wave2-ds1214-ratchet.patch; do
  git -C ~/ds1214/pico apply --whitespace=nowarn "$HOME/ds1214-recipe/patches/$p"
done
```

### 2. Build Engine (Stock CUDA 13.0 `nvcc`), Run SASS Audit & Build Rust `dsfront`

```bash
export CUDA_HOME=/usr/local/cuda-13.0
export CUBIT_OPT_ENABLE=0

cmake -S ~/ds1214/pico/ds41f-4xgx10-switchless/engine -B ~/ds1214/build-w2
cmake --build ~/ds1214/build-w2 -j8
python3 ~/ds1214-recipe/scripts/check_sass_and_spills_w2.py --build-dir ~/ds1214/build-w2

(cd ~/ds1214/pico/ds41f-4xgx10-switchless/frontend && cargo test && cargo build --release -j8)

cp ~/ds1214/build-w2/server/dsgb10_rank ~/ds1214/bin/dsgb10_rank
cp ~/ds1214/pico/ds41f-4xgx10-switchless/frontend/target/release/dsfront ~/ds1214/bin/dsfront
```

### 3. Download Stock `1214` Weights, Convert, Pack Engram & Copy `cfmlp_1214_w1g.bin`

```bash
# Download 100% official DeepSeek-V4.1-Flash-1214 checkpoint (~475 GiB)
bash ~/ds1214-recipe/scripts/download_ds1214.sh ~/ds1214/hf-official
cp ~/ds1214/hf-official/tokenizer.json ~/ds1214/tokenizer.json

# Convert 4 rank shards (~73 GiB each) + pack 96 GiB NVMe Engram + hashmap
for r in 0 1 2 3; do
  ~/ds1214/build-w2/weights/dsw_convert --ckpt ~/ds1214/hf-official --rank "$r" --out ~/ds1214/weights/rank${r}.dsw --threads 4 --mem-gib 8
  ~/ds1214/build-w2/engram/engram_pack ~/ds1214/hf-official ~/ds1214/engram-src "$r"
done
python3 ~/ds1214/pico/ds41f-4xgx10-switchless/engine/engram/py/make_hashmap_stdlib.py \
  ~/ds1214/hf-official ~/ds1214/engram-src/engram_hashmap.bin

# Stage rank 0 Engram symlinks locally
ln -sfn ~/ds1214/engram-src/engram-l1-r0of4.bin ~/ds1214/engram/engram-l1-r0of4.bin
ln -sfn ~/ds1214/engram-src/engram-l14-r0of4.bin ~/ds1214/engram/engram-l14-r0of4.bin
ln -sfn ~/ds1214/engram-src/engram_hashmap.bin ~/ds1214/engram/engram_hashmap.bin

# Install calibrated CF-MLP gate on rank 0 AND distribute to ranks 1..3
cp ~/ds1214-recipe/cfmlp_1214_w1g.bin ~/ds1214/cfmlp_1214_w1g.bin
```

Distribute `rank{1..3}.dsw`, `engram-l{1,14}-r{1..3}of4.bin`, `engram_hashmap.bin`, and `cfmlp_1214_w1g.bin` to `~/ds1214/` on ranks `1..3`, copy [`fleet.conf.example`](fleet.conf.example) to `~/ds1214/fleet.conf` with your cluster IPs/SSH hosts, and create your API token file (`chmod 600 ~/.ds1214_token`).

### 4. Optional `1214` Vision Sidecar & Launch

```bash
# Optional: extract compact 971 MB 1214 vision bundle + launch isolated sidecar on 127.0.0.1:18951
python3 ~/ds1214-recipe/scripts/extract_vision_1214.py --src ~/ds1214/hf-official --dst ~/ds1214/vision-ckpt
docker build -f ~/ds1214-recipe/vision.Dockerfile -t dsgx10-vision:v2 ~/ds1214-recipe
bash ~/ds1214-recipe/scripts/vision-enc-1214.sh

# Launch Wave 2 Post-Wave Ratchet Champion (100% unmodified stock 1214 weights)
bash ~/ds1214-recipe/scripts/start-1214-w2.sh start
# Stop:
bash ~/ds1214-recipe/scripts/stop-1214.sh
```

---

## Artifacts & Reproducibility

- **Wave 2 Bonelli 4K Retina Cards (`3840 × 2160`):**
  - Wave 2 Champion: [`assets/ds1214-4x-spark-w2-retina-card.png`](assets/ds1214-4x-spark-w2-retina-card.png) · [`assets/ds1214-4x-spark-w2-4k-retina.html`](assets/ds1214-4x-spark-w2-4k-retina.html) · [`scripts/render_w2_4k_retina.py`](scripts/render_w2_4k_retina.py)
  - Qwen4-35B vs DS-V4.1-1214 Comparison: [`assets/qwen4-vs-ds1214-4x-spark-4k-retina.png`](assets/qwen4-vs-ds1214-4x-spark-4k-retina.png) · [`scripts/render_qwen4_vs_ds1214_4k_retina.py`](scripts/render_qwen4_vs_ds1214_4k_retina.py)
  - Prior Wave 1G Card: [`assets/ds1214-4x-spark-w1g-retina-card.png`](assets/ds1214-4x-spark-w1g-retina-card.png)
- **Wave 2 Launch, Audit, Chaos & Opt-In TSI Scripts:** [`scripts/start-1214-w2.sh`](scripts/start-1214-w2.sh) · [`scripts/check_sass_and_spills_w2.py`](scripts/check_sass_and_spills_w2.py) · [`scripts/torture_swarm_10k_w2.py`](scripts/torture_swarm_10k_w2.py) · [`scripts/tsi_harness/`](scripts/tsi_harness/) · [`scripts/stop-1214.sh`](scripts/stop-1214.sh) · [`scripts/vision-enc-1214.sh`](scripts/vision-enc-1214.sh) · [`fleet.conf.example`](fleet.conf.example)
- **Raw Wave 2 JSON Receipts:** [`results/wave2_ratchet/`](results/wave2_ratchet/) (`conc_off_final.json`, `conc_low_t1_final.json`, `conc_low_t0_final.json`, `ablation5_slo_low_t0.json`, `prefill_aligned_final.json`, `prefill_full_final.json`, `decode_1m_over1m_final.json`, `decode_workloads_final.json`, `kl_final.json`, `tool_audit_final.json`, `sass_audit_final.json`, `torture_10k_w2_final.json`, `iq_tier2_base_w2.json`, `iq_tsi_best3.json`, `iq_tsi_r5_code.json`, `iq_tsi_auto_inst_tools.json`, `iq_base_max_apps_aime.json`)
- **Calibrated DSpark Confidence-Gate MLPs (5,536 bytes each = `1,384` raw float32 weights — zero prompts, zero model weights, zero secrets):**
  - Production (`DEC_FP4=15` + `GCOUPLE=0.8`, Val BCE `0.3060`): [`cfmlp_1214_w1g.bin`](cfmlp_1214_w1g.bin) (`sha256: a92228eb15b9ea58cdae597ff42b229399bed8bce6191cfc2ba4c00aa096defa`)
  - Pure-FP8 (`DEC_FP4=0` + `GCOUPLE=0.7`): [`cfmlp_1214.bin`](cfmlp_1214.bin) (`sha256: eb64813c9ed1c4e841e7f80a46b2a35035f1f55fb8ace5688d3365dbe7f50888`)
- **Base Patches (apply onto `fa535b1` in order):** [`patches/wave1-ds1214-pico.patch`](patches/wave1-ds1214-pico.patch) · [`patches/wave1e-ds1214-megacook.patch`](patches/wave1e-ds1214-megacook.patch) · [`patches/wave1f-ds1214-ratchet.patch`](patches/wave1f-ds1214-ratchet.patch) · [`patches/wave1g-dsfront-budget.patch`](patches/wave1g-dsfront-budget.patch) · [`patches/wave2-ds1214-ratchet.patch`](patches/wave2-ds1214-ratchet.patch)
- **Wave 2 Voxel Contact Sheets (`8W` & `88W` MAX SLO `thinking=low` + Tools ON):**
  - ![8-World Wave 2 Voxel Race Contact Sheet (low + tools, 8/8 in 6m26s, 744 pk) — DeepSeek-V4.1-Flash-1214](assets/voxel-8w-ds1214-w2-low-tools-contact-sheet.png)
  - ![88-World Wave 2 MAX SLO Mega Voxel Contact Sheet (low + tools, 88/88 in 24m05s, 2,640 pk, 1.70M tok) — DeepSeek-V4.1-Flash-1214](assets/voxel-88w-ds1214-w2-low-tools-contact-sheet.png)
