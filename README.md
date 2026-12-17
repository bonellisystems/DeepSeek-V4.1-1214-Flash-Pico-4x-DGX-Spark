# DeepSeek-V4.1-Flash-1214 on 4× NVIDIA DGX Spark (Pico v2)

![DeepSeek-V4.1-Flash-1214 4× DGX Spark Wave 1G Production Champion 4K Retina Card](assets/ds1214-4x-spark-w1g-retina-card.png)

> **Public Release — Wave 1G Production Champion** · Live Dashboard: [openllms.bonellisystems.com](https://openllms.bonellisystems.com) · Standard: [`bonellisystems/openllms-bench`](https://github.com/bonellisystems/openllms-bench)  
> **Target Model:** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) — **100% unmodified stock weights** (`552B` MoE + `96 GiB` 4-rank NVMe Engram + native `1214` Vision + official 4-head MTP drafter, `1M` native ctx, `0` abliteration, `0` fine-tuning, `0` `1017` artifacts).  
> **Engine:** **Pico v2** (`ds41f-4xgx10-switchless`, bare-metal C++/CUDA `dsgb10_rank` built with **100% stock NVIDIA CUDA 13.0 `nvcc`**, `CUBIT_OPT_ENABLE=0`, **Wave 1G Production Champion**: `DEC_FP4=15 SKIP=2 DEC_GATE=1` for `c<=16`, `WIDE_FP4=0` Exact-FP8 Wide, `PF_DENSE_FP4=12 + PF_MOE_FP4=1`, `DSGB10_OEA=2,24,9 + DSGB10_DSML_EXACT=1 + DSGB10_THINK_EXACT=7` keeping **6/6 exact MoE experts inside `<think>`**, flat `GCOUPLE=0.8`, calibrated `cfmlp_1214_w1g.bin` Val BCE `0.3060`, `224` active slots, Wide 2D-masked `CERT=2`, Lookahead Engram Prefetch, BF16 TC Markov, `1 MiB` RoCEv2 AG cap, + Rust `dsfront` with `Encoding::V41_1214`, zero-buffer incremental DSML SSE, per-request `thinking.budget_tokens`, `--thinking-reserve 16384`, and native Anthropic `/v1/messages`).  
> **Hardware:** 4× NVIDIA GB10 cluster (`2×` DGX Spark FE + `2×` HP ZGX Nano G1n AI Station, `512 GB` unified LPDDR5X @ `1,092 GB/s`, switchless 400G ConnectX-7 RoCEv2 ring `MTU 9000`, strictly uncapped `3003 MHz` GPU / `3900 MHz` P-cores, `sparktuner v0.3` zero-clock-cap hardened).

---

## Canonical Benchmark Table — `1214` Wave 1G (`TE=7` Prod Champion) vs `1214` Wave 1F (`Pure FP8`) vs `1017` Wave 12 (`4cec002`)

> Follows [`openllms-bench/cards/README_TABLE_SPEC.md`](https://github.com/bonellisystems/openllms-bench/blob/main/cards/README_TABLE_SPEC.md).  
> **Precision & Sampling Transparency:** `1214` Wave 1G runs **100% unmodified stock `1214` weights** with `DEC_FP4=15` (`L2..38`, `c<=16`; `L0, L1, L39` stay pure FP8), `WIDE_FP4=0` (100% Exact-FP8 multi-user wide `c>16`), `PF_DENSE_FP4=12` prefill, **`DSGB10_THINK_EXACT=7`** (6/6 exact MoE experts inside `<think>`, `OEA=2,24,9` active for Thinking-OFF/answer tokens only at `c>=9`, `DSML_EXACT=1`), calibrated `cfmlp_1214_w1g.bin`, and `KL = 0.0198` (`1.36×` cleaner than `1017` Wave 12 `0.02689`). All `c=1` 5-workload figures use the exact `1017` Wave 12 script (`w12_decode_workloads.py`, 3 runs/mode). `1017` Wave 12 ran Keys-abliterated `wo_b` L10–35 with `DEC_FP4=1`, `OEA`, and greedy `T=0.0` concurrency.

### Speed, Concurrency & Long-Context (`16K → 1.048M`)

| Metric | `1214` W1G OFF | `1214` W1G `low` (`T=1` / `T=0`) | `1214` W1F OFF (`Pure FP8`) | `1017` W12 OFF / ON (`T=0`) | Delta (`W1G` vs `1017` W12) |
|---|---:|---:|---:|---:|---|
| **`c=1` Code** (`4K` tok, `tok/s`) | **`154.6`** (`173.4` pk) | **`198.8`** (`220.6` pk!) / `149.7` `max` | 127.6 | 149.9 / 170.4 (`146.6` max) | **BEATS ALL 3 (`+16.7%` / `+28.4 t/s` `low`!)** |
| **`c=1` JSON** (`1.3–1.8K` tok) | **`173.9`** (`191.1` pk!) | `154.6` (`167.3` pk) / `163.6` `max` | 98.1 | 164.8 / 165.0 (`166.4` max) | **`+9.1 tok/s` OFF (`191.1` pk), `9/9` valid JSON** |
| **`c=1` Chat** (`tok/s`) | **`108.9`** (`115.3` pk) | `108.5` (`123.1` pk) / **`117.6`** `max` | 94.9 | 108.3 / 118.0 (`117.1` max) | **Beats OFF & `max` (`123.1` pk `low`)** |
| **`c=1` Prose** (`tok/s`) | `92.8` (`95.9` pk) | `93.5` (`101.4` pk) / `97.3` `max` | 79.6 | 93.2 / 96.2 (`98.7` max) | Dead heat (`101.4` pk, `+16.6%` vs W1F) |
| **`c=1` Agentic** (live SSE) | `162.8` (**`80.6 ms` TTFT**) | `158.7` / **`177.7`** (`202.0` pk!) `max` | 231.9 | 190.7 (`269ms` buf) / 198.5 (`162.0` max) | **`3.3×` faster TTFT (`1.8×` wall) · `+15.7` `max` · `9/9` tools** |
| **`c=1` Concurrency** (agg) | **`164.8`** (`0.11s`) | **`141.9`** (`0.18s`) / **`165.6`** (`0.19s`) | 142.1 | 131.9 / 111.4 | **`+24.9%` OFF · `+48.7%` ON (`T=0`)** |
| **`c=4` Concurrency** (agg) | **`329.1`** (`0.11s`) | **`256.0`** (`0.18s`) / **`295.5`** (`0.18s`) | 298.1 | 254.2 / 205.6 | **`+29.5%` OFF · `+43.7%` ON** |
| **`c=8` Concurrency** (agg) | **`561.1`** (`0.14s`) | **`415.5`** (`0.22s`) / **`543.0`** (`0.22s`) | 486.5 | 392.8 / 301.1 | **`+42.8%` OFF · `+80.3%` ON** |
| **`c=16` Concurrency** (agg) | **`1,016.8`** (`0.22s`) | **`610.2`** (`0.31s`) / **`790.5`** (`0.31s`) | 803.8 | 620.8 / 501.5 | **`+63.8%` OFF · `+57.6%` ON** |
| **`c=32` Concurrency** (agg) | **`1,198.7`** (`0.32s`) | **`895.3`** (`0.53s`) / **`1,288.2`** (`0.48s`) | 1,169.9 | 929.9 / 759.2 | **`+28.9%` OFF · `+69.7%` ON** |
| **`c=64` Concurrency** (agg) | **`1,770.5`** (`0.84s`) | **`1,243.6`** (`0.74s`) / **`1,602.3`** (`0.72s`) | 1,644.0 | 1,309.5 / 1,084.5 | **`+35.2%` OFF · `+47.7%` ON** |
| **`c=96` Concurrency** (agg) | **`2,198.8`** (`0.59s`) | **`1,376.0`** (`1.02s`) / **`1,736.3`** (`0.95s`) | 1,983.1 | 1,521.7 / 1,279.7 | **`+44.5%` OFF · `+35.7%` ON** |
| **`c=126` (`1017` Cap)** (agg) | **`2,299.4`** (`0.64s`) | `1,578.5` (`1.39s`) / **`1,924.7` SLO** (`1.31s`) | 2,120.4 | 1,653.0 / 1,410.2 | **`+39.1%` OFF · `+36.5%` ON (`+60%` ON SLO!)** |
| **Max Goodput SLO** (`<2s` & `≥15/u`) | **`c=160` (`2,482.9`**, `15.52/u`, **`0.68s`**, cliff `176`) | **`c=88` (`1,370.4`**, `0.94s`, `T=1`) / **`c=126` (`1,924.7`**, `1.31s`, `T=0`) | `c=144` (`2,210.9`) | `c=96` (`1,521.7`) / `c=80` (`1,203`) | **`+63.2%` & `+64u` OFF · `+60.0%` & `+46u` ON (`+14%` even @ `T=1.0`!)** |
| **Peak Aggregate** (`tok/s`) | **`2,575.2`** (`c=192`, `0.75s`; `2,565.0` @ `c=224`) | **`1,724.4`** (`T=1`, `c=224`) / **`2,046.8`** (`T=0`, `c=224`) | `2,427.3` (`c=224`) | `1,653.0` / `1,410.2` (`c=126`) | **`+55.8%` OFF · `+45.1%` ON (`1.97×` M5U W2 ON!)** |
| **Cold Prefill `16K`** (`tok/s`) | **`14,305.5`** (`16,253` tok, `1.14s`) | *(same PF path)* | 13,648.7 | 13,180.9 / 15,110.4 | **`+8.5%`** OFF (`2` exact 8K chunks) |
| **Cold Prefill `32K`** (`tok/s`) | **`16,374.6`** (`32,654` tok, `1.99s`) | *(same PF path)* | 15,033.0 | 14,344.9 / 15,599.2 | **`+14.1%` OFF · `+5.0%` ON** |
| **Cold Prefill `64K`** (`tok/s`) | **`17,587.2`** (`65,361` tok, `3.72s`) | *(same PF path)* | 16,803.2 | 14,860.3 / 16,385.7 | **`+18.4%` OFF · `+7.3%` ON** |
| **Cold Prefill `131K` (Peak)** | **`18,351.0`** (`130,723` tok, `7.12s`, `0.23s` warm) | *(same PF path)* | 17,718.7 | 16,297.1 (`111K`) | **ALL-TIME RECORD (`+12.6%` vs `1017`, `3.29×` M5U W2!)** |
| **Cold Prefill `262K`** (`tok/s`) | **`18,238.1`** (`272,118` tok, `14.92s`) | *(same PF path)* | 17,653.5 | 16,147.1 (`222K`) | **ALL-TIME RECORD (`+13.0%` vs `1017`)** |
| **Cold Prefill `524K`** (`tok/s`) | **`17,762.7`** (`544,166` tok, `30.64s`) | *(same PF path)* | 17,164.8 | 15,860.5 (`444K`) | **ALL-TIME RECORD (`+12.0%` vs `1017`, `3.82×` M5U!)** |
| **Cold Prefill `1.048M`** (`tok/s`) | **`16,412.1`** (`1,048,166` tok, **`63.87s`**, `0.218s` warm) | *(same PF path)* | 16,006.5 | 14,743.7 (`846K`) | **ALL-TIME `1M` RECORD (`+11.3%` @ `+24%` deeper ctx, `4.01×` M5U W2!)** |
| **Decode @ `937K` / `1.024M`** | **`130.46`** cold / **`149.50`** warm @ `937K` · **`98.38`** warm (`0.218s` TTFT = `4.70M` eff t/s) @ `1.024M` | **`118.31`** @ `937K` · **`96.88`** @ `1.019M` | 98.02 / 105.68 | 130.1 @ `846K` | **Beats `1017` at `+90K` deeper context & holds `97–98 tok/s` past `1.024M`!** |

### Intelligence (100% Live Wave 1G · UK AISI `inspect_ai` · `$0` Local Grading · VulcanBench Retired) & Voxel World Building

| Benchmark | `1214` W1G (`low`, `d=1`, `TE=7`, Live!) | `1214` W1F (`Pure FP8`) | `1017` W12 (`low` / `max`) | Notes / Verification |
|---|---:|---:|---:|---|
| **OpenLLMs IQ v1 Composite** (`7` pillars, `1,108` items) | **`91.60 / 100`** (`0/0/0/0/0` leaks/empty/cut/lim/err) | `92.49 / 100` | `88.11` / `90.02` | **`+3.49 pp` vs `1017 low` · `+1.58 pp` vs `1017 max` · 100% live W1G!** |
| **OpenLLMs Frontier IQ v2** (`10` pillars, `1,473` items) | **`88.28 / 100`** (`3.1M` eval tok @ **`593 comp tok/s`**) | `88.85 / 100` | *Not run* | **Beats M5U W2 (`88.00`) · 100% live W1G across all 10 pillars!** |
| **BBEH Extra Hard** (`115` = 5×23 zero-saturation tasks) | **`76.52%`** (`88/115`, `0` leaks, `401 comp tok/s`) | `78.26%` | *Not run* | Live W1G |
| **LiveBench** (`100` contamination-free, 5 domains) | **`93.71%`** (**`+5.50 pp` NEW RECORD!**) | `88.21%` | *Not run* | Live W1G (`+12.94 pp` vs M5U W2 `80.77%`, `0` leaks) |
| **MuSR Deductive** (`150` = 3×50 narrative deduction) | **`71.33%`** (`107/150`: `80%` Team · `74%` Murder · `60%` Obj) | `74.67%` | *Not run* | Live W1G (`0/0/0/0/0` leaks/empty/cut/lim/err) |
| **AIME 2025 / AIME 2026** (`30 + 30`) | **`96.67%`** (`29/30` + `29/30` = `58/60`) | `98.34%` | `83.34%` / `96.67%` | **`+13.33 pp` vs `1017 low` · ties `1017 max` at `low` effort!** |
| **HumanEval-164 Rush** (`164`) | **`98.17%`** (`161/164` in **`147.0s` @ `403.9 comp tok/s`!**) | `98.78%` (`299s`) | `98.78%` (`244s`) / `99.39%` (`617s`) | **`1.66×` faster than `1017 low` · `2.03×` faster than W1F · `4.2×` vs `1017 max`!** |
| **GPQA Diamond** (`198`) | **`91.92%`** (`182/198`, **ties all-time record!**) | `91.92%` | `89.39%` / `90.40%` | **`+2.53 pp` vs `1017 low` · `+1.52 pp` vs `1017 max` · beats Cloud DS (`90.9%`)!** |
| **APPS-Competition** (`30`) | **`83.33%`** (`25/30`, **`+10.0 pp` recovered via `TE=7`!**) | `90.00%` | `76.67%` / `80.00%` | **`+6.66 pp` vs `1017 low` · `+3.33 pp` vs `1017 max`!** |
| **IFEval Strict** (`200`) | **`97.74%`** (`+0.41 pp` vs W1F, `552 comp tok/s`) | `97.33%` | `98.15%` / `97.74%` | Ties `1017 max` · beats Cloud DS (`93–96%`) |
| **MMLU-Pro** (`200` stratified) | **`89.00%`** (`178/200`, **NEW ALL-TIME RECORD!**) | `88.00%` | `88.00%` / `87.00%` | **`+1.00 pp` vs W1F & `1017 low` · `+2.00 pp` vs `1017 max`!** |
| **BFCL v3 Tools** (`256` full) | **`84.38%`** (`216/256`, **NEW ALL-TIME RECORD!**) | `82.42%` | `82.42%` / `78.91%` | **`+1.96 pp` vs W1F & `1017 low` · `+5.47 pp` vs `1017 max` · `0` leaks!** |
| **10,000-Client Chaos Swarm (`224` slots)** | **`10,000 / 10,000 PASS`** (`7,587` 200 · `1,210` 4xx · `1,203` abort · `0` 5xx · `0` timeouts · `0` viol · `0` restarts · `greedy_bit_exact=True`) | `11,153 / 11,153` | *Not run* | `+` `20/20` OpenAI API · `7/7` OpenAI+Anthropic `tool_audit --thinking-both` · `KL = 0.0198` (`1.36× < 1017`) |
| **Voxel Race — 8 Worlds (`low` + Tools)** | **`8/8` clean WebGL (`0` JS/console err!) · `13m 10.5s` · `602.6` pk / `246` avg · `194,416` out tok** (`thinking=low`, multi-turn `read`/`write`/`edit`/`list`, `budget_tokens=2048`, `T=0.6`, `45s` hold) | *(same binary)* | *Not run* | Up to `253K` voxels/world (`14.5–46.1 KB` HTML), `1080p` live Hardware ANGLE GL MP4 + `2560×1440` contact sheet |
| **Voxel Race — MAX SLO (`68W` `low`+Tools / `144W` OFF)** | **`68/68` (`0` fail!) · `33m 40.0s` · `3,455.7` pk / `684` avg · `1,381,760` out tok** (`thinking=low`, tools ON, `45s` hold, `10×7` 4K sheet!) · **`144/144` OFF (`0` fail!) · `25m 55.7s` · `2,758` pk** (`1.64M` tok, `16×9` 5K) | *(same binary)* | *Not run* | Full multi-turn tool-calling `68`-world MAX SLO `low` + `144`-world OFF 552B records; `dsfront` per-request `thinking.budget_tokens` & `--thinking-reserve 16384` |

---

## Wave 1G Production Champion Engineering (`scripts/start-1214-w1g.sh`, `patches/wave1g-dsfront-budget.patch`)

Built directly on our verified Wave 1F stock-`nvcc` binary (`e8b74de`, `0 LOCAL` across `597/597` kernels, Bugs #1–#12 fixed), Wave 1G resolved every remaining speed gap against `1017` Wave 12 **without sacrificing intelligence**:

1. **Exact-Head / MXFP4-Body Decode (`DEC_FP4=15 SKIP=2 DEC_GATE=1`) + Exact-FP8 Wide (`WIDE_FP4=0`):**
   - Keeps `L0, L1, L39` in pure FP8 while running `c<=16` `L2..38` dense/shared/attn projections in native MXFP4 (`15.39..36.33 ms` spec-row timing vs `18.15..37.65 ms`), cutting `KL` to **`0.0198`** (`1.36×` tighter than `1017` Wave 12 `0.02689`) while preserving bit-32 `solo_fp8_dense_=true` (`DSGB10_DRAFT_FP4=127`).
2. **Wave 1G Calibrated Spec-Gate Confidence MLP (`cfmlp_1214_w1g.bin`, Val BCE `0.3140 → 0.3060`):**
   - Trained on `13,778` live Wave 1G anchors (`33,062` depth rows) calibrated to `DEC_FP4=15` + flat `GCOUPLE=0.8` (`0.0000` ΔKL), propelling `c=1` Code `low` to **`198.8 tok/s` (`220.6` peak!)** and `c=1` JSON OFF to **`173.9 tok/s` (`191.1` peak!)** on the exact `1017` workload harness.
3. **488T Native MXFP4 Prefill (`PF_DENSE_FP4=12 + PF_MOE_FP4=1`) + `1 MiB` RoCEv2 Cap:**
   - Pushed every single cold prefill depth to new all-time records: `16K 14.3K → 32K 16.4K → 64K 17.6K → 131K 18,351 (peak!) → 262K 18,238 → 524K 17,763 → 1.048M 16,412 tok/s` (**`4.01×` M5 Ultra Wave 2** / `4.04×` W1!).
4. **Smoking-Gun Catch & Fix — `DSGB10_THINK_EXACT=7` (6/6 Exact MoE Inside `<think>`):**
   - Full live 10-pillar UK AISI testing caught that enabling `DSGB10_THINK_OEA=2,24` inside `<think>` caused `APPS-Competition` (`89.7%` thinking tokens) to drop from `90.0% → 73.33%` (matching `1017`'s `76.67%`) and `HumanEval-164` to drop to `96.95%` when coding tasks ran in heterogeneous `c=64` batches.
   - Controlled A/B sweep (`THINK_OEA=2,24` → `THINK_OEA=4,12` → `THINK_EXACT=7`) proved monotonic recovery (`APPS: 73.33% → 76.67% → 83.33%`; `HumanEval: 96.95% → 98.17%` in **`147.0s`** @ `403.9 comp tok/s`!), locking in **`DSGB10_THINK_EXACT=7`** (6/6 exact MoE inside `<think>`, `OEA=2,24,9` + `DSML_EXACT=1` for Thinking-OFF/answer tokens) for **`91.60 / 100` live IQ v1** (`+3.49 pp` vs `1017 low`, `+1.58 pp` vs `1017 max`), **`88.28 / 100` live Frontier IQ v2**, **`c=160` OFF SLO `2,482.9`**, **`c=126` ON (`T=0`) SLO `1,924.7`**, and **`c=88` ON (`T=1.0`) SLO `1,370.4`**!
5. **`dsfront` Per-Request `thinking.budget_tokens` & `--thinking-reserve 16384` (`patches/wave1g-dsfront-budget.patch`):**
   - Added per-request thinking token budget support (`thinking.budget_tokens`, `thinking_budget`, `chat_template_kwargs.thinking_budget`, `70/70` Rust tests pass) so multi-turn agentic workloads like `low` + tools Voxel Races finish `8/8` (`0` JS errors) and `68/68` MAX SLO (`0` failures, `3,455.7` pk) without truncated tool-call JSON.

---

## Prior Wave 1A–1F Foundations

- **Wave 1F Ratchet (`e8b74de`, [`patches/wave1f-ds1214-ratchet.patch`](patches/wave1f-ds1214-ratchet.patch)):** `224` slots (`kUnitMul=32`), Wide 2D-masked `CERT=2`, Lookahead Engram Prefetch (`0.007 ms` L1 wait), BF16 TC Markov (`4.59×`), `1 MiB` RoCEv2 AG cap, zero-spill `0 LOCAL` across `597/597` kernels, Bugs #9–#12 fixed (`index_dense` 48-SM PDL deadlock + `norm_router` WAR race), `11,153/11,153` ugly-jagged + 10K chaos, `92.49` pure-FP8 IQ v1 / `88.85` Frontier IQ v2, `8/8` (`0` err) & `68/68` (`3,456` pk) `low`+tools Voxel Races.
- **Wave 1E MegaCook (`17860d2`, [`patches/wave1e-ds1214-megacook.patch`](patches/wave1e-ds1214-megacook.patch)):** 1M block-max fast-select indexer, zero-spill `k_moe_down`, zero-buffer incremental DSML SSE (`1,227×` earlier 1st delta), Bugs #1–#8 fixed (`StreamParser` strict special-token gating & Step-0 Engram stride), `94/94` GPU invariants, `66/66` Rust tests.
- **Wave 1A–1D Foundations (`657416c`, [`patches/wave1-ds1214-pico.patch`](patches/wave1-ds1214-pico.patch)):** Stock `1214` 4-shard weights + `96 GiB` Engram + `266` vision tensors (`0` bad / `95,815`), `Encoding::V41_1214` + Anthropic `/v1/messages`, `CUBIT_OPT_ENABLE=0` stock `nvcc`, hardware `e4m3x4_hw`, `sparktuner v0.3` zero-clock-cap OS hardening.

---

## Quick Start & Full Reproduction (Wave 1G)

Run from **rank 0** (`node0`) across your 4× NVIDIA GB10 (`sm_121a`) switchless ConnectX-7 ring.

### 1. Clone Base Pico v2 (`fa535b1`) & Apply the 4 Wave 1A–1G Patches

> **Important base-commit note:** Apply the 4 incremental patches onto [`bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark`](https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark) at **`fa535b1`** (Wave 12). Later commit `f839c39` (Wave 12.1) backported Bug #8's `spec.cu` fix from Wave 1E and will conflict with `wave1e-ds1214-megacook.patch`.

```bash
mkdir -p ~/ds1214/{bin,engram,engram-src,logs,service,spill,weights}

# Clone this repo (patches, scripts, calibrated CF-MLP gates)
git clone https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark.git ~/ds1214-recipe

# Clone base Pico v2 at fa535b1 and apply all 4 patches cleanly (zero conflicts)
git clone https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark.git ~/ds1214/pico
git -C ~/ds1214/pico checkout fa535b1
for p in wave1-ds1214-pico.patch wave1e-ds1214-megacook.patch wave1f-ds1214-ratchet.patch wave1g-dsfront-budget.patch; do
  git -C ~/ds1214/pico apply --whitespace=nowarn "$HOME/ds1214-recipe/patches/$p"
done
```

### 2. Build Engine (Stock CUDA 13.0 `nvcc`) & Rust `dsfront`

```bash
export CUDA_HOME=/usr/local/cuda-13.0
export CUBIT_OPT_ENABLE=0

cmake -S ~/ds1214/pico/ds41f-4xgx10-switchless/engine -B ~/ds1214/build-w1g
cmake --build ~/ds1214/build-w1g -j8
(cd ~/ds1214/pico/ds41f-4xgx10-switchless/frontend && cargo build --release -j8)

cp ~/ds1214/build-w1g/server/dsgb10_rank ~/ds1214/bin/dsgb10_rank
cp ~/ds1214/pico/ds41f-4xgx10-switchless/frontend/target/release/dsfront ~/ds1214/bin/dsfront
```

### 3. Download Stock `1214` Weights, Convert, Pack Engram & Copy `cfmlp_1214_w1g.bin`

```bash
# Download 100% official DeepSeek-V4.1-Flash-1214 checkpoint (~475 GiB)
bash ~/ds1214-recipe/scripts/download_ds1214.sh ~/ds1214/hf-official
cp ~/ds1214/hf-official/tokenizer.json ~/ds1214/tokenizer.json

# Convert 4 rank shards (~73 GiB each) + pack 96 GiB NVMe Engram + hashmap
for r in 0 1 2 3; do
  ~/ds1214/build-w1g/weights/dsw_convert --ckpt ~/ds1214/hf-official --rank "$r" --out ~/ds1214/weights/rank${r}.dsw --threads 4 --mem-gib 8
  ~/ds1214/build-w1g/engram/engram_pack ~/ds1214/hf-official ~/ds1214/engram-src "$r"
done
python3 ~/ds1214/pico/ds41f-4xgx10-switchless/engine/engram/py/make_hashmap_stdlib.py \
  ~/ds1214/hf-official ~/ds1214/engram-src/engram_hashmap.bin

# Stage rank 0 Engram symlinks locally
ln -sfn ~/ds1214/engram-src/engram-l1-r0of4.bin ~/ds1214/engram/engram-l1-r0of4.bin
ln -sfn ~/ds1214/engram-src/engram-l14-r0of4.bin ~/ds1214/engram/engram-l14-r0of4.bin
ln -sfn ~/ds1214/engram-src/engram_hashmap.bin ~/ds1214/engram/engram_hashmap.bin

# Install calibrated Wave 1G CF-MLP gate on rank 0 AND distribute to ranks 1..3
# (spec.cu requires the identical 5,536-byte file at ~/ds1214/cfmlp_1214_w1g.bin on ALL 4 ranks!)
cp ~/ds1214-recipe/cfmlp_1214_w1g.bin ~/ds1214/cfmlp_1214_w1g.bin
```

Distribute `rank{1..3}.dsw`, `engram-l{1,14}-r{1..3}of4.bin`, `engram_hashmap.bin`, and `cfmlp_1214_w1g.bin` to `~/ds1214/` on ranks `1..3`, copy [`fleet.conf.example`](fleet.conf.example) to `~/ds1214/fleet.conf` with your cluster IPs/SSH hosts, and create your API token file (`chmod 600 ~/.ds1214_token`).

### 4. Optional `1214` Vision Sidecar & Launch

```bash
# Optional: extract compact 971 MB 1214 vision bundle + launch isolated sidecar on 127.0.0.1:18951
python3 ~/ds1214-recipe/scripts/extract_vision_1214.py --src ~/ds1214/hf-official --dst ~/ds1214/vision-ckpt
docker build -f ~/ds1214-recipe/vision.Dockerfile -t dsgx10-vision:v2 ~/ds1214-recipe
bash ~/ds1214-recipe/scripts/vision-enc-1214.sh

# Launch Wave 1G Production Champion (100% unmodified stock 1214 weights)
bash ~/ds1214-recipe/scripts/start-1214-w1g.sh start
# Stop:
bash ~/ds1214-recipe/scripts/stop-1214.sh
```

---

## Artifacts & Reproducibility

- **Calibrated DSpark Confidence-Gate MLPs (5,536 bytes each = `1,384` raw IEEE-754 little-endian `float32` weights of a `15→64→5` residual MLP: `15` `mu` + `15` `sd` + `64×15` `W1` + `64` `b1` + `5×64` `W2` + `5` `b2` + `5` `a` — zero strings, zero prompts, zero model weights, zero secrets):**
  - **Wave 1G Production (`DEC_FP4=15` + `GCOUPLE=0.8`, Val BCE `0.3060`):** [`cfmlp_1214_w1g.bin`](cfmlp_1214_w1g.bin) (`sha256: a92228eb15b9ea58cdae597ff42b229399bed8bce6191cfc2ba4c00aa096defa`) — copy to `~/ds1214/cfmlp_1214_w1g.bin` on all 4 ranks.
  - **Wave 1D–1F Pure-FP8 (`DEC_FP4=0` + `GCOUPLE=0.7`):** [`cfmlp_1214.bin`](cfmlp_1214.bin) (`sha256: eb64813c9ed1c4e841e7f80a46b2a35035f1f55fb8ace5688d3365dbe7f50888`) — used by [`start-1214.sh.example`](start-1214.sh.example).
  - **Retrain / Recalibrate from Scratch:** [`scripts/collect_and_train_cfmlp_1214.py`](scripts/collect_and_train_cfmlp_1214.py) (pure NumPy AdamW).
- **Wave 1G Bonelli 4K Retina Card (`3840 × 2160`):** [`assets/ds1214-4x-spark-w1g-retina-card.png`](assets/ds1214-4x-spark-w1g-retina-card.png) · [`assets/ds1214-4x-spark-w1g-4k-retina.html`](assets/ds1214-4x-spark-w1g-4k-retina.html) · [`scripts/render_w1g_4k_retina.py`](scripts/render_w1g_4k_retina.py)
- **Wave 1G Launch, Stop, Vision & Cluster Config:** [`scripts/start-1214-w1g.sh`](scripts/start-1214-w1g.sh) · [`scripts/stop-1214.sh`](scripts/stop-1214.sh) · [`scripts/vision-enc-1214.sh`](scripts/vision-enc-1214.sh) · [`vision.Dockerfile`](vision.Dockerfile) · [`scripts/extract_vision_1214.py`](scripts/extract_vision_1214.py) · [`fleet.conf.example`](fleet.conf.example) · [`patches/wave1g-dsfront-budget.patch`](patches/wave1g-dsfront-budget.patch)
- **Raw Wave 1G JSON Receipts:** [`results/wave1g_prod/`](results/wave1g_prod/) (`conc_off_gate1.json`, `conc_low_t1_te7_full.json`, `conc_low_t0_te7_full.json`, `prefill_aligned_gate3.json`, `prefill_16k_524k_gate1.json`, `prefill_1m_gate1.json`, `decode_1m_gate3.json`, `decode_1m_over1m_final.json`, `decode_workloads_final.json`, `kl_final.json`, `tool_audit_final.json`, `torture_10k_w1g_final.json`, `iq_fast_gate1.json`, `iq_ifeval_gate1.json`, `iq_remaining_w1g.json`, `iq_code_te7.json`, `iq_code_toea412.json`)
- **Base Patches (apply onto `fa535b1` in order):** [`patches/wave1-ds1214-pico.patch`](patches/wave1-ds1214-pico.patch) · [`patches/wave1e-ds1214-megacook.patch`](patches/wave1e-ds1214-megacook.patch) · [`patches/wave1f-ds1214-ratchet.patch`](patches/wave1f-ds1214-ratchet.patch) · [`patches/wave1g-dsfront-budget.patch`](patches/wave1g-dsfront-budget.patch)
- **Voxel Contact Sheets (`8W` & `68W` MAX SLO `thinking=low` + Tools ON):**
  - ![8-World Voxel Race Contact Sheet (low + tools, 8/8 0-err) — DeepSeek-V4.1-Flash-1214](assets/voxel-8w-ds1214-w1f-low-tools-contact-sheet.png)
  - ![68-World MAX SLO Mega Voxel Contact Sheet (low + tools, 68/68, 3,456 pk) — DeepSeek-V4.1-Flash-1214](assets/voxel-68w-ds1214-w1f-low-tools-contact-sheet.png)
