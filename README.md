# DeepSeek-V4.1-Flash-1214 on 4× NVIDIA DGX Spark (Pico v2)

![DeepSeek-V4.1-Flash-1214 4× DGX Spark Wave 3 Post-Wave Ratchet 4K Retina Card](assets/ds1214-4x-spark-w3-retina-card.png)

> **Public Release — Wave 3 Post-Wave Ratchet (`2bc497e`)** · Live Dashboard: [openllms.bonellisystems.com](https://openllms.bonellisystems.com) · Standard: [`bonellisystems/openllms-bench`](https://github.com/bonellisystems/openllms-bench)  
> **Target Model:** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) — **100% unmodified stock weights** (`552B` MoE + `96 GiB` 4-rank NVMe Engram + native `1214` Vision + official 4-head MTP drafter, `1M` native ctx, `0` abliteration, `0` fine-tuning, `0` `1017` artifacts).  
> **Engine:** **Pico v2** (`ds41f-4xgx10-switchless`, bare-metal C++/CUDA `dsgb10_rank` built with **100% stock NVIDIA CUDA 13.0 `nvcc`**, `CUBIT_OPT_ENABLE=0`, **`0 LOCAL` across `634/634` kernels & `0` hot `STACK` across `239/239` hot kernels**, `0 / 2,846` odd-`UR` `LDGSTS`, `0` TMA fence hazards, `36/36` occupancy register-ceiling PASS, `0/0/0` `compute-sanitizer`, **Wave 3 Post-Wave Ratchet (`2bc497e`, 10 commits above Wave 2 `b4778e0`)**: 128-row MXFP4 MoE up + reg-stationary BF16x8 down + adaptive `AT=20` strips + `L39 M=1` CED replay fast path + compact a2a, zero-penalty `WIDE=896` compact row packing & zero-stack fused AllReduce, headroom-aware session eviction + zero-bloat `fadvise` spill + all-rank cache eviction, `attn_p32` WAR SMEM fix, **Bugs #14 / #14B / #14C** permanently locked behind `wave3b_invariants_test` `9/9` + `wave3_invariants_test` `14/14` + `10,000/10,000` Chaos Swarm PASS with `+0.00 MiB` swap delta).  
> **Hardware:** 4× NVIDIA GB10 cluster (`2×` DGX Spark FE + `2×` HP ZGX Nano G1n AI Station, `512 GB` unified LPDDR5X @ `1,092 GB/s`, switchless 400G ConnectX-7 RoCEv2 ring `MTU 9000`, strictly uncapped `3003 MHz` GPU / `3900 MHz` P-cores, `sparktuner v0.3` zero-clock-cap hardened, `191.3 W` mean / `67.2 °C` mean active load).

---

## Canonical Benchmark Tables — Wave 3 (`2bc497e`) vs Wave 2 (`b4778e0`) vs Baseline (Wave 1A/1D)

> Follows [`openllms-bench/cards/README_TABLE_SPEC.md`](https://github.com/bonellisystems/openllms-bench/blob/main/cards/README_TABLE_SPEC.md).  
> **Precision & Verification Transparency:** Wave 3 (`2bc497e`) runs **100% unmodified stock `1214` weights** with `DEC_FP4=15 SKIP=2 DEC_GATE=1` (`c<=16`, `L0, L1, L39` pure FP8), `WIDE_FP4=0` (100% Exact-FP8 wide `c>16`), `WIDE=896` compact row packing, `PF_DENSE_FP4=12 + PF_MOE_FP4=1`, `PF_IDX_PRUNE=2`, `PF_AG_SPLIT=1`, `DSGB10_THINK_EXACT=7` + `DSGB10_THINK_EXACT_WIDE_MAXR=0`, `OEA=2,24,9` + `DSML_EXACT=1` for OFF/answer tokens, calibrated `cfmlp_1214_w1g.bin`, and **`KL = 0.013008`** (**`-21.3%` cleaner than Wave 2 `0.016537`**, **`2.07×` cleaner than `1017` Wave 12 `0.02689`**!). Every number traces directly to a saved JSON receipt in [`results/wave3_ratchet/`](results/wave3_ratchet/).

### 1. Solo `C=1` 5-Workload Speed (Sorted Slowest → Fastest by Wave 3 Median `tok/s`)

#### Thinking OFF (`T=0.0`)

| Rank | Workload | Baseline W1A (`tok/s` · TTFT) | Prev Wave W2 (`tok/s` · TTFT) | Current Wave W3 (`tok/s` · TTFT) | Delta (vs W2 · vs W1A) |
|---:|---|---:|---:|---:|---|
| 1 | **PROSE** | `76.3` · `148.2 ms` | `93.3` · `137.7 ms` | **`93.8`** (`97.7` pk) · `135.7 ms` | **`+0.5`** (`-2.0 ms`) · **`+17.5` (`1.23×`)** |
| 2 | **CHAT** | `95.7` · `106.6 ms` | `114.0` · `195.7 ms` | **`118.0`** (`122.9` pk) · `195.5 ms` | **`+4.0`** (`+3.5%`) · **`+22.3` (`1.23×`)** |
| 3 | **CODE** | `118.5` · `156.9 ms` | `154.7` · `143.1 ms` | **`157.9`** (`188.4` pk) · `140.0 ms` | **`+3.2`** (`-3.1 ms`) · **`+39.4` (`1.33×`)** |
| 4 | **JSON** (`9/9`) | `100.0` · `209.7 ms` | `175.2` · `195.4 ms` | **`173.0`** (`177.7` mean, `193.8` pk) · `191.2 ms` | `-2.2` med (`+4.5` mean, `-4.2 ms`) · **`+73.0` (`1.73×`)** |
| 5 | **AGENTIC** (`9/9`) | `539.6`* · `369.8 ms` | `173.5` · `478.6 ms` | **`174.3`** (`180.1` pk) · **`270.8 ms`** | **`+0.8`** (**`-43.4%` TTFT!**) · *(W1A short-reply)* |

#### Thinking ON (`effort=low` & `effort=max`, Canonical `T=1.0`, `top_p=1.0`)

| Rank | Workload | Baseline W1A `low` / `max` (`tok/s` · TTFT) | Prev Wave W2 `low` / `max` (`tok/s` · TTFT) | Current Wave W3 `low` / `max` (`tok/s` · TTFT) | Delta (vs W2 · vs W1A) |
|---:|---|---:|---:|---:|---|
| 1 | **PROSE** | `67.7` (`176.4ms`) / `78.0` (`157.3ms`) | `95.5` (`174.4ms`) / `97.9` (`172.5ms`) | **`99.1`** (`170.7ms`) / **`101.8`** (`109.1` pk, `170.4ms`) | **`+3.6` `low` / `+3.9` `max`** · **`1.46×` `low` / `1.31×` `max`** |
| 2 | **CHAT** | `76.2` (`217.0ms`) / `101.4` (`201.1ms`) | `111.3` (`211.8ms`) / `121.5` (`207.3ms`) | **`114.4`** (`204.3ms`) / **`118.2`** (`206.5ms`) | **`+3.1` `low`** / `-3.3` `max` · **`1.50×` `low` / `1.17×` `max`** |
| 3 | **AGENTIC** | `140.9` (`102.6ms`) / `136.0` (`112.8ms`) | `196.8` (`485.3ms`) / `162.8` (`485.3ms`) | `138.1` (`150.4` mean, `280.7ms`) / **`186.1`** (`193.8` pk, **`278.5ms`**) | **`+23.3 (+14.3%)` `max` & `-42.6%` TTFT!** · **`1.37×` `max`** |
| 4 | **JSON** (`9/9`) | `98.7` (`90.2ms`) / `88.3` (`118.8ms`) | `169.1` (`204.8ms`) / `160.3` (`203.7ms`) | **`177.5`** (`198.6ms`) / **`162.3`** (`181.4` pk, `203.3ms`) | **`+8.4 (+5.0%)` `low` / `+2.0` `max`** · **`1.80×` `low` / `1.84×` `max`** |
| 5 | **CODE** | `137.6` (`160.0ms`) / `82.7` (`217.5ms`) | `180.1` (`176.8ms`) / `156.4` (`174.6ms`) | **`181.1`** (`185.2` mean, **`214.2` pk!**, `172.3ms`) / `155.7` (`171.6ms`) | **`+1.0` med / `+26.6` pk `low`** · **`1.32×` `low` / `1.88×` `max`** |

### 2. Concurrency & Goodput SLO Ladders (`p95 TTFT < 2.00s`, `Per-Stream >= 15.0 tok/s`, `0` Errors)

#### Thinking OFF (`T=0.0`, `224` Slots)

| Rung | Baseline W1A (`Agg` / `/u` / `p95`) | Prev Wave W2 (`Agg` / `/u` / `p95`) | Current Wave W3 (`Agg` / `/u` / `p95`) | W3 `p50 TTFT` · `p95 ITL` | Delta (vs W2 · vs W1A) |
|---|---:|---:|---:|---:|---|
| `C=1` | `91.6` / `91.58` / `129ms` | `158.1` / `158.11` / `155ms` | **`170.8` / `170.80` / `80ms`** | `80ms` · `33.6ms` | **`+12.7` (`-48%` p95)** · **`1.86×`** |
| `C=2` | *Not run* | *Not run* | **`321.8` / `160.90` / `46ms`** | `45ms` · `36.0ms` | New mandatory rung |
| `C=4` | `207.9` / `51.98` / `644ms` | `304.2` / `76.06` / `238ms` | **`363.3` / `90.83` / `72ms`** | `71ms` · `41.2ms` | **`+59.1 (+19.4%)` (`-70%` p95)** · **`1.75×`** |
| `C=8` | `395.2` / `49.40` / `686ms` | `633.0` / `79.12` / `192ms` | **`748.4` / `93.55` / `99ms`** | `97ms` · `62.3ms` | **`+115.4 (+18.2%)` (`-48%` p95)** · **`1.89×`** |
| `C=16` | `455.7` / `28.48` / `1.14s` *(W1A MAX)* | `1,003.0` / `62.69` / `232ms` | **`996.4` / `62.28` / `166ms`** | `164ms` · `81.5ms` | `-6.6` (**`-28%` p95**) · **`2.19×`** |
| `C=32` | `570.4` / `17.83` / `2.10s` *(W1A cliff)* | `1,457.1` / `45.53` / `339ms` | **`1,433.3` / `44.79` / `226ms`** | `221ms` · `112.1ms` | `-23.8` (**`-33%` p95**) · **`2.51×`** |
| `C=64` | `0.0` (`64` err) | `1,745.8` / `27.28` / `525ms` | **`1,924.0` / `30.06` / `421ms`** | `408ms` · `145.5ms` | **`+178.2 (+10.2%)` (`-20%` p95)** · *(W1A failed)* |
| `C=128` | `1,013.4` (`c=120`) / `8.44` / `10.4s` | `2,281.5` (`c=126`) / `18.11` / `796ms` | **`2,415.1` / `18.87` / `499ms`** | `479ms` · `206.2ms` | **`+133.6` (`-37%` p95)** · **`2.38×`** |
| **🏆 MAX SLO `C=160`** | *(W1A max was `C=16` `455.7`)* | `2,521.8` / `15.76` / `804ms` | **`2,502.7` / `15.64` / `632ms`** | `506ms` · `246.1ms` | `-19.1` (**`-21.4%` p95**) · **`5.49×` W1A MAX (`10×` users!)** |
| **⚠️ CLIFF `C=176`** | *(W1A cliff was `C=32`)* | `2,421.8` / `13.76` / `855ms` | **`2,538.5` / `14.42` / `687ms`** | `606ms` · `266.1ms` | **`+116.7 (+4.8%)` (`-20%` p95)** |
| **⚡ PEAK `C=224`** | `1,013.4` (`c=120`) / `8.44` / `10.4s` | `2,575.4` (`c=192`; `2,512.9` @ `224`) / `13.41` / `781ms` | **`2,702.5` / `12.06` / `928ms`** | `522ms` · `278.0ms` | **`+127.1` vs W2 pk (`+189.6` @ `224`, `-32%` p95) · `2.67×` W1A!** |

#### Thinking ON (`effort=low`, `T=1.0` Canonical & `T=0.0` Greedy)

| Rung (`low T=1.0`) | Baseline W1D (`Agg` / `/u` / `p95`) | Prev Wave W2 (`Agg` / `/u` / `p95`) | Current Wave W3 (`Agg` / `/u` / `p95`) | W3 `p50 TTFT` · `p95 ITL` | Delta (vs W2 · vs W1D) |
|---|---:|---:|---:|---:|---|
| `C=1` | *Not run* | `153.7` / `153.73` / `150ms` | **`153.4` / `153.40` / `189ms`** | `189ms` · `31.9ms` | `-0.3` |
| `C=2` / `C=4` | *Not run* | `—` / `230.1` (`57.52`, `198ms`) | **`186.9`** (`93.4`, `308ms`) / **`290.1`** (`72.5`, `200ms`) | `200ms` · `47.6ms` | **`+60.0 (+26.1%)` @ `C=4`** |
| `C=8` / `C=16` | `—` / `479.7` (`29.98`, `854ms`) | `398.9` (`235ms`) / `722.2` (`325ms`) | **`406.4`** (`50.8`, `247ms`) / `618.2` (`38.6`, `352ms`) | `349ms` · `107.1ms` | `+7.5` @ `C=8` · **`1.29×` @ `C=16`** |
| `C=32` / `C=64` | `773.0` / `1,038.7` *(W1D MAX)* | `952.0` (`552ms`) / `1,139.9` (`790ms`) | **`957.0`** (`29.9`, `550ms`) / `1,045.2` (`16.3`, `816ms`) | `803ms` · `207.7ms` | `+5.0` @ `C=32` · `1.24×` / `1.01×` |
| **🏆 MAX SLO `C=96`** | `1,209.9` / `12.60` / `1.18s` *(fail)* | `1,453.4` (`c=88` W2 MAX; `1,398.3` @ `96`) | **`1,466.8` / `15.28` / `1.04s`** | `1.02s` · `229.2ms` | **`+8` MAX SLO slots (`+68.5` @ `c=96`) · `1.41×` W1D MAX!** |
| **⚠️ CLIFF `C=104`** | *(W1D cliff `C=72`)* | `1,386.9` / `13.34` / `1.11s` | **`1,420.5` / `13.66` / `1.14s`** | `1.12s` · `247.7ms` | **`+33.6`** |
| `C=128` | `1,238.9` (`c=120`) / `10.32` / `1.62s` | `1,458.5` (`c=126`) / `11.58` / `1.32s` | **`1,521.3` / `11.89` / `1.39s`** | `1.16s` · `272.5ms` | **`+62.8`** · **`1.23×`** |
| **⚡ PEAK `C=224`** | `1,238.9` (`c=120`) | `1,764.2` / `7.88` / `2.04s` | **`1,835.9` / `8.20` / `2.35s`** | `1.24s` · `337.3ms` | **`+71.7 (+4.1%)` vs W2 · `1.48×` W1D (`1.73×` M5U W3!)** |
| **🏆 `low T=0.0` MAX `C=128`** | *Not run* | `1,946.5` (`c=126`, `15.45/u`, `1.39s`) | **`1,924.1` / `15.03` / `1.40s`** (cliff `144`, **⚡ pk `2,136.0` @ `224`**) | `1.18s` · `232.5ms` | **`+2` MAX SLO slots (`c=126 → 128`) & `+141.4 (+7.1%)` peak!** |

### 3. Cold Prefill & Context Depth Ladder (`4K → 1M` + Warm Cache + `36/36` RULER Multi-Needle)

| Depth | Baseline W1A (`tok/s` / TTFT / BPE) | Prev Wave W2 (`tok/s` / TTFT / BPE) | Current Wave W3 (`tok/s` / TTFT / BPE) | W3 Post-PF Decode · RULER | Delta (vs W2 · vs W1A) |
|---|---:|---:|---:|---:|---|
| `4K` | *Not run* | *Not run* | **`10,273.4`** / `395.7 ms` / `4,065` *(aligned `9,725.1`)* | `133.75 tok/s` · **`4/4`** | Standardized Wave 3 rung |
| `8K` | *Not run* | *Not run* | **`12,374.6`** / `662.6 ms` / `8,199` *(aligned `12,097.8`)* | `139.84 tok/s` · **`4/4`** | Standardized Wave 3 rung |
| `16K` | `12,574.4` / `1.35s` / `16,940` | `14,621.7` / `1.11s` / `16,232` | **`15,817.3`** / `1.03s` / `16,299` *(aligned `15,212.0`)* | `144.99 tok/s` · **`4/4`** | **`+1,195.6 (+8.2%)`** · **`1.26×`** |
| `32K` | `6,840.2` / `4.97s` / `33,967` | `16,410.4` / `1.99s` / `32,667` | **`17,582.9`** / `1.86s` / `32,696` *(aligned `17,391.6`)* | `141.40 tok/s` · **`4/4`** | **`+1,172.5 (+7.1%)`** · **`2.57×`** |
| `64K` | `8,066.3` / `8.43s` / `68,026` | `17,876.2` / `3.66s` / `65,370` | **`18,567.4`** / `3.52s` / `65,301` | `141.24 tok/s` · **`4/4`** | **`+691.2 (+3.9%)`** · **`2.30×`** |
| **`128K` ★** | `6,747.0` / `20.16s` / `136,007` | `18,560.9` / `7.33s` / `136,087` (`18,345.7` al) | **`19,113.9`** / `6.84s` / `130,720` *(aligned `19,010.7`)* | `148.31 tok/s` · **`4/4`** | **ALL-TIME PEAK (`+553` vs W2 · `2.83×` W1A · `3.38×` M5U W3!)** |
| `256K` | `5,355.0` / `50.81s` / `272,096` | `18,659.9` / `14.02s` / `261,524` | **`18,932.0`** / `13.80s` / `261,339` | `133.02 tok/s` · **`4/4`** | **`+272.1 (+1.5%)`** · **`3.54×`** |
| `512K` | `5,287.9` / `102.87s` / `543,955` | `18,096.9` / `28.91s` / `523,154` | **`18,252.5`** / `28.65s` / `522,906` | `120.00 tok/s` · **`4/4`** | **`+155.6 (+0.9%)`** · **`3.45×`** |
| **`1M` ★** | *W1C `10,489` / `98.9s` / `1.04M`* | `17,071.7` (`59.97s` @ `1.024M`) / `16,799.8` (`62.39s` @ `1.048M`) | **`17,449.8`** (**`59.91s` SUB-60s!** @ `1,045,443`) / **`17,220.6`** (`60.88s` @ `1,048,431`) | **`91.60` OFF / `109.39` `low` / `129.67` RULER · `4/4`** | **`+378.1` (`+420.8` @ `1.048M`, `+10.4%` `low` dec!) · `1.66×` W1C · `4.57×` M5U W3!** |
| **128K Warm** | `568.3K` / `239.3 ms` / `136,009` | `—` | **`690.5K`** / **`189.3 ms`** / `130,722` (`130,048` cached) | — | **`-50.0 ms` (`1.26×` faster)** |
| **1M Warm** | *W1E `4.03M` / `257.7 ms`* | `12.93M` / `79.2 ms` / `1,023,777` | **`14.91M`** / **`70.1 ms`** / `1,045,443` (`1,045,442` cached) | `94.53` OFF / `94.83` `low` (`257.5ms`) | **`-9.1 ms` (`1.13×` vs W2 · `3.68×` vs W1E · `2.26×` vs M5U W3!)** |

### 4. Intelligence, Parity, Torture & Voxel Scorecard (`Pure d=1`, `0` DSML Leaks)

| Pillar / Verification Gate | Baseline (W1D/W1E/W1F) | Prev Wave (W2 Full T2 `1,638`) | Current Wave (W3 `2bc497e`) | Delta (vs W2 · vs Baseline) |
|---|---:|---:|---:|---|
| **443-Item UK AISI Fast Gate (`low`, `c=64`)** | `86.62` *(W1F, `428.9 t/s`)* | *Ran full Tier-2 below* | **`88.52 / 100`** (`560.2 t/s`, `26.3m`, `0` leaks) | **`+1.90 pp` vs W1F (`+3.25 pp` vs M5U W3 `85.27`!)** |
| **Frontier IQ v2 (10-Pillar · `1,638` items)** | `88.85`* *(W1F fast-mix)* | **`86.88 / 100`** (`630.8 t/s`, `0` leaks) | **`86.88`** *(W2 Full T2 carried; W3 Fast `88.52`)* | `0.00` (Full T2 parity + W3 Fast uplift) |
| **OpenLLMs IQ v1 (7-Pillar · `1,108` items)** | `92.49` *(W1D pure FP8, `292.8 t/s`)* | **`90.30 / 100`** (`630.8 t/s`, `0` leaks) | **`90.30`** *(W2 Full T2 carried)* | `2.15×` faster eval than W1D |
| **BBEH Extra Hard (`115` fast / `230` full)** | `78.26%` *(W1F 115)* | `73.04%` *(W2 full 230)* | **`79.13%`** *(W3 Fast 115 — **ALL-TIME RECORD!**)* | **`+0.87 pp` vs W1F · `+2.61 pp` vs W1G · `+6.09 pp` vs W2 full** |
| **BFCL v3 Tools (`64` fast / `256` full)** | `82.42%` *(W1D 256)* / `81.25%` *(W1F 64)* | `84.38%` *(W2 full 256, `0` leaks)* | **`85.94%`** *(W3 Fast 64, `0` leaks)* | **`+1.56 pp` vs W2 · `+4.69 pp` vs W1F (`+9.38 pp` vs M5U W3!)** |
| **HumanEval-164 Rush (`164` items)** | `99.39%` (`344s @ 233.7 t/s`) | `98.78%` (`147s @ 407.8 t/s`) | **`98.17%`** (`279s @ 300.9 t/s`, `0` leaks) | `-0.61 pp` (`T=1.0` sampling variance; `0` leaks/cut) |
| **LiveBench (`100` fast / `150` full)** | `88.21%` *(W1F 100)* | `91.62%` *(W2 full 150)* | **`90.84%`** *(W3 Fast 100, `0` leaks)* | **`+2.63 pp` vs W1F (`+9.47 pp` vs M5U W3 `81.37%`!)** |
| **AIME 25+26 / IFEval / GPQA / APPS / MMLU / MuSR** | `98.3 / 97.3 / 91.9 / 90.0 / 88.0 / 74.7` | `95.0 / 98.36★ / 89.9 / 76.7 / 89.0 / 72.0` *(TSI `-b3`: MuSR `72.7%`, GPQA `92.2%*`)* | *(Carried W2 Full T2 baseline — identical stock weights, tighter `0.0130` KL)* | Zero weight modification; `-21.3%` cleaner KL |
| **KL Parity · RULER `4K→1M` · JSON-36 · Tools** | `0.000556` (FP8) · `7/7` tools | `0.016537` KL · `7/7` tools · `20/20` API | **`0.013008` KL (`-21.3%`!) · `36/36` RULER (`100%`) · `36/36` JSON · `7/7` tools · `20/20` API** | **`-21.3%` mean KL / `-37.1%` max KL vs W2 (`2.07×` < `1017`!)** |
| **SASS Audit · GPU Invariants · Sanitizer** | `597` kernels *(W1F)* | `0` LOC (`622`), `0` hot STK (`221`), `0/0/0` san | **`0` LOC (`634/634`), `0` hot STK (`239/239`), `0/2,846` odd-`UR`, `36/36` occ, `9/9`+`14/14` inv, `0/0/0` san** | Zero spills, zero hazards, permanent Bug #14/#14B/#14C gates |
| **10,000-Client Chaos Torture Swarm (`224` slots)** | `10,000/10,000` *(W1E `126` slots)* | `10,000/10,000` (`0` 5xx, `max ITL 27.5s`) | **`10,000 / 10,000 PASS`** (`7,638` 200 · `1,208` 4xx · `1,154` abort · `0` 5xx/viol/restarts · `9/9` budget · `0/323` DSML diffs · `+0.00 MiB` swap!) | Unbreakable across 53 min combined 10K Chaos + Fast IQ (`0` restarts) |
| **Voxel Race — 8 Worlds (`low`+tools)** | `8/8` (`13m 11s`, `603` pk, `246` avg) | `8/8` (`6m 26s`, `744` pk, `377` avg) | **`8/8` (`7m 26.4s`, `670.1` pk / `336.0` avg, `149,987` tok, `7/8` 0-JS-err, `5/8` rich GL)** | **`1.77×` faster vs W1F** + full-screen `1080p60` 8/8 interactive tour |
| **Voxel Race — MAX SLO (`low`+tools)** | `68/68` (`33m 40s`, `3,456` pk, `684` avg) | `88/88` (`24m 05s`, `2,640` pk, `1,173` avg, `1.70M`) | **`96/96` (`26m 05.2s`, `2,927.2` pk / `1,222.3` avg, `1,913,158` tok, `84/96` 0-JS-err, `62/96` rich GL)** | **`+8` worlds, `+287 (+10.9%)` pk & `+49` avg vs W2 (`2.24×` M5U W3 `92W` pk!)** |
| **Power · Thermals · Memory (`111` active samples)** | `195 W` / `74 °C` / `0` swap | `198 W` / `73 °C` / `0` swap | **`191.3 W` mean (`254.5 W` pk) · `14.13 tok/s/W` · `67.2 °C` mean (`78.0 °C` max) · `3003 MHz` ceiling · `0.0%` throttle · `+0.00 MiB` swap · `>=9.3 GiB` free/node** | **`-6.7 W` cooler & `-5.8 °C` lower die temp than W2!** |

---

## Wave 3 Post-Wave Ratchet Engineering (`2bc497e`, `patches/wave3-ds1214-ratchet.patch`, `scripts/start-1214-w3.sh`)

Executed across **3 parallel CUDA/systems worktrees (`w3-a..c`) + 3 torture-caught Bug #14 fixes** (10 commits above Wave 2 `b4778e0`, 100% unmodified stock weights, 100% stock NVIDIA CUDA 13.0 `nvcc`, `CUBIT_OPT_ENABLE=0`, uncapped `3003 MHz` clocks):

1. **Branch A — `19,114 tok/s` Peak Cold Prefill & Sub-60s `1.045M` (`ff8a104`, `68c0a9d`, `ddc6bf4`):**
   - Added 128-row SMEM MXFP4 MoE up, register-stationary `BF16x8` MoE down, and adaptive `AT=20` strips (`ff8a104`); honored `MHC_PARTS` + `R=2` in `hc_bsplit` and cleared `sm.hw` bank conflicts in `k_ub_chord` (`68c0a9d`); accelerated CED replay with an `L39 M=1` last-row fast path, `wob` Reduce-Scatter, compact all-to-all, and 2-strip `tr=32` MoE (`ddc6bf4`).
   - Delivered **all-time cold prefill records across the entire `4K → 1.048M` curve**: `128K` **`19,113.9 tok/s`** (`6.84s`), `1.045M` **`17,449.8 tok/s` (`59.91s` SUB-60s!)**, **`70.1 ms`** warm `1.045M` TTFT (`14.91M` eff tok/s), and **`109.39 tok/s` `low` decode at `1.045M`** (`+10.4%` vs W2 `99.10`!).
2. **Branch B — Zero-Penalty `WIDE=896` Compact Row Packing & Wide Roofline (`a09f4f7`):**
   - Decoupled compact row packing in sampler/spec (`k_step_in`, `k_sample<0>`, `BG=12` `masked2d`, zero-stack `hc_post_pre_u2`) so `WIDE=896` incurs zero overhead (`0` LOCAL across `634/634` kernels, `0` hot STACK across `239/239` hot kernels).
   - Unlocked **`2,702.5 tok/s` OFF peak** (`+127.1` vs W2 peak, `+189.6` at `c=224`), **`-21.4%` lower `p95` TTFT at `c=160` OFF MAX SLO (`804 → 632 ms`)**, **`c=96` `low` `T=1.0` MAX SLO (`+8` users over W2 `c=88`)**, **`c=128` `low` `T=0.0` MAX SLO (`+2` users, `2,136.0` pk = `+7.1%`)**, and **`-21.3%` cleaner `KL = 0.013008`**.
3. **Branch C — Watchdog Immunity, `4K/8K` Sweep & Occupancy Gate (`719cb71`, `c2a315f`, `4bde178`):**
   - Headroom-aware session eviction (`DSGB10_SESSION_MARGIN_GIB=6.5`, `DSGB10_STORE_MIN_AVAIL_GIB=6.0`), zero-bloat `POSIX_FADV_DONTNEED` spill, and all-rank `evict_cache.py` kept `MemAvailable >= 9.3 GiB` on every Spark through 10,000 chaos clients with `+0.00 MiB` swap delta.
   - Added `wave3_invariants_test` (`14/14 PASS`), 36-kernel occupancy register-ceiling enforcement (`36/36 PASS`), standardized `4K`/`8K` points in `scripts/prefill_sweep.py`, and fixed an `attn_p32_kernel` WAR SMEM race.
4. **Bugs #14, #14B & #14C Caught Under `c=180..224` Torture & Permanently Locked (`2457c5b`, `ba531d1`, `2bc497e`):**
   - **Bug #14 (`2457c5b`):** Restored `k_step_in` `__syncthreads` before `*counter` increment and reset `StepIn::spec` (`Test #7`).
   - **Bug #14B (`ba531d1`):** Disabled PDL on 48-SM `k_sample<0>` and dead-tile `masked2d` early trigger to eliminate rank-asymmetric deadlock (`Test #8`).
   - **Bug #14C (`2bc497e`):** Root-caused a 4-rank simultaneous `CUDA error 700` at `L=20` under `c=180..224` heavy spilling: `Server::batch_start()` admitted encoder-only CED snapshots (`enc_snaps`, where `L=20..39` KV/scale rings are uninitialized) on `ced_ok=true`, then a sibling `kCold` downgrade flipped `use_packed=false` and routed them into all-40-layer `kCmdBatchTf` (`launch_batch`)! Fixed via per-entry `needs_ced` partitioning (`idx_ced` / `idx_ex` / `idx_tf` + hard `die()` guard), defense-in-depth NaN router sentinel clamp, `(unsigned)x < (unsigned)E` guards in `k_moe_bucket`/`k_moe_scatter`, fail-fast `cudaStreamQuery` in `wait()`, and permanent `Test #9` (`9/9` `wave3b_invariants_test`, `0/0/0` `compute-sanitizer`, `10,000/10,000` chaos PASS!).

---

## Head-to-Head on Same 4× DGX Spark Cluster: `Qwen4-35B-A3B` (DP=4) vs `DeepSeek-V4.1-Flash-1214` (Wave 3 Ring)

![Qwen4-35B-A3B vs DeepSeek-V4.1-Flash-1214 on 4× NVIDIA DGX Spark 4K Retina Card](assets/qwen4-vs-ds1214-4x-spark-4k-retina.png)

---

## Quick Start & Full Reproduction (Wave 3)

Run from **rank 0** (`node0`) across your 4× NVIDIA GB10 (`sm_121a`) switchless ConnectX-7 ring.

### 1. Clone Base Pico v2 (`fa535b1`) & Apply the 6 Wave 1A–Wave 3 Patches

> **Base-commit note:** Apply all 6 incremental patches in order onto [`bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark`](https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark) at **`fa535b1`** (Wave 12).

```bash
mkdir -p ~/ds1214/{bin,engram,engram-src,logs,service,spill,weights}

# Clone this repo (patches, scripts, calibrated CF-MLP gates)
git clone https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark.git ~/ds1214-recipe

# Clone base Pico v2 at fa535b1 and apply all 6 patches cleanly (zero conflicts)
git clone https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark.git ~/ds1214/pico
git -C ~/ds1214/pico checkout fa535b1
for p in wave1-ds1214-pico.patch wave1e-ds1214-megacook.patch wave1f-ds1214-ratchet.patch wave1g-dsfront-budget.patch wave2-ds1214-ratchet.patch wave3-ds1214-ratchet.patch; do
  git -C ~/ds1214/pico apply --whitespace=nowarn "$HOME/ds1214-recipe/patches/$p"
done
```

### 2. Build Engine (Stock CUDA 13.0 `nvcc`), Run SASS + Occupancy Audit & Build Rust `dsfront`

```bash
export CUDA_HOME=/usr/local/cuda-13.0
export CUBIT_OPT_ENABLE=0

cmake -S ~/ds1214/pico/ds41f-4xgx10-switchless/engine -B ~/ds1214/build-w3
cmake --build ~/ds1214/build-w3 -j8
python3 ~/ds1214-recipe/scripts/check_sass_and_spills_w2.py --build-dir ~/ds1214/build-w3

(cd ~/ds1214/pico/ds41f-4xgx10-switchless/frontend && cargo test && cargo build --release -j8)

cp ~/ds1214/build-w3/server/dsgb10_rank ~/ds1214/bin/dsgb10_rank
cp ~/ds1214/pico/ds41f-4xgx10-switchless/frontend/target/release/dsfront ~/ds1214/bin/dsfront
```

### 3. Download Stock `1214` Weights, Convert, Pack Engram & Launch Wave 3

```bash
# Download 100% official DeepSeek-V4.1-Flash-1214 checkpoint (~475 GiB)
bash ~/ds1214-recipe/scripts/download_ds1214.sh ~/ds1214/hf-official
cp ~/ds1214/hf-official/tokenizer.json ~/ds1214/tokenizer.json

for r in 0 1 2 3; do
  ~/ds1214/build-w3/weights/dsw_convert --ckpt ~/ds1214/hf-official --rank "$r" --out ~/ds1214/weights/rank${r}.dsw --threads 4 --mem-gib 8
  ~/ds1214/build-w3/engram/engram_pack ~/ds1214/hf-official ~/ds1214/engram-src "$r"
done
python3 ~/ds1214/pico/ds41f-4xgx10-switchless/engine/engram/py/make_hashmap_stdlib.py \
  ~/ds1214/hf-official ~/ds1214/engram-src/engram_hashmap.bin

ln -sfn ~/ds1214/engram-src/engram-l1-r0of4.bin ~/ds1214/engram/engram-l1-r0of4.bin
ln -sfn ~/ds1214/engram-src/engram-l14-r0of4.bin ~/ds1214/engram/engram-l14-r0of4.bin
ln -sfn ~/ds1214/engram-src/engram_hashmap.bin ~/ds1214/engram/engram_hashmap.bin
cp ~/ds1214-recipe/cfmlp_1214_w1g.bin ~/ds1214/cfmlp_1214_w1g.bin

# Launch Wave 3 Post-Wave Ratchet Champion (100% unmodified stock 1214 weights)
bash ~/ds1214-recipe/scripts/start-1214-w3.sh start
# Stop:
bash ~/ds1214-recipe/scripts/stop-1214.sh
```

Distribute `rank{1..3}.dsw`, `engram-l{1,14}-r{1..3}of4.bin`, `engram_hashmap.bin`, and `cfmlp_1214_w1g.bin` to `~/ds1214/` on ranks `1..3`, copy [`fleet.conf.example`](fleet.conf.example) to `~/ds1214/fleet.conf`, and create your API token file (`chmod 600 ~/.ds1214_token`).

---

## Artifacts, Raw Receipts & Wave 3 Voxel Showcase

- **Wave 3 Bonelli 4K Retina Cards (`3840 × 2160`):**
  - Wave 3 Champion: [`assets/ds1214-4x-spark-w3-retina-card.png`](assets/ds1214-4x-spark-w3-retina-card.png) · [`assets/ds1214-4x-spark-w3-4k-retina.html`](assets/ds1214-4x-spark-w3-4k-retina.html) · [`scripts/render_w3_4k_retina.py`](scripts/render_w3_4k_retina.py)
  - Qwen4-35B vs DS-V4.1-1214 Wave 3 Comparison: [`assets/qwen4-vs-ds1214-4x-spark-4k-retina.png`](assets/qwen4-vs-ds1214-4x-spark-4k-retina.png) · [`scripts/render_qwen4_vs_ds1214_4k_retina.py`](scripts/render_qwen4_vs_ds1214_4k_retina.py)
  - Prior Wave Cards: [`assets/ds1214-4x-spark-w2-retina-card.png`](assets/ds1214-4x-spark-w2-retina-card.png) · [`assets/ds1214-4x-spark-w1g-retina-card.png`](assets/ds1214-4x-spark-w1g-retina-card.png)
- **Wave 3 Launch, Audit & Sweep Scripts:** [`scripts/start-1214-w3.sh`](scripts/start-1214-w3.sh) · [`scripts/check_sass_and_spills_w2.py`](scripts/check_sass_and_spills_w2.py) · [`scripts/prefill_sweep.py`](scripts/prefill_sweep.py) · [`scripts/torture_swarm_10k_w2.py`](scripts/torture_swarm_10k_w2.py) · [`scripts/stop-1214.sh`](scripts/stop-1214.sh) · [`scripts/vision-enc-1214.sh`](scripts/vision-enc-1214.sh) · [`fleet.conf.example`](fleet.conf.example)
- **Raw Wave 3 JSON Receipts:** [`results/wave3_ratchet/`](results/wave3_ratchet/) (`conc_off_w3_champ.json`, `conc_low_t1_w3_champ.json`, `conc_low_t0_w3_champ.json`, `decode_workloads_final.json`, `prefill_aligned_final.json`, `prefill_4k_128k_warmgpu.json`, `decode_1m_over1m_final.json`, `ruler_and_json36_final.json`, `kl_final.json`, `tool_audit_final.json`, `sass_audit_final.json`, `torture_10k_w3_final.json`, `iq_fast_w3.json`, `cluster_telemetry_final.json`)
- **Base Patches (apply onto `fa535b1` in order):** [`patches/wave1-ds1214-pico.patch`](patches/wave1-ds1214-pico.patch) · [`patches/wave1e-ds1214-megacook.patch`](patches/wave1e-ds1214-megacook.patch) · [`patches/wave1f-ds1214-ratchet.patch`](patches/wave1f-ds1214-ratchet.patch) · [`patches/wave1g-dsfront-budget.patch`](patches/wave1g-dsfront-budget.patch) · [`patches/wave2-ds1214-ratchet.patch`](patches/wave2-ds1214-ratchet.patch) · [`patches/wave3-ds1214-ratchet.patch`](patches/wave3-ds1214-ratchet.patch)
- **Wave 3 Voxel Contact Sheets (`8W` & `96W` MAX SLO `thinking=low` + Tools ON):**
  - ![8-World Wave 3 Voxel Race Contact Sheet (low + tools, 8/8 in 7m26s, 670 pk, 7/8 0-JS-err) — DeepSeek-V4.1-Flash-1214](assets/voxel-8w-ds1214-w3-low-tools-contact-sheet.png)
  - ![96-World Wave 3 MAX SLO Mega Voxel Contact Sheet (low + tools, 96/96 in 26m05s, 2,927 pk, 1.91M tok, 84/96 0-JS-err) — DeepSeek-V4.1-Flash-1214](assets/voxel-96w-ds1214-w3-low-tools-contact-sheet.png)
