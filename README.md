# DeepSeek-V4.1-Flash-1214 on 4× NVIDIA DGX Spark (Pico v2)

![DeepSeek-V4.1-Flash-1214 4× DGX Spark Wave 6 Native 4K Retina Card](assets/ds1214-4x-spark-w6-retina-card.png)

> **Latest Verified & Benchmarked Release: Wave 6 (`6f46f96`, CUDA `13.5.79`, `CUBIT_OPT_ENABLE=0`, driver `595.112.07`, kernel `7.0.0-1028-nvidia`) — Native Default (`--native`) + Opt-In Same-Binary `--turbo`**  
> **Published SparkModelBench Native Submission:** Wave 6 Pure-FP8 Native HQ (`f4aa862`, PR [#170](https://github.com/Enntity/sparkmodelbench/pull/170) — `#1 Native` · `#2 Overall` · `93.6` SparkIndex 2.3 · ONLY `12/12` Quality 1214 Run)  
> Live Dashboard: [openllms.bonellisystems.com](https://openllms.bonellisystems.com) · Standard: [`bonellisystems/openllms-bench`](https://github.com/bonellisystems/openllms-bench)  
> **Checkpoint on Disk:** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) — **stock checkpoint weights on disk** (`552B` MoE + `96 GiB` 4-rank NVMe Engram + native `1214` Vision + official 4-head MTP drafter, `1M` native ctx; `0` abliteration, `0` fine-tuning, `0` LoRAs, `0` `1017` artifacts).  
> **Active Runtime Compute & Routing Precision (Same `6f46f96` Binary, Benchmarked Side-by-Side Below):**
> - **Wave 6 Native Default ([`scripts/start-1214-w6.sh`](scripts/start-1214-w6.sh) `--native`, `as_shipped`):** Native FP8 dense + boot-repacked W73 `16U4_ALIGN16B` routed MoE (`0` extra VRAM) + exact 6/6 MoE + exact KV + pure-FP32 local W2 accumulation (`DEC_FP4=0, DEC_FP4_SKIP=0, DEC_GATE=0, WIDE_FP4=0, DEC_HADAMARD=0, FP4_MSE=0, PF_DENSE_FP4=0, PF_MOE_FP4=0, PF_ATTN32=1, PF_MOE_AT_BF16=0, PF_MOE_BF16RS=0, WIDE_BF16RS=0, W73_W2_TMP_BF16=0, OEA=off`) + unified `32K` `W13` / auto 4-part `W2` (`M_sub<=8192`, `B=4` `16 MiB` persisting L2) + `WS128 S3` MXFP8 TMA GEMM + `AG_CHUNK=8M` / `AG_SLICES=4` + `RING_DIRECT_MAX=1M` 0-drop hybrid RDMA + `PF_IDX_MODE=2` (`CERT=2, WIDE_CERT=0`) + live `1214` Vision. **`KL = 0.004127` (`4/8` exact, `6/8` 1st-tok, `65.06%` greedy match vs gold) · `+47.3%` native prefill (`18,557` `128K` / `17,119` `1M` [`59.69s` @ `1.016M`] · `19,410` SMB `64K`) · `89.93` 443-item Fast IQ RECORD (`+1.12 pp`) · fresh `1,638`-item Tier-2 `88.33` v2 / `92.09` v1 (`60/60` AIME, `99.39%` HE, `91.54%` LiveBench ★).**
> - **Wave 6 Opt-In `--turbo` ([`scripts/start-1214-w6.sh`](scripts/start-1214-w6.sh) `--turbo`, `modified`):** Runtime MXFP4 decode (`DEC_FP4=15, SKIP=2, DEC_GATE=1, FP4_MSE=2, DEC_HADAMARD=1`) + prefill FP4/TMA/BF16RS (`PF_DENSE_FP4=12, PF_MOE_FP4=1, PF_ATTN32=3, PF_MOE_AT_BF16=1, PF_MOE_BF16RS=1, PF_IDX_PRUNE=2, WIDE_BF16RS=1`) + `OEA=2,24,9` (`THINK_EXACT=7, DSML_EXACT=1`). **`KL = 0.010229` (`3/8` exact, `6/8` 1st-tok, `51.05%` match — lower KL than Wave 5 Speed `0.010925`!) · ALL-TIME RECORDS: `20,566` `64K` / `20,535` `128K` / `18,444` `1M` (`56.83s`!) · `c=184` OFF MAX SLO `2,770.5` (`+8` users) · `c=104` `low T=1` MAX SLO `1,706.7` (`+6.1%`) · OFF `C=1`: Agentic `197.4` / JSON `177.9` / Code `165.4`.**

---

## Canonical Benchmark Tables — Wave 6 (`6f46f96`) vs Wave 5 (`5b4b673`) vs Baseline (Wave 1A/1D/1F)

> Follows [`openllms-bench/cards/README_TABLE_SPEC.md`](https://github.com/bonellisystems/openllms-bench/blob/main/cards/README_TABLE_SPEC.md).  
> **Precision & Verification Disclosure:** Wave 6 loads the **stock `1214` Hugging Face checkpoint** with **zero fine-tuning or abliteration** and is benchmarked below in **BOTH** **Wave 6 Native Default (`--native`, `0` FP4 target activations, `OEA=off`, `KL = 0.004127`)** AND **Same-Binary `--turbo` (`KL = 0.010229`)** on commit **`6f46f96`**. **All 10 Frontier IQ v2 pillars (`1,638` items) + 443-item Fast Gate below were measured 100% fresh on Wave 6 Native (`6f46f96`, zero prior-wave carryover).** Every cell traces 1-to-1 to a saved JSON receipt in [`results/wave6_ratchet/`](results/wave6_ratchet/).

### 0. Same-Commit Precision Trade-Off — Wave 6 (`6f46f96`) vs Wave 5 (`5b4b673`)

| Metric (Stock 1214 Checkpoint on Disk) | W5 Pure-FP8 (`5b4b673`) | **W6 Native Default (`6f46f96`, `0` FP4, `OEA=off`)** | W5 Speed (`5b4b673`, `modified`) | **W6 `--turbo` (`6f46f96`, opt-in)** |
|---|---:|---:|---:|---:|
| **KL vs Gold (`exact / 1st-tok / match / max / lp`)** | `0.005098` (`3/8` · `6/8` · `50.52%` · `0.148` · `0.018`) | **`0.004127` (`4/8` · `6/8` · `65.06%` · `0.135` · `0.017`) ★** | `0.010925` (`2/8` · `6/8` · `48.54%` · `0.247` · `0.030`) | **`0.010229` (`3/8` · `6/8` · `51.05%` · `0.200` · `0.024`)** |
| **OFF MAX Goodput SLO (`mt=128`)** | `c=144` · `2,302.5` (`0.262s`) | **`c=152` · `2,306.2`** (`0.431s`, `+8` users) | `c=176` · `2,678.8` (`0.218s`) | **`c=184` · `2,770.5`** (`0.240s`, **`+8` users ★**) |
| **OFF Peak (`c=136..224`)** | `2,482.4` (`c=224`) | `2,312.6` (`c=136`) / `2,259.5` (`c=224`) | `2,862.8` (`c=224`) | `2,805.2` (`c=224`) |
| **`low` `T=1.0` MAX Goodput SLO (`mt=256`)** | `c=64` · `1,050.2` (`0.646s`) | `c=56` · `915.2` (`0.515s`; `c=64` `14.53/u` wall / `19.01/u` dec) | `c=104` · `1,608.1` (`0.818s`) | **`c=104` · `1,706.7`** (`0.800s`, **`+6.1%` ★**) |
| **Cold Prefill (`64K` / `128K` / `1.048M`)** | `12,562` / `12,599` / `11,676` (`89.74s`) | **`18,312` / `18,557` / `17,119` (`61.21s`; `59.69s` @ `1.016M`, `+47.3%` ★)** | `19,593` / `19,404` / `17,336` (`60.47s`) | **`20,566` / `20,535` / `18,444` (`56.83s`! ★)** |
| **Warm `128K` Prefill TTFT** | `149.8 ms` | `153.1–156.1 ms` (`854K t/s`) | `152.7 ms` | `153.9 ms` (`849K t/s`) |
| **Solo `C=1` (`Thinking OFF` uniform)** | Ag `163.4` · JSON `150.0` · Code `135.7` · Chat `95.6` · Prose `78.3` | **Ag `150.6` · JSON `149.5` · Code `139.6` · Chat `93.4` · Prose `80.9`** | JSON `160.4` · Ag `159.2` · Code `155.6` · Chat `111.3` · Prose `95.9` | **Ag `197.4` · JSON `177.9` · Code `165.4` · Chat `118.0` · Prose `98.0` ★** |
| **Solo `C=1` (`effort=low` uniform)** | JSON `153.0` · Code `152.3` · Ag `149.9` · Chat `98.4` · Prose `81.2` | **Ag `152.8` · JSON `151.4` · Code `147.5` · Chat `100.9` · Prose `81.1`** | Ag `163.0` · Code `160.8` · JSON `153.3` · Chat `118.1` · Prose `96.6` | **Code `177.1` · Ag `176.4` · JSON `168.4` · Chat `119.4` · Prose `98.5` ★** |
| **OpenAI API Conformance (`20` checks)** | `20 / 20 PASS` | **`20 / 20 PASS` (`0` leaks)** | `20 / 20 PASS` | **`20 / 20 PASS` (`0` leaks)** |

### 1. Solo `C=1` 5-Workload Speed (Sorted Slowest → Fastest by Wave 6 Native Median `tok/s`)

#### Thinking OFF (`T=0.0`, Uniform Across All 5 Workloads)

| Rank | Workload | Baseline W1A (`tok/s` · TTFT) | Prev Wave W5 (`5b4b673` Spd / FP8) | Current Wave W6 Native (`6f46f96`, `tok/s` · TTFT) | Delta (vs W5 Spd · vs W1A) |
|---:|---|---:|---:|---:|---|
| 1 | **PROSE** | `76.3` · `148.2 ms` | `95.9` (`131.4ms`) / FP8 `78.3` | **`80.9`** (`82.1` pk) · **`136.6 ms`** *(Turbo `98.0`)* | `-15.0` vs Spd (`+2.6` vs FP8) · **`+4.6` (`1.06×`)** |
| 2 | **CHAT** | `95.7` · `106.6 ms` | `111.3` (`188.5ms`) / FP8 `95.6` | **`93.4`** (`107.6` pk) · **`195.4 ms`** *(Turbo `118.0`)* | `-17.9` vs Spd (`-2.2` vs FP8) · `-2.3` (`0.98×`) |
| 3 | **CODE** | `118.5` · `156.9 ms` | `155.6` (`134.1ms`) / FP8 `135.7` | **`139.6`** (`164.9` pk) · **`138.8 ms`** *(Turbo `165.4`)* | `-16.0` vs Spd (**`+3.9` vs FP8**) · **`+21.1` (`1.18×`)** |
| 4 | **JSON** (`3/3` valid) | `100.0` · `209.7 ms` | `160.4` (`186.7ms`) / FP8 `150.0` | **`149.5`** (`157.7` pk) · **`193.5 ms`** *(Turbo `177.9`)* | `-10.9` vs Spd (`-0.5` vs FP8) · **`+49.5` (`1.50×`)** |
| 5 | **AGENTIC** (`3/3` tools) | `539.6`* · `369.8 ms` | `159.2` (`200.0ms`) / FP8 `163.4` | **`150.6`** (`154.3` pk) · **`206.7 ms`** *(Turbo `197.4`)* | `-8.6` vs Spd (`-12.8` vs FP8) · *(W1A short-reply)* |

#### Thinking ON (`effort=low` & `effort=max`, Canonical `T=1.0`, `top_p=1.0`)

| Rank | Workload | Baseline W1A `low` / `max` (`tok/s` · TTFT) | Prev Wave W5 `low` / `max` (`tok/s` · TTFT) | Current Wave W6 Native `low` / `max` (`tok/s` · TTFT) | Delta (vs W5 · vs W1A) |
|---:|---|---:|---:|---:|---|
| 1 | **PROSE** | `67.7` (`176.4ms`) / `78.0` (`157.3ms`) | `96.6` (`159.6ms`) / `104.5` (`162.3ms`) | **`81.1`** (`167.1ms`) / **`85.7`** (`166.2ms`) *(Turbo `98.5`/`98.8`)* | `-15.5` `low` / `-18.8` `max` · **`1.20×` `low` / `1.10×` `max`** |
| 2 | **CHAT** | `76.2` (`217.0ms`) / `101.4` (`201.1ms`) | `118.1` (`201.2ms`) / `118.9` (`200.5ms`) | **`100.9`** (`209.1ms`) / **`104.9`** (`207.0ms`) *(Turbo `119.4`/`128.7`)* | `-17.2` `low` / `-14.0` `max` · **`1.32×` `low` / `1.03×` `max`** |
| 3 | **CODE** | `137.6` (`160.0ms`) / `82.7` (`217.5ms`) | `160.8` (`172.7ms`) / `148.7` (`164.5ms`) | **`147.5`** (`176.1ms`) / **`130.9`** (`172.2ms`) *(Turbo `177.1`/`170.9`)* | `-13.3` `low` / `-17.8` `max` · **`1.07×` `low` / `1.58×` `max`** |
| 4 | **JSON** (`3/3` valid) | `98.7` (`90.2ms`) / `88.3` (`118.8ms`) | `153.3` (`196.7ms`) / `163.2` (`197.5ms`) | **`151.4`** (`206.3ms`) / **`132.4`** (`201.1ms`) *(Turbo `168.4`/`172.1`)* | `-1.9` `low` / `-30.8` `max` · **`1.53×` `low` / `1.50×` `max`** |
| 5 | **AGENTIC** (`3/3` tools) | `140.9` (`102.6ms`) / `136.0` (`112.8ms`) | `163.0` (`202.7ms`) / `164.0` (`198.7ms`) | **`152.8`** (`208.9ms`) / **`138.3`** (`213.0ms`) *(Turbo `176.4`/`168.4`)* | `-10.2` `low` / `-25.7` `max` · **`1.08×` `low` / `1.02×` `max`** |

### 2. Concurrency & Goodput SLO Ladders (`p95 TTFT < 2.00s`, `Per-Stream >= 15.0 tok/s`, `0` Errors)

#### Thinking OFF (`T=0.0`, `224` Slots, `max_tokens=128`)

| Rung | Baseline W1A (`Agg` / `/u` / `p95`) | Prev Wave W5 Spd (`Agg` / `/u` / `p95`) | Current Wave W6 Native (`Agg` / `/u` / `p95`) | W6 `p50 TTFT` · `p95 ITL` | Delta (vs W5 Spd · vs W1A) |
|---|---:|---:|---:|---:|---|
| `C=1` | `91.6` / `91.58` / `129ms` | `155.0` / `155.01` / `73ms` | **`145.4` / `145.38` / `86ms`** | `86ms` · `38.8ms` | `-9.6` · **`1.59×`** |
| `C=2` | *Not run* | `214.8` / `107.40` / `93ms` | **`196.5` / `98.26` / `102ms`** | `79ms` · `47.0ms` | `-18.3` |
| `C=4` | `207.9` / `51.98` / `644ms` | `285.9` / `71.47` / `80ms` | **`275.0` / `68.74` / `84ms`** | `83ms` · `56.0ms` | `-10.9` · **`1.32×`** |
| `C=8` | `395.2` / `49.40` / `686ms` | `654.0` / `81.75` / `88ms` | **`478.2` / `59.78` / `87ms`** *(Turbo `668.4`)* | `85ms` · `83.6ms` | `-175.8` (`-1ms` p95) · **`1.21×`** |
| `C=16` | `455.7` / `28.48` / `1.14s` *(W1A MAX)* | `1,127.1` / `70.44` / `83ms` | **`767.7` / `47.98` / `115ms`** | `112ms` · `108.2ms` | `-359.4` · **`1.68×`** |
| `C=32` | `570.4` / `17.83` / `2.10s` *(W1A cliff)* | `1,519.4` / `47.48` / `116ms` | **`1,269.7` / `39.68` / `143ms`** *(Turbo `1,580.7`)* | `137ms` · `132.6ms` | `-249.7` · **`2.23×`** |
| `C=64` | `0.0` (`64` err) | `1,988.8` / `31.07` / `183ms` | **`1,666.1` / `26.03` / `327ms`** *(Turbo `1,953.6`)* | `314ms` · `191.5ms` | `-322.7` · *(W1A failed)* |
| `C=128` | `1,013.4` (`c=120`) / `8.44` / `10.4s` | `2,480.9` / `19.38` / `413ms` | **`2,138.0` / `16.70` / `381ms`** *(Turbo `2,566.1`)* | `325ms` · `284.5ms` | `-342.9` (`-32ms` p95) · **`2.11×`** |
| **⚡ PEAK `C=136`** | *(W1A max `C=16`)* | *(not probed; W5 FP8 `c=144` `2,302.5`)* | **`2,312.6` / `17.00` / `174ms`** | **`131ms`** · `298.0ms` | Native peak (`+10.1` vs W5 FP8 `c=144`!) |
| **🏆 MAX SLO `C=152`** | *(W1A max `C=16` `455.7`)* | W5 Spd `c=176` `2,678.8` / FP8 `c=144` `2,302.5` | **`2,306.2` / `15.17` / `431ms`** *(Turbo `c=184`: **`2,770.5` ★**)* | `403ms` · `329.3ms` | **`+8` users vs W5 FP8** · **`5.06×` W1A MAX (`9.5×` users!)** |
| **⚠️ CLIFF `C=160`** | *(W1A cliff `C=32`)* | W5 Spd cliff `C=184` | **`2,207.7` / `13.80` / `549ms`** *(Turbo cliff `C=192`)* | `519ms` · `337.0ms` | Per-stream `<15.0` (`dec 15.87`) |
| `C=224` | `1,013.4` (`c=120`) / `8.44` / `10.4s` | `2,862.8` / `12.78` / `226ms` | **`2,259.5` / `10.09` / `1,148ms`** *(Turbo `2,805.2`)* | `1,102ms` · `330.1ms` | `-603.3` vs W5 Spd · **`2.23×` W1A** |

#### Thinking ON (`effort=low`, `max_tokens=256`, `T=1.0` Canonical & `T=0.0` Greedy)

| Rung (`low T=1.0`) | Baseline W1D (`Agg` / `/u` / `p95`) | Prev Wave W5 Spd (`Agg` / `/u` / `p95`) | Current Wave W6 Native (`Agg` / `/u` / `p95`) | W6 `p50 TTFT` · `p95 ITL` | Delta (vs W5 Spd · vs W1D) |
|---|---:|---:|---:|---:|---|
| `C=1` / `C=2` | *Not run* | `149.3` (`181ms`) / `210.5` (`307ms`) | **`140.2`** (`139ms`) / **`167.4`** (`316ms`) | `139ms` · `38.7ms` | `-9.1` (`-42ms` p95) @ `C=1` |
| `C=4` / `C=8` | *Not run* | `230.9` (`181ms`) / `434.1` (`214ms`) | **`233.6`** (`181ms`) / **`318.5`** (`206ms`) | `204ms` · `101.3ms` | **`+2.7`** @ `C=4` · `-115.6` @ `C=8` |
| `C=16` / `C=32` | `479.7` / `773.0` | `677.6` (`292ms`) / `780.9` (`470ms`) | **`495.6`** (`260ms`) / **`687.7`** (`367ms`) | `361ms` · `175.2ms` | `-182.0` / `-93.2` (**`-103ms` p95**) · **`1.03×` W1D @ `C=16`** |
| **🏆 MAX SLO `C=56`** | *(W1D max `C=64` `1,038.7`)* | W5 Spd `c=104` `1,608.1` / FP8 `c=64` `1,050.2` | **`915.2` / `16.34` / `515ms`** *(Turbo `c=104`: **`1,706.7` ★**)* | **`505ms`** · `216.0ms` | Native exact 6/6 MoE SLO (`dec 20.35/u`) |
| **⚠️ CLIFF `C=64`** | `1,038.7` *(W1D MAX)* | `1,181.6` (`18.5`, `722ms`) | **`930.2` / `14.53` / `545ms`** | `534ms` · `237.0ms` | Per-stream wall `<15.0` (`dec 19.01/u`, `-177ms` p95) |
| `C=128` | `1,238.9` (`c=120`) / `10.32` / `1.62s` | `1,532.6` (`11.97`, `1,098ms`) | **`1,328.9` / `10.38` / `939ms`** | `917ms` · `348.5ms` | `-203.7` (**`-159ms` p95**) · **`1.07×` W1D** |
| **⚡ PEAK `C=224`** | `1,238.9` (`c=120`) | `1,828.3` (`8.16`, `1,927ms`) | **`1,582.1` / `7.06` / `1,598ms`** *(Turbo `1,774.9`)* | `1,196ms` · `405.4ms` | **`+18.7` vs W5 FP8 `1,563.4`** (`-329ms` p95 vs W5 Spd) · **`1.28×` W1D** |
| **🏆 `low T=0.0` MAX `C=112`** | *Not run* | `c=136` `2,050.7` (`997ms`, pk `2,253.3`) | **`1,680.3` / `15.00` / `1,076ms`** (cliff `120`, **⚡ pk `1,893.6` @ `224`**) | `1,055ms` · `316.0ms` | Pure exact-MoE greedy thinking MAX SLO |

### 3. Cold Prefill & Context Depth Ladder (`4K → 1M` + Warm Cache + `36/36` RULER Multi-Needle)

| Depth | Baseline W1A (`tok/s` / TTFT / BPE) | Prev Wave W5 Spd / FP8 (`tok/s` / TTFT) | Current Wave W6 Native (`6f46f96` — Clean Aligned / Exact `×32K` / BPE) | W6 RULER Decode · Recall | Delta (vs W5 FP8 · vs W1A) |
|---|---:|---:|---:|---:|---|
| `4K` | *Not run* | `11,908` / FP8 `9,517` | **`10,419.6`** / `380.9 ms` / `3,969` *(Turbo `12,385`)* | `151.09 tok/s` · **`4/4`** | **`+9.5%` vs W5 FP8** |
| `8K` | *Not run* | `15,688` / FP8 `10,723` | **`14,350.8`** / `553.0 ms` / `7,936` *(SMB `16,194` · Turbo `16,333`)* | `152.01 tok/s` · **`4/4`** | **`+33.8%` vs W5 FP8** |
| `16K` | `12,574.4` / `1.35s` / `16,940` | `17,796` / FP8 `11,781` | **`16,043.8`** / **`0.981s`** / `15,735` *(Turbo `18,287`)* | `153.57 tok/s` · **`4/4`** | **`+36.2%` vs W5 FP8** · **`1.28×` W1A** |
| `32K` | `6,840.2` / `4.97s` / `33,967` | `19,161` / FP8 `12,395` | **`17,282.0`** / **`1.890s`** / `32,669` *(aligned `17,160` · SMB `18,948` · Turbo `20,095`)* | `145.89 tok/s` · **`4/4`** | **`+39.4%` vs W5 FP8** · **`2.53×` W1A** |
| `64K` | `8,066.3` / `8.43s` / `68,026` | `19,593` / FP8 `12,562` | **`18,312.3`** / **`3.569s`** / `65,357` *(aligned `17,909` · **SMB `19,410` ★** · Turbo `20,566`)* | `151.80 tok/s` · **`4/4`** | **`+45.8%` vs W5 FP8** · **`2.27×` W1A** |
| **`128K` ★** | `6,747.0` / `20.16s` / `136,007` | `19,404` / FP8 `12,599` | **`18,557.2`** / **`7.041s`** / `130,652` *(aligned `18,060` / `7.02s` · **SMB `19,374`** · Turbo `20,535`)* | `150.44 tok/s` · **`4/4`** | **`+47.3%` vs W5 FP8 (`+5,958 t/s`!) · `2.75×` W1A** |
| `256K` | `5,355.0` / `50.81s` / `272,096` | `19,162` / FP8 `12,501` | **`18,351.0`** / **`14.248s`** / `261,471` *(aligned `18,071` / `14.04s` · SMB `19,098` · Turbo `20,396`)* | `161.66 tok/s` · **`4/4`** | **`+46.8%` vs W5 FP8** · **`3.43×` W1A** |
| `512K` | `5,287.9` / `102.87s` / `543,955` | `18,501` / FP8 `12,265` | **`17,918.1`** / **`29.182s`** / `522,888` *(aligned `17,814` / `28.46s` · Turbo `19,764`)* | `144.76 tok/s` · **`4/4`** | **`+46.1%` vs W5 FP8** · **`3.39×` W1A** |
| **`1M` ★** | *W1C `10,489` / `98.9s`* | `17,336` (`60.47s`) / FP8 `11,676` (`89.74s`) | **`17,118.7`** / `61.215s` / `1,047,914` *(**`59.688s` sub-60s** @ `1,015,958` tok = `17,021.2` · `1M`-dec `17,242.4` / `60.59s` · Turbo **`18,444` / `56.83s`**)* | `107.63` OFF (`141.32` RULER) · **`4/4`** | **`+46.6%` (`-28.5s` / `-30.0s`) vs W5 FP8 · `1.63×` W1C** |
| **128K Warm** | `568.3K` / `239.3 ms` | `856.9K` (`152.7ms`) / FP8 `149.8ms` | **`853.5K`** / **`153.1 ms`** / `130,660` (`130,466` cached) *(SMB replay `60–80 ms`)* | — | Parity vs W5 · **`1.56×` vs W1A** |
| **1M Warm** | *W1E `4.03M` / `257.7 ms`* | `15.30M` / `68.3 ms` | **`14.29M`** / **`73.1 ms`** / `1,044,647` (`1,044,646` cached) | `98.46` OFF / `95.36` `low` (`2.48s`) | **`3.53×` faster warm TTFT vs W1E (`257.7 → 73.1 ms`)** |

*Transparency note: under `32K` prefill buffers, the per-rank session store is `1.65 GiB`, so switching straight from a `1M` session to a fresh `128K`/`256K` cold prompt can incur a one-time `~1–4.7s` eviction stall (`prefill_aligned_final.json` archived alongside clean `prefill_aligned_clean_n4i.json` and `prefill_aligned_4x32k_n4i.json`, all on `6f46f96`).*

### 4. Intelligence, Fidelity, Torture & Voxel Scorecard (`Pure d=1`, `100%` Fresh Wave 6 Native `1,638`-Item Tier-2, `0` Leaks/Empty/Cut)

| Pillar / Verification Gate | Baseline (W1D/W1E/W1F) | Prev Wave W5 (`5b4b673` Speed) | Current Wave W6 Native (`6f46f96` — **100% FRESH**) | Delta (vs W5 · vs Baseline) |
|---|---:|---:|---:|---|
| **Frontier IQ v2 (10-Pillar · `1,638` items)** | `88.85`* *(W1F mix)* | `89.04 / 100` (`615.3 t/s`, `1` empty) | **`88.33 / 100`** (`366.3 comp t/s`, `8,496.9s`, `3.97M` tok, **`0` leaks, `0` empty, `0` cut, `0` lim**, `1` err) | `-0.71 pp` vs W5 (`0` empty replies!) |
| **OpenLLMs IQ v1 (7-Pillar · `1,108` items)** | `92.49` *(W1D FP8)* | `92.60 / 100` | **`92.09 / 100`** (`0` leaks/empty/cut) | `-0.51 pp` vs W5 · `-0.40 pp` vs W1D |
| **443-Item UK AISI Fast Gate (`low`, `c=64`)** | `86.62` *(W1F)* | `88.81 / 100` (`558.5 t/s`) | **`89.93 / 100`** (`443.2 t/s`, `1,913.0s`, `0` leaks/empty/cut, `1` err — **ALL-TIME RECORD!**) | **`+1.12 pp` vs W5 · `+3.31 pp` vs W1F ★** |
| **AIME 2025 / AIME 2026 (`60` combined)** | `98.33%` (`59/60`) | `100.00%` (`60/60`) | **`100.00%`** (**`30/30` AIME25 + `30/30` AIME26 = `60/60` PERFECT SWEEP!!**) | **`0.00 pp` (PERFECT) · `+1.67 pp` vs W1D ★** |
| **HumanEval-164 Rush (`164` items)** | `99.39%` (`344s`) | `98.78%` (`162/164`, `161s`) | **`99.39%`** (**`163/164`**, `179.0s @ 319.4 t/s`; Fast: `98.78%` `164s @ 348.4 t/s`) | **`+0.61 pp` vs W5 T2 · `1.92×` faster vs W1D ★** |
| **IFEval Strict (`200` items)** | `97.30%` | `97.95%` | **`95.89%`** (`94.00%` prompt-strict · `96.14%` inst-strict, `0` leaks/cut) | `-2.06 pp` vs W5 |
| **GPQA Diamond (`198` items)** | `91.92%` (`182/198`) | `90.91%` (`180/198`) | **`90.40%`** (`179/198`, `0` leaks/cut) | `-0.51 pp` vs W5 |
| **APPS-Competition (`30` items)** | `90.00%` | `86.67%` (`26/30`) | **`86.67%`** (`26/30`, `0` leaks/cut) | `0.00 pp` tie vs W5 |
| **MMLU-Pro (`200` stratified)** | `88.00%` | `89.50%` (`179/200`) | **`89.50%`** (`179/200`, `0` leaks/cut — ties record) | `0.00 pp` vs W5 · **`+1.50 pp` vs W1D** |
| **BFCL v3 Tools (`256` stratified)** | `82.42%` | `84.38%` (`216/256`) | **`82.81%`** (`212/256`, `0` leaks; Fast 64: `85.94%`) | `-1.57 pp` vs W5 · `+0.39 pp` vs W1D |
| **BBEH Extra Hard (Full `230`)** | `78.26%` *(W1F 115)* | `80.00%` (`184/230`) | **`79.13%`** (`182/230`, `0` leaks/cut; Fast 115: **`83.48%` ★**) | `-0.87 pp` T2 (`+0.87 pp` Fast!) |
| **LiveBench (Full `150`)** | `88.21%` *(W1F 100)* | `91.52%` (`150`) | **`91.54%`** (`150`, `0` leaks/cut — **NEW RECORD!**; Fast 100: `91.51%`) | **`+0.02 pp` vs W5 · `+3.33 pp` vs W1F ★** |
| **MuSR Deductive (Full `150`)** | `74.67%` *(W1F)* | `70.67%` (`150`) | **`68.00%`** (`72%` Murder / `48%` Object / `84%` Team) | `-2.67 pp` vs W5 |
| **KL · Greedy Parity · RULER · JSON-36 · Tools** | `0.000556` (`7/8`, `88.3%`, W1F FP8) | Spd `0.010925` (`2/8`, `48.5%`) · FP8 `0.005098` (`3/8`, `50.5%`) | **Native `0.004127` (`4/8`, `6/8` 1st, `65.06%`, `max=0.1345`, `lp=0.0168`) · Turbo `0.010229` (`3/8`, `6/8` 1st, `51.05%`, `max=0.2004`, `lp=0.0238`) · `36/36` RULER · `36/36` JSON · `7/7` tools · `20/20` API · Vision ON** | **`-62.2%` KL vs W5 Spd (`+16.5 pp` match!) & `-19.0%` vs W5 FP8 ★** |
| **SparkModelBench 7-Lane (`--effort low`)** | — | W5 Spd `94.8` (`10/12` Q) · W6 HQ PR #170 `93.6` (`12/12` Q) | **Native `6f46f96`: `11/12` Q · `0.871134` NLL (`0` nf) · `24/24` 2-hop needles · `19,410` `64K` / `19,374` `128K` / `19,098` `262K` PF (`0.08s` replay) · `14.47s` C4 (`0.56–0.57s` gap)** | **`+36.1%` SMB `128K` PF vs PR #170 (`14.2K → 19.4K`)!** |
| **SASS Audit (`~/ds1214/bin/dsgb10_rank`)** | `597` krn *(W1F)* | `791` krn (`317` hot), `0` LOC, `0` hot STK, `27` TMA (CU `13.0`) | **`855` krn (`360` hot), `0` LOC, `44` TMA (`2,347` `bulk_shared`, `0` fence hazards), `52/52` occ PASS** *(CU `13.5.79` stock `nvcc`: `14` hot krn `8–32 B` `STACK` [`168 B` tot], `58` odd-`UR` [`54` in unused `nvf4`], `CUBIT_OPT_ENABLE=0`)* | **`+17` `sm_121a` TMA kernels, `0` `LOCAL`, `0` fence hazards** |
| **Ugly Non-Bucket + 10K Chaos (`224` slots)** | `10,000/10,000` *(W1E `126`)* | `10,000/10,000` (`1,132s`, `0` viol, `496/497` thk, `max_itl 14.8s`) | **`9,990/10,000` (`2,435.6s`, `4.11 RPS`, `7,628` 200 · `1,208` 4xx · `1,154` abort, `0` 5xx/viol/restarts, `max_itl 9.73s [-34%]`, `greedy_bit_exact=True`, `9/9` budget, `0/323` DSML, `0` prose drift, **`62/497` wide `<think>` diffs [`8×` ↓]**; `10` `600s` `big-slots=1` `64K/128K` queue timeouts @ `c=224`) · `117/117` Rust** | **`8.0×` fewer wide `<think>` diffs & `-34%` max ITL!** |
| **Voxel Race — 8 Worlds (`low`+tools)** | `8/8` (`13m11s`, `603` pk) | `8/8` (`8m38s`, `785` pk, `159K` tok, `6/8` 0-JS, `5/8` GL) | **`8/8` (`10m 28.4s`, `609.7` pk / `266.6` avg, `167,502` tok [`+5.3%`], **`8/8` 0-JS-err [`+2`!]**, **`6/8` rich GL [`+1`!]**)** | **`100%` clean JS (`8/8`) & `+1` rich WebGL (`5→6`)!** |
| **Voxel Race — MAX SLO (`low`+tools)** | `68/68` (`33m40s`, `3,456` pk) | `104/104` (`27m55s`, `3,069` pk, `2.12M` tok, `97` clean, `83` GL) | **`56/56` (`28m 54.2s`, `1,595.3` pk / `681.0` avg, `1,180,996` tok [`21.1K`/world], `49/56` 0-JS-err [`87.5%`], `42/56` rich GL [`75.0%`])** | `56/56` exact Native `low` MAX SLO (`0` failures) |
| **Power · Thermals · Memory (`1,774` samples)** | `195 W` / `74 °C` / `0` swap | `186.94 W` (`329.8 W` pk) / FE `71.0°C` HP `63.8°C` / `+0 MiB` | **`196.22 W` mean (`343.85 W` pk) · `11.75 tok/s/W` Native (`14.12` Turbo SLO) · FE `71.1/71.3 °C` (max `86/87 °C`) vs HP `64.0/64.2 °C` (max `82/78 °C`) · `3003 MHz` ceiling · `0 kB` `dsgb10_rank` `VmSwap` across ALL 4 nodes!** | Consistent `7.1 °C` cooler HP ZGX Nano envelope |

---

## Wave 5 (`5b4b673`) vs Wave 6 (`6f46f96`) Comparison — 4× DGX Spark

![DeepSeek-V4.1-Flash-1214 Wave 5 vs Wave 6 on 4× NVIDIA DGX Spark 4K Retina Card](assets/ds1214-w5-vs-w6-4x-spark-4k-retina.png)

---

## Wave 6 Engineering (`5b4b673..6f46f96`, Phases F2–N4i)

Built across **`5b4b673..6f46f96`** on **stock NVIDIA CUDA `13.5.79` (`CUBIT_OPT_ENABLE=0`, driver `595.112.07`, kernel `7.0.0-1028-nvidia`)**, preserving **100% unmodified stock `1214` checkpoint weights**, **Pico v2's `.dsw` + `engram_pack` formats**, **live `1214` Vision (`:18951`)**, and **`224`-slot scheduler**:

- **Phases F2–I (`f4aa862` → `976f60b`):** Reverted `CED_REPLAY_PAD` `16 -> 0` (eliminated cold prompt-echo bug), bumped `kMaxSnaps` `16 -> 32`, added LoopGuard short-visible guard (`117/117` Rust `dsfront` tests), added unified [`scripts/start-1214-w6.sh`](scripts/start-1214-w6.sh) (`--native` default / `--turbo` opt-in). *(Published SparkModelBench PR [#170](https://github.com/Enntity/sparkmodelbench/pull/170) at `f4aa862` achieved `93.6` SparkIndex 2.3 and `12/12` Quality.)*
- **Phases J–M (`8dda71b` → `8b7f00c`):** Boot-time in-place `L3 -> W73 (16U4_ALIGN16B)` routed MoE repack (`0` extra VRAM, `0` `.dsw` rebuild; layout credited to [`Aldrise/aldrise-dsv41-spark`](https://github.com/Aldrise/aldrise-dsv41-spark), Apache-2.0); `prefill_w73_moe.cuh` (`k_w13_64x192` + `k_w2_tile_y_128_w4_16w`); `k_moe_down_p_w73` CUDA-graph-capturable wide decode (`28/28` `0-ULP`); `2048`-row FP8 `wob` L2 sub-slicing + 2-slice `wob + bndA + agF(FP8)` overlap; `DSGB10_RING_DIRECT_MAX=1048576` zero-drop hybrid RDMA relay (`0/0/0/0/0/0` RoCE drops/retransmits/errors across 496-key comparison).
- **Phases N1–N4i (`985eae1` → `6f46f96`):**
  - Switched W73 down-projection to strict pure-FP32 local accumulation (`DSGB10_W73_W2_TMP_BF16=0`), eliminated `BF16` partial rounding.
  - Added `0-ULP rmsnorm_1280_fp8`, merged `sh13`, and Blackwell **`WS128 S3` MXFP8 TMA GEMM** (`DSGB10_PF_FP8_WS128=1`, `0-ULP`).
  - Added **Unified `32K` `W13` + Multi-Part `W2`** (`k_moe_bucket_parts`, auto `M_sub <= 8,192` [`np=4` at `M=32,768`], `B=4` capping persisting L2 strictly at GB10's `16.00 MiB` hardware ceiling; saved `2.37 GiB`/node workspace RAM while beating `B=5` L2 thrash by `+1,454 tok/s`), `DSGB10_PF_AG_CHUNK=8388608` + `DSGB10_PF_AG_SLICES=4`, and `DSGB10_PF_IDX_MODE=2` direct 3-wave FP4 indexer scan (`+393 tok/s` / `-1.45s` at `1M`, `0-ULP` verified across `26K/78K/157K` & `15/15` multi-part tests).

---

## Quick Start & Full Reproduction (Wave 6)

Run from **rank 0** (`node0`) across your 4× NVIDIA GB10 (`sm_121a`) switchless ConnectX-7 ring.

### 1. Clone Base Pico v2 (`fa535b1`) & Apply All 9 Incremental Patches (Wave 1A → Wave 6)

```bash
mkdir -p ~/ds1214/{bin,engram,engram-src,logs,service,spill,weights}

git clone https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark.git ~/ds1214-recipe
git clone https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark.git ~/ds1214/pico
git -C ~/ds1214/pico checkout fa535b1

for p in \
  wave1-ds1214-pico.patch \
  wave1e-ds1214-megacook.patch \
  wave1f-ds1214-ratchet.patch \
  wave1g-dsfront-budget.patch \
  wave2-ds1214-ratchet.patch \
  wave3-ds1214-ratchet.patch \
  wave4-ds1214-ratchet.patch \
  wave5-ds1214-iq-speed.patch \
  wave6-ds1214-native-w73.patch; do
  git -C ~/ds1214/pico apply --whitespace=nowarn "$HOME/ds1214-recipe/patches/$p"
done
```

### 2. Build Engine (Stock CUDA `13.5.79` `nvcc`), Run SASS Audit & Build Rust `dsfront`

```bash
export CUDA_HOME=/usr/local/cuda-13.5
export CUBIT_OPT_ENABLE=0

cmake -S ~/ds1214/pico/ds41f-4xgx10-switchless/engine -B ~/ds1214/build-w6
cmake --build ~/ds1214/build-w6 -j8
python3 ~/ds1214-recipe/scripts/check_sass_and_spills_w2.py ~/ds1214/build-w6/server/dsgb10_rank

(cd ~/ds1214/pico/ds41f-4xgx10-switchless/frontend && RUSTFLAGS="-C target-cpu=native" cargo test --release && RUSTFLAGS="-C target-cpu=native" cargo build --release -j8)

cp ~/ds1214/build-w6/server/dsgb10_rank ~/ds1214/bin/dsgb10_rank
cp ~/ds1214/pico/ds41f-4xgx10-switchless/frontend/target/release/dsfront ~/ds1214/bin/dsfront
```

### 3. Launch Wave 6 (`--native` Default or Opt-In `--turbo`)

```bash
# Default Native Pure-FP8 + W73 (0 FP4 target activations, OEA=off, KL 0.0041, Vision ON):
bash ~/ds1214-recipe/scripts/start-1214-w6.sh --native start

# Opt-In Turbo Mode (same binary: runtime MXFP4 + BF16RS + OEA=2,24,9, 20.6K PF / 184 OFF SLO):
bash ~/ds1214-recipe/scripts/start-1214-w6.sh --turbo start

# Stop:
bash ~/ds1214-recipe/scripts/stop-1214.sh
```

Distribute `rank{1..3}.dsw`, `engram-l{1,14}-r{1..3}of4.bin`, `engram_hashmap.bin`, `cfmlp_1214_w1g.bin`, `awq_scales_1214.bin` (if using `--turbo`), and `copy_repo_seed.bin` to `~/ds1214/` on ranks `1..3`, copy [`fleet.conf.example`](fleet.conf.example) to `~/ds1214/fleet.conf`, and create your API token file (`chmod 600 ~/api-key`).

---

## Artifacts, Raw Receipts & Wave 6 Voxel Showcase

- **Wave 6 Bonelli 4K Retina Cards (`3840 × 2160`):**
  - Wave 6 Native Headline: [`assets/ds1214-4x-spark-w6-retina-card.png`](assets/ds1214-4x-spark-w6-retina-card.png) · [`assets/ds1214-4x-spark-w6-4k-retina.html`](assets/ds1214-4x-spark-w6-4k-retina.html) · [`scripts/render_w6_4k_retina.py`](scripts/render_w6_4k_retina.py)
  - Wave 5 vs Wave 6 Comparison: [`assets/ds1214-w5-vs-w6-4x-spark-4k-retina.png`](assets/ds1214-w5-vs-w6-4x-spark-4k-retina.png) · [`assets/ds1214-w5-vs-w6-4x-spark-4k-retina.html`](assets/ds1214-w5-vs-w6-4x-spark-4k-retina.html) · [`scripts/render_w5_vs_w6_4k_retina.py`](scripts/render_w5_vs_w6_4k_retina.py)
  - Prior Wave Cards: [`assets/ds1214-4x-spark-w5-retina-card.png`](assets/ds1214-4x-spark-w5-retina-card.png) · [`assets/ds1214-w4-vs-w5-4x-spark-4k-retina.png`](assets/ds1214-w4-vs-w5-4x-spark-4k-retina.png) · [`assets/ds1214-4x-spark-w4-retina-card.png`](assets/ds1214-4x-spark-w4-retina-card.png) · [`assets/ds1214-4x-spark-w3-retina-card.png`](assets/ds1214-4x-spark-w3-retina-card.png) · [`assets/ds1214-4x-spark-w2-retina-card.png`](assets/ds1214-4x-spark-w2-retina-card.png) · [`assets/ds1214-4x-spark-w1g-retina-card.png`](assets/ds1214-4x-spark-w1g-retina-card.png)
- **Wave 6 Launch & Patch Files:** [`scripts/start-1214-w6.sh`](scripts/start-1214-w6.sh) · [`patches/wave6-ds1214-native-w73.patch`](patches/wave6-ds1214-native-w73.patch) · [`scripts/check_sass_and_spills_w2.py`](scripts/check_sass_and_spills_w2.py) · [`scripts/torture_swarm_10k_w2.py`](scripts/torture_swarm_10k_w2.py) · [`scripts/prefill_sweep.py`](scripts/prefill_sweep.py) · [`scripts/kl_parity_gate.py`](scripts/kl_parity_gate.py)
- **Raw Wave 6 JSON Receipts (`22` files + SparkModelBench 7-lane dir):** [`results/wave6_ratchet/`](results/wave6_ratchet/) (`iq_tier2_base_w6.json` [100% fresh 1,638-item Tier-2], `iq_fast_w6.json` [89.93 record], `conc_off_w6_native.json`, `conc_low_t1_w6_native.json`, `conc_low_t0_w6_native.json`, `decode_workloads_final.json`, `prefill_aligned_clean_n4i.json`, `prefill_aligned_4x32k_n4i.json`, `prefill_aligned_final.json`, `prefill_4k_128k_warmgpu.json`, `decode_1m_over1m_final.json`, `ruler_and_json36_final.json`, `kl_final.json`, `tool_audit_final.json`, `sass_audit_final.json`, `torture_10k_w6_final.json`, `cluster_telemetry_final.json`, `sparkmodelbench_w6_native_full/`, plus same-binary `--turbo` receipts: `kl_w6_turbo.json`, `decode_workloads_w6_turbo.json`, `prefill_w6_turbo.json`, `conc_off_w6_turbo.json`, `conc_low_t1_w6_turbo.json`)
- **Wave 6 Native Voxel Contact Sheets (`8W` & `56W` MAX SLO `thinking=low` + Tools ON):**
  - ![8-World Wave 6 Native Voxel Race Contact Sheet (low + tools, 8/8 in 10m28s, 610 pk, 167.5K tok, 8/8 0-JS-err, 6/8 rich GL) — DeepSeek-V4.1-Flash-1214](assets/voxel-8w-ds1214-w6-native-low-tools-contact-sheet.png)
  - ![56-World Wave 6 Native MAX SLO Mega Voxel Contact Sheet (low + tools, 56/56 in 28m54s, 1,595 pk, 1.18M tok, 49/56 0-JS-err, 42/56 rich GL) — DeepSeek-V4.1-Flash-1214](assets/voxel-56w-ds1214-w6-native-low-tools-contact-sheet.png)

---

## Credits & Acknowledgments

- **Upstream Pico v2 (`ds41f-4xgx10-switchless`, base `fa535b1`)** — foundational bare-metal C++/CUDA/Rust 4× GB10 switchless RoCEv2 engine, `.dsw` weight format, and `engram_pack` layout.
- **ALDRISE ([`Aldrise/aldrise-dsv41-spark`](https://github.com/Aldrise/aldrise-dsv41-spark), Apache-2.0)** — `16U4_ALIGN16B` (`W73`) routed MoE weight layout and `64×192` / `w2_tile_y_128_w4_16w` strict-native `sm_121a` prefill kernel architecture adapted in Wave 6 *(Wave 6 retains Pico v2's `.dsw` weight format, `engram_pack` layout, `1214` Vision pipeline, `224`-slot scheduler, and `DSGB10_MOE_W73=0` compatibility)*.
- **Zbigniew Majewski (`@majewskizby` / `knapcio/ds41-fast`)** — open 4× DGX Spark native engineering benchmarks, fidelity discussions, and community leadership *(this build uses Pico v2's `.dsw` / `engram_pack` formats, not `.ds41` / `DS41CI8H` / `engram-packed4k`)*.
- **Alex Ellis** ([`RigMark`](https://github.com/alexellis/rigmark) / [`RigMark Quality`](https://github.com/alexellis/rigmark-quality)), **Enntity** ([`SparkModelBench`](https://github.com/Enntity/sparkmodelbench)), and **DeepSeek** ([`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)).
