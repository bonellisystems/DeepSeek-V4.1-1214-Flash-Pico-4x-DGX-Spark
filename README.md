# DeepSeek-V4.1-Flash-1214 on 4× NVIDIA DGX Spark (Pico v2)

![DeepSeek-V4.1-Flash-1214 4× DGX Spark Wave 5 4K Retina Card](assets/ds1214-4x-spark-w5-retina-card.png)

> **Latest Verified Native Release (`as_shipped`): Wave 6 Pure-FP8 Native HQ (`f4aa862`, CUDA `13.5.79`, `CUBIT_OPT_ENABLE=0`) — SparkModelBench PR [#170](https://github.com/Enntity/sparkmodelbench/pull/170) (`#1 Native` · `#2 Overall` · `93.6` SparkIndex 2.3 · ONLY `12/12` Quality 1214 Run!)**  
> **Latest Verified Speed Release (`modified`): Wave 5 (`dsfront 5b4b673` / compiled `dsgb10_rank f02a091`) — `#1 Overall` (`94.8` SparkIndex 2.3)**  
> Live Dashboard: [openllms.bonellisystems.com](https://openllms.bonellisystems.com) · Standard: [`bonellisystems/openllms-bench`](https://github.com/bonellisystems/openllms-bench)  
> **Checkpoint on Disk:** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) — **stock checkpoint weights on disk** (`552B` MoE + `96 GiB` 4-rank NVMe Engram + native `1214` Vision + official 4-head MTP drafter, `1M` native ctx; `0` abliteration, `0` fine-tuning, `0` LoRAs, `0` `1017` artifacts).  
> **Active Runtime Compute & Routing Precision (Benchmarked Side-by-Side Below):**
> - **Wave 6 Pure-FP8 Native HQ (NEW `as_shipped` Native Default — [`scripts/start-1214-pure-fp8-hq-w6.sh`](scripts/start-1214-pure-fp8-hq-w6.sh)):** Native FP8 dense + MXFP4 routed experts + exact 6/6 MoE + exact KV (`DEC_FP4=0, DEC_FP4_SKIP=0, DEC_GATE=0, WIDE_FP4=0, DEC_HADAMARD=0, FP4_MSE=0, FP8X=0, PF_DENSE_FP4=0, PF_MOE_FP4=0, PF_ATTN32=1, PF_ATTN_HAD=0, PF_MOE_AT_BF16=0, PF_MOE_BF16RS=0, WIDE_BF16RS=0, PF_IDX_PRUNE=0, OEA=off, AWQ=off, ECOSPEC=0`) + deterministic quality flags (`CERT=0, WIDE_CERT=0, PF_MOE_DET=1, PF_MOE_AT=20, PF_DOWN_REG_FP8=1`) + `CED_REPLAY_PAD=16`, `WIDE_ROWS_MAXR=64`, `PF_YIELD_CHUNK=8192`, LoopGuard short-visible fix ([`patches/wave6-ds1214-pure-fp8-hq.patch`](patches/wave6-ds1214-pure-fp8-hq.patch)). Driver **`595.112.07`**, kernel **`7.0.0-1028-nvidia`**, CUDA **`13.5.79`**. **`12/12` RigMark Quality · `24/24` 2-hop needles in `20.67s` · `1.29299` / `0.55361` NLL (`0` non-finite) · `13,456` `128K` / `12,331` `1M` cold prefill (`74.9 ms` warm `128K`) · `2,355.9` OFF `c=144` MAX SLO (`2,483.4` @ `c=192`).**
> - **Wave 5 Speed Mode ([`scripts/start-1214-w5.sh`](scripts/start-1214-w5.sh), `modified`):** Runtime MXFP4 decode (`DEC_FP4=15`, `DEC_FP4_SKIP=2`, `DEC_GATE=1`, `FP4_MSE=2`, `DEC_HADAMARD=1`, `AWQ_ALPHA=0.0`, `WIDE_FP4=0`) + prefill FP4/TMA (`PF_TMA=1`, `PF_MOE_TMA=1`, `PF_DENSE_FP4=12`, `PF_MOE_FP4=1`, `PF_ATTN32=3`, `PF_MOE_AT_BF16=1`, `PF_MOE_BF16RS=1`, `PF_IDX_PRUNE=2`, `WIDE_BF16RS=1`) + `OEA=2,24,9` (`THINK_EXACT=7`, `DSML_EXACT=1`) — `KL = 0.010925` (`2/8` exact texts, `6/8` 1st-tok, `48.54%` greedy token match, `max=0.246921`, `mean_abs_lp_diff=0.02988`), delivering **fresh Wave 5 `89.04` Frontier IQ v2 / `92.60` IQ v1 (`1,638` items, `60/60` AIME 25+26, `0` leaks, `0` truncations)**.
> - **Wave 5 Pure-FP8 Exact-MoE Mode (`1a0bea0 / 5b4b673`, superseded by Wave 6 Pure-FP8 Native HQ):** Native FP8/BF16 target compute + exact 6/6 MoE routing — **`KL = 0.005098`** (`3/8` exact texts, `6/8` 1st-tok, `50.52%` greedy token match, `max=0.147769`, `mean_abs_lp_diff=0.0182`), `c=144` OFF MAX SLO (`2,302.5 t/s`), `c=224` OFF Peak (`2,482.4 t/s`), `c=64` `low` `T=1.0` MAX SLO (`1,050.2 t/s`), `12,561.7` `64K` / `12,599.4` `128K` pk / `11,676.3` `1M` cold prefill (`89.74s`).

---

## Wave 6 Pure-FP8 Native HQ (`f4aa862`, `as_shipped`) — `12/12` Quality & `#1 Native` (`93.6` SparkIndex 2.3)

> Receipts: [`results/wave6_pure_fp8_hq/`](results/wave6_pure_fp8_hq/) · Patch: [`patches/wave6-ds1214-pure-fp8-hq.patch`](patches/wave6-ds1214-pure-fp8-hq.patch) · Launcher: [`scripts/start-1214-pure-fp8-hq-w6.sh`](scripts/start-1214-pure-fp8-hq-w6.sh) · SparkModelBench PR: [#170](https://github.com/Enntity/sparkmodelbench/pull/170)

### SparkModelBench 7-Lane Summary (`--effort low`, `28/28 SHA256SUMS OK`, `errors: {}`)

| Lane / Metric | W5 Pure-FP8 (`1a0bea0`, `as_shipped`) | **W6 Pure-FP8 Native HQ (`f4aa862`, `as_shipped`)** | W5 Speed Ref (`modified`) |
|---|---:|---:|---:|
| **SparkIndex 2.3 (234 runs)** | `89.3` (`#10`) | **`93.6` (`#2` overall · `#1` Native)** | `94.8` (`#1` overall) |
| **RigMark Quality** | `11/12` | **`12/12` (ONLY 12/12 1214 run!)** | `10/12` |
| **Enntity Prompt NLL (Short / 32K)** | `1.29299` / `0.55394` (`0` nf) | **`1.29299` / `0.55361` (`0` nf)** | `1.29278` / `0.56026` (`0` nf) |
| **2-Hop Needles (to 128K)** | `24/24` (`25.01s`) | **`24/24` (`20.67s`, `-17.4%`!)** | `24/24` (`66.95s`) |
| **RigMark Decode (Code / Prose / Struct)** | `131.02` / `84.41` / `169.76` | **`132.00` / `86.83` / `163.63` (`15/15`)** | `143.91` / `98.29` / `182.04` |
| **Cold Prefill (`8K/32K/64K/128K/262K`)** | `11,964 / 13,119 / 13,309 / 13,307 / 13,180` | **`12,645 / 14,030 / 14,235 / 14,236 / 14,098`** | `18,032 / 20,673 / 20,908 / 20,538 / 20,038` |
| **Warm Replay (`262K`)** | `0.13–0.15s` | **`0.05–0.08s` (`3.46M tok/s` @ 262K!)** | `0.12–0.17s` |
| **Staggered C4 (wall / max gap)** | `16.39s` / `1.37s` (`4/4 T`) | **`14.32s` / `0.65–0.66s` (`4/4 T`, `-52%` gap!)** | `13.17s` / `0.96s` (`4/4 T`) |
| **SMB Concurrency (`C1 / C2 / C4 / C8`)** | `91.97 / 132.78 / 181.60 / 246.31` | **`101.58 / 131.14 / 196.69 / 280.88`** | `105.35 / 138.68 / 185.21 / 243.58` |

### Extended Sweeps — W6 Pure-FP8 Native HQ vs. W5 Pure-FP8 (`results/wave6_pure_fp8_hq/`)

- **Cold Prefill (`--aligned`, `0` cached):** `4K` `9,000` (`0.45s`) · `8K` `10,723` (`0.76s`) · `16K` **`12,181`** (`1.34s`, `+3.4%`) · `32K` **`12,842`** (`2.54s`, `+3.6%`) · `64K` **`13,147`** (`4.97s`, `+4.7%`) · `128K` **`13,456`** (`9.71s`, **`+6.8%`!**) · `256K` **`13,001`** (`20.12s`, `+4.0%`) · `512K` **`12,829`** (`40.76s`, `+4.6%`) · `1M` **`12,331`** (`85.02s`, **`+5.6%`, `-4.72s`!**). Warm: `4K` `83.5 ms` · `8K` `85.1 ms` · `128K` **`74.9 ms` (`2.00×` faster vs W5 `149.8 ms`!)**.
- **Concurrency (`OFF`, `T=0.0`, `max_tokens=128`):** **`c=144` MAX SLO `2,355.9 tok/s`** (`16.36/u`, `p95=0.256s`, `+2.3%` vs W5 `2,302.5`) · `c=128` **`2,280.6`** (`+5.6%`, `p95 0.525→0.37s`) · `c=192` **`2,483.4` peak** (exceeds W5 `c=224` `2,482.4`; `c=224` not probed in this run) · cliff `c=160` (`14.95/u`).
- **Concurrency (`low`, `T=1.0`, `max_tokens=256`):** `c=1` **`135.2`** (`p95 0.18s`, `+19.9%`) · `c=16` **`522.0`** (`+15.0%`) · `c=32` **`768.0`** (`+12.6%`) · **`c=64` MAX SLO `1,011.5`** (`15.80/u`, `p95=0.662s`) · `c=80` cliff `1,192.3` (`14.90/u`, `+10.6%` vs W5 `1,078.1`).
- **Solo `C=1` 5-Workload (`decode_workloads_pure_fp8_hq_w6.json`, median `tok/s` · median TTFT ms):** `off`: Prose `78.8` (`116.4ms`) · Code `131.4` (`117.6ms`) · Chat `98.6` (`44.6ms` warm r2/r3; cold r1 `113.0`/`197.3ms`) · JSON `78.7` (`209.3ms`, **`1/3` valid; r1/r3 stopped at 9 tokens with `finish_reason=stop`, r2 `333` tok valid @ `95.8 t/s`**) · Agentic **`216.9`** (`252.3ms`, `3/3` tools, `cached≈504`). `low`: Prose **`87.7`** (`152.8ms`) · Code `147.7` (`158.0ms`) · Chat `89.0` (`209.3ms`) · JSON `101.0` (`43.0ms`, `3/3`) · Agentic `129.8` (`44.9ms`, `3/3`). `max`: Prose `80.8` (`154.4ms`) · Code `104.2` (`155.3ms`) · Chat `102.4` (`208.8ms`) · JSON `96.5` (`43.2ms`, `3/3`) · Agentic `129.8` (`193.8ms`, `3/3`). *Disclosure: `r2/r3` on Chat/JSON/Agentic hit live prefix cache (`cached=128..524`), and `JSON off` hit `7/9` valid total across all 3 modes — flagged for follow-up.*

### Wave 6 Phases F2–I (Local Verified Update — Unpushed)

- **Changes (`976f60b`, binary MD5 `99788459`, CUDA `13.5.79`, `0 LOCAL`):** Reverted `CED_REPLAY_PAD` `16 -> 0` to eliminate the cold prompt-echo bug (`stock-transfer`, `node-idempotency`, `evidence-revisions` pass cleanly with zero prompt echo), bumped `kMaxSnaps` `16 -> 32`, added a `STACK:0 LOCAL:0` FP32 `uint4` + `discard.global.L2` fast path to `k_moe_strip_rs`, disabled `DSGB10_PF_DOWN_REG_FP8=0`, and added unified launcher [`scripts/start-1214-w6.sh`](scripts/start-1214-w6.sh) (`--native` default `as_shipped` / `--turbo` opt-in approximate). Frontend `cargo test`: **`117/117`** passed. An experimental persistent 3D-TMA `UP_WS` kernel was caught by the `32K` NLL gate (`3.38` vs `0.55361`) and cleanly reverted.
- **`--native` (`DET=1` default, `DSGB10_PF_MOE_BF16RS=0`):** Exact `1.29299` Short / `0.55361` Long `32K` NLL (`0` nf) and **`24/24` needles in `22.46s`**.
- **`--native` (`DET=0` opt-in FP32 atomic-strip, `PICO_EXTRA="--setenv DSGB10_PF_MOE_DET=0"`):** Cold aligned prefill `4K` `9,199` · `8K` `11,841` · `16K` `13,092` · `32K` `13,821` · `64K` `14,155` · **`128K` `14,170` (`9.23s`, `+714 tok/s` vs `f4aa862`)** · `256K` `14,000` · `512K` `13,580` · **`1M` `12,812` (`81.82s`, `-3.20s`!)**; RigMark `64K` **`14,616`**, `128K` **`14,592`**, `262K` **`14,410`**, `262K` replay **`3.77M tok/s` (`0.07s`)**, Prose decode **`110.59 tok/s`** (`15/15` decode, `24/24` needles, `10/12` Quality — `payment-recovery` formatted `"5,000"` with a comma instead of `"5000"`, `statement-redact` passed `public` via `pdftotext -bbox`). *PR [#170](https://github.com/Enntity/sparkmodelbench/pull/170) (`f4aa862`, `12/12` Quality) remains the published `#1 Native` submission.*
- **`--turbo` (`start-1214-w6.sh --turbo`, opt-in approximate, `16K` chunks, `0 MiB` swap):** `4K` `11,134` · `8K` `15,639` · `16K` `17,025` · `32K` `17,488` · `64K` `18,933` (`19,962` @ `8K`) · **`128K` `19,999` (`20,103` probe, `6.54s`)** · **`256K` `19,991` (`13.07s`)**.

### Wave 6 Phases J–M — W73 `16U4_ALIGN16B` Strict-Native Prefill & Zero-Drop Hybrid RoCE (Local Verified Update — Unpushed / BETA)

> **Release Gate:** Local milestone only (branch `wave6` commit `8b7f00c`, binary MD5 `fbe39870`, CUDA `13.5.79`, `CUBIT_OPT_ENABLE=0`, **`0 LOCAL`** in `prefill.cu.o`, **`117/117`** Rust `cargo test` PASS). **PR [#170](https://github.com/Enntity/sparkmodelbench/pull/170) (`f4aa862`, `12/12` Quality, `93.6` SparkIndex 2.3) remains the published `#1 Native` submission.**  
> **Launcher:** [`scripts/start-1214-w6.sh`](scripts/start-1214-w6.sh) (`--native` enables `DSGB10_MOE_W73=1`, `DSGB10_PF_FP8_AG_OVERLAP=2`, `DSGB10_W73_W2_TMP_BF16=1`, `DSGB10_W73_W2_COLD_W=1`, `--prefill-rows 16384 --snap-every 1024 --ring-cap 20971520`, `DSGB10_RING_DIRECT=3`, `DSGB10_RING_DIRECT_MAX=524288`, `DSGB10_PF_AG_CHUNK=4194304`; `--turbo` keeps `DSGB10_MOE_W73=0`).  
> **What Changed (Phases J–M):**
> - **Phase J (`8dda71b`):** In-place boot-time `L3 -> W73 (16U4_ALIGN16B)` routed MoE repack (`0` extra VRAM, `0` `.dsw` rebuild; layout credited to [`Aldrise/aldrise-dsv41-spark`](https://github.com/Aldrise/aldrise-dsv41-spark), Apache-2.0) + `W73` wired into all 6 routed MoE decode kernels (`20/20` `0`-diff across `CS=0,1`).
> - **Phase K–L (`d0ef107`, `8204eb3`):** `engine/kernels/prefill_w73_moe.cuh` (`k_w13_64x192<3,2,0>` + `k_w2_tile_y_128_w4_16w`, `STACK:0 LOCAL:0`, `96/96` RS parity OK) + `2048`-row FP8 `wob` L2 sub-slicing (`2.30×` speedup at `M=16384`, strict `0`-ULP) + 2-slice `wob + bndA + agF(FP8)` overlap.
> - **Phase M0 (`3f208db`):** `k_moe_down_p_w73` (CUDA-graph-capturable, `do_pipe`-compatible 2-step double-buffered W73 down-projection for wide decode, `STACK:0 LOCAL:0`, `28/28` strict `0`-ULP bit-exact across `M=17..3072`, `strips=1,4`, `CS=0,1`).
> - **Phase M2c (`8b7f00c`):** Diagnosed `DSGB10_RING_DIRECT=3` multi-MiB `rx_out_of_buffer` drops (`~156K / 128K`) caused by Linux `ip_forward=1` software RX ring overflow on opposite-rank hairpin transit; added `DSGB10_RING_DIRECT_MAX=524288` hybrid RDMA relay (1-hop direct for small decode ARs `<= 512 KiB`, 0-drop ConnectX-7 hardware 2-hop relay for bulk prefill collectives) → **`0/0/0/0/0/0`** drops, retransmits, timeouts, OOO, seq errors, and ICRC errors across both the full `4K -> 1M` sweep and the full 7-lane SparkModelBench run.

| Metric (`as_shipped` Native, `0` FP4 target acts, `OEA=off`, `CERT=0`) | W6 HQ (`f4aa862`, PR #170) | W6 Phase I (`976f60b`) | **W6 Phase M W73 (`8b7f00c`, local)** | ALDRISE `v2.0.1` Ref |
|---|---:|---:|---:|---:|
| **SparkIndex 2.3 (local `build.py`)** | **`93.6`** (`#1 Native`) | — | `93.1` (`93.07`, `Q=23.3 F=20.0 C4=18.7 PF=14.0 D=10.7 Conc=6.4`) | — |
| **RigMark Quality** | **`12/12`** | `10/12` | `11/12` *(`payment-recovery`: `"5,000"` comma format; 4/4 logic checks pass)* | — |
| **Enntity Prompt NLL (Short / 32K)** | `1.29299` / `0.55361` (`0` nf) | `1.29299` / `0.55361` (`0` nf) | **`1.29398` / `0.55188` (`0` nf!)** | `—` / `0.55349` |
| **2-Hop Needles (to 128K)** | `24/24` (`20.67s`) | `24/24` (`22.46s` gate / `83.35s` full) | **`24/24` (`23.02s`)** | — |
| **SMB Cold Prefill (`8K / 32K / 64K / 128K / 262K`)** | `12,645 / 14,030 / 14,235 / 14,236 / 14,098` | `13,138 / 14,416 / 14,616 / 14,592 / 14,410` *(DET=0)* | **`15,890 / 18,325 / 18,710 / 18,700 / 18,425`** (`+28.2%` @ `128K`, `7.01s`!) | `~19.6K` |
| **Aligned `4K → 1M` Sweep (`128K / 1M` · `128K` warm)** | `13,456` / `12,331` (`85.02s`) · `74.9 ms` | `14,170` / `12,812` (`81.82s`) · `145.7 ms` | **`17,997` / `15,883` (`66.00s`, `-15.83s`!)** · `154.5 ms` | — |
| **Staggered C4 (wall / max gap)** | `14.32s` / `0.65–0.66s` (`4/4 T`) | — | **`14.54s` / `0.57–0.58s` (`4/4 T`)** | `15.31s` |
| **RigMark Decode (`Code / Prose / Struct`, `15/15`)** | `132.00 / 86.83 / 163.63` | `129.09 / 110.59 / 163.38` | `126.36` / **`87.44`** / **`165.45`** | `116.7` code |
| **Concurrency (`SMB C=8` / `OFF C=128` / `C=144`)** | `280.88` / `2,280.6` / **`2,355.9` (`16.36/u`, SLO)** | — | `249.62` / `2,269.6` (`17.73/u`, `p95 0.34s` SLO) / `2,136.7` (`14.84/u`, *cliff*) | `max_batch=8` |
| **Live `1214` Vision + RoCEv2 Hygiene** | Vision ✅ | Vision ✅ | **Vision ✅ (`"BONELLI W6M"` test) · `0/0/0/0/0/0` RoCE drops/retransmits · `0` Xids · `+0 MiB` swap** | No vision |

---
> **Engine:** **Pico v2** (`ds41f-4xgx10-switchless`, bare-metal C++/CUDA `dsgb10_rank` compiled with **100% stock NVIDIA CUDA 13.0 `nvcc`**, `CUBIT_OPT_ENABLE=0`, **`0 LOCAL` across `791/791` kernels & `0` hot `STACK` across `317/317` hot kernels**, `1` non-hot `32 B` `rope_table_kernel`, `0 / 3,279` odd-`UR` `LDGSTS`, **`27` `sm_121a` TMA kernels (`2,113` `shared_bulk` ops, `0` TMA-fence hazards)**, **`52/52` occupancy register-ceiling PASS**, native Rust `dsfront` `116/116` tests with `--no-tool-schema-grammar` default, live `:8889/v1` TSI companion on spare Grace cores).  
> **Hardware:** 4× NVIDIA GB10 cluster (`2×` DGX Spark FE + `2×` HP ZGX Nano G1n AI Station, `512 GB` unified LPDDR5X @ `1,092 GB/s`, switchless 400G ConnectX-7 RoCEv2 ring `MTU 9000`, strictly uncapped `3003 MHz` GPU / `3900 MHz` P-cores, `sparktuner v0.3` zero-clock-cap hardened, **`186.94 W` cluster mean / `329.83 W` peak** across `1,377` samples, **`FE 71.0 °C / HP 63.8 °C` mean**, `+0.00 MiB` swap delta across all 4 nodes).

---

## Canonical Benchmark Tables — Wave 5 (`5b4b673 / f02a091`) vs Wave 4 (`79a64c4`) vs Baseline (Wave 1A/1D/1F)

> Follows [`openllms-bench/cards/README_TABLE_SPEC.md`](https://github.com/bonellisystems/openllms-bench/blob/main/cards/README_TABLE_SPEC.md).  
> **Precision & Verification Disclosure:** Wave 5 loads the **stock `1214` Hugging Face checkpoint** with **zero fine-tuning or abliteration** and is benchmarked below in **BOTH** **Speed Mode** (`KL = 0.010925`) AND **Pure-FP8 Exact-MoE Mode** (`KL = 0.005098`) on the exact same `5b4b673 / f02a091` build. **All 10 Frontier IQ v2 pillars (`1,638` items) below were measured 100% fresh on Wave 5 (`5b4b673 / f02a091`, zero prior-wave carryover).** Every cell traces directly to a saved JSON receipt in [`results/wave5_ratchet/`](results/wave5_ratchet/).

### 0. Same-Commit Precision Trade-Off — Wave 5 (`5b4b673 / f02a091`): Pure-FP8 Exact-MoE vs. Runtime MXFP4 + OEA

| Metric (`Wave 5 · 5b4b673 / f02a091`, Stock 1214 Checkpoint) | Pure-FP8 Exact-MoE (`ALL 5 + IDX_PRUNE=0 + OEA=off`) | Speed Mode: Runtime MXFP4 + H32 + OEA (`TE=7, DSML=1`) | Speed Mode Uplift |
|---|---:|---:|---:|
| **KL vs Gold (`exact / 1st-tok / token-match / max / lp`)** | **`0.005098`** (`3/8` · `6/8` · `50.52%` · `0.1478` · `0.0182`) | `0.010925` (`2/8` · `6/8` · `48.54%` · `0.2469` · `0.0299`) | `+0.0058` KL (`89.04` v2 / `92.60` v1 fresh, `60/60` AIME!) |
| **OFF MAX Goodput SLO** | `c=144` · `2,302.5 t/s` (`0.262s` p95) | **`c=176` · `2,678.8 t/s`** (`0.218s` p95) | **`+32` users (`+16.3%`)** |
| **OFF Peak (`c=224`)** | `2,482.4 t/s` (`0.491s` p95) | **`2,862.8 t/s`** (`0.226s` p95) | **`+15.3%` (`-54%` p95!)** |
| **`low` `T=1.0` MAX Goodput SLO** | `c=64` · `1,050.2 t/s` (`0.646s` p95) | **`c=104` · `1,608.1 t/s`** (`0.818s` p95) | **`+40` users (`+53.1%`!)** |
| **`low` `T=1.0` Peak (`c=224`)** | `1,563.4 t/s` (`2.861s` p95) | **`1,828.3 t/s`** (`1.927s` p95) | **`+16.9%` (`-33%` p95!)** |
| **Cold Prefill (`64K` / `128K` / `1.048M`)** | `12,561.7` / `12,599.4 pk` / `11,676.3` (`89.74s`) | **`19,592.5 pk` / `19,404.3` / `17,335.7` (`60.47s`)** | **`+56.0%` `64K` / `+48.5%` `1M` (`-29.3s`)** |
| **Warm `128K` Prefill TTFT** | `149.8 ms` (`872.6K t/s`) | `152.7 ms` (`856.9K t/s`) | Parity |
| **Solo `C=1` (`Thinking OFF` uniform)** | Ag `163.4` · JSON `150.0` · Code `135.7` · Chat `95.6` · Prose `78.3` | **JSON `160.4` · Ag `159.2` · Code `155.6` · Chat `111.3` · Prose `95.9`** | **`-2.6%` Ag to `+22.5%` Prose** |
| **Solo `C=1` (`effort=low` uniform)** | JSON `153.0` · Code `152.3` · Ag `149.9` · Chat `98.4` · Prose `81.2` | **Ag `163.0` · Code `160.8` · JSON `153.3` · Chat `118.1` · Prose `96.6`** | **`+0.2%` JSON to `+20.0%` Chat** |
| **OpenAI API Conformance (`20` checks)** | **`20 / 20 PASS` (`0` leaks)** | **`20 / 20 PASS` (`0` leaks)** | Parity |

### 1. Solo `C=1` 5-Workload Speed (Sorted Slowest → Fastest by Wave 5 Median `tok/s`)

#### Thinking OFF (`T=0.0`, Uniform Across All 5 Workloads)

| Rank | Workload | Baseline W1A (`tok/s` · TTFT) | Prev Wave W4 (`79a64c4`, `tok/s` · TTFT) | Current Wave W5 (`5b4b673`, `tok/s` · TTFT) | Delta (vs W4 · vs W1A) |
|---:|---|---:|---:|---:|---|
| 1 | **PROSE** | `76.3` · `148.2 ms` | `88.8` · `135.8 ms` | **`95.9`** (`99.7` pk) · **`131.4 ms`** | **`+7.1 (+8.0%)`** (`-4.4 ms`) · **`+19.6` (`1.26×`)** |
| 2 | **CHAT** | `95.7` · `106.6 ms` | `112.9` · `191.9 ms` | **`111.3`** (`120.9` pk) · **`188.5 ms`** | `-1.6` (`-3.4 ms`) · **`+15.6` (`1.16×`)** |
| 3 | **CODE** | `118.5` · `156.9 ms` | `144.1` · `137.3 ms` | **`155.6`** (`174.4` pk) · **`134.1 ms`** | **`+11.5 (+8.0%)`** (`-3.2 ms`) · **`+37.1` (`1.31×`)** |
| 4 | **AGENTIC** (`3/3` tools) | `539.6`* · `369.8 ms` | `184.5` · `479.9 ms` | **`159.2`** (`168.5` pk) · **`200.0 ms`** | `-25.3` (**`2.40×` faster TTFT!**) · *(W1A short-reply)* |
| 5 | **JSON** (`3/3` valid) | `100.0` · `209.7 ms` | `173.8` · `188.1 ms` | **`160.4`** (`163.4` pk) · **`186.7 ms`** | `-13.4` (`-1.4 ms`) · **`+60.4` (`1.60×`)** |

#### Thinking ON (`effort=low` & `effort=max`, Canonical `T=1.0`, `top_p=1.0`)

| Rank | Workload | Baseline W1A `low` / `max` (`tok/s` · TTFT) | Prev Wave W4 `low` / `max` (`tok/s` · TTFT) | Current Wave W5 `low` / `max` (`tok/s` · TTFT) | Delta (vs W4 · vs W1A) |
|---:|---|---:|---:|---:|---|
| 1 | **PROSE** | `67.7` (`176.4ms`) / `78.0` (`157.3ms`) | `94.0` (`163.3ms`) / `98.0` (`165.0ms`) | **`96.6`** (**`159.6ms`**) / **`104.5`** (**`162.3ms`**) | **`+2.6` `low` / `+6.5 (+6.6%)` `max`** · **`1.43×` `low` / `1.34×` `max`** |
| 2 | **CHAT** | `76.2` (`217.0ms`) / `101.4` (`201.1ms`) | `113.1` (`204.3ms`) / `118.8` (`199.3ms`) | **`118.1`** (**`201.2ms`**) / **`118.9`** (`200.5ms`) | **`+5.0 (+4.4%)` `low` / `+0.1` `max`** · **`1.55×` `low` / `1.17×` `max`** |
| 3 | **JSON** (`3/3` valid) | `98.7` (`90.2ms`) / `88.3` (`118.8ms`) | `161.3` (`196.0ms`) / `171.8` (`196.5ms`) | **`153.3`** (`196.7ms`) / **`163.2`** (`197.5ms`) | `-8.0` `low` / `-8.6` `max` · **`1.55×` `low` / `1.85×` `max`** |
| 4 | **CODE** | `137.6` (`160.0ms`) / `82.7` (`217.5ms`) | `173.5` (`167.4ms`) / `156.5` (`166.0ms`) | **`160.8`** (`172.7ms`) / **`148.7`** (**`164.5ms`**) | `-12.7` `low` / `-7.8` `max` · **`1.17×` `low` / `1.80×` `max`** |
| 5 | **AGENTIC** (`3/3` tools) | `140.9` (`102.6ms`) / `136.0` (`112.8ms`) | `171.6` (`473.2ms`) / `191.7` (`471.8ms`) | **`163.0`** (**`202.7ms`**) / **`164.0`** (**`198.7ms`**) | `-8.6` `low` / `-27.7` `max` (**`2.37×` faster TTFT!**) · **`1.16×` `low` / `1.21×` `max`** |

### 2. Concurrency & Goodput SLO Ladders (`p95 TTFT < 2.00s`, `Per-Stream >= 15.0 tok/s`, `0` Errors)

#### Thinking OFF (`T=0.0`, `224` Slots, `max_tokens=128`)

| Rung | Baseline W1A (`Agg` / `/u` / `p95`) | Prev Wave W4 (`Agg` / `/u` / `p95`) | Current Wave W5 (`Agg` / `/u` / `p95`) | W5 `p50 TTFT` · `p95 ITL` | Delta (vs W4 · vs W1A) |
|---|---:|---:|---:|---:|---|
| `C=1` | `91.6` / `91.58` / `129ms` | `159.5` / `159.51` / `143ms` | **`155.0` / `155.01` / `73ms`** | **`73ms`** · `35.1ms` | `-4.5` (**`-49%` p95!**) · **`1.69×`** |
| `C=2` | *Not run* | `242.0` / `121.01` / `144ms` | **`214.8` / `107.40` / `93ms`** | `72ms` · `43.4ms` | `-27.2` (**`-35%` p95**) |
| `C=4` | `207.9` / `51.98` / `644ms` | `327.8` / `81.95` / `228ms` | **`285.9` / `71.47` / `80ms`** | `79ms` · `48.7ms` | `-41.9` (**`-65%` p95**) · **`1.38×`** |
| `C=8` | `395.2` / `49.40` / `686ms` | `636.2` / `79.53` / `150ms` | **`654.0` / `81.75` / `88ms`** | `87ms` · `67.2ms` | **`+17.8 (+2.8%)` & `-41%` p95!** · **`1.65×`** |
| `C=16` | `455.7` / `28.48` / `1.14s` *(W1A MAX)* | `1,009.9` / `63.12` / `167ms` | **`1,127.1` / `70.44` / `83ms`** | `79ms` · `80.7ms` | **`+117.2 (+11.6%)` & `-50%` p95!** · **`2.47×`** |
| `C=32` | `570.4` / `17.83` / `2.10s` *(W1A cliff)* | `1,481.4` / `46.29` / `216ms` | **`1,519.4` / `47.48` / `116ms`** | `111ms` · `112.1ms` | **`+38.0 (+2.6%)` & `-46%` p95!** · **`2.66×`** |
| `C=64` | `0.0` (`64` err) | `2,055.7` / `32.12` / `308ms` | **`1,988.8` / `31.07` / `183ms`** | `171ms` · `145.1ms` | `-66.9` (**`-41%` p95!**) · *(W1A failed)* |
| `C=128` | `1,013.4` (`c=120`) / `8.44` / `10.4s` | `2,512.3` / `19.63` / `365ms` | **`2,480.9` / `19.38` / `413ms`** | `200ms` · `236.1ms` | `-31.4` · **`2.45×`** |
| `C=160` | *(W1A max was `C=16`)* | `2,595.9` / `16.22` / `266ms` | **`2,587.0` / `16.17` / `568ms`** | `538ms` · `280.2ms` | `-8.9` |
| **🏆 MAX SLO `C=176`** | *(W1A max was `C=16` `455.7`)* | `2,686.6` / `15.26` / `280ms` | **`2,678.8` / `15.22` / `218ms`** | **`183ms`** · `271.1ms` | `-7.8` (**`-22.1%` p95!**) · **`5.88×` W1A MAX (`11×` users!)** |
| **⚠️ CLIFF `C=184`** | *(W1A cliff was `C=32`)* | *W4 cliff was `C=192`* | **`2,449.1` / `13.31` / `1,219ms`** | `134ms` · `280.2ms` | Per-stream `<15.0` (`c=192`: `2,748.1`, `14.31/u`) |
| **⚡ PEAK `C=224`** | `1,013.4` (`c=120`) / `8.44` / `10.4s` | `2,769.6` / `12.36` / `488ms` | **`2,862.8` / `12.78` / `226ms`** | **`155ms`** · `278.6ms` | **`+93.2 (+3.4%)` RECORD & `-53.7%` p95! · `2.82×` W1A!** |

#### Thinking ON (`effort=low`, `max_tokens=256`, `T=1.0` Canonical & `T=0.0` Greedy)

| Rung (`low T=1.0`) | Baseline W1D (`Agg` / `/u` / `p95`) | Prev Wave W4 (`Agg` / `/u` / `p95`) | Current Wave W5 (`Agg` / `/u` / `p95`) | W5 `p50 TTFT` · `p95 ITL` | Delta (vs W4 · vs W1D) |
|---|---:|---:|---:|---:|---|
| `C=1` / `C=2` | *Not run* | `153.8` (`176ms`) / `169.5` (`262ms`) | **`149.3`** (`181ms`) / **`210.5`** (`307ms`) | `181ms` · `34.4ms` | **`+41.0 (+24.2%)` @ `C=2`** |
| `C=4` / `C=8` | *Not run* | `253.1` (`176ms`) / `425.4` (`204ms`) | **`230.9`** (`181ms`) / **`434.1`** (`214ms`) | `213ms` · `81.8ms` | **`+8.7` @ `C=8`** |
| `C=16` / `C=32` | `479.7` / `773.0` | `632.9` (`269ms`) / `937.7` (`427ms`) | **`677.6`** (`42.4`, `292ms`) / **`780.9`** (`24.4`, `470ms`) | `465ms` · `143.3ms` | **`+44.7 (+7.1%)` @ `C=16`** |
| `C=64` | `1,038.7` *(W1D MAX)* | `1,237.4` (`19.3`, `564ms`) | **`1,181.6`** (`18.5`, `722ms`) | `711ms` · `200.1ms` | `-55.8` · **`1.14×` W1D** |
| `C=96` | `1,209.9` *(fail)* | `1,479.8` (`15.4`, `766ms`) | **`1,410.5`** (`14.69/u`, `1,081ms`, *dip <15*) | `1,065ms` · `238.0ms` | Minor single-rung dip (`slo=False`); `c=104` passed |
| **🏆 MAX SLO `C=104`** | *(W1D max `C=64` `1,038.7`)* | `1,585.2` / `15.24` / `801ms` | **`1,608.1` / `15.46` / `818ms`** | **`800ms`** · `241.3ms` | **`+22.9 (+1.4%)` ALL-TIME RECORD! · `1.55×` W1D MAX!** |
| **⚠️ CLIFF `C=112`** | *(W1D cliff `C=72`)* | `1,530.4` / `13.66` / `850ms` | **`1,421.1` / `12.69` / `872ms`** | `784ms` · `264.7ms` | Same cliff boundary (`c=112`) |
| `C=128` | `1,238.9` (`c=120`) / `10.32` / `1.62s` | `1,466.7` / `11.46` / `1.05s` | **`1,532.6` / `11.97` / `1,098ms`** | `842ms` · `285.8ms` | **`+65.9 (+4.5%)`** · **`1.24×` W1D** |
| **⚡ PEAK `C=224`** | `1,238.9` (`c=120`) | `1,797.6` / `8.03` / `1.63s` | **`1,828.3` / `8.16` / `1,927ms`** | `1,866ms` · `331.8ms` | **`+30.7 (+1.7%)` · `1.48×` W1D!** |
| **🏆 `low T=0.0` MAX `C=136`** | *Not run* | `2,056.8` / `15.12` / `1.154s` (pk `2,170.5`) | **`2,050.7` / `15.08` / `997ms`** (cliff `144`, **⚡ pk `2,253.3` @ `224`**) | `940ms` · `265.5ms` | **`-13.6%` p95 TTFT & `+82.8 (+3.8%)` PEAK RECORD!** |

### 3. Cold Prefill & Context Depth Ladder (`4K → 1M` + Warm Cache + `36/36` RULER Multi-Needle)

| Depth | Baseline W1A (`tok/s` / TTFT / BPE) | Prev Wave W4 (`79a64c4`, `tok/s` / TTFT / BPE) | Current Wave W5 (`5b4b673`, `tok/s` / TTFT / BPE) | W5 RULER Decode · Recall | Delta (vs W4 · vs W1A) |
|---|---:|---:|---:|---:|---|
| `4K` | *Not run* | `11,945.4` / `340.6 ms` / `4,069` | **`11,908.2`** / `345.1 ms` / `4,110` *(aligned `11,790.2`)* | `164.16 tok/s` · **`4/4`** | `-37.2` (`+0.3%` flat) |
| `8K` | *Not run* | `15,588.4` / `524.4 ms` / `8,174` | **`15,688.4`** / **`521.9 ms`** / `8,188` *(aligned `14,085.8`)* | `159.42 tok/s` · **`4/4`** | **`+100.0 (+0.6%)`** |
| `16K` | `12,574.4` / `1.35s` / `16,940` | `17,687.7` / `0.92s` / `16,331` | **`17,795.9`** / **`0.915s`** / `16,288` *(aligned `17,481.1`)* | `166.26 tok/s` · **`4/4`** | **`+108.2 (+0.6%)`** · **`1.42×` W1A** |
| `32K` | `6,840.2` / `4.97s` / `33,967` | `18,996.6` / `1.72s` / `32,646` | **`19,160.9`** / **`1.706s`** / `32,690` *(aligned `19,083.4`)* | `165.46 tok/s` · **`4/4`** | **`+164.3 (+0.9%)`** · **`2.80×` W1A** |
| **`64K` ★** | `8,066.3` / `8.43s` / `68,026` | `19,399.1` / `3.37s` / `65,323` | **`19,592.5`** / **`3.340s`** / `65,440` *(1 blip in warmgpu: `14,008.8`)* | `159.53 tok/s` · **`4/4`** | **ALL-TIME PEAK (`+193.4/+1.0%` vs W4 · `2.43×` W1A!)** |
| `128K` | `6,747.0` / `20.16s` / `136,007` | `19,214.4` / `6.81s` / `130,855` | **`19,404.3`** / **`6.737s`** / `130,716` *(warmgpu `19,131.3`)* | `163.69 tok/s` · **`4/4`** | **`+189.9 (+1.0%)`** · **`2.88×` W1A** |
| `256K` | `5,355.0` / `50.81s` / `272,096` | `18,959.8` / `13.79s` / `261,485` | **`19,162.0`** / **`13.641s`** / `261,385` | `156.79 tok/s` · **`4/4`** | **`+202.2 (+1.1%)`** · **`3.58×` W1A** |
| `512K` | `5,287.9` / `102.87s` / `543,955` | `18,333.4` / `28.54s` / `523,143` | **`18,501.1`** / **`28.289s`** / `523,377` | `149.92 tok/s` · **`4/4`** | **`+167.7 (+0.9%)`** · **`3.50×` W1A** |
| **`1M` ★** | *W1C `10,489` / `98.9s` / `1.04M`* | `17,370.7` / `60.34s` / `1,048,170` | **`17,335.7`** / `60.467s` / `1,048,230` | `123.68` OFF cold (`15,419.3` in 1M-dec sweep) · `151.92` RULER · **`4/4`** | `-35.0` (`-0.2%`) · **`1.65×` W1C** |
| **128K Warm** | `568.3K` / `239.3 ms` / `136,009` | `859.1K` / `152.2 ms` / `130,749` | **`856.9K`** / **`152.7 ms`** / `130,828` (`130,634` cached) | — | `+0.5 ms` parity · **`1.57×` vs W1A** |
| **1M Warm** | *W1E `4.03M` / `257.7 ms`* | `6.99M` / `149.4 ms` / `1,044,647` | **`15.30M`** / **`68.3 ms`** / `1,044,647` (`1,044,646` cached) | **`127.28` OFF** / **`104.38` `low`** (`224.0ms`)* | **`2.19×` faster warm TTFT vs W4 (`149.4 → 68.3 ms`)!** |

*\*Transparency note: in `decode_1m_over1m_final.json`, `low_cold` hit `cached=1,044,480` from the immediately preceding `off_cold`/`off_warm` prompt (`0.4792s` TTFT, `104.28 tok/s` decode).*

### 4. Intelligence, Fidelity, Torture & Voxel Scorecard (`Pure d=1`, `100%` Fresh Wave 5 `1,638`-Item Tier-2, `0` DSML Leaks)

| Pillar / Verification Gate | Baseline (W1D/W1E/W1F) | Prev Wave W4 (`79a64c4`) | Current Wave W5 (`5b4b673 / f02a091` — **100% FRESH**) | Delta (vs W4 · vs Baseline) |
|---|---:|---:|---:|---|
| **Frontier IQ v2 (10-Pillar · `1,638` items)** | `88.85`* *(W1F fast-mix)* | `89.00 / 100` (`427.3 t/s`) | **`89.04 / 100`** (`615.3 comp t/s`, `5,325.9s`, `4.14M` tok, `0` leaks/cut, `1` empty/`1` err — **NEW RECORD!**) | **`+0.04 pp` & `+44.0%` faster vs W4!** |
| **OpenLLMs IQ v1 (7-Pillar · `1,108` items)** | `92.49` *(W1D Pure-FP8)* | `92.04 / 100` | **`92.60 / 100`** (**NEW RECORD — beats W1D Pure-FP8 `92.49`!**) | **`+0.56 pp` vs W4 · `+0.11 pp` vs W1D Pure-FP8!** |
| **443-Item UK AISI Fast Gate (`low`, `c=64`)** | `86.62` *(W1F)* | `88.75 / 100` (`579.6 t/s`) | **`88.81 / 100`** (`558.5 t/s`, `1,571.4s`, `0` leaks/empty/cut, `1` err — **NEW RECORD!**) | **`+0.06 pp` vs W4 · `+2.19 pp` vs W1F** |
| **AIME 2025 / AIME 2026 (`60` combined)** | `98.33%` (`59/60`) | `98.34%` (`59/60`) | **`100.00%`** (**`30/30` AIME25 + `30/30` AIME26 = `60/60` PERFECT SWEEP!!**) | **`+1.66 pp` vs W4 · `+1.67 pp` vs W1D!** |
| **APPS-Competition (`30` items)** | `90.00%` | `80.00%` (`24/30`) | **`86.67%`** (**`26/30`, `0` leaks/cut**) | **`+6.67 pp` vs W4!** |
| **HumanEval-164 Rush (`164` items)** | `99.39%` (`344s`) | `99.39%` (`163/164`, `144s`) | **`98.78%`** (`162/164`, `161s @ 352.4 t/s`) *(Fast Gate: **`99.39%`** `163/164`!)* | `-0.61 pp` T2 (`0.00 pp` Fast) |
| **IFEval Strict (`200` items)** | `97.30%` | `97.74%` | **`97.95%`** (`0` leaks/cut) | **`+0.21 pp` vs W4 · `+0.65 pp` vs W1D** |
| **MMLU-Pro (`200` stratified)** | `88.00%` | `89.00%` (`178/200`) | **`89.50%`** (`179/200`, `0` leaks/cut) | **`+0.50 pp` vs W4 · `+1.50 pp` vs W1D** |
| **GPQA Diamond (`198` items)** | `91.92%` (`182/198`) | `91.92%` (`182/198`) | **`90.91%`** (`180/198`, `0` leaks/cut) | `-1.01 pp` vs W4 |
| **BFCL v3 Tools (Full `256` stratified)** | `82.42%` | `87.89%` (`225/256`) | **`84.38%`** (`216/256`, `0` leaks) | `-3.51 pp` vs W4 · **`+1.96 pp` vs W1D** |
| **BBEH Extra Hard (Full `230`)** | `78.26%` *(W1F 115)* | `82.17%` (`230`) | **`80.00%`** (`184/230`, `0` leaks/cut) *(Fast 115: **`82.61%`**!)* | `-2.17 pp` T2 |
| **LiveBench (Full `150`)** | `88.21%` *(W1F 100)* | `92.87%` (`150`) | **`91.52%`** (`150`, `0` leaks/cut) *(Fast 100: `90.41%`)* | `-1.35 pp` T2 |
| **MuSR Deductive (Full `150`)** | `74.67%` *(W1F)* | `70.67%` (`150`) | **`70.67%`** (`74%` Murder / `56%` Object / `82%` Team) | `0.00 pp` vs W4 |
| **KL · Greedy Parity · RULER · JSON-36 · Tools** | `0.000556` (`7/8`, `88.3%`, W1F Pure-FP8) | Speed `0.013008` (`1/8`, `36.2%`) · FP8 `0.006181` (`2/8`, `55.0%`) | **Speed `0.010925` (`2/8`, `6/8` 1st, `48.54%`, `max=0.2469`, `lp=0.0299`) · Pure-FP8 `0.005098` (`3/8`, `6/8` 1st, `50.52%`, `max=0.1478`, `lp=0.0182`) · `36/36` RULER (`149.9–166.3 t/s`) · `36/36` JSON · `7/7` tools · `20/20` API** | **`-16.0%` Speed KL (`+12.35 pp` match) & `-17.5%` Pure-FP8 KL (`-37.1%` max)** |
| **SASS Audit (`~/ds1214/bin/dsgb10_rank`)** | `597` kernels *(W1F)* | `658` krn (`259` hot), `0` LOC, `0` hot STK, `0` TMA | **`791` krn (`317` hot), `0` LOC, `0` hot STK (`1` non-hot `32 B`), `0/3,279` odd-`UR`, `27` TMA (`2,113` `shared_bulk`, `0` fence hazard), `52/52` occ PASS** | **`+27` `sm_121a` TMA kernels, `0` spills/hazards** |
| **10,000-Client Chaos Torture Swarm (`224` slots)** | `10,000/10,000` *(W1E `126` slots)* | `10,000/10,000` Phase B (`2,524.4s`, `3.96 RPS`, `233/497` thk) | **`10,000 / 10,000` Phase B PASS (`1,131.7s` = `2.23×` FASTER, `8.84 RPS`!)** (`7,638` 200 · `1,208` 4xx · `1,154` abort · `0` 5xx/viol/restarts · `max_ttft 274.3s [-43%]` · `max_itl 14.8s [-64%]` · `greedy_bit_exact=True` · `9/9` budget · `0/323` DSML · `0` prose drift · *honest note: `496/497` wide `<think>` diffs*) | **`2.23×` faster chaos throughput, `0` `tool_call_violation`s after Bug #17b!** |
| **Voxel Race — 8 Worlds (`low`+tools)** | `8/8` (`13m 11s`, `603` pk, `246` avg) | `8/8` (`6m 17.9s`, `869.4` pk / `392.1` avg, `6/8` 0-JS, `6/8` GL) | **`8/8` (`8m 37.6s`, `785.1` pk / `307.4` avg, `159,114` tok [`+7.4%`], `6/8` 0-JS-err, `5/8` rich GL)** | `+7.4%` richer output tokens |
| **Voxel Race — MAX SLO (`low`+tools)** | `68/68` (`33m 40s`, `3,456` pk, `684` avg) | `104/104` (`27m 17.7s`, `3,111.8` pk / `1,283.6` avg, `91/104` 0-JS, `68/104` GL) | **`104/104` (`27m 55.1s`, `3,068.7` pk / `1,262.6` avg, `2,115,038` tok, **`97/104` 0-JS-err [`+6`!]**, **`83/104` rich GL [`+15`!]**)** | **`+15` rich WebGL worlds (`68→83`) & `+6` 0-JS-err (`91→97`)!** |
| **Power · Thermals · Memory (`1,377` samples)** | `195 W` / `74 °C` / `0` swap | `211.0 W` / `67.5 °C` (`86 °C` max) / `+0.00 MiB` | **`186.94 W` mean (`329.83 W` pk) · `15.31 tok/s/W` (`16.41` @ VR pk) · FE `71.0/70.9 °C` (max `85/87 °C`) vs HP `63.8/63.8 °C` (max `79/78 °C`) · `3003 MHz` ceiling · `+0.00 MiB` swap across ALL 4 nodes!** | **`-24.1 W` lower mean power; HP ZGX Nano runs `7.1 °C` cooler than FE!** |

---

## Wave 5 Engineering (Phases A–V, Bugs #17 & #17b & 22-Probe Controlled Ablation)

Built across **`79a64c4..5b4b673`** (22 phases `A–V` + Bug #17/#17b fixes, `100` files, `+57,508 / -3,311` lines, **100% stock NVIDIA CUDA 13.0 `nvcc`**, `CUBIT_OPT_ENABLE=0`, zero new Rust crates, zero modified checkpoint files):

- **Key Engine & Kernel Additions (`f02a091`):**
  - **Phases A–E:** Formally sound `k_ub_chord` (`PF_IDX_PRUNE=2`, `safe_warp_norm_ru` + `f2bf_ru`, `0/32,768` diffs on `1e-22 × 1e+28` inputs), optional `FWHT-16/32` NVFP4 QK, Block-32 Walsh-Hadamard decode MXFP4 (`DEC_HADAMARD=1`), 3-mode outlier-safe `FP4_MSE=2` (`{e0, e0-1, e0-2}`), hardened `CF_MLP_BATCH=1` + `k128` MXFP4 draft head + `DRAFT_ASYNC_MH=1`, Zipfian S3-FIFO Engram hot-RAM (`1536 MiB/rank`), CRC32 Peer-RAM KV spill (`512 MiB/rank`), immutable `CopyRepoSeed`, native Rust `dsfront` `6,305/6,305` `1214` parity + premature-EOS recovery + `-adaptive`/`-deepconf`/`-best3`/`-best4`/`-smart`/`-strict` + `--burst-dedup-ms 4`, and [`scripts/tsi_harness/`](scripts/tsi_harness/) (`:8889/v1` companion on spare Grace cores `0-4,10-14,16-19`).
  - **Phases F–O:** Live `fp8x` codec & `W5AWQ1` Hessian-AWQ collector (`AWQ_ALPHA=0.0` selected), fused persistent `AllReduce + mHC + RMSNorm + H_32` (`DSGB10_FUSED_AR_MHC=1`, `-67%` graph nodes), `k+1` speculative sparse KV-page L2 prefetch (`DSGB10_KV_L2_PREFETCH=1`), mid-stream `fe::kJumpForward = 0x05`, `kTokenMask` (`0x06`) + `kPrewarm` (`0x07`), DSDO v1 draft-only overlay loader.
  - **Phases P–V:** **27 `sm_121a` N-D TMA (`UTMALDG.2D/3D/4D`) + `mbarrier` + `stmatrix` kernels (`PF_TMA=1`, `PF_MOE_TMA=1`, `2,113` `shared_bulk` ops, `0` fence hazards)** for FP8 (`nseg=2`, SwiGLU), MXFP4 (`woa_128`, `swiglu_128`), and routed MoE `up_128r`, `sm_121a` cluster/DSMEM split-KV primitives, thermal-first idle backoff (`-24.1 W` mean, `99.5%` idle CPU), `-march=armv9.2-a` Grace codegen, and GPU-only `DSDO` `mtp.2.markov_head` script.
- **Chaos-Caught Bugs Fixed & Locked (`4d7918c`, `5b4b673`):**
  - **Bug #17 (`4d7918c`, `frontend/src/server.rs`):** `rf_strict` auto-activated `StrictJumpForward` and async `0x06` `MaskMode::Json`, racing with speculative verify and dropping `": "` (causing `JSON 0/9 valid=False`). Fixed by making `StrictJumpForward` strictly opt-in (`-strict`/`--strict-schema`) and disabling async `0x06` `MaskMode::Json`.
  - **Bug #17b (`5b4b673`, `frontend/src/main.rs`):** `tool_schema_grammar` defaulted to `true`, triggering an async `0x06` `MaskMode::DsmlParam` burst race that caused `8/10,000` `tool_call_violation`s inside `"celsius"`. Changed default to `false` (`--no-tool-schema-grammar`, opt-in via `--tool-schema-grammar`) → **`10,000/10,000` Phase B PASS (`0` violations)** & `116/116` Rust tests PASS.
- **22-Probe Controlled Ablation Champion & Permanent Ban List ([`results/wave5_ratchet/ablation_summary.json`](results/wave5_ratchet/ablation_summary.json)):**
  - Champion **`probe3n_cfbatch_no36_had1`** (`KL 0.009001` / `4/8` / `58.4%` in probe; `0.010925` / `2/8` / `48.5%` in canonical `kl_final.json`) beat baseline `probe0_w4_exact` (`KL 0.014538`, `64K 18,924`, `c=176 2,591`, `pk 2,731`) on every axis (`64K 19,688`, `c=176 2,656`, `pk 2,862`).
  - **Empirical Dead Ends Permanently Disabled in `start-1214-w5.sh`:** `FP8X=0` (`probe3e`: KL `0.0245`, `0/8` exact, Code `120.1`), `ECOSPEC=0` (`probe3f`: Code `118.0`), `WIDE_PINGPONG=0` (`probe3g`: KL `0.0215`, `64K` stalled to `1,063 t/s`), `L2_PIN=0` (`probe3d` `14 MiB`: `-17.2%` prefill/SLO, KL `0.0188`), `OEA_CONF_EXACT=0` (`probe2b`: `low c=96` `1,169.7`), `STRUCT_EXACT=0`, `FUSED_AR_MHC_WIDE=0`, `CED_MIN_SKIP=0`, `CED_PYRAMID=0`, `PF_ATTN_HAD=0` (`probe1b`: `64K 18,478`), and no `DEC_FP8_LAYERS=36-38` in Speed Mode.

---

## Wave 4 (`79a64c4`) vs Wave 5 (`5b4b673 / f02a091`) Comparison — 4× DGX Spark

![DeepSeek-V4.1-Flash-1214 Wave 4 vs Wave 5 on 4× NVIDIA DGX Spark 4K Retina Card](assets/ds1214-w4-vs-w5-4x-spark-4k-retina.png)

---

## Quick Start & Full Reproduction (Wave 5)

Run from **rank 0** (`node0`) across your 4× NVIDIA GB10 (`sm_121a`) switchless ConnectX-7 ring.

### 1. Clone Base Pico v2 (`fa535b1`) & Apply All 8 Incremental Patches (Wave 1A → Wave 5)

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
  wave5-ds1214-iq-speed.patch; do
  git -C ~/ds1214/pico apply --whitespace=nowarn "$HOME/ds1214-recipe/patches/$p"
done
```

### 2. Build Engine (Stock CUDA 13.0 `nvcc`), Run SASS Audit & Build Rust `dsfront`

```bash
export CUDA_HOME=/usr/local/cuda-13.0
export CUBIT_OPT_ENABLE=0

cmake -S ~/ds1214/pico/ds41f-4xgx10-switchless/engine -B ~/ds1214/build-w5
cmake --build ~/ds1214/build-w5 -j8
python3 ~/ds1214-recipe/scripts/check_sass_and_spills_w2.py ~/ds1214/build-w5/server/dsgb10_rank

(cd ~/ds1214/pico/ds41f-4xgx10-switchless/frontend && RUSTFLAGS="-C target-cpu=native" cargo test --release && RUSTFLAGS="-C target-cpu=native" cargo build --release -j8)

cp ~/ds1214/build-w5/server/dsgb10_rank ~/ds1214/bin/dsgb10_rank
cp ~/ds1214/pico/ds41f-4xgx10-switchless/frontend/target/release/dsfront ~/ds1214/bin/dsfront
```

### 3. Download Stock `1214` Weights, Convert, Pack Engram & Launch Wave 5

```bash
bash ~/ds1214-recipe/scripts/download_ds1214.sh ~/ds1214/hf-official
cp ~/ds1214/hf-official/tokenizer.json ~/ds1214/tokenizer.json

for r in 0 1 2 3; do
  ~/ds1214/build-w5/weights/dsw_convert --ckpt ~/ds1214/hf-official --rank "$r" --out ~/ds1214/weights/rank${r}.dsw --threads 4 --mem-gib 8
  ~/ds1214/build-w5/engram/engram_pack ~/ds1214/hf-official ~/ds1214/engram-src "$r"
done
python3 ~/ds1214/pico/ds41f-4xgx10-switchless/engine/engram/py/make_hashmap_stdlib.py \
  ~/ds1214/hf-official ~/ds1214/engram-src/engram_hashmap.bin

ln -sfn ~/ds1214/engram-src/engram-l1-r0of4.bin ~/ds1214/engram/engram-l1-r0of4.bin
ln -sfn ~/ds1214/engram-src/engram-l14-r0of4.bin ~/ds1214/engram/engram-l14-r0of4.bin
ln -sfn ~/ds1214/engram-src/engram_hashmap.bin ~/ds1214/engram/engram_hashmap.bin
cp ~/ds1214-recipe/cfmlp_1214_w1g.bin ~/ds1214/cfmlp_1214_w1g.bin

# Launch Wave 5 Champion (:8888/v1) + optional TSI Companion (:8889/v1 on spare Grace cores)
bash ~/ds1214-recipe/scripts/start-1214-w5.sh start
bash ~/ds1214-recipe/scripts/start-tsi-companion.sh start
# Stop:
bash ~/ds1214-recipe/scripts/stop-1214.sh
```

Distribute `rank{1..3}.dsw`, `engram-l{1,14}-r{1..3}of4.bin`, `engram_hashmap.bin`, `cfmlp_1214_w1g.bin`, `awq_scales_1214.bin` (if generated), and `copy_repo_seed.bin` to `~/ds1214/` on ranks `1..3`, copy [`fleet.conf.example`](fleet.conf.example) to `~/ds1214/fleet.conf`, and create your API token file (`chmod 600 ~/.ds1214_token`).

---

## Artifacts, Raw Receipts & Wave 5 Voxel Showcase

- **Wave 5 Bonelli 4K Retina Cards (`3840 × 2160`):**
  - Wave 5 Champion: [`assets/ds1214-4x-spark-w5-retina-card.png`](assets/ds1214-4x-spark-w5-retina-card.png) · [`assets/ds1214-4x-spark-w5-4k-retina.html`](assets/ds1214-4x-spark-w5-4k-retina.html) · [`scripts/render_w5_4k_retina.py`](scripts/render_w5_4k_retina.py)
  - Wave 4 vs Wave 5 Comparison: [`assets/ds1214-w4-vs-w5-4x-spark-4k-retina.png`](assets/ds1214-w4-vs-w5-4x-spark-4k-retina.png) · [`assets/ds1214-w4-vs-w5-4x-spark-4k-retina.html`](assets/ds1214-w4-vs-w5-4x-spark-4k-retina.html) · [`scripts/render_w4_vs_w5_4k_retina.py`](scripts/render_w4_vs_w5_4k_retina.py)
  - Archive Comparison (Qwen4-35B vs DS-V4.1-1214): [`assets/qwen4-vs-ds1214-4x-spark-4k-retina.png`](assets/qwen4-vs-ds1214-4x-spark-4k-retina.png) · [`scripts/render_qwen4_vs_ds1214_4k_retina.py`](scripts/render_qwen4_vs_ds1214_4k_retina.py)
  - Prior Wave Cards: [`assets/ds1214-4x-spark-w4-retina-card.png`](assets/ds1214-4x-spark-w4-retina-card.png) · [`assets/ds1214-4x-spark-w3-retina-card.png`](assets/ds1214-4x-spark-w3-retina-card.png) · [`assets/ds1214-4x-spark-w2-retina-card.png`](assets/ds1214-4x-spark-w2-retina-card.png) · [`assets/ds1214-4x-spark-w1g-retina-card.png`](assets/ds1214-4x-spark-w1g-retina-card.png)
- **Wave 5 Launch, Audit & Helper Scripts:** [`scripts/start-1214-w5.sh`](scripts/start-1214-w5.sh) · [`scripts/start-tsi-companion.sh`](scripts/start-tsi-companion.sh) · [`scripts/check_sass_and_spills_w2.py`](scripts/check_sass_and_spills_w2.py) · [`scripts/train_cfmlp_w5.py`](scripts/train_cfmlp_w5.py) · [`scripts/wave5_kl_sensitivity_audit.py`](scripts/wave5_kl_sensitivity_audit.py) · [`scripts/evolve_kernels_gb10.py`](scripts/evolve_kernels_gb10.py) · [`scripts/prefill_sweep.py`](scripts/prefill_sweep.py) · [`scripts/torture_swarm_10k_w2.py`](scripts/torture_swarm_10k_w2.py) · [`scripts/stop-1214.sh`](scripts/stop-1214.sh) · [`scripts/vision-enc-1214.sh`](scripts/vision-enc-1214.sh) · [`fleet.conf.example`](fleet.conf.example)
- **Raw Wave 5 JSON Receipts (`21` files):** [`results/wave5_ratchet/`](results/wave5_ratchet/) (`iq_tier2_base_w5.json` [100% fresh 1,638-item Full Tier-2], `iq_fast_w5.json`, `conc_off_w5_champ.json`, `conc_low_t1_w5_champ.json`, `conc_low_t0_w5_champ.json`, `decode_workloads_final.json`, `prefill_aligned_final.json`, `prefill_4k_128k_warmgpu.json`, `decode_1m_over1m_final.json`, `ruler_and_json36_final.json`, `kl_final.json`, `tool_audit_final.json`, `sass_audit_final.json`, `torture_10k_w5_final.json`, `cluster_telemetry_final.json`, `ablation_summary.json` [22 controlled probes], plus same-commit Pure-FP8 Exact-MoE receipts: `kl_pure_fp8_w5.json`, `decode_workloads_pure_fp8_w5.json`, `prefill_pure_fp8_w5.json`, `conc_off_pure_fp8_w5.json`, `conc_low_t1_pure_fp8_w5.json`)
- **Base Patches (apply onto `fa535b1` in order):** [`patches/wave1-ds1214-pico.patch`](patches/wave1-ds1214-pico.patch) · [`patches/wave1e-ds1214-megacook.patch`](patches/wave1e-ds1214-megacook.patch) · [`patches/wave1f-ds1214-ratchet.patch`](patches/wave1f-ds1214-ratchet.patch) · [`patches/wave1g-dsfront-budget.patch`](patches/wave1g-dsfront-budget.patch) · [`patches/wave2-ds1214-ratchet.patch`](patches/wave2-ds1214-ratchet.patch) · [`patches/wave3-ds1214-ratchet.patch`](patches/wave3-ds1214-ratchet.patch) · [`patches/wave4-ds1214-ratchet.patch`](patches/wave4-ds1214-ratchet.patch) · [`patches/wave5-ds1214-iq-speed.patch`](patches/wave5-ds1214-iq-speed.patch)
- **Wave 5 Voxel Contact Sheets (`8W` & `104W` MAX SLO `thinking=low` + Tools ON):**
  - ![8-World Wave 5 Voxel Race Contact Sheet (low + tools, 8/8 in 8m38s, 785 pk, 159K tok, 6/8 0-JS-err, 5/8 rich GL) — DeepSeek-V4.1-Flash-1214](assets/voxel-8w-ds1214-w5-low-tools-contact-sheet.png)
  - ![104-World Wave 5 MAX SLO Mega Voxel Contact Sheet (low + tools, 104/104 in 27m55s, 3,069 pk, 2.12M tok, 97/104 0-JS-err, 83/104 rich GL!) — DeepSeek-V4.1-Flash-1214](assets/voxel-104w-ds1214-w5-low-tools-contact-sheet.png)

---

## Credits & Acknowledgments

- **Upstream Pico v2 (`ds41f-4xgx10-switchless`, base `fa535b1`)** — foundational bare-metal C++/CUDA/Rust 4× GB10 switchless RoCEv2 engine, `.dsw` weight format, and `engram_pack` layout.
- **ALDRISE ([`Aldrise/aldrise-dsv41-spark`](https://github.com/Aldrise/aldrise-dsv41-spark), Apache-2.0)** — `16U4_ALIGN16B` (`W73`) routed MoE weight layout and `64×192` / `w2_tile_y_128_w4_16w` strict-native `sm_121a` prefill kernel architecture adapted in Wave 6 Phases J–M *(Wave 6 retains Pico v2's `.dsw` weight format, `engram_pack` layout, `1214` Vision pipeline, `224`-slot scheduler, and `DSGB10_MOE_W73=0` compatibility)*.
- **Zbigniew Majewski (`@majewskizby` / `knapcio/ds41-fast`)** — open 4× DGX Spark native engineering benchmarks, fidelity discussions, and community leadership *(note: this build uses Pico v2's `.dsw` / `engram_pack` formats, not `.ds41` / `DS41CI8H` / `engram-packed4k`)*.
- **Alex Ellis** ([`RigMark`](https://github.com/alexellis/rigmark) / [`RigMark Quality`](https://github.com/alexellis/rigmark-quality)), **Enntity** ([`SparkModelBench`](https://github.com/Enntity/sparkmodelbench)), and **DeepSeek** ([`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)).
