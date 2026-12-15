# Project Obsidian Spark (`DeepSeek-V4.1-Flash-1214` on 4× NVIDIA DGX Spark)

> **Private Wave 1 R&D Repository** *(codename until public release)*  
> **Target Model:** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) — **100% unmodified stock weights** (`510.31 GB` / `475.26 GiB`, `0` `config.json` diffs vs `1017`, official native `FP8` dense + `NVFP4` routed experts + `MXFP8` Engram + `DSpark` block-size 5 + `1M` native context + Vision).  
> **Hardware:** 4× GB10 cluster (`2×` NVIDIA DGX Spark FE + `2×` HP ZGX Nano G1n AI Station, `512 GB` unified LPDDR5X, `1,092 GB/s` aggregate DRAM BW, switchless 400G ConnectX-7 RoCEv2 ring at `MTU 9000`, uncapped `3003 MHz` GPU / `3900 MHz` P-cores, `sparktuner v0.3` memory/storage/protect/docker hardened).

## Wave 1 Status
- [x] Private repo initialized (`bonellisystems/project-obsidian-spark`)
- [x] Cluster OS hardening applied (`sparktuner v0.3` zero-clock-cap profile: `8192 KiB` NVMe read-ahead, `512 MiB` min_free + `watermark=100` + `boost=0` + non-lethal compaction watchdog, `protect`, `docker`, `wifi`, `0.5 GB` display request on FE Sparks)
- [x] Architecture & engine trade study completed ([docs/ENGINE_EVALUATION.md](docs/ENGINE_EVALUATION.md))
- [ ] Download official `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`510.31 GB`) to `node-3:~/ds1214/hf-official/`
- [ ] Engine decision & Day-1 lossless bringup + bit-exact parity gate
- [ ] Wave 1 baseline speed (`c=1`..MAX SLO, cold prefill `16K→1M`), `OpenLLMs IQ v1`, `VulcanBench cii-v4`, and `voxel-race`

## Core Ground Rules
1. **100% Stock Unmodified Weights:** No abliteration baked into weights, no fine-tuning, no contamination.
2. **Zero Intelligence Compromise:** Every kernel/scheduler/speculation change must pass strict parity & `tool_audit.py --thinking-both` (`0` leaks) + canonical `openllms-bench` suites.
3. **Apples-to-Apples Reporting:** Canonical `openllms-card/v2` Retina cards via `bonellisystems/openllms-bench`.
