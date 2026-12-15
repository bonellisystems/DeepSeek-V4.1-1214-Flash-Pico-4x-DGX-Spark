# Wave 1 Engine Trade Study — `DeepSeek-V4.1-Flash-1214` on 4× DGX Spark

## Model Physics (`deepseek-ai/DeepSeek-V4.1-Flash-1214`)
- **Checkpoint footprint:** `510.31 GB` (`475.26 GiB`, 85 files) — official `FP8` dense + `NVFP4` routed experts (`384` routed / `6` active) + `MXFP8` Engram (`L1`, `L14`) + native `DSpark` (`dspark_block_size=5`, 3 nextn layers) + Vision + `1,048,576` native context.
- **Architecture diff vs `DeepSeek-V4.1-Flash-1017`:** **`0` `config.json` diffs** (identical `deepseek_v41` geometry: `40L`, `hidden=5120`, `64` heads, `head_dim=512`, `q_lora=1280`, `o_lora=1024`, `index_topk=512`).

## Engine Candidates Compared

| Engine | Runs `DS-V4.1-Flash-1214` across 4× Sparks? | Native Switchless 400G CX-7 RoCEv2? | Native Lossless Official `FP8+FP4`? | Assessment |
|---|---|---|---|---|
| **ALDRISE V8.1** (`Aldrise/aldrise-qwen4-spark`) | **No** (single-node, hardcoded to `Qwen4-35B-A3B`) | No | No | Cannot serve DeepSeek. **Steal its kernel/OS ideas** (NVFP4 interior dense prefill, VMM FP8 attention mirror, Dual-SAM grafted into speculative drafting, `POSIX_FADV_DONTNEED`). |
| **Basalt** (`jesdga95/basalt` `deepseek41`) | **No multi-node** (`memory_plan.cpp` supports 1 GPU or single-host PCIe/NVLink `PeerShare` only) | No | Single-host only (needs ≥512 GB RAM on 1 host or heavy NVMe streaming) | Wrong topology fit for 4 separate 128 GB Sparks. |
| **Pico v2** (`ds41f-4xgx10-switchless`, C++/CUDA + Rust `dsfront`) | **Yes (purpose-built!)** | **Yes** (`cx7_tx_tag` switchless 400G RoCEv2 hairpin ring) | **Yes** (`4 × ~73 GiB = ~292 GiB` sharded + sharded Engram, ~200 GiB free cluster RAM for 1M KV!) | **Recommended Primary Engine.** Already runs identical `deepseek_v41` architecture at `~1,667 tok/s` (`c=126` OFF) / `~1,203 tok/s` (`c=80` ON) with `CERT=2` bit-exact Gumbel-max head, opt-in `d=2` looping, and Nighttime Dreaming — ready to evolve with Wave 25 + ALDRISE-inspired prefill/SAM upgrades! |
| **vLLM TP=4** (`christopherowen/spark-ds41f`, merged `1214` PR Dec 14) | **Yes** (Dockerized vLLM TP=4 over NCCL RoCEv2) | Via NCCL (`30.8 µs` ring) | Yes (`FP8+FP4`) | **Recommended Reference Baseline.** Great for Day-1 cross-checking `1214` logits, chat template / tool-call encoding, and apples-to-apples speed comparison against Pico v2. |
