# DeepSeek-V4.1-Flash-1214 · SparkModelBench

4x NVIDIA DGX Spark (GB10, 128 GB unified memory each, 512 GB total) · Bonelli Systems DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark Wave 6 Phase M Pure-FP8 Native W73 (as_shipped, commit 8b7f00c, bin md5 fbe39870, CUDA 13.5.79 sm_121a, CUBIT_OPT_ENABLE=0; DSGB10_MOE_W73=1 16U4_ALIGN16B credited to Aldrise/aldrise-dsv41-spark Apache-2.0, W73_W2_TMP_BF16=1, W73_W2_COLD_W=1, PF_FP8_AG_OVERLAP=2, PF_AG_CHUNK=4194304, prefill-rows=16384, ring-cap=20971520, RING_DIRECT=3, RING_DIRECT_MAX=524288 0-drop hybrid RDMA relay, CERT=0, OEA=off)

Serving measurements and quality tasks by **Alex Ellis, OpenFaaS Ltd**. [RigMark](https://github.com/alexellis/rigmark) · [RigMark Quality](https://github.com/alexellis/rigmark-quality). Enntity adds staggered C4, prompt NLL, and 2-hop long-context needles.

Comparison `sparkmodelbench-v1` · suite `13805ee71e38`

## RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 11.70 | 1303 |
| node-idempotency | True | True | 23.90 | 3064 |
| go-worker-pool | True | True | 71.70 | 5366 |
| go-transfer-ledger | True | True | 76.00 | 5571 |
| statement-redact | True | True | 166.80 | 19646 |
| stock-transfer | True | True | 3.90 | 390 |
| payment-recovery | False | True | 6.30 | 710 |
| ticket-routing | True | True | 2.00 | 183 |
| evidence-revisions | True | True | 2.40 | 262 |
| multilingual-evidence | True | True | 2.90 | 308 |
| long-context-retrieval | True | True | 1.10 | 126 |
| security-boundary | True | True | 8.40 | 723 |

## Enntity · prompt NLL

Compare matching buckets and tokenizers. Lower NLL means higher geometric mean probability on these tokens. Prompt logprobs cannot establish decode parity.

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Seconds |
|---|---:|---:|---:|---:|---:|
| Short mix | 23,527 | 1.29427 | 3.65 | 0 | 14.51 |
| Long 32K doc | 31,430 | 0.55439 | 1.74 | 0 | 5.03 |
| Overall | 54,957 | 0.87113 | 2.39 | 0 | 19.54 |

## Enntity · long-context 2-hop needles

Overall: **24/24** (100.00%) in 42.82 s.

| Target depth | Median prompt tokens | Passed | Seconds |
|---:|---:|---:|---:|
| 16384 | 9,595 | 6/6 | 6.56 |
| 32768 | 19,115 | 6/6 | 7.40 |
| 65536 | 38,155 | 6/6 | 11.80 |
| 131072 | 72,325 | 6/6 | 17.06 |

## RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 126.02 | 37.80 | 4739 | 5/5 |
| prose | 86.95 | 20.09 | 1825 | 5/5 |
| structured | 163.65 | 4.38 | 683 | 5/5 |

## RigMark · concurrency

Code prompts started together, 256 output tokens each, median of 3 rounds. Aggregate throughput includes prefill and scheduling.

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) |
|---:|---:|---:|---:|
| 1 | 92.76 | 100.78 | 0.21 |
| 2 | 128.81 | 71.41 | 0.24 |
| 4 | 186.62 | 52.79 | 0.29 |
| 8 | 263.76 | 35.80 | 0.35 |

## SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 14.40 | 0.95, 1.08, 1.23, 1.43 | 0.56 | True |
| 1 | 14.30 | 0.94, 1.07, 1.22, 1.43 | 0.56 | True |
| 2 | 14.47 | 0.94, 1.10, 1.26, 1.48 | 0.57 | True |
| 3 | 14.76 | 0.95, 1.12, 1.28, 1.50 | 0.57 | True |

Median measured wall time **14.47 s**.

## RigMark · prefill

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 0.51 | 16,193.72 | 0.05 | 154,124.02 | zero cached tokens reported |
| 32768 | 1.73 | 18,947.94 | 0.13 | 250,424.15 | zero cached tokens reported |
| 65536 | 3.38 | 19,410.47 | 0.06 | 1,071,077.19 | zero cached tokens reported |
| 131072 | 6.76 | 19,374.03 | 0.07 | 1,898,466.13 | zero cached tokens reported |
| 262144 | 13.73 | 19,097.55 | 0.08 | 3,164,843.66 | zero cached tokens reported |
