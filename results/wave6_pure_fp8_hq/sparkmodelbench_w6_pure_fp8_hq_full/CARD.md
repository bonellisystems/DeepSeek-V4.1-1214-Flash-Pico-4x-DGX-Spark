# DeepSeek-V4.1-Flash-1214 · SparkModelBench

4x NVIDIA DGX Spark (GB10, 128 GB unified memory each, 512 GB total) · Bonelli Systems DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark Wave 6 Pure-FP8 Native HQ + CERT=0, PF_MOE_DET=1, CED_REPLAY_PAD=16, WIDE_ROWS_MAXR=64, PF_YIELD_CHUNK=8192, LoopGuard short-visible fix (f4aa862, CUDA 13.5.79 sm_121a, CUBIT_OPT_ENABLE=0)

Serving measurements and quality tasks by **Alex Ellis, OpenFaaS Ltd**. [RigMark](https://github.com/alexellis/rigmark) · [RigMark Quality](https://github.com/alexellis/rigmark-quality). Enntity adds staggered C4, prompt NLL, and 2-hop long-context needles.

Comparison `sparkmodelbench-v1` · suite `13805ee71e38`

## RigMark Quality · task completion

| Task | Checks passed | Finished | Seconds | Output tokens |
|---|---|---|---:|---:|
| python-expiry | True | True | 13.90 | 1665 |
| node-idempotency | True | True | 17.70 | 2232 |
| go-worker-pool | True | True | 67.00 | 4809 |
| go-transfer-ledger | True | True | 84.20 | 7163 |
| statement-redact | True | True | 145.80 | 19422 |
| stock-transfer | True | True | 3.50 | 398 |
| payment-recovery | True | True | 4.70 | 609 |
| ticket-routing | True | True | 2.00 | 199 |
| evidence-revisions | True | True | 4.00 | 451 |
| multilingual-evidence | True | True | 3.60 | 399 |
| long-context-retrieval | True | True | 1.00 | 126 |
| security-boundary | True | True | 6.10 | 525 |

## Enntity · prompt NLL

Compare matching buckets and tokenizers. Lower NLL means higher geometric mean probability on these tokens. Prompt logprobs cannot establish decode parity.

| Bucket | Scored tokens | Mean NLL (nats) | Perplexity | Non-finite | Seconds |
|---|---:|---:|---:|---:|---:|
| Short mix | 23,527 | 1.29299 | 3.64 | 0 | 13.69 |
| Long 32K doc | 31,430 | 0.55361 | 1.74 | 0 | 6.40 |
| Overall | 54,957 | 0.87014 | 2.39 | 0 | 20.09 |

## Enntity · long-context 2-hop needles

Overall: **24/24** (100.00%) in 20.67 s.

| Target depth | Median prompt tokens | Passed | Seconds |
|---:|---:|---:|---:|
| 16384 | 9,595 | 6/6 | 4.01 |
| 32768 | 19,115 | 6/6 | 4.22 |
| 65536 | 38,155 | 6/6 | 5.63 |
| 131072 | 72,325 | 6/6 | 6.81 |

## RigMark · generation, median

| Workload | Tok/s | Last output (s) | Output tokens | Gates |
|---|---:|---:|---:|---:|
| code | 132.00 | 31.71 | 4391 | 5/5 |
| prose | 86.83 | 21.05 | 1838 | 5/5 |
| structured | 163.63 | 4.37 | 686 | 5/5 |

## RigMark · concurrency

Code prompts started together, 256 output tokens each, median of 3 rounds. Aggregate throughput includes prefill and scheduling.

| Requests | Aggregate tok/s | Per-stream tok/s | Per-stream TTFT (s) |
|---:|---:|---:|---:|
| 1 | 101.58 | 106.29 | 0.21 |
| 2 | 131.14 | 68.27 | 0.21 |
| 4 | 196.69 | 52.57 | 0.23 |
| 8 | 280.88 | 38.66 | 0.30 |

## SparkGLM · staggered C4

| Round | Wall (s) | Stream TTFT (s) | Longest visible gap (s) | Full streams |
|---|---:|---|---:|---|
| warmup | 14.43 | 1.23, 1.57, 1.96, 2.39 | 0.68 | True |
| 1 | 14.24 | 1.21, 1.54, 1.92, 2.31 | 0.66 | True |
| 2 | 14.32 | 1.22, 1.55, 1.91, 2.26 | 0.65 | True |
| 3 | 14.83 | 1.21, 1.54, 1.90, 2.24 | 0.65 | True |

Median measured wall time **14.32 s**.

## RigMark · prefill

| Prompt tokens | First TTFT (s) | First tok/s | Replay TTFT (s) | Replay tok/s | First cache evidence |
|---:|---:|---:|---:|---:|---|
| 8192 | 0.65 | 12,644.71 | 0.05 | 174,803.69 | zero cached tokens reported |
| 32768 | 2.34 | 14,030.26 | 0.05 | 666,409.06 | zero cached tokens reported |
| 65536 | 4.60 | 14,235.40 | 0.05 | 1,207,613.92 | zero cached tokens reported |
| 131072 | 9.21 | 14,235.60 | 0.06 | 2,126,273.44 | zero cached tokens reported |
| 262144 | 18.59 | 14,097.97 | 0.08 | 3,462,063.68 | zero cached tokens reported |
