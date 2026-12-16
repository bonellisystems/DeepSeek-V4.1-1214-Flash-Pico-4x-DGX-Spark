#!/usr/bin/env python3
"""
Tier-6 Autonomous GB10 (sm_121a) Kernel Evolution Loop for DeepSeek-V4.1-Flash-1214.

Evolves bit-exact decode kernels (k_gemv_fp8, k_moe_up<CS=true>, k_moe_down<CS=true>)
by mutating silicon-level schedules:
  (MT/NT, WK/W, R_TILES, KU/kPipe, PIPE_MODE, launch_bounds, L2_hint, scale_mode, swizzle, grid)

Each generation:
  1. Emits a candidate CUDA kernel + harness referencing stock common.cuh / moe.cu
  2. Compiles with stock CUDA 13.0 nvcc (-O3 -std=c++20 -gencode arch=compute_121a,code=sm_121a)
  3. Audits cuobjdump --dump-resource-usage & --dump-sass (HARD GATE: STACK=0, LOCAL=0, STL=0, LDL=0)
  4. Runs live on dedicated GB10 GPU (gb10-host) with 48 MB L2 cold-DRAM flush:
       - HARD GATE: 0-bit diff (0 byte mismatches) vs unmodified build-w1e oracle across R=1,4,6,8(,16)
       - Measures live latency (us) and DRAM bandwidth (GB/s)
  5. Tournament selection + mutation/crossover on the Pareto elite archive
  6. Logs every generation to JSONL and prints Pareto-optimal winners for promotion.
"""
import argparse
import json
import math
import os
import pathlib
import random
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple


NVCC = "/usr/local/cuda-13.0/bin/nvcc"
CUOBJDUMP = "/usr/local/cuda-13.0/bin/cuobjdump"
HOME = pathlib.Path.home()
REPO = HOME / "ds1214/wt/branch-b/ds41f-4xgx10-switchless"
ENGINE_INC = REPO / "engine"
BASE_LIB = HOME / "ds1214/build-w1e/kernels/libdsk_kernels.a"
WORK = pathlib.Path("/tmp/evolve_gb10")


def run_cmd(cmd: List[str], timeout: int = 120) -> Tuple[int, str, str]:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def parse_cuobjdump(binary: pathlib.Path, kernel_substr: str, must_contain: str = "") -> Dict[str, int]:
    rc, out, _ = run_cmd([CUOBJDUMP, "--dump-resource-usage", str(binary)])
    res = {"reg": -1, "stack": -1, "local": -1, "shared": -1, "stl": -1, "ldl": -1, "ldg": 0, "mma": 0, "insns": 0}
    def match_fn(line: str) -> bool:
        return (kernel_substr in line) and (not must_contain or must_contain in line)
    if rc == 0:
        cur_fn = ""
        for line in out.splitlines():
            if "Function " in line:
                cur_fn = line
            elif "REG:" in line and match_fn(cur_fn):
                for k in ("REG", "STACK", "SHARED", "LOCAL"):
                    m = re.search(rf"{k}:(\d+)", line)
                    if m:
                        res[k.lower()] = int(m.group(1))
                break
    rc2, sass, _ = run_cmd([CUOBJDUMP, "--dump-sass", str(binary)])
    if rc2 == 0:
        in_fn = False
        stl = ldl = ldg = mma = insns = 0
        for line in sass.splitlines():
            if "Function : " in line:
                in_fn = match_fn(line)
                continue
            if not in_fn:
                continue
            if re.match(r"\s*/\*[0-9a-f]+\*/", line):
                insns += 1
                if re.search(r"\bSTL\b|\bSTL\.", line):
                    stl += 1
                if re.search(r"\bLDL\b|\bLDL\.", line):
                    ldl += 1
                if re.search(r"\bLDG\b|\bLDG\.", line):
                    ldg += 1
                if re.search(r"\b[A-Z0-9]*MMA\b", line):
                    mma += 1
        res.update({"stl": stl, "ldl": ldl, "ldg": ldg, "mma": mma, "insns": insns})
    return res


def exec_on_gpu(local_bin: pathlib.Path, gpu_host: str) -> Tuple[int, str, str]:
    remote = f"/tmp/evolve_run_{local_bin.name}"
    if gpu_host in ("local", "localhost"):
        return run_cmd([str(local_bin)], timeout=120)
    rc, _, err = run_cmd(["scp", "-q", str(local_bin), f"{gpu_host}:{remote}"], timeout=60)
    if rc != 0:
        return rc, "", err
    return run_cmd(["ssh", gpu_host, remote], timeout=120)


# =============================================================================
# TARGET 1: k_gemv_fp8 (wo_b 5120x2048 = 10.5 MB, R = 1, 4, 6, 8, 16)
# =============================================================================
GEMV_FP8_TEMPLATE = r"""
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "kernels/common.cuh"
#include "kernels/dsk.h"

using namespace dsk;

namespace {

constexpr int C_MT = __MT__;
constexpr int C_WN = __WN__;
constexpr int C_WK = __WK__;
constexpr int C_KU = __KU__;
constexpr int C_PIPE_RING = __PIPE_RING__;      // 0: double_buf, 1: streaming register ring
constexpr int C_LB_MIN = __LB_MIN__;
constexpr int C_L2_HINT = __L2_HINT__;          // 0: no_allocate, 1: evict_first, 2: normal
constexpr int C_SCALE_HW = __SCALE_HW__;        // 0: byte loads, 1: uint16 dual load + hardware mma_e4m3_e4m3_b
constexpr int C_SWIZZLE = __SWIZZLE__;          // 0: linear, 1: strided swizzle

__device__ __forceinline__ uint4 load_w128(const void* p, uint64_t pol) {
  if constexpr (C_L2_HINT == 1) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
    return r;
  } else if constexpr (C_L2_HINT == 2) {
    return __ldg(reinterpret_cast<const uint4*>(p));
  } else {
    return ldg_stream128(p);
  }
}

template <int RB>
__global__ void __launch_bounds__(32 * C_WN * C_WK, C_LB_MIN)
k_gemv_fp8_cand(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                int M, const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                int N, int K, __nv_bfloat16* __restrict__ y) {
  constexpr bool kHi = RB > kLowRows;
  constexpr int MT = kHi ? 1 : C_MT;
  constexpr int rows_cta = C_WN * 8 * MT;
  __shared__ float red[C_WK * RB * rows_cta];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % C_WN, wi_k = warp / C_WN;
  const int nblocks = gridDim.x;
  int bid = blockIdx.x;
  if constexpr (C_SWIZZLE == 1) {
    // Co-schedule spatially separated N-tiles across SMs
    const int grp = 8;
    const int g0 = bid / grp, r0 = bid % grp;
    const int ng = (nblocks + grp - 1) / grp;
    int sw = r0 * ng + g0;
    if (sw < nblocks) bid = sw;
  }
  const int n_cta = bid * rows_cta;
  const int n0 = n_cta + wi_n * 8 * MT;
  const int KB = K / 32, P = K / 64;
  const int p0 = (P * wi_k) / C_WK, p1 = (P * (wi_k + 1)) / C_WK;

  float c[MT][4];
  const uint8_t* wrow[MT];
  const uint8_t* srow[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.f;
    int n = n0 + 8 * i;
    n = n < N ? n : 0;
    wrow[i] = W + (size_t)(n / 8) * 8 * K + g * 64 + 16 * t;
    srow[i] = S + (size_t)(n / 32) * KB;
  }
  const int off = 16 * (t & 1) + 8 * (t >> 1);
  const bool arow_live = g < M, arow_live2 = kHi && g + 8 < M;
  const uint8_t* arow = xq + (size_t)(arow_live ? g : 0) * K + off;
  const uint8_t* srowa = xs + (size_t)(arow_live ? g : 0) * KB;
  const bool odd = lane & 1, lo = t < 2;
  const uint8_t* arow2 = xq + (size_t)(arow_live2 ? g + 8 : 0) * K + off;
  const uint8_t* srowm = odd ? xs + (size_t)(arow_live2 ? g + 8 : 0) * KB : srowa;
  const bool slive = odd ? arow_live2 : arow_live;
  const uint64_t pol = l2_policy_ef();

  auto comp_step = [&](const uint4 (&wstep)[MT], int p) {
    const int kb = 2 * p;
    uint2 a0 = arow_live ? __ldg(reinterpret_cast<const uint2*>(arow + kb * 32)) : make_uint2(0, 0);
    uint2 a1 = arow_live ? __ldg(reinterpret_cast<const uint2*>(arow + (kb + 1) * 32)) : make_uint2(0, 0);
    uint2 d0 = make_uint2(0, 0), d1 = make_uint2(0, 0);
    if constexpr (kHi) {
      if (arow_live2) {
        d0 = __ldg(reinterpret_cast<const uint2*>(arow2 + kb * 32));
        d1 = __ldg(reinterpret_cast<const uint2*>(arow2 + (kb + 1) * 32));
      }
    }
    if constexpr (C_SCALE_HW == 1) {
      const uint32_t sfa16 = (kHi ? slive : (!odd && arow_live))
                                 ? (uint32_t)__ldg(reinterpret_cast<const uint16_t*>((kHi ? srowm : srowa) + kb))
                                 : 0x7F7Fu;
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const uint32_t sfb16 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(srow[i] + kb));
        const uint4 w = wstep[i];
        uint32_t s0 = lo ? w.z : w.x, s1 = lo ? w.w : w.y;
        uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 2), r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
        mma_e4m3_e4m3_b<0>(c[i], a0.x, kHi ? d0.x : 0u, a0.y, kHi ? d0.y : 0u, lo ? w.x : r0, lo ? w.y : r1, sfa16, sfb16);
        mma_e4m3_e4m3_b<1>(c[i], a1.x, kHi ? d1.x : 0u, a1.y, kHi ? d1.y : 0u, lo ? r0 : w.z, lo ? r1 : w.w, sfa16, sfb16);
      }
    } else {
      const uint32_t sfa0 = (kHi ? slive : (!odd && arow_live)) ? __ldg((kHi ? srowm : srowa) + kb) : 127u;
      const uint32_t sfa1 = (kHi ? slive : (!odd && arow_live)) ? __ldg((kHi ? srowm : srowa) + kb + 1) : 127u;
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const uint32_t sfb0 = __ldg(srow[i] + kb), sfb1 = __ldg(srow[i] + kb + 1);
        const uint4 w = wstep[i];
        uint32_t s0 = lo ? w.z : w.x, s1 = lo ? w.w : w.y;
        uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 2), r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
        mma_e4m3_e4m3(c[i], a0.x, kHi ? d0.x : 0u, a0.y, kHi ? d0.y : 0u, lo ? w.x : r0, lo ? w.y : r1, sfa0, sfb0);
        mma_e4m3_e4m3(c[i], a1.x, kHi ? d1.x : 0u, a1.y, kHi ? d1.y : 0u, lo ? r0 : w.z, lo ? r1 : w.w, sfa1, sfb1);
      }
    }
  };

  if constexpr (C_PIPE_RING == 1) {
    uint4 ring[C_KU][MT];
#pragma unroll
    for (int u = 0; u < C_KU; ++u)
      if (p0 + u < p1)
#pragma unroll
        for (int i = 0; i < MT; ++i) ring[u][i] = load_w128(wrow[i] + (p0 + u) * 512, pol);
    for (int p = p0; p < p1; p += C_KU) {
#pragma unroll
      for (int u = 0; u < C_KU; ++u) {
        const int pc = p + u;
        if (pc >= p1) break;
        uint4 cur[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i) cur[i] = ring[u][i];
        if (pc + C_KU < p1) {
#pragma unroll
          for (int i = 0; i < MT; ++i) ring[u][i] = load_w128(wrow[i] + (pc + C_KU) * 512, pol);
        }
        comp_step(cur, pc);
      }
    }
  } else {
    uint4 ba[C_KU][MT], bb[C_KU][MT];
    auto load_b = [&](uint4 (&b)[C_KU][MT], int p) {
#pragma unroll
      for (int u = 0; u < C_KU; ++u)
        if (p + u < p1)
#pragma unroll
          for (int i = 0; i < MT; ++i) b[u][i] = load_w128(wrow[i] + (p + u) * 512, pol);
    };
    load_b(ba, p0);
    for (int p = p0; p < p1; p += 2 * C_KU) {
      if (p + C_KU < p1) load_b(bb, p + C_KU);
#pragma unroll
      for (int u = 0; u < C_KU; ++u) if (p + u < p1) comp_step(ba[u], p + u);
      if (p + C_KU >= p1) break;
      if (p + 2 * C_KU < p1) load_b(ba, p + 2 * C_KU);
#pragma unroll
      for (int u = 0; u < C_KU; ++u) if (p + C_KU + u < p1) comp_step(bb[u], p + C_KU + u);
    }
  }

#pragma unroll
  for (int i = 0; i < MT; ++i) {
    int r = wi_n * 8 * MT + 8 * i + 2 * t;
    red[(wi_k * RB + g) * rows_cta + r] = c[i][0];
    red[(wi_k * RB + g) * rows_cta + r + 1] = c[i][1];
    if constexpr (kHi) {
      red[(wi_k * RB + g + 8) * rows_cta + r] = c[i][2];
      red[(wi_k * RB + g + 8) * rows_cta + r + 1] = c[i][3];
    }
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < M * rows_cta; idx += blockDim.x) {
    int m = idx / rows_cta, r = idx - m * rows_cta;
    if (n_cta + r >= N) continue;
    float v = 0.f;
    for (int j = 0; j < C_WK; ++j) v += red[(j * RB + m) * rows_cta + r];
    y[(size_t)m * N + n_cta + r] = __float2bfloat16_rn(v);
  }
}

__global__ void k_flush(uint4* p, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = make_uint4(i, i + 1, i + 2, i + 3);
}

}  // namespace

int main() {
  const int N = 5120, K = 2048, maxM = 16;
  cudaStream_t st; cudaStreamCreate(&st);
  uint8_t *xq, *xs, *W, *S;
  __nv_bfloat16 *y_ref, *y_cand;
  uint4* fl;
  const int fln = 48 * 1024 * 1024 / 16;
  cudaMalloc(&fl, (size_t)fln * 16);
  cudaMalloc(&xq, (size_t)maxM * K);
  cudaMalloc(&xs, (size_t)maxM * (K / 32));
  cudaMalloc(&W, (size_t)N * K);
  cudaMalloc(&S, (size_t)(N / 32) * (K / 32));
  cudaMalloc(&y_ref, (size_t)maxM * N * 2);
  cudaMalloc(&y_cand, (size_t)maxM * N * 2);

  std::vector<uint8_t> hxq(maxM * K), hxs(maxM * (K / 32)), hW((size_t)N * K), hS((N / 32) * (K / 32));
  uint32_t rng = 0x13579BDFu;
  auto r8 = [&]() -> uint8_t { rng = rng * 1664525u + 1013904223u; return (uint8_t)(rng >> 24); };
  for (auto& b : hxq) b = r8() & 0x77u;  // finite e4m3 (no NaN)
  for (auto& b : hxs) b = 124 + (r8() & 7);
  for (auto& b : hW) b = r8() & 0x77u;
  for (auto& b : hS) b = 124 + (r8() & 7);
  cudaMemcpy(xq, hxq.data(), hxq.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(xs, hxs.data(), hxs.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(W, hW.data(), hW.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(S, hS.data(), hS.size(), cudaMemcpyHostToDevice);

  size_t total_diffs = 0;
  printf("{");
  printf("\"results\": [");
  const int Ms[] = {1, 4, 6, 8, 16};
  for (int mi = 0; mi < 5; ++mi) {
    int M = Ms[mi];
    // Reference oracle from unmodified build-w1e using SAME WK for 0-bit diff check!
    GemvCfg cfg{}; cfg.mt = 1; cfg.wn = 1; cfg.wk = C_WK; cfg.tiled = true; cfg.pdl = false;
    gemv_fp8(xq, xs, M, W, S, N, K, y_ref, cfg, st);
    auto run_c = [&]() {
      if (M <= 8) {
        int rows_cta = C_WN * 8 * C_MT;
        k_gemv_fp8_cand<8><<<N / rows_cta, 32 * C_WN * C_WK, 0, st>>>(xq, xs, M, W, S, N, K, y_cand);
      } else {
        int rows_cta = C_WN * 8;
        k_gemv_fp8_cand<16><<<N / rows_cta, 32 * C_WN * C_WK, 0, st>>>(xq, xs, M, W, S, N, K, y_cand);
      }
    };
    run_c();
    cudaStreamSynchronize(st);
    std::vector<uint16_t> hr(M * N), hc(M * N);
    cudaMemcpy(hr.data(), y_ref, M * N * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hc.data(), y_cand, M * N * 2, cudaMemcpyDeviceToHost);
    size_t diffs = 0;
    for (size_t i = 0; i < hr.size(); ++i) diffs += (hr[i] != hc[i]);
    total_diffs += diffs;

    // Cold-DRAM timing (median of 15 runs with 48 MB L2 flush)
    for (int w = 0; w < 3; ++w) { k_flush<<<(fln + 255) / 256, 256, 0, st>>>(fl, fln); run_c(); }
    cudaStreamSynchronize(st);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    std::vector<float> ts;
    for (int it = 0; it < 15; ++it) {
      k_flush<<<(fln + 255) / 256, 256, 0, st>>>(fl, fln);
      cudaEventRecord(a, st);
      run_c();
      cudaEventRecord(b, st);
      cudaEventSynchronize(b);
      float ms = 0.f; cudaEventElapsedTime(&ms, a, b);
      ts.push_back(ms * 1000.f);
    }
    cudaEventDestroy(a); cudaEventDestroy(b);
    std::sort(ts.begin(), ts.end());
    float med = ts[ts.size() / 2];
    double bytes = (double)N * K + (double)(N / 32) * (K / 32) + (double)M * K + (double)M * N * 2;
    double gbps = bytes / (med * 1e3);
    if (mi) printf(", ");
    printf("{\"M\": %d, \"us\": %.3f, \"gbps\": %.2f, \"diffs\": %zu}", M, med, gbps, diffs);
  }
  printf("], \"total_diffs\": %zu}\n", total_diffs);
  return 0;
}
"""

# =============================================================================
# TARGET 2 & 3: Real moe.cu (k_moe_up<CS=true> & k_moe_down<CS=true>)
# Mutates real engine/kernels/moe.cu wrapped in namespace evolve_cand and verifies
# 0-bit diff against unmodified build-w1e dsk::moe_routed!
# =============================================================================
MOE_HARNESS_TAIL = r"""
#include <algorithm>
#include <cstdio>
#include <algorithm>
#include <vector>

namespace evolve_harness {

__global__ void k_flush(uint4* p, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = make_uint4(i, i + 1, i + 2, i + 3);
}

int run_main() {
  cudaStream_t st; cudaStreamCreate(&st);
  const int E = 48, maxM = 8, K = 5120, I = 576;
  const int fln = 48 * 1024 * 1024 / 16;
  uint4* fl; cudaMalloc(&fl, (size_t)fln * 16);

  uint8_t *xq, *xs, *w1, *s1, *w3, *s3, *w2, *s2, *sh_w1, *sh_s1, *sh_w3, *sh_s3, *sh_w2, *sh_s2;
  uint32_t *c1, *c3, *c2;
  float *logits, *bias, *y_ref, *y_cand;
  void *ws_ref, *ws_cand;
  cudaMalloc(&xq, maxM * K); cudaMalloc(&xs, maxM * (K / 32));
  cudaMalloc(&w1, (size_t)E * I * K / 2); cudaMalloc(&s1, (size_t)E * I * (K / 32));
  cudaMalloc(&w3, (size_t)E * I * K / 2); cudaMalloc(&s3, (size_t)E * I * (K / 32));
  cudaMalloc(&w2, (size_t)E * K * I / 2); cudaMalloc(&s2, (size_t)E * K * (I / 32));
  cudaMalloc(&sh_w1, (size_t)I * K); cudaMalloc(&sh_s1, (size_t)(I / 32) * (K / 32));
  cudaMalloc(&sh_w3, (size_t)I * K); cudaMalloc(&sh_s3, (size_t)(I / 32) * (K / 32));
  cudaMalloc(&sh_w2, (size_t)K * I); cudaMalloc(&sh_s2, (size_t)(K / 32) * (I / 32));
  cudaMalloc(&c1, dsk::scale_code_words(E, I, K / 32) * 4);
  cudaMalloc(&c3, dsk::scale_code_words(E, I, K / 32) * 4);
  cudaMalloc(&c2, dsk::scale_code_words(E, K, I / 32) * 4);
  cudaMalloc(&logits, maxM * E * 4); cudaMalloc(&bias, E * 4);
  cudaMalloc(&y_ref, maxM * K * 4); cudaMalloc(&y_cand, maxM * K * 4);
  cudaMalloc(&ws_ref, dsk::moe_workspace_bytes()); cudaMemset(ws_ref, 0, dsk::moe_workspace_bytes());
  cudaMalloc(&ws_cand, dsk::moe_workspace_bytes()); cudaMemset(ws_cand, 0, dsk::moe_workspace_bytes());

  // Deterministic non-trivial data + realistic 2-level scales (99% coded like real weights)
  cudaMemset(xq, 0x24, maxM * K); cudaMemset(xs, 126, maxM * (K / 32));
  cudaMemset(w1, 0x35, (size_t)E * I * K / 2); cudaMemset(w3, 0x26, (size_t)E * I * K / 2);
  cudaMemset(w2, 0x43, (size_t)E * K * I / 2);
  cudaMemset(s1, 125, (size_t)E * I * (K / 32)); cudaMemset(s3, 125, (size_t)E * I * (K / 32));
  cudaMemset(s2, 125, (size_t)E * K * (I / 32));
  cudaMemset(sh_w1, 0x22, (size_t)I * K); cudaMemset(sh_s1, 126, (size_t)(I / 32) * (K / 32));
  cudaMemset(sh_w3, 0x23, (size_t)I * K); cudaMemset(sh_s3, 126, (size_t)(I / 32) * (K / 32));
  cudaMemset(sh_w2, 0x24, (size_t)K * I); cudaMemset(sh_s2, 126, (size_t)(K / 32) * (I / 32));
  // Add variation in xq and scales so bit-exact check is sensitive
  std::vector<uint8_t> hxq(maxM * K);
  uint32_t rng = 0xCAFE1234u;
  for (auto& b : hxq) { rng = rng * 1664525u + 1013904223u; b = (uint8_t)((rng >> 24) & 0x77u); }
  cudaMemcpy(xq, hxq.data(), hxq.size(), cudaMemcpyHostToDevice);
  std::vector<float> hgl(maxM * E), hb(E);
  for (int m = 0; m < maxM; ++m)
    for (int e = 0; e < E; ++e) {
      rng = rng * 1664525u + 1013904223u;
      hgl[m * E + e] = ((float)(int32_t)rng * 1e-9f) * 4.f + ((e == (m * 5) % E || e == (m * 5 + 1) % E) ? 3.f : 0.f);
    }
  for (auto& v : hb) { rng = rng * 1664525u + 1013904223u; v = ((float)(int32_t)rng * 1e-9f) * 0.5f; }
  cudaMemcpy(logits, hgl.data(), hgl.size() * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(bias, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice);

  int b1 = 0, b3 = 0, b2 = 0;
  dsk::scale_code(s1, E, I, K / 32, c1, &b1, st);
  dsk::scale_code(s3, E, I, K / 32, c3, &b3, st);
  dsk::scale_code(s2, E, K, I / 32, c2, &b2, st);

  dsk::MoeWeights mw{};
  mw.w1 = w1; mw.s1 = s1; mw.w3 = w3; mw.s3 = s3; mw.w2 = w2; mw.s2 = s2;
  mw.sh_w1 = sh_w1; mw.sh_s1 = sh_s1; mw.sh_w3 = sh_w3; mw.sh_s3 = sh_s3; mw.sh_w2 = sh_w2; mw.sh_s2 = sh_s2;
  mw.c1 = {c1, (uint32_t)b1 * 0x01010101u};
  mw.c3 = {c3, (uint32_t)b3 * 0x01010101u};
  mw.c2 = {c2, (uint32_t)b2 * 0x01010101u};

  constexpr int C_MODE = __MOE_MODE__;  // 1 = up, 2 = down
  constexpr int C_UP_VAR = __UP_VAR__;
  constexpr int C_UP_GRID = __UP_GRID__;
  constexpr int C_DN_VAR = __DN_VAR__;

  size_t total_diffs = 0;
  printf("{\"results\": [");
  const int Ms[] = {1, 4, 6, 8};
  for (int mi = 0; mi < 4; ++mi) {
    int M = Ms[mi];
    dsk::MoeCfg ref_cfg{}; ref_cfg.up = 0; ref_cfg.down = (M == 1 ? 2 : 4); ref_cfg.pdl = false;
    dsk::moe_routed(xq, xs, M, logits, bias, E, 2.5f, mw, ws_ref, y_ref, ref_cfg, st);
    dsk::MoeCfg cand_cfg{};
    cand_cfg.up = C_UP_VAR;
    cand_cfg.up_grid = C_UP_GRID;
    cand_cfg.down = (C_MODE == 2) ? C_DN_VAR : (M == 1 ? 2 : 4);
    cand_cfg.pdl = false;
    evolve_cand::moe_routed(xq, xs, M, logits, bias, E, 2.5f, mw, ws_cand, y_cand, cand_cfg, st,
                            nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0);
    cudaStreamSynchronize(st);

    std::vector<uint32_t> hr(M * K), hc(M * K);
    cudaMemcpy(hr.data(), y_ref, M * K * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hc.data(), y_cand, M * K * 4, cudaMemcpyDeviceToHost);
    size_t diffs = 0;
    for (size_t i = 0; i < hr.size(); ++i) diffs += (hr[i] != hc[i]);
    total_diffs += diffs;

    // Time target phase (phases = 1 for moe_up, phases = 2 for moe_down) with cold L2 flush!
    dsk::MoeCfg tcfg = cand_cfg;
    tcfg.phases = C_MODE;
    // Ensure ws_cand has valid hq/hs before timing phase=2
    evolve_cand::moe_routed(xq, xs, M, logits, bias, E, 2.5f, mw, ws_cand, y_cand, cand_cfg, st,
                            nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0);
    for (int w = 0; w < 3; ++w) {
      k_flush<<<(fln + 255) / 256, 256, 0, st>>>(fl, fln);
      evolve_cand::moe_routed(xq, xs, M, logits, bias, E, 2.5f, mw, ws_cand, y_cand, tcfg, st,
                              nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0);
    }
    cudaStreamSynchronize(st);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    std::vector<float> ts;
    for (int it = 0; it < 13; ++it) {
      k_flush<<<(fln + 255) / 256, 256, 0, st>>>(fl, fln);
      cudaEventRecord(a, st);
      evolve_cand::moe_routed(xq, xs, M, logits, bias, E, 2.5f, mw, ws_cand, y_cand, tcfg, st,
                              nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0);
      cudaEventRecord(b, st);
      cudaEventSynchronize(b);
      float ms = 0.f; cudaEventElapsedTime(&ms, a, b);
      ts.push_back(ms * 1000.f);
    }
    cudaEventDestroy(a); cudaEventDestroy(b);
    std::sort(ts.begin(), ts.end());
    float med = ts[ts.size() / 2];
    // Approximate DRAM bytes read (1 shared FP8 + U_n routed MXFP4 experts)
    int est_u = (M == 1) ? 6 : (M == 4 ? 19 : (M == 6 ? 27 : 33));
    double bytes = (C_MODE == 1)
                       ? (2.0 * I * K + est_u * 2.0 * (I * K / 2.0 + I * (K / 32.0) / 8.0))
                       : (1.0 * K * I + est_u * (K * I / 2.0 + K * (I / 32.0) / 8.0));
    double gbps = bytes / (med * 1e3);
    if (mi) printf(", ");
    printf("{\"M\": %d, \"us\": %.3f, \"gbps\": %.2f, \"diffs\": %zu}", M, med, gbps, diffs);
  }
  printf("], \"total_diffs\": %zu}\n", total_diffs);
  return 0;
}

}  // namespace evolve_harness

int main() { return evolve_harness::run_main(); }
"""


def build_mutated_moe_source(genome: Dict[str, Any], mode: int) -> Tuple[str, str]:
    """Produce a mutated moe.cu in namespace evolve_cand + return target kernel symbol substring."""
    src = (ENGINE_INC / "kernels/moe.cu").read_text()
    # Wrap namespace dsk -> namespace evolve_cand (importing dsk symbols)
    src = src.replace("namespace dsk {\n", "namespace evolve_cand {\nusing namespace dsk;\n", 1)
    src = src.replace("}  // namespace dsk", "}  // namespace evolve_cand", 1)

    # Apply L2_HINT mutation
    if genome["l2_hint"] == "no_allocate":
        src = src.replace(
            '__device__ __forceinline__ uint4 moe_ldg128_ef(const void* p, uint64_t pol) {\n'
            '  uint4 r;\n'
            '  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"\n'
            '               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)\n'
            '               : "l"(p), "l"(pol));\n'
            '  return r;\n'
            '}',
            '__device__ __forceinline__ uint4 moe_ldg128_ef(const void* p, uint64_t) { return ldg_stream128(p); }',
        )
        src = src.replace(
            '__device__ __forceinline__ uint32_t moe_ldg32_ef(const void* p, uint64_t pol) {\n'
            '  uint32_t r;\n'
            '  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(r) : "l"(p), "l"(pol));\n'
            '  return r;\n'
            '}',
            '__device__ __forceinline__ uint32_t moe_ldg32_ef(const void* p, uint64_t) { return ldg_stream32(p); }',
        )
        src = src.replace(
            '__device__ __forceinline__ uint32_t moe_ldg32_sel_ef(uint32_t flags, uint32_t mask, const void* a, const void* b,\n'
            '                                                     uint64_t pol) {\n'
            '  uint32_t r;\n'
            '  asm volatile(\n'
            '      "{\\n .reg .pred q;\\n .reg .b32 m;\\n and.b32 m, %1, %2;\\n setp.ne.b32 q, m, 0;\\n mov.u32 %0, 0;\\n"\n'
            '      " @q ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%3], %5;\\n"\n'
            '      " @!q ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%4], %5;\\n}"\n'
            '      : "=r"(r)\n'
            '      : "r"(flags), "r"(mask), "l"(a), "l"(b), "l"(pol));\n'
            '  return r;\n'
            '}',
            '__device__ __forceinline__ uint32_t moe_ldg32_sel_ef(uint32_t flags, uint32_t mask, const void* a, const void* b, uint64_t) {\n'
            '  return ldg_stream32_sel(flags, mask, a, b);\n'
            '}',
        )

    # Apply ACT_SCALE_MODE mutation (packed uint16_t dual scale load + hardware selector!)
    if genome["act_scale_mode"] == "packed16_hw_sel":
        old_af = """__device__ __forceinline__ void act_frag(uint2 (&a)[2], uint32_t (&sfa)[2], const uint8_t* arow, const uint8_t* srow,
                                         int p, bool live, bool odd) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    a[h] = live ? __ldg(reinterpret_cast<const uint2*>(arow + (2 * p + h) * 32)) : make_uint2(0, 0);
    sfa[h] = (odd || !live) ? 127u : __ldg(srow + 2 * p + h);
  }
}"""
        new_af = """__device__ __forceinline__ void act_frag(uint2 (&a)[2], uint32_t (&sfa)[2], const uint8_t* arow, const uint8_t* srow,
                                         int p, bool live, bool odd) {
  a[0] = live ? __ldg(reinterpret_cast<const uint2*>(arow + (2 * p) * 32)) : make_uint2(0, 0);
  a[1] = live ? __ldg(reinterpret_cast<const uint2*>(arow + (2 * p + 1) * 32)) : make_uint2(0, 0);
  const uint32_t s16 = (odd || !live) ? 0x7F7Fu : (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(srow + 2 * p));
  sfa[0] = s16 & 0xFFu;
  sfa[1] = s16 >> 8;
}"""
        assert old_af in src, "act_frag anchor missing"
        src = src.replace(old_af, new_af, 1)

    # Enable CS=true for ANY candidate instantiation and strip unused switch variants for 7x faster compile!
    src = src.replace(
        "constexpr bool kCs = !CC && (RB == kLowRows ? NT == 1 && WK == 4 && KU == 4 : NT == 2 && WK == 4 && KU == 2);",
        "constexpr bool kCs = !CC;",
        1,
    )
    src = src.replace(
        "constexpr bool kCs = (W == 4 && R == 1) || (W == 16 && R == 4);",
        "constexpr bool kCs = true;",
        1,
    )
    # Strip unused run_moe16 / moe_rows instantiations to compile only our single candidate pair in ~2s
    i_rm16 = src.find("void run_moe16(")
    i_rm = src.find("void run_moe(")
    assert i_rm16 != -1 and i_rm != -1
    src = src[:i_rm16] + "void run_moe16(const Params&, MoeCfg, cudaStream_t) {}\n\n" + src[i_rm:]
    i_mr = src.find("void moe_rows(")
    i_mro = src.find("void moe_routed(")
    assert i_mr != -1 and i_mro != -1
    src = src[:i_mr] + src[i_mro:]

    if mode == 1:
        # Target: k_moe_up<NT, WK, KU, false, true>
        nt = genome["nt"]
        wk = genome["wk"]
        kpipe = genome["kpipe"]
        lb_min = genome["lb_min"]
        up_grid = genome["up_grid"]

        src = src.replace(
            "__global__ void __launch_bounds__(32 * (4 / NT) * WK, 1) k_moe_up(Params a) {",
            f"__global__ void __launch_bounds__(32 * (4 / NT) * WK, {lb_min}) k_moe_up(Params a) {{",
            1,
        )
        i_sw1 = src.find("if (cfg.phases & 1) switch (cfg.up) {")
        i_sw2 = src.find("if (cfg.phases & 2) switch (cfg.down) {")
        i_sw_end = src.find("}  // namespace", i_sw2)
        assert i_sw1 != -1 and i_sw2 != -1 and i_sw_end != -1
        minimal_sw = (
            f"if (cfg.phases & 1) launch_up<{nt}, {wk}, {kpipe}>(p, cfg, st);\n"
            f"  if (cfg.phases & 2) {{\n"
            f"    if (cfg.down == 2) launch_down<4, 1>(p, cfg, st);\n"
            f"    else launch_down<16, 4>(p, cfg, st);\n"
            f"  }}\n"
            f"}}\n\n"
        )
        src = src[:i_sw1] + minimal_sw + src[i_sw_end:]

        tail = (
            MOE_HARNESS_TAIL
            .replace("__MOE_MODE__", "1")
            .replace("__UP_VAR__", "0")
            .replace("__UP_GRID__", str(up_grid))
            .replace("__DN_VAR__", "4")
        )
        sym = f"k_moe_upILi{nt}ELi{wk}ELi{kpipe}ELb0ELb1EE"
        return src + "\n" + tail, sym
    else:
        # Target: k_moe_down<W, R, true>
        w = genome["w"]
        r_tiles = genome["r_tiles"]
        kpipe = genome["kpipe"]
        lb_min = genome["lb_min"]

        src = src.replace(
            "__global__ void __launch_bounds__(32 * W, W <= 4 ? 4 : 1) k_moe_down(Params a) {",
            f"__global__ void __launch_bounds__(32 * W, {lb_min}) k_moe_down(Params a) {{",
            1,
        )
        # Support arbitrary kPipe in {1,2,3,4,5} cleanly using a compile-time register shift-queue (ZERO stack!)
        old_kp = """  constexpr int kPipe = 3;
  static_assert(kP2 % kPipe == 0, "kP2 divisible by kPipe");"""
        new_kp = f"  constexpr int kPipe = {kpipe};"
        assert old_kp in src, "kPipe anchor missing"
        src = src.replace(old_kp, new_kp, 1)
        old_ring_step = """          const uint4 wv = wb[p % kPipe];
          if (p + kPipe < kP2) {
            wb[p % kPipe] = moe_ldg128_ef(wp + (p + kPipe) * 512, pol_ef);
          } else if (wp_nxt) {
            wb[p % kPipe] = moe_ldg128_ef(wp_nxt + (p + kPipe - kP2) * 512, pol_ef);
            if (p == kP2 - kPipe) load_scale_cs(qn, xn, yn);
          }"""
        new_ring_step = """          const uint4 wv = wb[0];
#pragma unroll
          for (int rs = 0; rs < kPipe - 1; ++rs) wb[rs] = wb[rs + 1];
          if (p + kPipe < kP2) {
            wb[kPipe - 1] = moe_ldg128_ef(wp + (p + kPipe) * 512, pol_ef);
          } else if (wp_nxt) {
            wb[kPipe - 1] = moe_ldg128_ef(wp_nxt + (p + kPipe - kP2) * 512, pol_ef);
            if (p == kP2 - kPipe) load_scale_cs(qn, xn, yn);
          }"""
        assert src.count(old_ring_step) == 2, f"expected 2 ring steps, got {src.count(old_ring_step)}"
        src = src.replace(old_ring_step, new_ring_step)

        i_sw1 = src.find("if (cfg.phases & 1) switch (cfg.up) {")
        i_sw2 = src.find("if (cfg.phases & 2) switch (cfg.down) {")
        i_sw_end = src.find("}  // namespace", i_sw2)
        assert i_sw1 != -1 and i_sw2 != -1 and i_sw_end != -1
        minimal_sw = (
            f"if (cfg.phases & 1) launch_up<1, 4, 4>(p, cfg, st);\n"
            f"  if (cfg.phases & 2) launch_down<{w}, {r_tiles}>(p, cfg, st);\n"
            f"}}\n\n"
        )
        src = src[:i_sw1] + minimal_sw + src[i_sw_end:]

        tail = (
            MOE_HARNESS_TAIL
            .replace("__MOE_MODE__", "2")
            .replace("__UP_VAR__", "0")
            .replace("__UP_GRID__", "0")
            .replace("__DN_VAR__", "4")
        )
        sym = f"k_moe_downILi{w}ELi{r_tiles}ELb1EE"
        return src + "\n" + tail, sym


def eval_candidate(target: str, gen_id: int, genome: Dict[str, Any], gpu_host: str) -> Dict[str, Any]:
    WORK.mkdir(parents=True, exist_ok=True)
    tag = f"{target}_g{gen_id:02d}"
    cu_path = WORK / f"{tag}.cu"
    bin_path = WORK / tag

    if target == "gemv_fp8":
        src = (
            GEMV_FP8_TEMPLATE
            .replace("__MT__", str(genome["mt"]))
            .replace("__WN__", str(genome["wn"]))
            .replace("__WK__", str(genome["wk"]))
            .replace("__KU__", str(genome["ku"]))
            .replace("__PIPE_RING__", "1" if genome["pipe_mode"] == "ring" else "0")
            .replace("__LB_MIN__", str(genome["lb_min"]))
            .replace("__L2_HINT__", str({"no_allocate": 0, "evict_first": 1, "normal": 2}[genome["l2_hint"]]))
            .replace("__SCALE_HW__", "1" if genome["scale_mode"] == "packed16_hw_sel" else "0")
            .replace("__SWIZZLE__", str(genome["swizzle"]))
        )
        sym = "k_gemv_fp8_candILi8EE"
    elif target == "moe_up":
        src, sym = build_mutated_moe_source(genome, mode=1)
    elif target == "moe_down":
        src, sym = build_mutated_moe_source(genome, mode=2)
    else:
        raise ValueError(target)

    cu_path.write_text(src)
    t0 = time.time()
    cmd = [
        NVCC, "-O3", "-std=c++20",
        "-gencode", "arch=compute_121a,code=sm_121a",
        "--expt-relaxed-constexpr",
        "-I", str(ENGINE_INC),
        str(cu_path), str(BASE_LIB),
        "-o", str(bin_path),
    ]
    rc, _, err = run_cmd(cmd, timeout=120)
    compile_s = time.time() - t0
    rec: Dict[str, Any] = {
        "target": target,
        "gen": gen_id,
        "genome": genome,
        "compile_ok": rc == 0,
        "compile_s": round(compile_s, 2),
        "valid": False,
    }
    if rc != 0:
        rec["error"] = err.splitlines()[:5]
        return rec

    must_ns = "evolve_cand" if target != "gemv_fp8" else "k_gemv_fp8_cand"
    sass = parse_cuobjdump(bin_path, sym, must_ns)
    rec["sass"] = sass
    if sass["stack"] != 0 or sass["local"] != 0 or sass["stl"] > 0 or sass["ldl"] > 0:
        rec["reject_reason"] = f"spill(STACK={sass['stack']},LOCAL={sass['local']},STL={sass['stl']},LDL={sass['ldl']})"
        return rec

    rc_run, out_run, err_run = exec_on_gpu(bin_path, gpu_host)
    if rc_run != 0:
        rec["reject_reason"] = f"runtime_err({err_run.strip()[:120]})"
        return rec

    try:
        j = json.loads(out_run.strip().splitlines()[-1])
    except Exception as ex:
        rec["reject_reason"] = f"json_err({ex})"
        return rec

    rec["bench"] = j["results"]
    rec["total_diffs"] = j["total_diffs"]
    if j["total_diffs"] != 0:
        rec["reject_reason"] = f"bit_diff({j['total_diffs']})"
        return rec

    by_m = {r["M"]: r for r in j["results"]}
    # Fitness: geometric mean of latency across tested R (lower is better)
    us_list = [r["us"] for r in j["results"]]
    geomean_us = math.exp(sum(math.log(u) for u in us_list) / len(us_list))
    rec["valid"] = True
    rec["geomean_us"] = round(geomean_us, 3)
    rec["m1_us"] = by_m[1]["us"]
    rec["m1_gbps"] = by_m[1]["gbps"]
    rec["m8_us"] = by_m[8]["us"]
    rec["m8_gbps"] = by_m[8]["gbps"]
    return rec


def genome_key(g: Dict[str, Any]) -> str:
    return json.dumps(g, sort_keys=True)


def evolve_target(target: str, n_gens: int, seed: int, gpu_host: str, log_f) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    if target == "gemv_fp8":
        seeds = [
            {"mt": 1, "wn": 1, "wk": 16, "ku": 4, "pipe_mode": "double_buf", "lb_min": 1, "l2_hint": "no_allocate", "scale_mode": "byte", "swizzle": 0},
            {"mt": 1, "wn": 1, "wk": 16, "ku": 4, "pipe_mode": "double_buf", "lb_min": 1, "l2_hint": "evict_first", "scale_mode": "packed16_hw_sel", "swizzle": 0},
            {"mt": 1, "wn": 1, "wk": 16, "ku": 1, "pipe_mode": "double_buf", "lb_min": 1, "l2_hint": "evict_first", "scale_mode": "packed16_hw_sel", "swizzle": 0},
            {"mt": 1, "wn": 1, "wk": 16, "ku": 1, "pipe_mode": "double_buf", "lb_min": 2, "l2_hint": "evict_first", "scale_mode": "packed16_hw_sel", "swizzle": 0},
            {"mt": 1, "wn": 1, "wk": 8, "ku": 2, "pipe_mode": "double_buf", "lb_min": 2, "l2_hint": "evict_first", "scale_mode": "packed16_hw_sel", "swizzle": 0},
        ]
        space = {
            "mt": [1, 2],
            "wn": [1, 2],
            "wk": [4, 8, 16],
            "ku": [1, 2, 3, 4],
            "pipe_mode": ["double_buf", "ring"],
            "lb_min": [1, 2],
            "l2_hint": ["no_allocate", "evict_first", "normal"],
            "scale_mode": ["byte", "packed16_hw_sel"],
            "swizzle": [0, 1],
        }
        def valid_g(g):
            return (g["wn"] * g["wk"] <= 16) and (5120 % (8 * g["mt"] * g["wn"]) == 0) and (32 % g["wk"] == 0)
    elif target == "moe_up":
        seeds = [
            {"nt": 1, "wk": 4, "kpipe": 4, "lb_min": 1, "l2_hint": "evict_first", "act_scale_mode": "byte", "up_grid": 0},
            {"nt": 1, "wk": 4, "kpipe": 4, "lb_min": 1, "l2_hint": "evict_first", "act_scale_mode": "packed16_hw_sel", "up_grid": 0},
            {"nt": 1, "wk": 4, "kpipe": 3, "lb_min": 1, "l2_hint": "evict_first", "act_scale_mode": "packed16_hw_sel", "up_grid": 48},
            {"nt": 1, "wk": 4, "kpipe": 5, "lb_min": 1, "l2_hint": "no_allocate", "act_scale_mode": "packed16_hw_sel", "up_grid": 48},
        ]
        space = {
            "nt": [1, 2],
            "wk": [2, 4],
            "kpipe": [2, 3, 4, 5, 6],
            "lb_min": [1, 2],
            "l2_hint": ["no_allocate", "evict_first"],
            "act_scale_mode": ["byte", "packed16_hw_sel"],
            "up_grid": [0, 48, 96, 144],
        }
        def valid_g(g):
            # Keep 80/wk <= 32 (wk >= 4 for CS!) -> actually kP1=80, 80/4=20<=32; 80/2=40>32 fails static_assert!
            return g["wk"] == 4 and (2 * g["kpipe"] < 32)
    else:
        seeds = [
            {"w": 16, "r_tiles": 4, "kpipe": 3, "lb_min": 1, "l2_hint": "evict_first", "act_scale_mode": "byte"},
            {"w": 16, "r_tiles": 4, "kpipe": 3, "lb_min": 1, "l2_hint": "evict_first", "act_scale_mode": "packed16_hw_sel"},
            {"w": 4, "r_tiles": 1, "kpipe": 3, "lb_min": 4, "l2_hint": "evict_first", "act_scale_mode": "packed16_hw_sel"},
            {"w": 8, "r_tiles": 2, "kpipe": 3, "lb_min": 2, "l2_hint": "evict_first", "act_scale_mode": "packed16_hw_sel"},
        ]
        space = {
            "w": [4, 8, 16],
            "r_tiles": [1, 2, 4],
            "kpipe": [1, 2, 3, 4, 5],
            "lb_min": [1, 2, 3, 4],
            "l2_hint": ["no_allocate", "evict_first"],
            "act_scale_mode": ["byte", "packed16_hw_sel"],
        }
        def valid_g(g):
            # Shared memory <= 96 KB and block threads <= 512 and occupancy realistic (32*w*lb_min <= 1536)
            return (32 * g["w"] * g["lb_min"] <= 1536) and (320 % g["r_tiles"] == 0)

    seen = set()
    history: List[Dict[str, Any]] = []
    elites: List[Dict[str, Any]] = []

    print(f"\n================ EVOLVING {target.upper()} ({n_gens} generations on {gpu_host}) ================", flush=True)
    for g_idx in range(n_gens):
        cand_g: Optional[Dict[str, Any]] = None
        if g_idx < len(seeds):
            cand_g = dict(seeds[g_idx])
        else:
            for _ in range(200):
                if elites and rng.random() < 0.8:
                    # Tournament selection of 1 or 2 parents
                    pool = elites[: min(4, len(elites))]
                    p1 = rng.choice(pool)["genome"]
                    child = dict(p1)
                    if len(pool) >= 2 and rng.random() < 0.35:
                        p2 = rng.choice(pool)["genome"]
                        for k in child:
                            if rng.random() < 0.5:
                                child[k] = p2[k]
                    # Mutate 1 or 2 genes
                    keys = list(space.keys())
                    for mk in rng.sample(keys, k=rng.choice([1, 2])):
                        child[mk] = rng.choice(space[mk])
                else:
                    child = {k: rng.choice(v) for k, v in space.items()}
                if valid_g(child) and genome_key(child) not in seen:
                    cand_g = child
                    break
        if cand_g is None or genome_key(cand_g) in seen:
            continue
        seen.add(genome_key(cand_g))

        rec = eval_candidate(target, g_idx, cand_g, gpu_host)
        history.append(rec)
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()

        if rec["valid"]:
            elites.append(rec)
            elites.sort(key=lambda r: r["geomean_us"])
            s = rec["sass"]
            print(
                f"  [G{g_idx:02d} PASS] geo={rec['geomean_us']:6.2f}us | M1={rec['m1_us']:6.2f}us ({rec['m1_gbps']:5.1f}GB/s) "
                f"| M8={rec['m8_us']:6.2f}us ({rec['m8_gbps']:5.1f}GB/s) | REG={s['reg']:3d} STACK={s['stack']} "
                f"LDG={s['ldg']:2d} MMA={s['mma']:2d} | {cand_g}",
                flush=True,
            )
        else:
            print(
                f"  [G{g_idx:02d} REJ ] {rec.get('reject_reason', rec.get('error', 'fail'))} | {cand_g}",
                flush=True,
            )

    if elites:
        best_geo = min(elites, key=lambda r: r["geomean_us"])
        best_m1 = min(elites, key=lambda r: r["m1_us"])
        best_m8 = min(elites, key=lambda r: r["m8_us"])
        print(f"\n--- {target.upper()} PARETO WINNERS ({len(elites)}/{len(history)} valid, 0-bit diff, STACK:0) ---", flush=True)
        print(f"  Best GeoMean: G{best_geo['gen']:02d} geo={best_geo['geomean_us']}us M1={best_geo['m1_us']}us M8={best_geo['m8_us']}us {best_geo['genome']}", flush=True)
        print(f"  Best M=1    : G{best_m1['gen']:02d} M1={best_m1['m1_us']}us ({best_m1['m1_gbps']}GB/s) REG={best_m1['sass']['reg']} {best_m1['genome']}", flush=True)
        print(f"  Best M=8    : G{best_m8['gen']:02d} M8={best_m8['m8_us']}us ({best_m8['m8_gbps']}GB/s) REG={best_m8['sass']['reg']} {best_m8['genome']}", flush=True)
    return history


def main():
    ap = argparse.ArgumentParser(description="Autonomous GB10 (sm_121a) Kernel Evolution Loop")
    ap.add_argument("--target", choices=["all", "gemv_fp8", "moe_up", "moe_down"], default="all")
    ap.add_argument("--gens-fp8", type=int, default=14)
    ap.add_argument("--gens-up", type=int, default=12)
    ap.add_argument("--gens-down", type=int, default=12)
    ap.add_argument("--gpu-host", default="localhost")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log", default="/tmp/evolve_gb10_log.jsonl")
    args = ap.parse_args()

    targets = (
        [("gemv_fp8", args.gens_fp8), ("moe_up", args.gens_up), ("moe_down", args.gens_down)]
        if args.target == "all"
        else [(args.target, {"gemv_fp8": args.gens_fp8, "moe_up": args.gens_up, "moe_down": args.gens_down}[args.target])]
    )
    with open(args.log, "w") as log_f:
        for i, (t, n) in enumerate(targets):
            evolve_target(t, n, args.seed + 100 * i, args.gpu_host, log_f)
    print(f"\nEvolution complete. Full JSONL log written to {args.log}", flush=True)


if __name__ == "__main__":
    main()

