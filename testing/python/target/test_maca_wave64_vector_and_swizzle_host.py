"""Host C++17 tests for MACA Wave64 float2 shuffle, vector packing, mma.h, and multi-TU debug.h."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"


def _find_cxx_compiler() -> str | None:
    for candidate in ("clang++", "g++", "c++"):
        path = shutil.which(candidate)
        if path:
            return path
    return None


def _compiler_supports_flag(cxx: str, flag: str, link: bool = False) -> bool:
    cmd = [cxx, "-std=c++17", flag, "-x", "c++", "-"]
    if not link:
        cmd.insert(3, "-c")
    cmd.extend(["-o", "/dev/null"])
    proc = subprocess.run(
        cmd,
        input="int main() { return 0; }\n",
        text=True,
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0


def _write_maca_wave64_stubs(stub_root: pathlib.Path, define_float16_fallback: bool) -> None:
    (stub_root / "common").mkdir(parents=True, exist_ok=True)
    (stub_root / "mcr").mkdir(parents=True, exist_ok=True)
    (stub_root / "linux").mkdir(parents=True, exist_ok=True)

    (stub_root / "linux" / "limits.h").write_text("#pragma once\n#include <climits>\n", encoding="utf-8")

    vector_types = r"""#pragma once
#include <cstdint>

struct uchar2 { unsigned char x, y; };
struct uchar3 { unsigned char x, y, z; };
struct uchar4 { unsigned char x, y, z, w; };
struct char2 { signed char x, y; };
struct char3 { signed char x, y, z; };
struct char4 { signed char x, y, z, w; };
struct short2 { short x, y; };
struct ushort2 { unsigned short x, y; };
struct int2 { int x, y; };
struct int4 { int x, y, z, w; };
struct uint1 { unsigned int x; };
struct uint2 { unsigned int x, y; };
struct uint3 { unsigned int x, y, z; };
struct uint4 { unsigned int x, y, z, w; };
struct longlong2 { long long x, y; };
struct longlong3 { long long x, y, z; };
struct longlong4 { long long x, y, z, w; };
struct ulonglong2 { unsigned long long x, y; };
struct ulonglong3 { unsigned long long x, y, z; };
struct ulonglong4 { unsigned long long x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct double2 { double x, y; };

inline short2 make_short2(short x, short y) { return short2{x, y}; }
inline int2 make_int2(int x, int y) { return int2{x, y}; }
inline uint1 make_uint1(unsigned int x) { return uint1{x}; }
inline uint2 make_uint2(unsigned int x, unsigned int y) { return uint2{x, y}; }
inline uint3 make_uint3(unsigned int x, unsigned int y, unsigned int z) { return uint3{x, y, z}; }
inline uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w) { return uint4{x, y, z, w}; }
inline ulonglong3 make_ulonglong3(unsigned long long x, unsigned long long y, unsigned long long z) {
  return ulonglong3{x, y, z};
}
inline ulonglong4 make_ulonglong4(unsigned long long x, unsigned long long y, unsigned long long z, unsigned long long w) {
  return ulonglong4{x, y, z, w};
}
inline float2 make_float2(float x, float y) { return float2{x, y}; }
inline double2 make_double2(double x, double y) { return double2{x, y}; }
"""
    (stub_root / "common" / "__clang_maca_vector_types.h").write_text(vector_types, encoding="utf-8")

    fp16_header = r"""#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

struct __half_raw { uint16_t x; };
struct __half2_raw { uint16_t x; uint16_t y; };

struct __half {
  uint16_t __x;
  constexpr __half() : __x(0) {}
  constexpr __half(__half_raw r) : __x(r.x) {}
  explicit __half(float f) {
    uint32_t b;
    std::memcpy(&b, &f, sizeof(b));
    uint32_t s = (b >> 16) & 0x8000u;
    uint32_t e = (b >> 23) & 0xffu;
    uint32_t m = b & 0x7fffffu;
    if (e == 0xffu) __x = static_cast<uint16_t>(s | (m ? 0x7fffu : 0x7c00u));
    else if (e == 0 || static_cast<int>(e) - 127 + 15 <= 0) __x = static_cast<uint16_t>(s);
    else __x = static_cast<uint16_t>(s | ((static_cast<uint32_t>(static_cast<int>(e) - 127 + 15)) << 10) | (m >> 13));
  }
  operator float() const {
    uint32_t s = static_cast<uint32_t>(__x & 0x8000u) << 16;
    uint32_t e = (__x >> 10) & 0x1fu;
    uint32_t m = __x & 0x03ffu;
    uint32_t b = (e == 0) ? s : ((e == 31) ? (s | 0x7f800000u | (m << 13)) : (s | ((e + 112u) << 23) | (m << 13)));
    float out;
    std::memcpy(&out, &b, sizeof(out));
    return out;
  }
};
using half = __half;
struct half2 { __half x; __half y; };

inline float __half2float(__half h) { return float(h); }
inline __half __float2half(float f) { return __half(f); }
inline uint16_t __half_as_ushort(__half h) { return h.__x; }
inline __half __ushort_as_half(uint16_t u) { return __half(__half_raw{u}); }
inline half2 __floats2half2_rn(float a, float b) { return half2{__half(a), __half(b)}; }
inline __half __hmax(__half a, __half b) { return float(a) < float(b) ? b : a; }
inline __half __hmin(__half a, __half b) { return float(b) < float(a) ? b : a; }
inline __half __hmax_nan(__half a, __half b) {
  if (std::isnan(float(a)) || std::isnan(float(b))) return __ushort_as_half(0x7fffu);
  return __hmax(a, b);
}
inline __half __hmin_nan(__half a, __half b) {
  if (std::isnan(float(a)) || std::isnan(float(b))) return __ushort_as_half(0x7fffu);
  return __hmin(a, b);
}
inline half2 __hadd2(half2 a, half2 b) { return half2{__half(float(a.x) + float(b.x)), __half(float(a.y) + float(b.y))}; }
inline half2 __hsub2(half2 a, half2 b) { return half2{__half(float(a.x) - float(b.x)), __half(float(a.y) - float(b.y))}; }
inline half2 __hmul2(half2 a, half2 b) { return half2{__half(float(a.x) * float(b.x)), __half(float(a.y) * float(b.y))}; }
inline half2 __hfma2(half2 a, half2 b, half2 c) {
  return half2{__half(float(a.x) * float(b.x) + float(c.x)), __half(float(a.y) * float(b.y) + float(c.y))};
}
inline half2 __hmax2(half2 a, half2 b) { return half2{__hmax(a.x, b.x), __hmax(a.y, b.y)}; }
inline half2 __hmin2(half2 a, half2 b) { return half2{__hmin(a.x, b.x), __hmin(a.y, b.y)}; }
inline half2 __hmax2_nan(half2 a, half2 b) { return half2{__hmax_nan(a.x, b.x), __hmax_nan(a.y, b.y)}; }
inline half2 __hmin2_nan(half2 a, half2 b) { return half2{__hmin_nan(a.x, b.x), __hmin_nan(a.y, b.y)}; }
inline half2 __habs2(half2 a) { return half2{__ushort_as_half(a.x.__x & 0x7fffu), __ushort_as_half(a.y.__x & 0x7fffu)}; }
"""
    (stub_root / "common" / "maca_fp16.h").write_text(fp16_header, encoding="utf-8")

    bf16_header = r"""#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include "common/__clang_maca_vector_types.h"

struct __maca_bfloat16_raw { uint16_t x; };
struct __maca_bfloat162_raw { uint16_t x; uint16_t y; };

struct __maca_bfloat16 {
  uint16_t __x;
  constexpr __maca_bfloat16() : __x(0) {}
  constexpr __maca_bfloat16(__maca_bfloat16_raw r) : __x(r.x) {}
  explicit __maca_bfloat16(float f) {
    uint32_t b;
    std::memcpy(&b, &f, sizeof(b));
    __x = static_cast<uint16_t>(b >> 16);
  }
  operator float() const {
    uint32_t b = static_cast<uint32_t>(__x) << 16;
    float out;
    std::memcpy(&out, &b, sizeof(out));
    return out;
  }
};
using maca_bfloat16 = __maca_bfloat16;
struct __maca_bfloat162 { __maca_bfloat16 x; __maca_bfloat16 y; };
using maca_bfloat162 = __maca_bfloat162;

inline __maca_bfloat16 __float2bfloat16(float f) { return __maca_bfloat16(f); }
inline uint16_t __bfloat16_as_ushort(__maca_bfloat16 b) { return b.__x; }
inline __maca_bfloat16 __ushort_as_bfloat16(uint16_t u) { return __maca_bfloat16(__maca_bfloat16_raw{u}); }
inline __maca_bfloat162 __floats2bfloat162_rn(float a, float b) {
  return __maca_bfloat162{__maca_bfloat16(a), __maca_bfloat16(b)};
}
inline __maca_bfloat162 __float22bfloat162_rn(float2 v) { return __floats2bfloat162_rn(v.x, v.y); }
inline __maca_bfloat16 __hmax(__maca_bfloat16 a, __maca_bfloat16 b) { return float(a) < float(b) ? b : a; }
inline __maca_bfloat16 __hmin(__maca_bfloat16 a, __maca_bfloat16 b) { return float(b) < float(a) ? b : a; }
inline __maca_bfloat16 __hmax_nan(__maca_bfloat16 a, __maca_bfloat16 b) {
  if (std::isnan(float(a)) || std::isnan(float(b))) return __ushort_as_bfloat16(0x7fffu);
  return __hmax(a, b);
}
inline __maca_bfloat16 __hmin_nan(__maca_bfloat16 a, __maca_bfloat16 b) {
  if (std::isnan(float(a)) || std::isnan(float(b))) return __ushort_as_bfloat16(0x7fffu);
  return __hmin(a, b);
}
inline __maca_bfloat162 __hadd2(__maca_bfloat162 a, __maca_bfloat162 b) {
  return __maca_bfloat162{__maca_bfloat16(float(a.x) + float(b.x)), __maca_bfloat16(float(a.y) + float(b.y))};
}
inline __maca_bfloat162 __hsub2(__maca_bfloat162 a, __maca_bfloat162 b) {
  return __maca_bfloat162{__maca_bfloat16(float(a.x) - float(b.x)), __maca_bfloat16(float(a.y) - float(b.y))};
}
inline __maca_bfloat162 __hmul2(__maca_bfloat162 a, __maca_bfloat162 b) {
  return __maca_bfloat162{__maca_bfloat16(float(a.x) * float(b.x)), __maca_bfloat16(float(a.y) * float(b.y))};
}
inline __maca_bfloat162 __hfma2(__maca_bfloat162 a, __maca_bfloat162 b, __maca_bfloat162 c) {
  return __maca_bfloat162{__maca_bfloat16(float(a.x) * float(b.x) + float(c.x)),
                          __maca_bfloat16(float(a.y) * float(b.y) + float(c.y))};
}
inline __maca_bfloat162 __hmax2(__maca_bfloat162 a, __maca_bfloat162 b) { return __maca_bfloat162{__hmax(a.x, b.x), __hmax(a.y, b.y)}; }
inline __maca_bfloat162 __hmin2(__maca_bfloat162 a, __maca_bfloat162 b) { return __maca_bfloat162{__hmin(a.x, b.x), __hmin(a.y, b.y)}; }
inline __maca_bfloat162 __hmax2_nan(__maca_bfloat162 a, __maca_bfloat162 b) {
  return __maca_bfloat162{__hmax_nan(a.x, b.x), __hmax_nan(a.y, b.y)};
}
inline __maca_bfloat162 __hmin2_nan(__maca_bfloat162 a, __maca_bfloat162 b) {
  return __maca_bfloat162{__hmin_nan(a.x, b.x), __hmin_nan(a.y, b.y)};
}
inline __maca_bfloat162 __habs2(__maca_bfloat162 a) {
  return __maca_bfloat162{__ushort_as_bfloat16(a.x.__x & 0x7fffu), __ushort_as_bfloat16(a.y.__x & 0x7fffu)};
}
inline __maca_bfloat16 htanh(__maca_bfloat16 x) { return __maca_bfloat16(std::tanh(float(x))); }
"""
    (stub_root / "common" / "maca_bfloat16.h").write_text(bf16_header, encoding="utf-8")

    sdk_fp8 = r"""#pragma once
#include <cstdint>
#include "common/maca_fp16.h"
#include "common/maca_bfloat16.h"
#define __MACA_ALIGN__(N) __attribute__((aligned(N)))
using __maca_fp8_storage_t = uint8_t;
using __maca_fp8x2_storage_t = uint16_t;
enum __maca_saturation_t { __MACA_NOSAT = 0, __MACA_SATFINITE = 1 };
enum __maca_fp8_interpretation_t { __MACA_E4M3 = 0, __MACA_E5M2 = 1 };
struct __maca_fp8_e4m3 { uint8_t __x = 0; constexpr __maca_fp8_e4m3() = default; explicit __maca_fp8_e4m3(float) {} };
struct __maca_fp8_e5m2 { uint8_t __x = 0; constexpr __maca_fp8_e5m2() = default; explicit __maca_fp8_e5m2(float) {} };
inline __half_raw __maca_cvt_fp8_to_halfraw(__maca_fp8_storage_t, __maca_fp8_interpretation_t) { return __half_raw{0}; }
inline half2 __maca_cvt_fp8x2_to_halfraw2(__maca_fp8x2_storage_t, __maca_fp8_interpretation_t) { return half2{}; }
inline __maca_fp8_storage_t __maca_cvt_bfloat16raw_to_fp8(__maca_bfloat16_raw, __maca_saturation_t, __maca_fp8_interpretation_t) { return 0; }
inline __maca_fp8x2_storage_t __maca_cvt_bfloat16raw2_to_fp8x2(__maca_bfloat162_raw, __maca_saturation_t, __maca_fp8_interpretation_t) { return 0; }
"""
    (stub_root / "maca_fp8.h").write_text(sdk_fp8, encoding="utf-8")

    # Crucially, mirror MACA SDK's REAL __shfl_xor_sync overload set (32-bit/64-bit
    # scalars only -- NO `float2` or `uint1` overload!), plus a real 64-thread
    # Wave64 shuffle + DPP row-shuffle simulator so `warp_reduce(float2, SumOp_f32x2())`
    # fails to compile without our `shfl_xor_sync_fallback` fix and runs a real
    # 64-lane reduction with it!
    mc_runtime = r"""#pragma once
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#include "common/__clang_maca_vector_types.h"
#include "common/maca_fp16.h"
#include "common/maca_bfloat16.h"

#define __device__
#define __host__
#define __forceinline__ inline
#define __noinline__

using maca_uint64_t = uint64_t;
enum mcError_t { mcSuccess = 0 };
inline const char *mcGetErrorName(mcError_t) { return "mcSuccess"; }
inline const char *mcGetErrorString(mcError_t) { return "ok"; }
inline mcError_t mcGetLastError() { return mcSuccess; }

struct dim3 { unsigned int x = 1, y = 1, z = 1; };
inline thread_local dim3 blockIdx{0, 0, 0};
inline thread_local dim3 threadIdx{0, 0, 0};
inline thread_local dim3 blockDim{1, 1, 1};

struct HostBarrier {
  std::mutex mu;
  std::condition_variable cv;
  int total = 64, arrived = 0, epoch = 0;
  void reset(int n) { total = n; arrived = 0; epoch = 0; }
  void wait() {
    std::unique_lock<std::mutex> lk(mu);
    int e = epoch;
    if (++arrived == total) { arrived = 0; ++epoch; cv.notify_all(); }
    else { cv.wait(lk, [&] { return epoch != e; }); }
  }
};

struct Wave64Sim {
  HostBarrier bar;
  uint32_t slots[64]{};
  int dpp_slots[64]{};
};
inline Wave64Sim *g_wave = nullptr;

inline void __syncthreads() { if (g_wave) g_wave->bar.wait(); }
inline void __trap() { std::abort(); }
inline void __threadfence() {}
inline uintptr_t __cvta_generic_to_shared(const void *p) { return reinterpret_cast<uintptr_t>(p); }

inline float __int_as_float(int v) { float f; std::memcpy(&f, &v, sizeof(f)); return f; }
inline int __float_as_int(float f) { int v; std::memcpy(&v, &f, sizeof(v)); return v; }
inline uint32_t __float_as_uint(float f) { uint32_t v; std::memcpy(&v, &f, sizeof(v)); return v; }
inline long long __double_as_longlong(double d) { long long v; std::memcpy(&v, &d, sizeof(v)); return v; }
inline double __hiloint2double(int hi, int lo) {
  uint64_t b = (static_cast<uint64_t>(static_cast<uint32_t>(hi)) << 32) | static_cast<uint32_t>(lo);
  double d; std::memcpy(&d, &b, sizeof(d)); return d;
}
inline float __fdividef(float a, float b) { return a / b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }

// Simulate __builtin_mxc_update_shfl for row-local XOR 1, 2, 4, 8
inline int __builtin_mxc_update_shfl(int old_val, int src_val, int ctrl, int, int bank_mask, bool) {
  int lane = static_cast<int>(threadIdx.x) & 63;
  g_wave->dpp_slots[lane] = src_val;
  g_wave->bar.wait();
  int bank = (lane & 15) / 4;
  int out = old_val;
  if ((bank_mask >> bank) & 1) {
    int src_lane = lane;
    if (ctrl == 0x0b1) src_lane = lane ^ 1;
    else if (ctrl == 0x04e) src_lane = lane ^ 2;
    else if (ctrl == 0x104) src_lane = (lane & ~15) | (((lane & 15) + 4) & 15);
    else if (ctrl == 0x114) src_lane = (lane & ~15) | (((lane & 15) - 4) & 15);
    else if (ctrl == 0x128) src_lane = lane ^ 8;
    out = g_wave->dpp_slots[src_lane];
  }
  g_wave->bar.wait();
  return out;
}

struct MxcF32x2 { float x, y; };
using float32x4_b = __attribute__((__vector_size__(4 * sizeof(float)))) float;
using int32x4_b = __attribute__((__vector_size__(4 * sizeof(int)))) int;
inline float32x4_b __builtin_mxc_mma_16x16x8tf32(MxcF32x2 a, MxcF32x2 b, float32x4_b c) {
  c[0] += a.x * b.x;
  return c;
}
inline int32x4_b __builtin_mxc_mma_16x16x16i8(int a, int b, int32x4_b c) {
  c[0] += (a & 0xff) * (b & 0xff);
  return c;
}

// Provide ONLY scalar arithmetic overloads (NO float2, NO uint1) to match MACA SDK!
inline uint32_t host_xor_u32(uint32_t v, int lane_mask, int width) {
  int lane = static_cast<int>(threadIdx.x) & 63;
  g_wave->slots[lane] = v;
  g_wave->bar.wait();
  int base = (lane / width) * width;
  int target = base + ((lane % width) ^ lane_mask);
  uint32_t out = g_wave->slots[target];
  g_wave->bar.wait();
  return out;
}

inline unsigned int __shfl_xor_sync(uint64_t, unsigned int v, int m, int w = 64) { return host_xor_u32(v, m, w); }
inline int __shfl_xor_sync(uint64_t, int v, int m, int w = 64) {
  return static_cast<int>(host_xor_u32(static_cast<uint32_t>(v), m, w));
}
inline float __shfl_xor_sync(uint64_t, float v, int m, int w = 64) {
  uint32_t b; std::memcpy(&b, &v, 4); b = host_xor_u32(b, m, w); float r; std::memcpy(&r, &b, 4); return r;
}
inline unsigned int __shfl_sync(uint64_t, unsigned int v, int, int = 64) { return v; }
inline unsigned int __shfl_down_sync(uint64_t, unsigned int v, int, int = 64) { return v; }
inline unsigned int __shfl_up_sync(uint64_t, unsigned int v, int, int = 64) { return v; }

template <typename T, typename U> inline T atomicAdd(T *a, U v) { T o = *a; *a = static_cast<T>(o + static_cast<T>(v)); return o; }
template <typename T> inline T atomicMax(T *a, T v) { T o = *a; if (v > o) *a = v; return o; }
template <typename T> inline T atomicMin(T *a, T v) { T o = *a; if (v < o) *a = v; return o; }
template <typename T> inline T atomicOr(T *a, T v) { T o = *a; *a = static_cast<T>(o | v); return o; }
template <typename T> inline T atomicCAS(T *a, T c, T v) { T o = *a; if (o == c) *a = v; return o; }
"""
    if define_float16_fallback:
        mc_runtime += "\n#ifndef _Float16\n#define _Float16 uint16_t\n#endif\n"
    (stub_root / "mc_runtime.h").write_text(mc_runtime, encoding="utf-8")
    (stub_root / "mcr" / "mc_runtime.h").write_text('#pragma once\n#include "mc_runtime.h"\n', encoding="utf-8")


def test_maca_wave64_float2_reduce_vector_pack_mma_and_multi_tu_debug(tmp_path: pathlib.Path):
    cxx = _find_cxx_compiler()
    if cxx is None:
        pytest.skip("C++17 host compiler (clang++/g++) is not available")

    supports_f16 = (
        subprocess.run(
            [cxx, "-std=c++17", "-c", "-x", "c++", "-", "-o", "/dev/null"],
            input="_Float16 x = 0;\n",
            text=True,
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )

    stub_dir = tmp_path / "stubs"
    _write_maca_wave64_stubs(stub_dir, define_float16_fallback=not supports_f16)

    # TU 2 includes debug.h and mma.h simultaneously to catch any missing
    # `inline` / ODR duplicate-symbol linker error or broken `#include "../common.h"`!
    tu2_source = r"""
#include "tl_templates/maca/debug.h"
#include "tl_templates/maca/mma.h"

int helper_tu2_run() {
  device_assert(true);
  float32x4 acc = {1.0f, 0.0f, 0.0f, 0.0f};
  acc = tl::mxc_mma_16x16x4f32(2.0f, 3.0f, acc);
  int32x4 iacc = {5, 0, 0, 0};
  iacc = tl::mxc_mma_16x16x16i8(3, 4, iacc);
  return (acc[0] == 7.0f && iacc[0] == 17) ? 0 : 1;
}
"""
    tu1_source = r"""
#include <cassert>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>
#include "tl_templates/maca/debug.h"
#include "tl_templates/maca/mma.h"
#include "tl_templates/maca/reduce.h"

int helper_tu2_run();

int main() {
  assert(helper_tu2_run() == 0);
  device_assert_with_msg(true, "ok");

  // 1. make_uint with x3 >= 0x80 (must not trigger signed-shift UB)
  unsigned int u = make_uint(0x11u, 0x22u, 0x33u, 0xFEu);
  assert(u == 0xFE332211u);

  // 2. pack_float16x4, pack_bfloat16x4, float32x32, bfloat16x8_vec
  unsigned long long p_h4 = tl::pack_float16x4(half_t(1.0f), half_t(2.0f), half_t(3.0f), half_t(4.0f));
  half2 h_lo, h_hi;
  uint32_t h_lo_u = static_cast<uint32_t>(p_h4 & 0xFFFFFFFFULL);
  uint32_t h_hi_u = static_cast<uint32_t>(p_h4 >> 32U);
  std::memcpy(&h_lo, &h_lo_u, 4);
  std::memcpy(&h_hi, &h_hi_u, 4);
  assert(float(h_lo.x) == 1.0f && float(h_lo.y) == 2.0f && float(h_hi.x) == 3.0f && float(h_hi.y) == 4.0f);

  unsigned long long p_bf4 = tl::pack_bfloat16x4(bfloat16_t(5.0f), bfloat16_t(6.0f), bfloat16_t(7.0f), bfloat16_t(8.0f));
  maca_bfloat162 bf_lo, bf_hi;
  uint32_t bf_lo_u = static_cast<uint32_t>(p_bf4 & 0xFFFFFFFFULL);
  uint32_t bf_hi_u = static_cast<uint32_t>(p_bf4 >> 32U);
  std::memcpy(&bf_lo, &bf_lo_u, 4);
  std::memcpy(&bf_hi, &bf_hi_u, 4);
  assert(float(bf_lo.x) == 5.0f && float(bf_lo.y) == 6.0f && float(bf_hi.x) == 7.0f && float(bf_hi.y) == 8.0f);

  float32x32 vec32{};
  vec32[31] = 42.0f;
  assert(vec32[31] == 42.0f);
  bfloat16x8_vec bvec8{};
  bvec8[7] = 123;
  assert(bvec8[7] == 123);

  // 3. 64-lane Wave64 AllReduce / warp_reduce on 8-byte `float2` (`SumOp_f32x2` & `MaxOp_f32x2`)
  Wave64Sim sim;
  sim.bar.reset(64);
  g_wave = &sim;
  std::vector<float2> sum_out(64), max_out(64);
  std::vector<std::thread> threads;
  for (unsigned int t = 0; t < 64; ++t) {
    threads.emplace_back([&, t]() {
      threadIdx = dim3{t, 0, 0};
      blockDim = dim3{64, 1, 1};
      float2 v = make_float2(static_cast<float>(t + 1), static_cast<float>(100 - static_cast<int>(t)));
      sum_out[t] = tl::AllReduce<tl::SumOp_f32x2, 64, 1>::run(v);
      max_out[t] = tl::AllReduce<tl::MaxOp_f32x2, 64, 1>::run(v);
    });
  }
  for (auto &th : threads) th.join();
  g_wave = nullptr;

  for (unsigned int t = 0; t < 64; ++t) {
    // sum_{k=1..64} k = 2080; sum_{k=0..63} (100 - k) = 6400 - 2016 = 4384
    assert(sum_out[t].x == 2080.0f && sum_out[t].y == 4384.0f);
    assert(max_out[t].x == 64.0f && max_out[t].y == 100.0f);
  }
  return 0;
}
"""
    tu1_file = tmp_path / "tu1.cc"
    tu2_file = tmp_path / "tu2.cc"
    bin_file = tmp_path / "test_wave64_multi_tu"
    tu1_file.write_text(tu1_source, encoding="utf-8")
    tu2_file.write_text(tu2_source, encoding="utf-8")

    cmd = [
        cxx,
        "-std=c++17",
        "-O2",
        "-Wall",
        "-Wextra",
        "-pthread",
        "-I",
        str(stub_dir),
        "-I",
        str(SRC_DIR),
        str(tu1_file),
        str(tu2_file),
        "-o",
        str(bin_file),
    ]
    if _compiler_supports_flag(cxx, "-fsanitize=undefined", link=True):
        cmd.extend(["-fsanitize=undefined", "-fno-sanitize-recover=all"])

    build = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert build.returncode == 0, f"Multi-TU host compilation failed:\nSTDOUT:\n{build.stdout}\nSTDERR:\n{build.stderr}"

    run = subprocess.run([str(bin_file)], capture_output=True, text=True, check=False, timeout=30)
    assert run.returncode == 0, f"Host binary failed (rc={run.returncode}):\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
