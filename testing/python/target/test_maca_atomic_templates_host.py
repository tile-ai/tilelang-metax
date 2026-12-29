"""Host C++17 multi-threaded regression tests for MACA atomic templates."""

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


def _write_maca_atomic_stubs(stub_root: pathlib.Path, define_float16_fallback: bool) -> None:
    (stub_root / "common").mkdir(parents=True, exist_ok=True)

    fp16_header = r"""#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

struct __half_raw { uint16_t x; };

inline float host_fp16_bits_to_f32(uint16_t h) {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x03ffu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 1;
      while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
      mant &= 0x03ffu;
      bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | (mant << 13);
    if (mant != 0) bits |= 0x00400000u;
  } else {
    bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

inline uint16_t host_f32_to_fp16_bits(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  uint32_t sign = (bits >> 16) & 0x8000u;
  uint32_t abs_b = bits & 0x7fffffffu;
  if (abs_b > 0x7f800000u) return 0x7fffu;
  if (abs_b == 0x7f800000u) return static_cast<uint16_t>(sign | 0x7c00u);
  if (abs_b < 0x33000000u) return static_cast<uint16_t>(sign);
  uint32_t exp = (abs_b >> 23) & 0xffu;
  int new_exp = static_cast<int>(exp) - 127 + 15;
  uint32_t mant = abs_b & 0x007fffffu;
  if (new_exp <= 0) {
    int shift = 14 - new_exp;
    uint32_t full_m = 0x00800000u | mant;
    uint32_t man10 = full_m >> shift;
    uint32_t half_way = 1u << (shift - 1);
    uint32_t rem = full_m & ((1u << shift) - 1u);
    if (rem > half_way || (rem == half_way && (man10 & 1u))) ++man10;
    return static_cast<uint16_t>(sign | man10);
  }
  uint32_t man10 = mant >> 13;
  uint32_t rem = mant & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (man10 & 1u))) {
    ++man10;
    if (man10 == 0x400u) { man10 = 0; ++new_exp; }
  }
  if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | man10);
}

struct __half {
  uint16_t __x;
  constexpr __half() : __x(0) {}
  constexpr __half(__half_raw r) : __x(r.x) {}
  explicit __half(float f) : __x(host_f32_to_fp16_bits(f)) {}
  explicit __half(double d) : __x(host_f32_to_fp16_bits(static_cast<float>(d))) {}
  explicit __half(int v) : __x(host_f32_to_fp16_bits(static_cast<float>(v))) {}
  operator float() const { return host_fp16_bits_to_f32(__x); }
};
using half = __half;
struct half2 { __half x; __half y; };

inline __half __float2half(float f) { return __half(f); }
inline half2 __floats2half2_rn(float a, float b) { return half2{__half(a), __half(b)}; }
"""
    (stub_root / "common" / "maca_fp16.h").write_text(fp16_header, encoding="utf-8")

    bf16_header = r"""#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

struct __maca_bfloat16_raw { uint16_t x; };

inline float host_bf16_bits_to_f32(uint16_t b) {
  uint32_t bits = static_cast<uint32_t>(b) << 16;
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

inline uint16_t host_f32_to_bf16_bits(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fffu;
  uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7fffu + lsb;
  return static_cast<uint16_t>(bits >> 16);
}

struct __maca_bfloat16 {
  uint16_t __x;
  constexpr __maca_bfloat16() : __x(0) {}
  constexpr __maca_bfloat16(__maca_bfloat16_raw r) : __x(r.x) {}
  explicit __maca_bfloat16(float f) : __x(host_f32_to_bf16_bits(f)) {}
  explicit __maca_bfloat16(double d) : __x(host_f32_to_bf16_bits(static_cast<float>(d))) {}
  explicit __maca_bfloat16(int v) : __x(host_f32_to_bf16_bits(static_cast<float>(v))) {}
  operator float() const { return host_bf16_bits_to_f32(__x); }
};
using maca_bfloat16 = __maca_bfloat16;
struct __maca_bfloat162 { __maca_bfloat16 x; __maca_bfloat16 y; };
using maca_bfloat162 = __maca_bfloat162;

inline __maca_bfloat16 __float2bfloat16(float f) { return __maca_bfloat16(f); }
inline __maca_bfloat162 __floats2bfloat162_rn(float a, float b) {
  return __maca_bfloat162{__maca_bfloat16(a), __maca_bfloat16(b)};
}
"""
    (stub_root / "common" / "maca_bfloat16.h").write_text(bf16_header, encoding="utf-8")

    # Note: provide ONLY the exact `atomicAdd`, `atomicMax`, `atomicMin`, and
    # `atomicCAS` overloads that exist in the real MACA SDK (`int`, `unsigned int`,
    # `long long`, `unsigned long long`, `float`, `double`, `half`, `half2`,
    # `maca_bfloat16`, `maca_bfloat162`), so calling `atomicMax(half*)` or an
    # unsupported overload fails at compile time just as under `mxcc`!
    mc_runtime = r"""#pragma once
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include "common/maca_fp16.h"
#include "common/maca_bfloat16.h"

#define __device__
#define __host__
#define __forceinline__ inline

struct uint2 { unsigned int x, y; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
inline float2 make_float2(float x, float y) { return float2{x, y}; }
inline float4 make_float4(float x, float y, float z, float w) { return float4{x, y, z, w}; }

inline std::mutex g_atomic_mu;
inline std::atomic<int> g_fence_count{0};

inline void __trap() { std::abort(); }
inline void __threadfence() { g_fence_count.fetch_add(1, std::memory_order_relaxed); }

inline float __int_as_float(int v) {
  float f;
  std::memcpy(&f, &v, sizeof(f));
  return f;
}
inline int __float_as_int(float f) {
  int v;
  std::memcpy(&v, &f, sizeof(v));
  return v;
}

#define DEFINE_HOST_ATOMIC_ADD(T) \
  inline T atomicAdd(T *addr, T val) { \
    std::lock_guard<std::mutex> lk(g_atomic_mu); \
    T old = *addr; \
    *addr = static_cast<T>(old + val); \
    return old; \
  }

DEFINE_HOST_ATOMIC_ADD(int)
DEFINE_HOST_ATOMIC_ADD(unsigned int)
DEFINE_HOST_ATOMIC_ADD(unsigned long long)
DEFINE_HOST_ATOMIC_ADD(float)
DEFINE_HOST_ATOMIC_ADD(double)

inline half atomicAdd(half *addr, half val) {
  std::lock_guard<std::mutex> lk(g_atomic_mu);
  half old = *addr;
  *addr = half(float(old) + float(val));
  return old;
}
inline half2 atomicAdd(half2 *addr, half2 val) {
  std::lock_guard<std::mutex> lk(g_atomic_mu);
  half2 old = *addr;
  addr->x = half(float(old.x) + float(val.x));
  addr->y = half(float(old.y) + float(val.y));
  return old;
}
inline maca_bfloat16 atomicAdd(maca_bfloat16 *addr, maca_bfloat16 val) {
  std::lock_guard<std::mutex> lk(g_atomic_mu);
  maca_bfloat16 old = *addr;
  *addr = maca_bfloat16(float(old) + float(val));
  return old;
}
inline maca_bfloat162 atomicAdd(maca_bfloat162 *addr, maca_bfloat162 val) {
  std::lock_guard<std::mutex> lk(g_atomic_mu);
  maca_bfloat162 old = *addr;
  addr->x = maca_bfloat16(float(old.x) + float(val.x));
  addr->y = maca_bfloat16(float(old.y) + float(val.y));
  return old;
}

#define DEFINE_HOST_ATOMIC_MINMAX(T) \
  inline T atomicMax(T *addr, T val) { \
    std::lock_guard<std::mutex> lk(g_atomic_mu); \
    T old = *addr; \
    if (val > old) *addr = val; \
    return old; \
  } \
  inline T atomicMin(T *addr, T val) { \
    std::lock_guard<std::mutex> lk(g_atomic_mu); \
    T old = *addr; \
    if (val < old) *addr = val; \
    return old; \
  }

DEFINE_HOST_ATOMIC_MINMAX(int)
DEFINE_HOST_ATOMIC_MINMAX(unsigned int)
DEFINE_HOST_ATOMIC_MINMAX(long long)
DEFINE_HOST_ATOMIC_MINMAX(unsigned long long)

inline int atomicCAS(int *addr, int cmp, int val) {
  std::lock_guard<std::mutex> lk(g_atomic_mu);
  int old = *addr;
  if (old == cmp) *addr = val;
  return old;
}
inline unsigned short atomicCAS(unsigned short *addr, unsigned short cmp, unsigned short val) {
  std::lock_guard<std::mutex> lk(g_atomic_mu);
  unsigned short old = *addr;
  if (old == cmp) *addr = val;
  return old;
}
template <typename T>
inline T atomicOr(T *addr, T val) {
  std::lock_guard<std::mutex> lk(g_atomic_mu);
  T old = *addr;
  *addr = static_cast<T>(old | val);
  return old;
}
"""
    if define_float16_fallback:
        mc_runtime += "\n#ifndef _Float16\n#define _Float16 uint16_t\n#endif\n"
    (stub_root / "mc_runtime.h").write_text(mc_runtime, encoding="utf-8")


def test_maca_atomic_templates_all_types_and_orders(tmp_path: pathlib.Path):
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
    _write_maca_atomic_stubs(stub_dir, define_float16_fallback=not supports_f16)

    source = r"""
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>
#include "tl_templates/maca/atomic.h"

int main() {
  // 1. 16-bit AtomicAddRet with non-relaxed memory_order must NOT corrupt adjacent 2-byte elements!
  {
    alignas(8) half_t h_arr[4] = {half_t(1.0f), half_t(10.0f), half_t(20.0f), half_t(30.0f)};
    g_fence_count.store(0);
    half_t prev_h0 = AtomicAddRet(&h_arr[0], half_t(2.5f), int(std::memory_order_seq_cst));
    half_t prev_h1 = AtomicAddRet(&h_arr[1], 1.5f, int(std::memory_order_acq_rel));
    assert(float(prev_h0) == 1.0f && float(h_arr[0]) == 3.5f);
    assert(float(prev_h1) == 10.0f && float(h_arr[1]) == 11.5f);
    assert(float(h_arr[2]) == 20.0f && float(h_arr[3]) == 30.0f);
    assert(g_fence_count.load() >= 4);

    alignas(8) bfloat16_t bf_arr[4] = {bfloat16_t(2.0f), bfloat16_t(5.0f), bfloat16_t(7.0f), bfloat16_t(9.0f)};
    bfloat16_t prev_b0 = AtomicAddRet(&bf_arr[0], bfloat16_t(3.0f), int(std::memory_order_seq_cst));
    bfloat16_t prev_b1 = AtomicAddRet(&bf_arr[1], 4.0f, int(std::memory_order_release));
    assert(float(prev_b0) == 2.0f && float(bf_arr[0]) == 5.0f);
    assert(float(prev_b1) == 5.0f && float(bf_arr[1]) == 9.0f);
    assert(float(bf_arr[2]) == 7.0f && float(bf_arr[3]) == 9.0f);
  }

  // 2. 32-bit & 64-bit signed and unsigned AtomicMax / AtomicMin / AtomicAddRet
  {
    int32_t s32 = -10;
    assert(AtomicMaxRet(&s32, -3) == -10 && s32 == -3);
    AtomicMin(&s32, -25);
    assert(s32 == -25);

    uint32_t u32 = 1u;
    assert(AtomicMaxRet(&u32, 0x80000000u) == 1u && u32 == 0x80000000u);
    assert(AtomicMinRet(&u32, 7u) == 0x80000000u && u32 == 7u);
    assert(AtomicAddRet(&u32, 5u) == 7u && u32 == 12u);

    int64_t s64 = -5LL;
    assert(AtomicMaxRet(&s64, 2LL) == -5LL && s64 == 2LL);
    assert(AtomicMinRet(&s64, -100LL) == 2LL && s64 == -100LL);
    assert(AtomicAddRet(&s64, 150LL) == -100LL && s64 == 50LL);

    // Crucial: uint64_t with bit 63 set must compare as UNSIGNED (> 1ULL), not negative!
    uint64_t u64 = 1ULL;
    const uint64_t big = (1ULL << 63) | 42ULL;
    assert(AtomicMaxRet(&u64, big) == 1ULL && u64 == big);
    assert(AtomicMinRet(&u64, 9ULL) == big && u64 == 9ULL);
    assert(AtomicAddRet(&u64, big) == 9ULL && u64 == big + 9ULL);
  }

  // 3. Multi-threaded 16-bit half / bfloat16 CAS AtomicMaxRet & AtomicMinRet + NaN termination
  {
    half_t h_max = half_t(-100.0f);
    bfloat16_t bf_min = bfloat16_t(100.0f);
    std::vector<std::thread> workers;
    for (int t = 0; t < 16; ++t) {
      workers.emplace_back([&, t]() {
        float v = static_cast<float>(t * 3 - 20);
        AtomicMax(&h_max, v);
        AtomicMinRet(&bf_min, v);
      });
    }
    for (auto &w : workers) w.join();
    assert(float(h_max) == 25.0f);
    assert(float(bf_min) == -20.0f);

    // NaN argument must terminate cleanly without hanging the CAS loop
    AtomicMax(&h_max, NAN);
    AtomicMin(&bf_min, NAN);
    assert(float(h_max) == 25.0f);
    assert(float(bf_min) == -20.0f);
  }

  // 4. AtomicAddx2Ret / AtomicAddx4Ret on bfloat16_t* with float2 value and float* pointer
  {
    bfloat16_t dst2[2] = {bfloat16_t(1.0f), bfloat16_t(2.0f)};
    __maca_bfloat162 prev2 = AtomicAddx2Ret(dst2, make_float2(3.5f, 4.5f));
    assert(float(prev2.x) == 1.0f && float(prev2.y) == 2.0f);
    assert(float(dst2[0]) == 4.5f && float(dst2[1]) == 6.5f);

    float add_f[2] = {0.5f, 1.5f};
    __maca_bfloat162 prev2_ptr = AtomicAddx2Ret(dst2, add_f);
    assert(float(prev2_ptr.x) == 4.5f && float(prev2_ptr.y) == 6.5f);
    assert(float(dst2[0]) == 5.0f && float(dst2[1]) == 8.0f);

    bfloat16_t dst4[4] = {bfloat16_t(1.0f), bfloat16_t(2.0f), bfloat16_t(3.0f), bfloat16_t(4.0f)};
    float add4[4] = {10.0f, 20.0f, 30.0f, 40.0f};
    uint2 prev4 = AtomicAddx4Ret(dst4, add4);
    __maca_bfloat162 lo, hi;
    std::memcpy(&lo, &prev4.x, sizeof(lo));
    std::memcpy(&hi, &prev4.y, sizeof(hi));
    assert(float(lo.x) == 1.0f && float(lo.y) == 2.0f && float(hi.x) == 3.0f && float(hi.y) == 4.0f);
    assert(float(dst4[0]) == 11.0f && float(dst4[1]) == 22.0f &&
           float(dst4[2]) == 33.0f && float(dst4[3]) == 44.0f);
  }

  return 0;
}
"""
    src_file = tmp_path / "test_atomic.cc"
    bin_file = tmp_path / "test_atomic"
    src_file.write_text(source, encoding="utf-8")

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
        str(src_file),
        "-o",
        str(bin_file),
    ]
    if _compiler_supports_flag(cxx, "-fsanitize=undefined", link=True):
        cmd.extend(["-fsanitize=undefined", "-fno-sanitize-recover=all"])

    build = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert build.returncode == 0, f"Host compilation failed:\nSTDOUT:\n{build.stdout}\nSTDERR:\n{build.stderr}"

    run = subprocess.run([str(bin_file)], capture_output=True, text=True, check=False, timeout=30)
    assert run.returncode == 0, f"Host binary failed (rc={run.returncode}):\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
