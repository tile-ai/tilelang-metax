"""Host C++17 and MACA codegen regression tests for MACA FP8/E8M0/FP4/TF32 casts."""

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


def _write_maca_cast_stubs(stub_root: pathlib.Path, define_float16_fallback: bool) -> None:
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
struct uint4 { unsigned int x, y, z, w; };
struct longlong4 { long long x, y, z, w; };
struct ulonglong4 { unsigned long long x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct double2 { double x, y; };

inline short2 make_short2(short x, short y) { return short2{x, y}; }
inline int2 make_int2(int x, int y) { return int2{x, y}; }
inline float2 make_float2(float x, float y) { return float2{x, y}; }
inline double2 make_double2(double x, double y) { return double2{x, y}; }
"""
    (stub_root / "common" / "__clang_maca_vector_types.h").write_text(vector_types, encoding="utf-8")

    fp16_header = r"""#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

struct __half_raw {
  uint16_t x;
};

struct __half2_raw {
  uint16_t x;
  uint16_t y;
};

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
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        --exp;
      }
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
  if (abs_b >= 0x477fe000u) {
    if (abs_b == 0x7f800000u) return static_cast<uint16_t>(sign | 0x7c00u);
    uint32_t exp = (abs_b >> 23) & 0xffu;
    int new_exp = static_cast<int>(exp) - 127 + 15;
    uint32_t mant = abs_b & 0x007fffffu;
    uint32_t man10 = mant >> 13;
    uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (man10 & 1u))) {
      ++man10;
      if (man10 == 0x400u) { man10 = 0; ++new_exp; }
    }
    if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | man10);
  }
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
    if (rem > half_way || (rem == half_way && (man10 & 1u))) {
      ++man10;
    }
    return static_cast<uint16_t>(sign | man10);
  }
  uint32_t man10 = mant >> 13;
  uint32_t rem = mant & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (man10 & 1u))) {
    ++man10;
    if (man10 == 0x400u) { man10 = 0; ++new_exp; }
  }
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

struct half2 {
  __half x;
  __half y;
};

inline float __half2float(__half h) { return static_cast<float>(h); }
inline __half __float2half(float f) { return __half(f); }
inline uint16_t __half_as_ushort(__half h) { return h.__x; }
inline __half __ushort_as_half(uint16_t u) { return __half(__half_raw{u}); }
inline half2 __floats2half2_rn(float a, float b) { return half2{__half(a), __half(b)}; }
inline __half __hmax(__half a, __half b) {
  float fa = float(a), fb = float(b);
  if (std::isnan(fa)) return b;
  if (std::isnan(fb)) return a;
  return (fa < fb) ? b : a;
}
inline __half __hmin(__half a, __half b) {
  float fa = float(a), fb = float(b);
  if (std::isnan(fa)) return b;
  if (std::isnan(fb)) return a;
  return (fb < fa) ? b : a;
}
inline half2 __hadd2(half2 a, half2 b) { return half2{__half(float(a.x) + float(b.x)), __half(float(a.y) + float(b.y))}; }
inline half2 __hsub2(half2 a, half2 b) { return half2{__half(float(a.x) - float(b.x)), __half(float(a.y) - float(b.y))}; }
inline half2 __hmul2(half2 a, half2 b) { return half2{__half(float(a.x) * float(b.x)), __half(float(a.y) * float(b.y))}; }
inline half2 __hfma2(half2 a, half2 b, half2 c) {
  return half2{__half(std::fma(float(a.x), float(b.x), float(c.x))),
               __half(std::fma(float(a.y), float(b.y), float(c.y)))};
}
inline half2 __hmax2(half2 a, half2 b) { return half2{__hmax(a.x, b.x), __hmax(a.y, b.y)}; }
inline half2 __hmin2(half2 a, half2 b) { return half2{__hmin(a.x, b.x), __hmin(a.y, b.y)}; }
inline half2 __hmax2_nan(half2 a, half2 b) {
  auto one = [](__half u, __half v) {
    if (std::isnan(float(u)) || std::isnan(float(v))) return __ushort_as_half(0x7fffu);
    return __hmax(u, v);
  };
  return half2{one(a.x, b.x), one(a.y, b.y)};
}
inline half2 __hmin2_nan(half2 a, half2 b) {
  auto one = [](__half u, __half v) {
    if (std::isnan(float(u)) || std::isnan(float(v))) return __ushort_as_half(0x7fffu);
    return __hmin(u, v);
  };
  return half2{one(a.x, b.x), one(a.y, b.y)};
}
inline half2 __habs2(half2 a) {
  return half2{__ushort_as_half(a.x.__x & 0x7fffu), __ushort_as_half(a.y.__x & 0x7fffu)};
}
"""
    (stub_root / "common" / "maca_fp16.h").write_text(fp16_header, encoding="utf-8")

    bf16_header = r"""#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include "common/__clang_maca_vector_types.h"

struct __maca_bfloat16_raw {
  uint16_t x;
};

struct __maca_bfloat162_raw {
  uint16_t x;
  uint16_t y;
};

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

struct __maca_bfloat162 {
  __maca_bfloat16 x;
  __maca_bfloat16 y;
};
using maca_bfloat162 = __maca_bfloat162;

inline __maca_bfloat16 __float2bfloat16(float f) { return __maca_bfloat16(f); }
inline uint16_t __bfloat16_as_ushort(__maca_bfloat16 b) { return b.__x; }
inline __maca_bfloat16 __ushort_as_bfloat16(uint16_t u) { return __maca_bfloat16(__maca_bfloat16_raw{u}); }
inline __maca_bfloat162 __floats2bfloat162_rn(float a, float b) {
  return __maca_bfloat162{__maca_bfloat16(a), __maca_bfloat16(b)};
}
inline __maca_bfloat162 __float22bfloat162_rn(float2 v) {
  return __floats2bfloat162_rn(v.x, v.y);
}
inline float2 __bfloat1622float2(__maca_bfloat162 v) {
  return make_float2(float(v.x), float(v.y));
}
inline __maca_bfloat16 __hmax(__maca_bfloat16 a, __maca_bfloat16 b) {
  float fa = float(a), fb = float(b);
  if (std::isnan(fa)) return b;
  if (std::isnan(fb)) return a;
  return (fa < fb) ? b : a;
}
inline __maca_bfloat16 __hmin(__maca_bfloat16 a, __maca_bfloat16 b) {
  float fa = float(a), fb = float(b);
  if (std::isnan(fa)) return b;
  if (std::isnan(fb)) return a;
  return (fb < fa) ? b : a;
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
  return __maca_bfloat162{__maca_bfloat16(std::fma(float(a.x), float(b.x), float(c.x))),
                          __maca_bfloat16(std::fma(float(a.y), float(b.y), float(c.y)))};
}
inline __maca_bfloat162 __hmax2(__maca_bfloat162 a, __maca_bfloat162 b) {
  return __maca_bfloat162{__hmax(a.x, b.x), __hmax(a.y, b.y)};
}
inline __maca_bfloat162 __hmin2(__maca_bfloat162 a, __maca_bfloat162 b) {
  return __maca_bfloat162{__hmin(a.x, b.x), __hmin(a.y, b.y)};
}
inline __maca_bfloat162 __hmax2_nan(__maca_bfloat162 a, __maca_bfloat162 b) {
  auto one = [](__maca_bfloat16 u, __maca_bfloat16 v) {
    if (std::isnan(float(u)) || std::isnan(float(v))) return __ushort_as_bfloat16(0x7fffu);
    return __hmax(u, v);
  };
  return __maca_bfloat162{one(a.x, b.x), one(a.y, b.y)};
}
inline __maca_bfloat162 __hmin2_nan(__maca_bfloat162 a, __maca_bfloat162 b) {
  auto one = [](__maca_bfloat16 u, __maca_bfloat16 v) {
    if (std::isnan(float(u)) || std::isnan(float(v))) return __ushort_as_bfloat16(0x7fffu);
    return __hmin(u, v);
  };
  return __maca_bfloat162{one(a.x, b.x), one(a.y, b.y)};
}
inline __maca_bfloat162 __habs2(__maca_bfloat162 a) {
  return __maca_bfloat162{__ushort_as_bfloat16(a.x.__x & 0x7fffu), __ushort_as_bfloat16(a.y.__x & 0x7fffu)};
}
inline __maca_bfloat16 htanh(__maca_bfloat16 x) { return __maca_bfloat16(std::tanh(float(x))); }
"""
    (stub_root / "common" / "maca_bfloat16.h").write_text(bf16_header, encoding="utf-8")

    # Note: __maca_cvt_fp8*_to_halfraw* deliberately mirrors the real MACA SDK /
    # N260 hardware E4M3 defect (decoding 0x7F/0xFF NaN as +-480.0 and adding a
    # phantom leading bit to E4M3 subnormals) so any regression that routes
    # E4M3FN through __maca_cvt_fp8*_to_halfraw* fails immediately on host CI.
    sdk_fp8 = r"""#pragma once
#include <cmath>
#include <cstdint>
#include "common/maca_fp16.h"
#include "common/maca_bfloat16.h"

#define __MACA_ALIGN__(N) __attribute__((aligned(N)))

using __maca_fp8_storage_t = uint8_t;
using __maca_fp8x2_storage_t = uint16_t;

enum __maca_saturation_t { __MACA_NOSAT = 0, __MACA_SATFINITE = 1 };
enum __maca_fp8_interpretation_t { __MACA_E4M3 = 0, __MACA_E5M2 = 1 };

inline uint8_t host_encode_e4m3fn(float f) {
  if (std::isnan(f)) return 0x7fu;
  uint8_t sign = std::signbit(f) ? 0x80u : 0u;
  float af = std::fabs(f);
  if (std::isinf(af) || af > 448.0f) return static_cast<uint8_t>(sign | 0x7eu);
  uint8_t best = 0;
  float best_err = af;
  for (int code = 0; code < 0x7f; ++code) {
    int e = (code >> 3) & 0xf;
    int m = code & 0x7;
    float val = (e == 0) ? std::ldexp(static_cast<float>(m), -9)
                         : std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
    float err = std::fabs(af - val);
    if (err < best_err || (err == best_err && ((code & 1) == 0) && ((best & 1) != 0))) {
      best_err = err;
      best = static_cast<uint8_t>(code);
    }
  }
  return static_cast<uint8_t>(sign | best);
}

inline uint8_t host_encode_e5m2(float f) {
  if (std::isnan(f)) return 0x7du;
  uint8_t sign = std::signbit(f) ? 0x80u : 0u;
  float af = std::fabs(f);
  if (std::isinf(af)) return static_cast<uint8_t>(sign | 0x7cu);
  // Max finite E5M2 is 57344.0; tie to Inf is 61440.0 (even mantissa 0 at Inf).
  if (af >= 61440.0f) return static_cast<uint8_t>(sign | 0x7cu);
  uint8_t best = 0;
  float best_err = af;
  for (int code = 0; code < 0x7c; ++code) {
    int e = (code >> 2) & 0x1f;
    int m = code & 0x3;
    float val = (e == 0) ? std::ldexp(static_cast<float>(m), -16)
                         : std::ldexp(1.0f + static_cast<float>(m) / 4.0f, e - 15);
    float err = std::fabs(af - val);
    if (err < best_err || (err == best_err && ((code & 1) == 0) && ((best & 1) != 0))) {
      best_err = err;
      best = static_cast<uint8_t>(code);
    }
  }
  return static_cast<uint8_t>(sign | best);
}

struct __maca_fp8_e4m3 {
  uint8_t __x;
  constexpr __maca_fp8_e4m3() : __x(0) {}
  explicit __maca_fp8_e4m3(float f) : __x(host_encode_e4m3fn(f)) {}
  explicit __maca_fp8_e4m3(double d) : __x(host_encode_e4m3fn(static_cast<float>(d))) {}
  explicit __maca_fp8_e4m3(__half h) : __x(host_encode_e4m3fn(float(h))) {}
  explicit __maca_fp8_e4m3(__maca_bfloat16 b) : __x(host_encode_e4m3fn(float(b))) {}
};

struct __maca_fp8_e5m2 {
  uint8_t __x;
  constexpr __maca_fp8_e5m2() : __x(0) {}
  explicit __maca_fp8_e5m2(float f) : __x(host_encode_e5m2(f)) {}
  explicit __maca_fp8_e5m2(double d) : __x(host_encode_e5m2(static_cast<float>(d))) {}
  explicit __maca_fp8_e5m2(__half h) : __x(host_encode_e5m2(float(h))) {}
  explicit __maca_fp8_e5m2(__maca_bfloat16 b) : __x(host_encode_e5m2(float(b))) {}
};

inline __half_raw __maca_cvt_fp8_to_halfraw(__maca_fp8_storage_t x,
                                            __maca_fp8_interpretation_t interp) {
  if (interp == __MACA_E4M3) {
    // Reproduces N260 hardware/SDK E4M3 defect: treats exp=0 as exp=8+0 and
    // 0x7F/0xFF as +-480.0 (0x5f80 / 0xdf80) instead of NaN!
    uint16_t sign = (x & 0x80u) ? 0x8000u : 0u;
    uint16_t exp4 = (x >> 3) & 0x0fu;
    uint16_t man3 = x & 0x07u;
    if ((x & 0x7fu) == 0) return __half_raw{sign};
    return __half_raw{static_cast<uint16_t>(sign | ((exp4 + 8u) << 10) | (man3 << 7))};
  }
  uint16_t sign = (x & 0x80u) ? 0x8000u : 0u;
  uint16_t be = static_cast<uint16_t>(x) << 8;
  uint16_t exponent = be & 0x7c00u;
  uint16_t mantissa = be & 0x0300u;
  if (exponent == 0x7c00u && mantissa != 0) mantissa |= 0x0200u;
  return __half_raw{static_cast<uint16_t>(sign | exponent | mantissa)};
}

inline half2 __maca_cvt_fp8x2_to_halfraw2(__maca_fp8x2_storage_t x,
                                          __maca_fp8_interpretation_t interp) {
  __half_raw lo = __maca_cvt_fp8_to_halfraw(static_cast<uint8_t>(x & 0xffu), interp);
  __half_raw hi = __maca_cvt_fp8_to_halfraw(static_cast<uint8_t>((x >> 8) & 0xffu), interp);
  return half2{__half(lo), __half(hi)};
}

inline __maca_fp8_storage_t __maca_cvt_bfloat16raw_to_fp8(
    __maca_bfloat16_raw r, __maca_saturation_t, __maca_fp8_interpretation_t interp) {
  float f = host_bf16_bits_to_f32(r.x);
  return (interp == __MACA_E4M3) ? host_encode_e4m3fn(f) : host_encode_e5m2(f);
}

inline __maca_fp8x2_storage_t __maca_cvt_bfloat16raw2_to_fp8x2(
    __maca_bfloat162_raw r, __maca_saturation_t sat, __maca_fp8_interpretation_t interp) {
  uint8_t lo = __maca_cvt_bfloat16raw_to_fp8(__maca_bfloat16_raw{r.x}, sat, interp);
  uint8_t hi = __maca_cvt_bfloat16raw_to_fp8(__maca_bfloat16_raw{r.y}, sat, interp);
  return static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8);
}
"""
    (stub_root / "maca_fp8.h").write_text(sdk_fp8, encoding="utf-8")

    mc_runtime = r"""#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "common/__clang_maca_vector_types.h"

using std::isnan;
using std::signbit;

#define __device__
#define __host__
#define __global__
#define __forceinline__ inline
#define __noinline__

using maca_uint64_t = uint64_t;
enum mcError_t { mcSuccess = 0 };
inline const char *mcGetErrorName(mcError_t) { return "mcSuccess"; }
inline const char *mcGetErrorString(mcError_t) { return "ok"; }
inline mcError_t mcGetLastError() { return mcSuccess; }

inline void __trap() { std::abort(); }
inline void __threadfence() {}
inline void __syncthreads() {}
inline uintptr_t __cvta_generic_to_shared(const void *p) { return reinterpret_cast<uintptr_t>(p); }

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
inline uint32_t __float_as_uint(float f) {
  uint32_t v;
  std::memcpy(&v, &f, sizeof(v));
  return v;
}
inline long long __double_as_longlong(double d) {
  long long v;
  std::memcpy(&v, &d, sizeof(v));
  return v;
}
inline double __hiloint2double(int hi, int lo) {
  uint64_t bits = (static_cast<uint64_t>(static_cast<uint32_t>(hi)) << 32) |
                  static_cast<uint64_t>(static_cast<uint32_t>(lo));
  double d;
  std::memcpy(&d, &bits, sizeof(d));
  return d;
}
inline float __fdividef(float a, float b) { return a / b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }

inline int __builtin_mxc_update_shfl(int a, int, int, int, int, bool) { return a; }

template <typename T>
inline T __shfl_sync(uint64_t, T val, int, int = 64) { return val; }
template <typename T>
inline T __shfl_xor_sync(uint64_t, T val, int, int = 64) { return val; }
template <typename T>
inline T __shfl_down_sync(uint64_t, T val, int, int = 64) { return val; }
template <typename T>
inline T __shfl_up_sync(uint64_t, T val, int, int = 64) { return val; }

template <typename T, typename U>
inline T atomicAdd(T *addr, U val) { T old = *addr; *addr = static_cast<T>(old + static_cast<T>(val)); return old; }
template <typename T>
inline T atomicMax(T *addr, T val) { T old = *addr; if (val > old) *addr = val; return old; }
template <typename T>
inline T atomicMin(T *addr, T val) { T old = *addr; if (val < old) *addr = val; return old; }
template <typename T>
inline T atomicOr(T *addr, T val) { T old = *addr; *addr = static_cast<T>(old | val); return old; }
template <typename T>
inline T atomicCAS(T *addr, T cmp, T val) { T old = *addr; if (old == cmp) *addr = val; return old; }
"""
    if define_float16_fallback:
        mc_runtime += "\n#ifndef _Float16\n#define _Float16 uint16_t\n#endif\n"
    (stub_root / "mc_runtime.h").write_text(mc_runtime, encoding="utf-8")
    (stub_root / "mcr" / "mc_runtime.h").write_text('#pragma once\n#include "mc_runtime.h"\n', encoding="utf-8")


def _compile_and_run(tmp_path: pathlib.Path, source: str, name: str) -> None:
    cxx = _find_cxx_compiler()
    if cxx is None:
        pytest.skip("C++17 host compiler (clang++/g++) is not available")

    supports_f16 = (
        _compiler_supports_flag(cxx, "-O1")
        and subprocess.run(
            [cxx, "-std=c++17", "-c", "-x", "c++", "-", "-o", "/dev/null"],
            input="_Float16 x = 0;\n",
            text=True,
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )

    stub_dir = tmp_path / "stubs"
    _write_maca_cast_stubs(stub_dir, define_float16_fallback=not supports_f16)

    src_file = tmp_path / f"{name}.cc"
    bin_file = tmp_path / name
    src_file.write_text(source, encoding="utf-8")

    # Note: `-idirafter` places stub_dir after `-I SRC_DIR` only if needed, or
    # putting `-I stub_dir` first would shadow `tl_templates/maca/maca_fp8.h`
    # only when included via `<maca_fp8.h>`! `common.h` includes `<maca_fp8.h>`
    # (the SDK header), while user code includes `"tl_templates/maca/maca_fp8.h"`.
    cmd = [
        cxx,
        "-std=c++17",
        "-O2",
        "-Wall",
        "-Wextra",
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

    run = subprocess.run([str(bin_file)], capture_output=True, text=True, check=False, timeout=60)
    assert run.returncode == 0, f"Host binary failed (rc={run.returncode}):\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"


def test_maca_fp8_e4m3_e5m2_exhaustive_and_comparison_semantics(tmp_path: pathlib.Path):
    source = r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "tl_templates/maca/maca_fp8.h"

static uint32_t f32_bits(float f) {
  uint32_t b;
  std::memcpy(&b, &f, sizeof(b));
  return b;
}

static float host_decode_e4m3fn(uint8_t b) {
  if ((b & 0x7fu) == 0x7fu) {
    return NAN;
  }
  const float sign = (b & 0x80u) ? -1.0f : 1.0f;
  const int e = (b >> 3) & 0x0f;
  const int m = b & 0x07;
  const float mag = (e == 0) ? std::ldexp(static_cast<float>(m), -9)
                             : std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
  return std::copysign(mag, sign);
}

int main() {
  // 1. Exhaustive 65,536-input FP16 -> E4M3FN & E5M2 verification against exact RNE reference
  for (uint32_t h_bits = 0; h_bits <= 0xFFFFu; ++h_bits) {
    uint16_t u16 = static_cast<uint16_t>(h_bits);
    half h = __ushort_as_half(u16);
    float f = __half2float(h);

    uint8_t got_e4 = __tl_cvt_half_to_fp8(h, __MACA_E4M3);
    uint8_t ref_e4 = host_encode_e4m3fn(f);
    if (got_e4 != ref_e4) {
      std::fprintf(stderr, "FP16->E4M3 mismatch at h=0x%04x (f=%g): got=0x%02x ref=0x%02x\n",
                   u16, f, got_e4, ref_e4);
      return 1;
    }

    uint8_t got_e5 = __tl_cvt_half_to_fp8(h, __MACA_E5M2);
    uint8_t ref_e5 = host_encode_e5m2(f);
    if ((u16 & 0x7c00u) == 0x7c00u && (u16 & 0x03ffu) != 0) {
      // NaN: any E5M2 NaN encoding (exp=31, mant!=0) is valid
      assert((got_e5 & 0x7cu) == 0x7cu && (got_e5 & 0x03u) != 0);
    } else if (got_e5 != ref_e5) {
      std::fprintf(stderr, "FP16->E5M2 mismatch at h=0x%04x (f=%g): got=0x%02x ref=0x%02x\n",
                   u16, f, got_e5, ref_e5);
      return 1;
    }
  }

  // 2. Exhaustive 256-input E4M3FN -> FP16 / BF16 / half2 / bfloat162 verification
  // (Stub __maca_cvt_fp8*_to_halfraw* reproduces the N260 hardware E4M3 NaN/subnormal defect!)
  for (int code = 0; code < 256; ++code) {
    uint8_t b = static_cast<uint8_t>(code);
    uint8_t b_hi = static_cast<uint8_t>(b ^ 0x80u);
    fp8_e4_t e4 = fp8_e4_t::bitcast(b);
    float ref_f = host_decode_e4m3fn(b);
    float ref_hi = host_decode_e4m3fn(b_hi);

    half h1 = __tl_cvt_fp8_to_half(b, __MACA_E4M3);
    half2 h2 = __tl_cvt_fp8x2_to_half2(static_cast<uint16_t>(b | (static_cast<uint16_t>(b_hi) << 8)), __MACA_E4M3);
    maca_bfloat16 bf1 = __tl_cvt_fp8_to_bfloat16(b, __MACA_E4M3);
    maca_bfloat162 bf2 = __tl_cvt_e4m3x2_to_bfloat162(static_cast<uint16_t>(b | (static_cast<uint16_t>(b_hi) << 8)));

    if ((b & 0x7fu) == 0x7fu) {
      assert(std::isnan(static_cast<float>(e4)));
      assert(std::isnan(float(h1)));
      assert(std::isnan(float(h2.x)) && std::isnan(float(h2.y)));
      assert(std::isnan(float(bf1)));
      assert(std::isnan(float(bf2.x)) && std::isnan(float(bf2.y)));
    } else {
      assert(f32_bits(static_cast<float>(e4)) == f32_bits(ref_f));
      assert(f32_bits(float(h1)) == f32_bits(ref_f));
      assert(f32_bits(float(h2.x)) == f32_bits(ref_f));
      assert(f32_bits(float(h2.y)) == f32_bits(ref_hi));
      assert(f32_bits(float(bf1)) == f32_bits(float(__float2bfloat16(ref_f))));
      assert(f32_bits(float(bf2.x)) == f32_bits(float(__float2bfloat16(ref_f))));
      assert(f32_bits(float(bf2.y)) == f32_bits(float(__float2bfloat16(ref_hi))));
    }
  }

  // 3. IEEE-754 operator== / operator!= on fp8_e4_t and fp8_e5_t
  assert(fp8_e4_t::bitcast(0x00) == fp8_e4_t::bitcast(0x80));
  assert(!(fp8_e4_t::bitcast(0x00) != fp8_e4_t::bitcast(0x80)));
  assert(!(fp8_e4_t::bitcast(0x7f) == fp8_e4_t::bitcast(0x7f)));
  assert(fp8_e4_t::bitcast(0x7f) != fp8_e4_t::bitcast(0x7f));

  assert(fp8_e5_t::bitcast(0x00) == fp8_e5_t::bitcast(0x80));
  assert(!(fp8_e5_t::bitcast(0x7e) == fp8_e5_t::bitcast(0x7e)));
  assert(fp8_e5_t::bitcast(0x7e) != fp8_e5_t::bitcast(0x7e));

  return 0;
}
"""
    _compile_and_run(tmp_path, source, "test_fp8_exhaustive")


def test_maca_e8m0_fp4_and_tf32_casts(tmp_path: pathlib.Path):
    source = r"""
#include <cassert>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "tl_templates/maca/maca_fp8.h"
#include "tl_templates/maca/maca_fp4.h"

static uint32_t f32_bits(float f) {
  uint32_t b;
  std::memcpy(&b, &f, sizeof(b));
  return b;
}

static float bits_to_f32(uint32_t b) {
  float f;
  std::memcpy(&f, &b, sizeof(f));
  return f;
}

int main() {
  // 1. E8M0 decode & encode parity with OCP / CUDA __nv_fp8_e8m0
  assert(f32_bits(__tl_cvt_e8m0_to_float(0x00)) == 0x00400000u); // 2^-127
  assert(std::isnan(__tl_cvt_e8m0_to_float(0xFF)));              // NaN
  assert(f32_bits(static_cast<float>(fp8_e8_t(1.0f))) == 0x3F800000u);
  assert(static_cast<float>(static_cast<half_t>(fp8_e8_t(0.5f))) == 0.5f);
  assert(static_cast<float>(static_cast<bfloat16_t>(fp8_e8_t(4.0f))) == 4.0f);

  // Float edge cases: 0, -0, <= 2^-127, 2^-127 + 2^-149, > 2^127, +-Inf, NaN
  assert(fp8_e8_t(0.0f).v == 0x00u);
  assert(fp8_e8_t(-0.0f).v == 0x00u);
  assert(fp8_e8_t(bits_to_f32(0x00000001u)).v == 0x00u); // 2^-149 -> 2^-127
  assert(fp8_e8_t(bits_to_f32(0x00400000u)).v == 0x00u); // 2^-127 exact -> 0x00
  assert(fp8_e8_t(bits_to_f32(0x00400001u)).v == 0x01u); // 2^-127 + 2^-149 -> 2^-126
  assert(fp8_e8_t(-3.0f).v == 0x81u);                    // |-3| -> 4.0
  assert(fp8_e8_t(1.5f * std::ldexp(1.0f, 127)).v == 0xFEu);
  assert(fp8_e8_t(INFINITY).v == 0xFEu);
  assert(fp8_e8_t(-INFINITY).v == 0xFEu);
  assert(fp8_e8_t(NAN).v == 0xFFu);
  assert(!(fp8_e8_t::bitcast(0xFF) == fp8_e8_t::bitcast(0xFF)));

  // Double -> E8M0 without premature float32 narrowing
  assert(fp8_e8_t(1.0 + std::ldexp(1.0, -25)).v == 0x80u); // 2.0, NOT 1.0!
  assert(fp8_e8_t(std::ldexp(1.0, -127) * (1.0 + std::ldexp(1.0, -30))).v == 0x01u);
  assert(fp8_e8_t(-(1.0 + std::ldexp(1.0, -40))).v == 0x80u);
  double2 d2 = make_double2(1.0 + std::ldexp(1.0, -25), std::ldexp(1.0, 200));
  uint16_t e8x2 = __tl_cvt_double2_to_e8m0x2(d2);
  assert((e8x2 & 0xFFu) == 0x80u && ((e8x2 >> 8) & 0xFFu) == 0xFEu);

  // Integer -> E8M0 without premature float32/float64 narrowing or INT_MIN UB
  assert(fp8_e8_t(0).v == 0x00u);
  assert(fp8_e8_t(static_cast<uint8_t>(2)).v == 0x80u);  // numeric 2.0, NOT raw 0x02!
  assert(fp8_e8_t((1 << 24) + 1).v == 0x98u);            // 2^25, NOT 2^24!
  assert(fp8_e8_t(-((1 << 24) + 1)).v == 0x98u);
  assert(fp8_e8_t(INT32_MIN).v == 0x9Eu);                // |-2^31| = 2^31 -> 127 + 31 = 158 (0x9E)
  assert(fp8_e8_t((1LL << 53) + 1LL).v == 0xB5u);        // 2^54 -> 127 + 54 = 181 (0xB5), NOT 2^53 (0xB4)!
  assert(fp8_e8_t(INT64_MIN).v == 0xBEu);                // |-2^63| = 2^63 -> 127 + 63 = 190 (0xBE)

  // FP8 / FP4 wrapper -> E8M0 unambiguous construction
  assert(fp8_e8_t(fp8_e4_t::bitcast(0x00)).v == 0x00u);
  assert(fp8_e8_t(fp8_e4_t(1.0f)).v == 0x7Fu);
  assert(fp8_e8_t(fp8_e4_t::bitcast(0x7F)).v == 0xFFu);
  assert(fp8_e8_t(fp8_e5_t::bitcast(0x00)).v == 0x00u);
  assert(fp8_e8_t(fp8_e5_t(1.0f)).v == 0x7Fu);
  assert(fp8_e8_t(fp8_e5_t::bitcast(0x7E)).v == 0xFFu);
  assert(fp8_e8_t(fp4_e2_t(1.0f)).v == 0x7Fu);

  // 2. FP4 E2M1 parity with CUDA / ROCm
  assert(f32_bits(static_cast<float>(fp4_e2_t::from_bits(0x8u))) == 0x80000000u); // -0.0f
  assert(fp4_e2_t(NAN).__x == 0x7u && static_cast<float>(fp4_e2_t(NAN)) == 6.0f);
  assert(fp4_e2_t(-NAN).__x == 0x7u && static_cast<float>(fp4_e2_t(-NAN)) == 6.0f);
  assert(static_cast<float>(fp4_e2_t(2)) == 2.0f);
  assert(static_cast<float>(fp4_e2_t(static_cast<uint8_t>(2))) == 2.0f);
  assert(static_cast<float>(fp4_e2_t(static_cast<int64_t>(-3))) == -3.0f);
  assert(static_cast<float>(static_cast<bfloat16_t>(fp4_e2_t(1.5f))) == 1.5f);
  assert(static_cast<float>(static_cast<half_t>(fp4_e2_t(-4.0f))) == -4.0f);
  fp4_e2_2_t p2 = make_fp4_e2_2_t(fp4_e2_t(1.5f), fp4_e2_t(-0.0f));
  assert(static_cast<float>(p2.x()) == 1.5f);
  assert(f32_bits(static_cast<float>(p2.y())) == 0x80000000u);

  // 3. TF32 RNE (`tl::__tl_cvt_f32_to_tf32_rn<false/true>`)
  const uint32_t in_bits[16] = {
      0x3F801000u, 0x3F803000u, 0xBF801000u, 0xBF803000u,
      0x3F800FFFu, 0x3F801001u, 0x00000000u, 0x80000000u,
      0x7F7FFFFFu, 0xFF7FFFFFu, 0x7F800000u, 0xFF800000u,
      0x3F800000u, 0xBF800000u, 0x7F7FE000u, 0xFF7FE000u,
  };
  for (int sat = 0; sat < 2; ++sat) {
    uint32_t largest = sat ? 0x7F7FE000u : 0x7F800000u;
    const uint32_t exp_bits[16] = {
        0x3F800000u, 0x3F804000u, 0xBF800000u, 0xBF804000u,
        0x3F800000u, 0x3F802000u, 0x00000000u, 0x80000000u,
        largest, largest | 0x80000000u, largest, largest | 0x80000000u,
        0x3F800000u, 0xBF800000u, 0x7F7FE000u, 0xFF7FE000u,
    };
    for (int i = 0; i < 16; ++i) {
      float res = sat ? tl::__tl_cvt_f32_to_tf32_rn<true>(bits_to_f32(in_bits[i]))
                      : tl::__tl_cvt_f32_to_tf32_rn<false>(bits_to_f32(in_bits[i]));
      assert(f32_bits(res) == exp_bits[i]);
    }
  }
  assert(std::isnan(tl::__tl_cvt_f32_to_tf32_rn<false>(NAN)));
  assert(std::isnan(tl::__tl_cvt_f32_to_tf32_rn<true>(NAN)));

  return 0;
}
"""
    _compile_and_run(tmp_path, source, "test_e8m0_fp4_tf32")
