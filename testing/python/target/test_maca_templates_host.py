"""Host C++17 regression tests for MACA wave64 template headers.

Compiles the real headers under ``src/tl_templates/maca/`` (``intrin.h``,
``scan.h``, ``reduce.h``) on the host using thin MACA SDK stubs and a
multi-threaded 64-lane wave64 shuffle simulator so wave64 bugs can be
verified deterministically without MACA GPU hardware.
"""

from __future__ import annotations

import functools
import pathlib
import shutil
import subprocess
import tempfile

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"


def _find_cxx_compiler() -> str | None:
    for candidate in ("clang++", "g++"):
        path = shutil.which(candidate)
        if path:
            return path
    return None


@functools.lru_cache(maxsize=4)
def _compiler_supports_float16(cxx: str) -> bool:
    with tempfile.TemporaryDirectory() as td:
        src = pathlib.Path(td) / "probe_f16.cc"
        obj = pathlib.Path(td) / "probe_f16.o"
        src.write_text("using f16 = _Float16;\nint main() { return 0; }\n", encoding="utf-8")
        proc = subprocess.run([cxx, "-std=c++17", "-c", str(src), "-o", str(obj)], capture_output=True, check=False)
        return proc.returncode == 0


@functools.lru_cache(maxsize=4)
def _compiler_supports_ubsan(cxx: str) -> bool:
    with tempfile.TemporaryDirectory() as td:
        src = pathlib.Path(td) / "probe_ubsan.cc"
        exe = pathlib.Path(td) / "probe_ubsan"
        src.write_text("int main() { return 0; }\n", encoding="utf-8")
        proc = subprocess.run(
            [cxx, "-std=c++17", "-fsanitize=undefined", "-fno-sanitize-recover=all", str(src), "-o", str(exe)],
            capture_output=True,
            check=False,
        )
        return proc.returncode == 0


@functools.lru_cache(maxsize=4)
def _div_by_zero_werror_flag(cxx: str) -> str | None:
    """Return the compiler-specific -Werror flag for division-by-zero (Clang vs GCC)."""
    with tempfile.TemporaryDirectory() as td:
        src = pathlib.Path(td) / "probe_div0.cc"
        obj = pathlib.Path(td) / "probe_div0.o"
        src.write_text("int main() { return 0; }\n", encoding="utf-8")
        for flag in ("-Werror=division-by-zero", "-Werror=div-by-zero"):
            proc = subprocess.run(
                [cxx, "-std=c++17", flag, "-c", str(src), "-o", str(obj)],
                capture_output=True,
                check=False,
            )
            if proc.returncode == 0:
                return flag
    return None


def _write_maca_sdk_stubs(stub_root: pathlib.Path, define_float16_fallback: bool = False) -> None:
    """Create thin host stubs for MACA SDK headers included by common.h."""
    (stub_root / "common").mkdir(parents=True, exist_ok=True)
    (stub_root / "mcr").mkdir(parents=True, exist_ok=True)
    (stub_root / "linux").mkdir(parents=True, exist_ok=True)

    (stub_root / "linux" / "limits.h").write_text("#pragma once\n#include <climits>\n", encoding="utf-8")

    (stub_root / "common" / "__clang_maca_vector_types.h").write_text(
        """#pragma once
#include <cstdint>

using maca_uint64_t = uint64_t;

struct short2 { short x, y; };
struct ushort2 { unsigned short x, y; };
struct char2 { signed char x, y; };
struct uchar2 { unsigned char x, y; };
struct uint1 { unsigned int x; };
struct uint2 { unsigned int x, y; };
struct uint4 { unsigned int x, y, z, w; };
struct int2 { int x, y; };
struct int4 { int x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct longlong2 { long long x, y; };
struct ulonglong2 { unsigned long long x, y; };
struct longlong4 { long long x, y, z, w; };
struct ulonglong4 { unsigned long long x, y, z, w; };

inline short2 make_short2(short x, short y) { return {x, y}; }
inline ushort2 make_ushort2(unsigned short x, unsigned short y) { return {x, y}; }
inline char2 make_char2(signed char x, signed char y) { return {x, y}; }
inline uchar2 make_uchar2(unsigned char x, unsigned char y) { return {x, y}; }
inline uint2 make_uint2(unsigned int x, unsigned int y) { return {x, y}; }
inline uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w) { return {x, y, z, w}; }
inline int2 make_int2(int x, int y) { return {x, y}; }
inline int4 make_int4(int x, int y, int z, int w) { return {x, y, z, w}; }
inline float2 make_float2(float x, float y) { return {x, y}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
""",
        encoding="utf-8",
    )

    (stub_root / "maca_fp8.h").write_text(
        """#pragma once
struct __maca_fp8_e4m3 {
  unsigned char __x = 0;
  __maca_fp8_e4m3() = default;
  explicit __maca_fp8_e4m3(float) : __x(0) {}
};
struct __maca_fp8_e5m2 {
  unsigned char __x = 0;
  __maca_fp8_e5m2() = default;
  explicit __maca_fp8_e5m2(float) : __x(0) {}
};
""",
        encoding="utf-8",
    )

    (stub_root / "common" / "maca_fp16.h").write_text(
        """#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

struct __half {
  uint16_t raw = 0;
  __half() = default;
  explicit __half(float f) { raw = from_float(f); }
  explicit __half(double d) { raw = from_float(static_cast<float>(d)); }
  explicit __half(int v) { raw = from_float(static_cast<float>(v)); }
  operator float() const { return to_float(raw); }

  static uint16_t from_float(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = bits & 0x7fffffu;
    if (((bits >> 23) & 0xffu) == 0xffu) {
      if (mant != 0) return static_cast<uint16_t>(sign | 0x7e00u | (mant >> 13));
      return static_cast<uint16_t>(sign | 0x7c00u);
    }
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
  }

  static float to_float(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
      if (mant == 0) {
        bits = sign;
      } else {
        float v = std::ldexp(static_cast<float>(mant), -24);
        return sign ? -v : v;
      }
    } else if (exp == 31) {
      bits = sign | 0x7f800000u | (mant << 13);
    } else {
      bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
  }
};

using half = __half;

struct __half2 {
  __half x;
  __half y;
};
using half2 = __half2;

inline bool operator<(const __half &a, const __half &b) { return float(a) < float(b); }
inline bool operator>(const __half &a, const __half &b) { return float(a) > float(b); }
inline __half operator+(const __half &a, const __half &b) { return __half(float(a) + float(b)); }
inline __half operator-(const __half &a) {
  __half r = a;
  r.raw ^= 0x8000u;
  return r;
}

inline unsigned short __half_as_ushort(__half h) { return h.raw; }
inline __half __ushort_as_half(unsigned short u) {
  __half h;
  h.raw = u;
  return h;
}
inline __half __float2half(float f) { return __half(f); }
inline half2 __floats2half2_rn(float a, float b) { return {__half(a), __half(b)}; }
inline __half __hmax(__half a, __half b) { return __half(std::fmax(float(a), float(b))); }
inline __half __hmin(__half a, __half b) { return __half(std::fmin(float(a), float(b))); }
inline __half __hmax_nan(__half a, __half b) {
  float fa = float(a), fb = float(b);
  if (std::isnan(fa)) return a;
  if (std::isnan(fb)) return b;
  return fa >= fb ? a : b;
}
inline __half __hmin_nan(__half a, __half b) {
  float fa = float(a), fb = float(b);
  if (std::isnan(fa)) return a;
  if (std::isnan(fb)) return b;
  return fa <= fb ? a : b;
}
inline half2 __hadd2(half2 a, half2 b) { return {__half(float(a.x) + float(b.x)), __half(float(a.y) + float(b.y))}; }
inline half2 __hsub2(half2 a, half2 b) { return {__half(float(a.x) - float(b.x)), __half(float(a.y) - float(b.y))}; }
inline half2 __hmul2(half2 a, half2 b) { return {__half(float(a.x) * float(b.x)), __half(float(a.y) * float(b.y))}; }
inline half2 __hfma2(half2 a, half2 b, half2 c) {
  return {__half(float(a.x) * float(b.x) + float(c.x)), __half(float(a.y) * float(b.y) + float(c.y))};
}
inline half2 __hmax2(half2 a, half2 b) { return {__hmax(a.x, b.x), __hmax(a.y, b.y)}; }
inline half2 __hmin2(half2 a, half2 b) { return {__hmin(a.x, b.x), __hmin(a.y, b.y)}; }
inline half2 __hmax2_nan(half2 a, half2 b) { return {__hmax_nan(a.x, b.x), __hmax_nan(a.y, b.y)}; }
inline half2 __hmin2_nan(half2 a, half2 b) { return {__hmin_nan(a.x, b.x), __hmin_nan(a.y, b.y)}; }
inline half2 __habs2(half2 a) {
  half2 r = a;
  r.x.raw &= 0x7fffu;
  r.y.raw &= 0x7fffu;
  return r;
}
""",
        encoding="utf-8",
    )

    (stub_root / "common" / "maca_bfloat16.h").write_text(
        """#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

struct __maca_bfloat16_raw { uint16_t x; };

struct maca_bfloat16 {
  uint16_t raw = 0;
  maca_bfloat16() = default;
  explicit maca_bfloat16(__maca_bfloat16_raw r) : raw(r.x) {}
  explicit maca_bfloat16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    raw = static_cast<uint16_t>(bits >> 16);
  }
  explicit maca_bfloat16(double d) : maca_bfloat16(static_cast<float>(d)) {}
  explicit maca_bfloat16(int v) : maca_bfloat16(static_cast<float>(v)) {}
  operator float() const {
    uint32_t bits = static_cast<uint32_t>(raw) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
  }
};

struct __maca_bfloat162 {
  maca_bfloat16 x;
  maca_bfloat16 y;
};
using maca_bfloat162 = __maca_bfloat162;

inline bool operator<(const maca_bfloat16 &a, const maca_bfloat16 &b) { return float(a) < float(b); }
inline bool operator>(const maca_bfloat16 &a, const maca_bfloat16 &b) { return float(a) > float(b); }
inline maca_bfloat16 operator+(const maca_bfloat16 &a, const maca_bfloat16 &b) {
  return maca_bfloat16(float(a) + float(b));
}
inline maca_bfloat16 operator-(const maca_bfloat16 &a) {
  maca_bfloat16 r = a;
  r.raw ^= 0x8000u;
  return r;
}

inline unsigned short __bfloat16_as_ushort(maca_bfloat16 b) { return b.raw; }
inline maca_bfloat16 __ushort_as_bfloat16(unsigned short u) {
  return maca_bfloat16(__maca_bfloat16_raw{u});
}
inline maca_bfloat16 __float2bfloat16(float f) { return maca_bfloat16(f); }
inline maca_bfloat162 __floats2bfloat162_rn(float a, float b) { return {maca_bfloat16(a), maca_bfloat16(b)}; }
inline maca_bfloat16 __hmax(maca_bfloat16 a, maca_bfloat16 b) { return maca_bfloat16(std::fmax(float(a), float(b))); }
inline maca_bfloat16 __hmin(maca_bfloat16 a, maca_bfloat16 b) { return maca_bfloat16(std::fmin(float(a), float(b))); }
inline maca_bfloat16 __hmax_nan(maca_bfloat16 a, maca_bfloat16 b) {
  float fa = float(a), fb = float(b);
  if (std::isnan(fa)) return a;
  if (std::isnan(fb)) return b;
  return fa >= fb ? a : b;
}
inline maca_bfloat16 __hmin_nan(maca_bfloat16 a, maca_bfloat16 b) {
  float fa = float(a), fb = float(b);
  if (std::isnan(fa)) return a;
  if (std::isnan(fb)) return b;
  return fa <= fb ? a : b;
}
inline maca_bfloat162 __hadd2(maca_bfloat162 a, maca_bfloat162 b) {
  return {maca_bfloat16(float(a.x) + float(b.x)), maca_bfloat16(float(a.y) + float(b.y))};
}
inline maca_bfloat162 __hsub2(maca_bfloat162 a, maca_bfloat162 b) {
  return {maca_bfloat16(float(a.x) - float(b.x)), maca_bfloat16(float(a.y) - float(b.y))};
}
inline maca_bfloat162 __hmul2(maca_bfloat162 a, maca_bfloat162 b) {
  return {maca_bfloat16(float(a.x) * float(b.x)), maca_bfloat16(float(a.y) * float(b.y))};
}
inline maca_bfloat162 __hfma2(maca_bfloat162 a, maca_bfloat162 b, maca_bfloat162 c) {
  return {maca_bfloat16(float(a.x) * float(b.x) + float(c.x)),
          maca_bfloat16(float(a.y) * float(b.y) + float(c.y))};
}
inline maca_bfloat162 __hmax2(maca_bfloat162 a, maca_bfloat162 b) { return {__hmax(a.x, b.x), __hmax(a.y, b.y)}; }
inline maca_bfloat162 __hmin2(maca_bfloat162 a, maca_bfloat162 b) { return {__hmin(a.x, b.x), __hmin(a.y, b.y)}; }
inline maca_bfloat162 __hmax2_nan(maca_bfloat162 a, maca_bfloat162 b) {
  return {__hmax_nan(a.x, b.x), __hmax_nan(a.y, b.y)};
}
inline maca_bfloat162 __hmin2_nan(maca_bfloat162 a, maca_bfloat162 b) {
  return {__hmin_nan(a.x, b.x), __hmin_nan(a.y, b.y)};
}
inline maca_bfloat162 __habs2(maca_bfloat162 a) {
  maca_bfloat162 r = a;
  r.x.raw &= 0x7fffu;
  r.y.raw &= 0x7fffu;
  return r;
}
""",
        encoding="utf-8",
    )

    mc_runtime = """#pragma once
#include <atomic>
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

#define __device__
#define __host__
#define __forceinline__ inline
#define __noinline__
#define __MACA_ARCH__ 1000

using mcError_t = int;
constexpr mcError_t mcSuccess = 0;
inline const char *mcGetErrorName(mcError_t) { return "mcSuccess"; }
inline const char *mcGetErrorString(mcError_t) { return "ok"; }
inline mcError_t mcGetLastError() { return mcSuccess; }

inline void __trap() { std::abort(); }
inline float __int_as_float(int x) {
  float f = 0.0f;
  std::memcpy(&f, &x, sizeof(f));
  return f;
}
inline int __float_as_int(float f) {
  int x = 0;
  std::memcpy(&x, &f, sizeof(x));
  return x;
}
inline double __hiloint2double(int hi, int lo) {
  uint64_t u = (static_cast<uint64_t>(static_cast<uint32_t>(hi)) << 32) |
               static_cast<uint32_t>(lo);
  double d = 0.0;
  std::memcpy(&d, &u, sizeof(d));
  return d;
}
inline float __fdividef(float a, float b) { return a / b; }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fmaf_rn(float a, float b, float c) { return a * b + c; }
inline uintptr_t __cvta_generic_to_shared(const void *p) { return reinterpret_cast<uintptr_t>(p); }

template <typename T, typename U> inline T atomicAdd(T *addr, U val) {
  T old = *addr;
  *addr = static_cast<T>(old + static_cast<T>(val));
  return old;
}
template <typename T> inline T atomicCAS(T *addr, T cmp, T val) {
  T old = *addr;
  if (old == cmp) *addr = val;
  return old;
}
template <typename T> inline T atomicMax(T *addr, T val) {
  T old = *addr;
  if (val > old) *addr = val;
  return old;
}
template <typename T> inline T atomicMin(T *addr, T val) {
  T old = *addr;
  if (val < old) *addr = val;
  return old;
}
template <typename T> inline T atomicOr(T *addr, T val) {
  T old = *addr;
  *addr = static_cast<T>(old | val);
  return old;
}

struct dim3 {
  unsigned int x = 1, y = 1, z = 1;
};

struct HostBarrier {
  std::mutex mu;
  std::condition_variable cv;
  int total = 0;
  int arrived = 0;
  int epoch = 0;

  void reset(int n) {
    total = n;
    arrived = 0;
    epoch = 0;
  }

  void wait() {
    std::unique_lock<std::mutex> lock(mu);
    int my_epoch = epoch;
    if (++arrived == total) {
      arrived = 0;
      ++epoch;
      cv.notify_all();
    } else {
      cv.wait(lock, [&] { return epoch != my_epoch; });
    }
  }
};

struct SubWarpState {
  HostBarrier bar;
  uint64_t slots[64]{};
  uint64_t active_mask = 0;
  int active_count = 0;
  std::atomic<int> mask_mismatch_count{0};
  std::atomic<int> inactive_lane_read_count{0};
  std::atomic<uint64_t> last_mask{0};
};

struct Wave64Runtime {
  dim3 bdim{1, 1, 1};
  int total_threads = 1;
  HostBarrier cta_bar;
  // Indexed by hardware warp id (linear_tid / 64).
  std::vector<SubWarpState *> warps;
  // Sub-warp barrier keyed by (warp_id, width_idx, sub_id) so partial-warp
  // returns (e.g. threads==64, SEG==32, H==1 where lanes 32..63 return early)
  // never deadlock.
  std::vector<SubWarpState *> sub32;

  ~Wave64Runtime() {
    for (auto *w : warps) delete w;
    for (auto *s : sub32) delete s;
  }
};

inline Wave64Runtime *g_rt = nullptr;
inline thread_local dim3 threadIdx{0, 0, 0};
inline thread_local dim3 blockDim{1, 1, 1};

inline void __syncthreads() { g_rt->cta_bar.wait(); }

inline int host_linear_tid() {
  return static_cast<int>(threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z));
}

inline SubWarpState &host_group_state(int width, int &local_lane, int &group_size) {
  int tid = host_linear_tid();
  int warp_id = tid / 64;
  int lane64 = tid % 64;
  if (width == 32) {
    int half_id = lane64 / 32;
    local_lane = lane64 % 32;
    group_size = 32;
    return *g_rt->sub32[static_cast<size_t>(warp_id * 2 + half_id)];
  }
  if (width != 64) {
    std::fprintf(stderr, "Unsupported host wave64 shuffle width=%d\\n", width);
    std::abort();
  }
  local_lane = lane64;
  group_size = 64;
  return *g_rt->warps[static_cast<size_t>(warp_id)];
}

template <typename T>
inline T host_shfl_exchange(uint64_t mask, T val, int src_local_lane, int width) {
  int local_lane = 0;
  int group_size = 64;
  SubWarpState &st = host_group_state(width, local_lane, group_size);
  st.last_mask.store(mask);
  if (mask != st.active_mask) {
    st.mask_mismatch_count.fetch_add(1);
  }
  uint64_t bits = 0;
  static_assert(sizeof(T) <= sizeof(uint64_t));
  std::memcpy(&bits, &val, sizeof(T));
  st.slots[local_lane] = bits;
  st.bar.wait();
  uint64_t out_bits = bits;
  if (src_local_lane < 0 || src_local_lane >= st.active_count) {
    st.inactive_lane_read_count.fetch_add(1);
    out_bits = 0xdeadbeefULL;
  } else {
    out_bits = st.slots[src_local_lane];
  }
  st.bar.wait();
  T out{};
  std::memcpy(&out, &out_bits, sizeof(T));
  return out;
}

template <typename T>
inline T __shfl_sync(uint64_t mask, T val, int srcLane, int width = 64) {
  int src_local = ((srcLane % width) + width) % width;
  return host_shfl_exchange(mask, val, src_local, width);
}

template <typename T>
inline T __shfl_up_sync(uint64_t mask, T val, unsigned int delta, int width = 64) {
  int local_lane = host_linear_tid() % width;
  int src_local = (local_lane >= static_cast<int>(delta)) ? (local_lane - static_cast<int>(delta)) : local_lane;
  return host_shfl_exchange(mask, val, src_local, width);
}

template <typename T>
inline T __shfl_down_sync(uint64_t mask, T val, unsigned int delta, int width = 64) {
  int local_lane = host_linear_tid() % width;
  int src_local = (local_lane + static_cast<int>(delta) < width) ? (local_lane + static_cast<int>(delta)) : local_lane;
  return host_shfl_exchange(mask, val, src_local, width);
}

template <typename T>
inline T __shfl_xor_sync(uint64_t mask, T val, int laneMask, int width = 64) {
  int local_lane = host_linear_tid() % width;
  int src_local = local_lane ^ laneMask;
  return host_shfl_exchange(mask, val, src_local, width);
}

inline int __builtin_mxc_update_shfl(int old_val, int src_val, int ctrl, int row_mask, int bank_mask, bool) {
  (void)row_mask;
  int lane = host_linear_tid() % 64;
  int src_lane = lane;
  if (ctrl == 0x0b1) {
    src_lane = lane ^ 1;
  } else if (ctrl == 0x04e) {
    src_lane = lane ^ 2;
  } else if (ctrl == 0x104) {
    src_lane = ((lane % 16) < 12) ? (lane + 4) : lane;
  } else if (ctrl == 0x114) {
    src_lane = ((lane % 16) >= 4) ? (lane - 4) : lane;
  } else if (ctrl == 0x128) {
    src_lane = (lane & ~15) | ((lane + 8) & 15);
  }
  int exchanged = host_shfl_exchange(UINT64_MAX, src_val, src_lane, 64);
  int bank = (lane % 16) / 4;
  if ((bank_mask & (1 << bank)) == 0) {
    return old_val;
  }
  return exchanged;
}

template <typename Fn>
inline void launch_block(dim3 bdim, Fn fn, int *mask_mismatches = nullptr, int *inactive_reads = nullptr) {
  Wave64Runtime rt;
  rt.bdim = bdim;
  rt.total_threads = static_cast<int>(bdim.x * bdim.y * bdim.z);
  rt.cta_bar.reset(rt.total_threads);
  int num_warps = (rt.total_threads + 63) / 64;
  rt.warps.resize(static_cast<size_t>(num_warps));
  rt.sub32.resize(static_cast<size_t>(num_warps * 2));
  for (int w = 0; w < num_warps; ++w) {
    int rem = rt.total_threads - w * 64;
    int cnt = rem >= 64 ? 64 : rem;
    auto *ws = new SubWarpState();
    ws->active_count = cnt;
    ws->active_mask = (cnt == 64) ? UINT64_MAX : ((1ULL << cnt) - 1ULL);
    ws->bar.reset(cnt);
    rt.warps[static_cast<size_t>(w)] = ws;

    for (int h = 0; h < 2; ++h) {
      int srem = cnt - h * 32;
      int scnt = srem <= 0 ? 0 : (srem >= 32 ? 32 : srem);
      auto *ss = new SubWarpState();
      ss->active_count = scnt;
      ss->active_mask = (scnt == 0) ? 0ULL : (((1ULL << scnt) - 1ULL) << (h * 32));
      ss->bar.reset(scnt > 0 ? scnt : 1);
      rt.sub32[static_cast<size_t>(w * 2 + h)] = ss;
    }
  }
  g_rt = &rt;
  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(rt.total_threads));
  for (unsigned int z = 0; z < bdim.z; ++z) {
    for (unsigned int y = 0; y < bdim.y; ++y) {
      for (unsigned int x = 0; x < bdim.x; ++x) {
        threads.emplace_back([&, x, y, z]() {
          threadIdx = dim3{x, y, z};
          blockDim = bdim;
          fn();
        });
      }
    }
  }
  for (auto &t : threads) t.join();
  int mm = 0;
  int ir = 0;
  for (auto *w : rt.warps) {
    mm += w->mask_mismatch_count.load();
    ir += w->inactive_lane_read_count.load();
  }
  for (auto *s : rt.sub32) {
    mm += s->mask_mismatch_count.load();
    ir += s->inactive_lane_read_count.load();
  }
  if (mask_mismatches) *mask_mismatches = mm;
  if (inactive_reads) *inactive_reads = ir;
  g_rt = nullptr;
}
"""
    if define_float16_fallback:
        mc_runtime += "\n#ifndef _Float16\n#define _Float16 uint16_t\n#endif\n"
    (stub_root / "mc_runtime.h").write_text(mc_runtime, encoding="utf-8")
    (stub_root / "mcr" / "mc_runtime.h").write_text('#pragma once\n#include "mc_runtime.h"\n', encoding="utf-8")


def _compile_and_run(tmp_path: pathlib.Path, source: str, name: str) -> subprocess.CompletedProcess[str]:
    cxx = _find_cxx_compiler()
    if cxx is None:
        pytest.skip("C++17 host compiler (clang++/g++) is not available")

    stub_dir = tmp_path / "stubs"
    _write_maca_sdk_stubs(stub_dir, define_float16_fallback=not _compiler_supports_float16(cxx))

    src_file = tmp_path / f"{name}.cc"
    bin_file = tmp_path / name
    src_file.write_text(source, encoding="utf-8")

    cmd = [
        cxx,
        "-std=c++17",
        "-O1",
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
    div0_flag = _div_by_zero_werror_flag(cxx)
    if div0_flag:
        cmd.append(div0_flag)
    if _compiler_supports_ubsan(cxx):
        cmd.extend(["-fsanitize=undefined", "-fno-sanitize-recover=all"])

    build = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert build.returncode == 0, f"Host compilation failed:\nSTDOUT:\n{build.stdout}\nSTDERR:\n{build.stderr}"

    run = subprocess.run([str(bin_file)], capture_output=True, text=True, check=False, timeout=30)
    assert run.returncode == 0, f"Host binary failed (rc={run.returncode}):\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
    return run


def test_maca_intrin_wave64_election_and_canonical_warp(tmp_path: pathlib.Path):
    source = r"""
#include <cassert>
#include <cstdio>
#include <vector>
#include "tl_templates/maca/intrin.h"

int main() {
  // 1. canonical_warp_idx_sync must use full 64-bit wave mask and linear tid
  {
    int mm = 0, ir = 0;
    std::vector<int> warps(256, -1);
    launch_block(dim3{16, 4, 4}, [&]() {
      int tid = host_linear_tid();
      warps[static_cast<size_t>(tid)] = tl::canonical_warp_idx_sync();
    }, &mm, &ir);
    assert(mm == 0);
    assert(ir == 0);
    for (int tid = 0; tid < 256; ++tid) {
      assert(warps[static_cast<size_t>(tid)] == tid / 64);
    }
  }

  // 2. tl_shuffle_elect<0> elects only thread 0 in a 256-thread block (incl. 2D/3D)
  {
    int mm = 0, ir = 0;
    std::vector<int> elected(256, 0);
    launch_block(dim3{32, 8, 1}, [&]() {
      elected[static_cast<size_t>(host_linear_tid())] = tl::tl_shuffle_elect<0>() ? 1 : 0;
    }, &mm, &ir);
    assert(mm == 0 && ir == 0);
    for (int tid = 0; tid < 256; ++tid) {
      assert(elected[static_cast<size_t>(tid)] == (tid == 0 ? 1 : 0));
    }
  }

  // 3. tl_shuffle_elect<32> must not divide by zero and must preserve 32-thread groups ({0, 32, 64, 96})
  {
    int mm = 0, ir = 0;
    std::vector<int> elected(128, 0);
    launch_block(dim3{128, 1, 1}, [&]() {
      elected[static_cast<size_t>(host_linear_tid())] = tl::tl_shuffle_elect<32>() ? 1 : 0;
    }, &mm, &ir);
    assert(mm == 0 && ir == 0);
    for (int tid = 0; tid < 128; ++tid) {
      assert(elected[static_cast<size_t>(tid)] == (tid % 32 == 0 ? 1 : 0));
    }
  }

  // 3b. tl_shuffle_elect<16> preserves 16-thread sub-wave groups in a 2D block
  {
    int mm = 0, ir = 0;
    std::vector<int> elected(64, 0);
    launch_block(dim3{8, 8, 1}, [&]() {
      elected[static_cast<size_t>(host_linear_tid())] = tl::tl_shuffle_elect<16>() ? 1 : 0;
    }, &mm, &ir);
    assert(mm == 0 && ir == 0);
    for (int tid = 0; tid < 64; ++tid) {
      assert(elected[static_cast<size_t>(tid)] == (tid % 16 == 0 ? 1 : 0));
    }
  }

  // 4. tl_shuffle_elect<64> elects lane 0 of every wave64
  {
    int mm = 0, ir = 0;
    std::vector<int> elected(256, 0);
    launch_block(dim3{64, 4, 1}, [&]() {
      elected[static_cast<size_t>(host_linear_tid())] = tl::tl_shuffle_elect<64>() ? 1 : 0;
    }, &mm, &ir);
    assert(mm == 0 && ir == 0);
    for (int tid = 0; tid < 256; ++tid) {
      assert(elected[static_cast<size_t>(tid)] == (tid % 64 == 0 ? 1 : 0));
    }
  }

  // 5. tl_shuffle_elect<128> in 256-thread CTA must elect {0, 128} (NOT {0, 64})
  {
    int mm = 0, ir = 0;
    std::vector<int> elected(256, 0);
    launch_block(dim3{256, 1, 1}, [&]() {
      elected[static_cast<size_t>(host_linear_tid())] = tl::tl_shuffle_elect<128>() ? 1 : 0;
    }, &mm, &ir);
    assert(mm == 0 && ir == 0);
    for (int tid = 0; tid < 256; ++tid) {
      int expected = (tid == 0 || tid == 128) ? 1 : 0;
      if (elected[static_cast<size_t>(tid)] != expected) {
        std::fprintf(stderr, "elect<128> mismatch at tid=%d: got=%d expected=%d\n",
                     tid, elected[static_cast<size_t>(tid)], expected);
        return 1;
      }
    }
  }

  // 6. tl_shuffle_elect<256> in 256-thread CTA must elect ONLY {0} (NOT {0,64,128,192})
  {
    int mm = 0, ir = 0;
    std::vector<int> elected(256, 0);
    launch_block(dim3{256, 1, 1}, [&]() {
      elected[static_cast<size_t>(host_linear_tid())] = tl::tl_shuffle_elect<256>() ? 1 : 0;
    }, &mm, &ir);
    assert(mm == 0 && ir == 0);
    for (int tid = 0; tid < 256; ++tid) {
      int expected = (tid == 0) ? 1 : 0;
      if (elected[static_cast<size_t>(tid)] != expected) {
        std::fprintf(stderr, "elect<256> mismatch at tid=%d: got=%d expected=%d\n",
                     tid, elected[static_cast<size_t>(tid)], expected);
        return 1;
      }
    }
  }

  return 0;
}
"""
    _compile_and_run(tmp_path, source, "test_maca_intrin")


def test_maca_scan_32_threads_subwarp_and_thread_offset(tmp_path: pathlib.Path):
    source = r"""
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <vector>
#include "tl_templates/maca/scan.h"

int main() {
  // 1. CumSum1D<32> forward & reverse with N=100 (> 32, multi-segment)
  for (bool rev : {false, true}) {
    const int N = 100;
    std::vector<int> src(N), dst(N, -999);
    for (int i = 0; i < N; ++i) src[i] = (i % 7) + 1;
    int mm = 0, ir = 0;
    launch_block(dim3{32, 1, 1}, [&]() {
      if (rev) {
        tl::CumSum1D<32, true>::run(src.data(), dst.data(), N);
      } else {
        tl::CumSum1D<32, false>::run(src.data(), dst.data(), N);
      }
    }, &mm, &ir);
    assert(mm == 0);
    assert(ir == 0);
    int acc = 0;
    if (!rev) {
      for (int i = 0; i < N; ++i) {
        acc += src[i];
        assert(dst[i] == acc);
      }
    } else {
      for (int i = N - 1; i >= 0; --i) {
        acc += src[i];
        assert(dst[i] == acc);
      }
    }
  }

  // 2. CumSum2D<32, Axis=1> and CumMax2D<32, Axis=0> (previously TILE = 32/64 = 0 div-by-zero!)
  {
    const int H = 3, W = 70;
    std::vector<int> src(H * W), dst(H * W, -999);
    for (int r = 0; r < H; ++r)
      for (int c = 0; c < W; ++c)
        src[r * W + c] = (r + 1) * 10 + (c % 5);
    int mm = 0, ir = 0;
    launch_block(dim3{32, 1, 1}, [&]() {
      tl::CumSum2D<32, 1, false>::run(src.data(), dst.data(), H, W, W, W);
    }, &mm, &ir);
    assert(mm == 0 && ir == 0);
    for (int r = 0; r < H; ++r) {
      int acc = 0;
      for (int c = 0; c < W; ++c) {
        acc += src[r * W + c];
        assert(dst[r * W + c] == acc);
      }
    }
  }
  {
    const int H = 40, W = 3;
    std::vector<int> src(H * W), dst(H * W, -999);
    for (int r = 0; r < H; ++r)
      for (int c = 0; c < W; ++c)
        src[r * W + c] = ((r * 13 + c * 7) % 29) - 10;
    int mm = 0, ir = 0;
    launch_block(dim3{32, 1, 1}, [&]() {
      tl::CumMax2D<32, 0, true>::run(src.data(), dst.data(), H, W, W, W);
    }, &mm, &ir);
    assert(mm == 0 && ir == 0);
    for (int c = 0; c < W; ++c) {
      int acc = -1000000;
      for (int r = H - 1; r >= 0; --r) {
        acc = std::max(acc, src[r * W + c]);
        assert(dst[r * W + c] == acc);
      }
    }
  }

  // 3. Explicit SEG=32 inside a 64-lane wave64: lanes 0..31 and 32..63 must NOT cross-talk!
  for (bool rev : {false, true}) {
    const int H = 4, W = 75;
    std::vector<int> src(H * W), dst(H * W, -999);
    for (int r = 0; r < H; ++r)
      for (int c = 0; c < W; ++c)
        src[r * W + c] = (r + 1) * 100 + (c % 11);
    int mm = 0, ir = 0;
    launch_block(dim3{64, 1, 1}, [&]() {
      if (rev) {
        tl::CumSum2D<64, 1, true>::template run<int, 32>(src.data(), dst.data(), H, W, W, W);
      } else {
        tl::CumSum2D<64, 1, false>::template run<int, 32>(src.data(), dst.data(), H, W, W, W);
      }
    }, &mm, &ir);
    assert(mm == 0 && ir == 0);
    for (int r = 0; r < H; ++r) {
      int acc = 0;
      if (!rev) {
        for (int c = 0; c < W; ++c) {
          acc += src[r * W + c];
          assert(dst[r * W + c] == acc);
        }
      } else {
        for (int c = W - 1; c >= 0; --c) {
          acc += src[r * W + c];
          assert(dst[r * W + c] == acc);
        }
      }
    }
  }

  // 3b. Partial-warp early exit: H=1 with threads=64, SEG=32 (lanes 32..63 return early)
  {
    const int H = 1, W = 75;
    std::vector<int> src(H * W), dst(H * W, -999);
    for (int c = 0; c < W; ++c) src[c] = (c % 9) + 1;
    int mm = 0, ir = 0;
    launch_block(dim3{64, 1, 1}, [&]() {
      tl::CumSum2D<64, 1, false>::template run<int, 32>(src.data(), dst.data(), H, W, W, W);
    }, &mm, &ir);
    assert(mm == 0 && ir == 0);
    int acc = 0;
    for (int c = 0; c < W; ++c) {
      acc += src[c];
      assert(dst[c] == acc);
    }
  }

  // 4. Warp-specialized thread_offset=64 inside a 256-thread block (threads=64):
  // threads [0..63] and [128..255] must be ignored without OOB or races!
  {
    const int H = 4, W = 70;
    std::vector<int> src(H * W), dst(H * W, -999);
    for (int r = 0; r < H; ++r)
      for (int c = 0; c < W; ++c)
        src[r * W + c] = r + c + 1;
    int mm = 0, ir = 0;
    launch_block(dim3{256, 1, 1}, [&]() {
      tl::CumSum2D<64, 1, false, 64>::run(src.data(), dst.data(), H, W, W, W);
    }, &mm, &ir);
    assert(mm == 0 && ir == 0);
    for (int r = 0; r < H; ++r) {
      int acc = 0;
      for (int c = 0; c < W; ++c) {
        acc += src[r * W + c];
        assert(dst[r * W + c] == acc);
      }
    }
  }

  // 5. Edge extents (0 and 1), non-unit src_stride != dst_stride > W, and 1D thread_offset > 0
  {
    std::vector<int> src = {7}, dst = {-999};
    int mm = 0, ir = 0;
    launch_block(dim3{64, 1, 1}, [&]() {
      tl::CumSum1D<64, false>::run(src.data(), dst.data(), 0);
    }, &mm, &ir);
    assert(mm == 0 && ir == 0 && dst[0] == -999);
    launch_block(dim3{64, 1, 1}, [&]() {
      tl::CumSum1D<64, false>::run(src.data(), dst.data(), 1);
    }, &mm, &ir);
    assert(mm == 0 && ir == 0 && dst[0] == 7);
  }
  {
    const int H = 2, W = 35, src_stride = 48, dst_stride = 40;
    std::vector<int> src(H * src_stride, 0), dst(H * dst_stride, -999);
    for (int r = 0; r < H; ++r)
      for (int c = 0; c < W; ++c)
        src[r * src_stride + c] = (r + 1) * 3 + c;
    int mm = 0, ir = 0;
    launch_block(dim3{64, 1, 1}, [&]() {
      tl::CumSum2D<64, 1, false>::template run<int, 32>(src.data(), dst.data(), H, W, src_stride, dst_stride);
    }, &mm, &ir);
    assert(mm == 0 && ir == 0);
    for (int r = 0; r < H; ++r) {
      int acc = 0;
      for (int c = 0; c < W; ++c) {
        acc += src[r * src_stride + c];
        assert(dst[r * dst_stride + c] == acc);
      }
      for (int c = W; c < dst_stride; ++c) {
        assert(dst[r * dst_stride + c] == -999);
      }
    }
  }
  {
    const int N = 90;
    std::vector<int> src(N), dst(N, -999);
    for (int i = 0; i < N; ++i) src[i] = i + 1;
    int mm = 0, ir = 0;
    launch_block(dim3{192, 1, 1}, [&]() {
      tl::CumSum1D<64, false, 64>::run(src.data(), dst.data(), N);
    }, &mm, &ir);
    assert(mm == 0 && ir == 0);
    int acc = 0;
    for (int i = 0; i < N; ++i) {
      acc += src[i];
      assert(dst[i] == acc);
    }
  }

  return 0;
}
"""
    _compile_and_run(tmp_path, source, "test_maca_scan")


def test_maca_reduce_packed_nan_ops_and_allreduce(tmp_path: pathlib.Path):
    source = r"""
#include <cassert>
#include <cmath>
#include <vector>
#include "tl_templates/maca/reduce.h"

int main() {
  // 1. Packed BF16x2 NaN-propagating max/min
  {
    maca_bfloat162 a{maca_bfloat16(1.5f), maca_bfloat16(std::nanf(""))};
    maca_bfloat162 b{maca_bfloat16(3.0f), maca_bfloat16(2.0f)};
    uint1 ua = tl::to_uint1(a);
    uint1 ub = tl::to_uint1(b);

    maca_bfloat162 rmax = tl::from_uint1<maca_bfloat162>(tl::MaxOpNan_bf16x2()(ua, ub));
    assert(float(rmax.x) == 3.0f);
    assert(std::isnan(float(rmax.y)));

    maca_bfloat162 rmin = tl::from_uint1<maca_bfloat162>(tl::MinOpNan_bf16x2()(ua, ub));
    assert(float(rmin.x) == 1.5f);
    assert(std::isnan(float(rmin.y)));
  }

  // 2. Packed FP16x2 NaN-propagating max/min
  {
    half2 a{__half(4.0f), __half(-2.0f)};
    half2 b{__half(std::nanf("")), __half(-5.0f)};
    uint1 ua = tl::to_uint1(a);
    uint1 ub = tl::to_uint1(b);

    half2 rmax = tl::from_uint1<half2>(tl::MaxOpNan_fp16x2()(ua, ub));
    assert(std::isnan(float(rmax.x)));
    assert(float(rmax.y) == -2.0f);

    half2 rmin = tl::from_uint1<half2>(tl::MinOpNan_fp16x2()(ua, ub));
    assert(std::isnan(float(rmin.x)));
    assert(float(rmin.y) == -5.0f);
  }

  // 3. AllReduce<MaxOpNan_fp16x2, 64, 1>::run and AllReduce<MaxOpNan_bf16x2, 64, 1>::run_batch
  {
    int mm = 0, ir = 0;
    std::vector<uint1> out(64);
    std::vector<uint1> out_b0(64), out_b1(64);
    launch_block(dim3{64, 1, 1}, [&]() {
      int tid = host_linear_tid();
      half2 v = (tid == 37) ? half2{__half(std::nanf("")), __half(10.0f)}
                            : half2{__half(static_cast<float>(tid)), __half(static_cast<float>(tid % 9))};
      out[static_cast<size_t>(tid)] = tl::AllReduce<tl::MaxOpNan_fp16x2, 64, 1>::run(tl::to_uint1(v));

      maca_bfloat162 b0 = (tid == 5)
                              ? maca_bfloat162{maca_bfloat16(std::nanf("")), maca_bfloat16(20.0f)}
                              : maca_bfloat162{maca_bfloat16(static_cast<float>(tid)), maca_bfloat16(1.0f)};
      maca_bfloat162 b1 = (tid == 63)
                              ? maca_bfloat162{maca_bfloat16(42.0f), maca_bfloat16(std::nanf(""))}
                              : maca_bfloat162{maca_bfloat16(-1.0f), maca_bfloat16(2.0f)};
      uint1 batch[2] = {tl::to_uint1(b0), tl::to_uint1(b1)};
      tl::AllReduce<tl::MaxOpNan_bf16x2, 64, 1, 0, tl::SyncThreadsBarrier, 2>::run_batch(batch);
      out_b0[static_cast<size_t>(tid)] = batch[0];
      out_b1[static_cast<size_t>(tid)] = batch[1];
    }, &mm, &ir);
    assert(mm == 0 && ir == 0);
    for (int tid = 0; tid < 64; ++tid) {
      half2 r = tl::from_uint1<half2>(out[static_cast<size_t>(tid)]);
      assert(std::isnan(float(r.x)));
      assert(float(r.y) == 10.0f);

      maca_bfloat162 r0 = tl::from_uint1<maca_bfloat162>(out_b0[static_cast<size_t>(tid)]);
      assert(std::isnan(float(r0.x)));
      assert(float(r0.y) == 20.0f);

      maca_bfloat162 r1 = tl::from_uint1<maca_bfloat162>(out_b1[static_cast<size_t>(tid)]);
      assert(float(r1.x) == 42.0f);
      assert(std::isnan(float(r1.y)));
    }
  }

  // 4. Cross-warp AllReduce<MaxOpNan_fp16x2, 128, 1> across 2 wave64 warps
  {
    int mm = 0, ir = 0;
    std::vector<uint1> smem(128);
    std::vector<uint1> out(128);
    launch_block(dim3{128, 1, 1}, [&]() {
      int tid = host_linear_tid();
      half2 v = (tid == 100) ? half2{__half(std::nanf("")), __half(77.0f)}
                             : half2{__half(static_cast<float>(tid % 17)), __half(static_cast<float>(tid % 11))};
      out[static_cast<size_t>(tid)] = tl::AllReduce<tl::MaxOpNan_fp16x2, 128, 1>::run(tl::to_uint1(v), smem.data());
    }, &mm, &ir);
    assert(mm == 0 && ir == 0);
    for (int tid = 0; tid < 128; ++tid) {
      half2 r = tl::from_uint1<half2>(out[static_cast<size_t>(tid)]);
      assert(std::isnan(float(r.x)));
      assert(float(r.y) == 77.0f);
    }
  }

  return 0;
}
"""
    _compile_and_run(tmp_path, source, "test_maca_reduce")
