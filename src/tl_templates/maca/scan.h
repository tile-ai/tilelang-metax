// Copyright (c) 2025 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights
// reserved.

#pragma once

#include "common.h"
#include <cstdint>

namespace tl {

struct ScanSumOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return x + y;
  }

  template <typename T> TL_DEVICE static T identity() { return T(0); }
};

struct ScanMaxOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return tl::fast_max(x, y);
  }

  template <typename T> TL_DEVICE static T identity() {
    if constexpr (std::numeric_limits<T>::is_specialized) {
      if constexpr (std::numeric_limits<T>::has_infinity) {
        return -std::numeric_limits<T>::infinity();
      } else {
        return std::numeric_limits<T>::lowest();
      }
    } else if constexpr (platform::numeric_limits<T>::has_infinity) {
      return -platform::numeric_limits<T>::infinity();
    } else {
      return platform::numeric_limits<T>::lowest();
    }
  }
};

template <class Reducer, bool reverse, typename T, int SEG = 64>
static TL_DEVICE void InclusiveScanLine(const T *__restrict__ src,
                                        T *__restrict__ dst, int extent,
                                        int src_stride, int dst_stride) {
  static_assert(SEG > 0 && SEG <= 64 && (SEG & (SEG - 1)) == 0,
                "InclusiveScanLine SEG must be a power of two in [1, 64]");
  if (extent <= 0)
    return;

  constexpr uint64_t SEG_MASK =
      (SEG == 64) ? 0xFFFFFFFFFFFFFFFFULL : ((uint64_t{1} << SEG) - 1ULL);
  const int tid_x = static_cast<int>(threadIdx.x);
  const uint64_t MASK =
      (SEG == 64) ? SEG_MASK : (SEG_MASK << ((tid_x & 63) & ~(SEG - 1)));
  const int lane = tid_x % SEG;
  T carry = Reducer::template identity<T>();
  const int num_segments = (extent + SEG - 1) / SEG;

  if constexpr (reverse) {
    for (int seg = num_segments - 1; seg >= 0; --seg) {
      const int idx = seg * SEG + lane;
      T val = (idx < extent) ? src[idx * src_stride]
                             : Reducer::template identity<T>();

#pragma unroll
      for (int off = 1; off < SEG; off <<= 1) {
        T n = __shfl_down_sync(MASK, val, off, SEG);
        if (lane < SEG - off)
          val = Reducer()(val, n);
      }

      val = Reducer()(val, carry);

      if (idx < extent)
        dst[idx * dst_stride] = val;

      carry = __shfl_sync(MASK, val, 0, SEG);
    }
  } else {
    for (int seg = 0; seg < num_segments; ++seg) {
      const int idx = seg * SEG + lane;
      T val = (idx < extent) ? src[idx * src_stride]
                             : Reducer::template identity<T>();

#pragma unroll
      for (int off = 1; off < SEG; off <<= 1) {
        T n = __shfl_up_sync(MASK, val, off, SEG);
        if (lane >= off)
          val = Reducer()(val, n);
      }

      val = Reducer()(val, carry);

      if (idx < extent)
        dst[idx * dst_stride] = val;

      carry = __shfl_sync(MASK, val, SEG - 1, SEG);
    }
  }
}

template <class Reducer, int threads, bool reverse = false,
          int thread_offset = 0>
struct InclusiveScan1D {
  static_assert(threads == 1024 or threads == 512 or threads == 256 or
                threads == 128 or threads == 64 or threads == 32);
  template <typename T, int SEG = (threads < 64 ? threads : 64)>
  static TL_DEVICE void run(const T *__restrict__ src, T *__restrict__ dst,
                            int N) {
    static_assert(
        SEG > 0 && SEG <= 64 && SEG <= threads && (SEG & (SEG - 1)) == 0,
        "InclusiveScan1D SEG must be a power of two <= min(threads, 64)");
    static_assert(
        thread_offset >= 0 && thread_offset % SEG == 0,
        "InclusiveScan1D thread_offset must be a non-negative multiple of SEG");
    const int rel_tid = static_cast<int>(threadIdx.x) - thread_offset;
    if (rel_tid < 0 || rel_tid >= SEG)
      return;
    InclusiveScanLine<Reducer, reverse, T, SEG>(src, dst, N, 1, 1);
  }
};

template <class Reducer, int threads, int Axis = 0, bool reverse = false,
          int thread_offset = 0>
struct InclusiveScan2D {
  static_assert(threads == 1024 or threads == 512 or threads == 256 or
                threads == 128 or threads == 64 or threads == 32);
  static_assert(Axis == 0 or Axis == 1);
  template <typename T, int SEG = (threads < 64 ? threads : 64)>
  static TL_DEVICE void run(const T *__restrict__ src, T *__restrict__ dst,
                            int H, int W, int src_stride, int dst_stride) {
    static_assert(
        SEG > 0 && SEG <= 64 && SEG <= threads && (SEG & (SEG - 1)) == 0 &&
            threads % SEG == 0,
        "InclusiveScan2D SEG must divide threads and be a power of two in "
        "[1, 64]");
    static_assert(
        thread_offset >= 0 && thread_offset % SEG == 0,
        "InclusiveScan2D thread_offset must be a non-negative multiple of SEG");
    if (H <= 0 || W <= 0)
      return;

    const int rel_tid = static_cast<int>(threadIdx.x) - thread_offset;
    if (rel_tid < 0 || rel_tid >= threads)
      return;

    constexpr int TILE = threads / SEG;
    const int item = rel_tid / SEG;

    if constexpr (Axis == 1) {
      const int num_blocks = (H + TILE - 1) / TILE;
      for (int b = 0; b < num_blocks; ++b) {
        const int row = b * TILE + item;
        if (row >= H)
          return;
        InclusiveScanLine<Reducer, reverse, T, SEG>(
            src + row * src_stride, dst + row * dst_stride, W, 1, 1);
      }
    } else {
      const int num_blocks = (W + TILE - 1) / TILE;
      for (int b = 0; b < num_blocks; ++b) {
        const int col = b * TILE + item;
        if (col >= W)
          return;
        InclusiveScanLine<Reducer, reverse, T, SEG>(src + col, dst + col, H,
                                                    src_stride, dst_stride);
      }
    }
  }
};

template <int threads, bool reverse = false, int thread_offset = 0>
struct CumSum1D {
  template <typename T, int SEG = (threads < 64 ? threads : 64)>
  static TL_DEVICE void run(const T *__restrict__ src, T *__restrict__ dst,
                            int N) {
    InclusiveScan1D<ScanSumOp, threads, reverse,
                    thread_offset>::template run<T, SEG>(src, dst, N);
  }
};

template <int threads, int Axis = 0, bool reverse = false,
          int thread_offset = 0>
struct CumSum2D {
  template <typename T, int SEG = (threads < 64 ? threads : 64)>
  static TL_DEVICE void run(const T *__restrict__ src, T *__restrict__ dst,
                            int H, int W, int src_stride, int dst_stride) {
    InclusiveScan2D<ScanSumOp, threads, Axis, reverse,
                    thread_offset>::template run<T, SEG>(src, dst, H, W,
                                                         src_stride,
                                                         dst_stride);
  }
};

template <int threads, bool reverse = false, int thread_offset = 0>
struct CumMax1D {
  template <typename T, int SEG = (threads < 64 ? threads : 64)>
  static TL_DEVICE void run(const T *__restrict__ src, T *__restrict__ dst,
                            int N) {
    InclusiveScan1D<ScanMaxOp, threads, reverse,
                    thread_offset>::template run<T, SEG>(src, dst, N);
  }
};

template <int threads, int Axis = 0, bool reverse = false,
          int thread_offset = 0>
struct CumMax2D {
  template <typename T, int SEG = (threads < 64 ? threads : 64)>
  static TL_DEVICE void run(const T *__restrict__ src, T *__restrict__ dst,
                            int H, int W, int src_stride, int dst_stride) {
    InclusiveScan2D<ScanMaxOp, threads, Axis, reverse,
                    thread_offset>::template run<T, SEG>(src, dst, H, W,
                                                         src_stride,
                                                         dst_stride);
  }
};

} // namespace tl
