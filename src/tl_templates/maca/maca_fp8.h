#pragma once

#include "common.h"
using fp8_e4_t = tl::fp8_e4_t;
using fp8_e5_t = tl::fp8_e5_t;

TL_DEVICE bool operator==(fp8_e4_t lhs, fp8_e4_t rhs) {
  return static_cast<float>(lhs) == static_cast<float>(rhs);
}

TL_DEVICE bool operator!=(fp8_e4_t lhs, fp8_e4_t rhs) {
  return static_cast<float>(lhs) != static_cast<float>(rhs);
}

TL_DEVICE bool operator==(fp8_e5_t lhs, fp8_e5_t rhs) {
  return static_cast<float>(lhs) == static_cast<float>(rhs);
}

TL_DEVICE bool operator!=(fp8_e5_t lhs, fp8_e5_t rhs) {
  return static_cast<float>(lhs) != static_cast<float>(rhs);
}

TL_DEVICE float __tl_cvt_e8m0_to_float(const unsigned char src);
TL_DEVICE unsigned char __tl_cvt_float_to_e8m0(const float src);
TL_DEVICE unsigned char __tl_cvt_double_to_e8m0(const double src);
TL_DEVICE unsigned char __tl_cvt_int_to_e8m0(const int src);

template <typename T,
          std::enable_if_t<std::is_integral_v<T> && !std::is_same_v<T, bool>,
                           int> = 0>
TL_DEVICE unsigned char __tl_cvt_integral_to_e8m0(T val) {
  using U = std::make_unsigned_t<T>;
  U mag;
  if constexpr (std::is_signed_v<T>) {
    mag = (val < 0) ? static_cast<U>(U(0) - static_cast<U>(val))
                    : static_cast<U>(val);
  } else {
    mag = val;
  }
  if (mag == 0) {
    return 0U;
  }
  int log2_floor = 63 - __builtin_clzll(static_cast<unsigned long long>(mag));
  int e8 = 127 + log2_floor + (((mag & (mag - 1)) != 0) ? 1 : 0);
  return static_cast<unsigned char>(e8 > 254 ? 0xFEU : e8);
}

// E8M0 (float8_e8m0fnu): unbiased power-of-two exponent with bias 127;
// 0x00 encodes 2^-127, 0xFE encodes 2^127, and 0xFF encodes NaN.
// Numeric conversions mirror CUDA's __nv_fp8_e8m0 (cudaRoundPosInf,
// __NV_SATFINITE). Use bitcast / from_bits when constructing from raw storage.
struct fp8_e8_t {
  using value_t = unsigned char;
  value_t v;

  TL_DEVICE constexpr fp8_e8_t() : v{} {}

  TL_DEVICE static constexpr fp8_e8_t bitcast(value_t raw) {
    fp8_e8_t result;
    result.v = raw;
    return result;
  }

  TL_DEVICE static constexpr fp8_e8_t from_bits(value_t raw) {
    return bitcast(raw);
  }

  TL_DEVICE explicit fp8_e8_t(float x) : v(__tl_cvt_float_to_e8m0(x)) {}
  TL_DEVICE explicit fp8_e8_t(double x) : v(__tl_cvt_double_to_e8m0(x)) {}
  TL_DEVICE explicit fp8_e8_t(half_t x)
      : v(__tl_cvt_float_to_e8m0(static_cast<float>(x))) {}
  TL_DEVICE explicit fp8_e8_t(bfloat16_t x)
      : v(__tl_cvt_float_to_e8m0(static_cast<float>(x))) {}
  TL_DEVICE explicit fp8_e8_t(fp8_e4_t x)
      : v(__tl_cvt_float_to_e8m0(static_cast<float>(x))) {}
  TL_DEVICE explicit fp8_e8_t(fp8_e5_t x)
      : v(__tl_cvt_float_to_e8m0(static_cast<float>(x))) {}
  TL_DEVICE explicit fp8_e8_t(bool x) : v(x ? 0x7FU : 0x00U) {}

  template <typename T,
            std::enable_if_t<std::is_integral_v<std::decay_t<T>> &&
                                 !std::is_same_v<std::decay_t<T>, bool>,
                             int> = 0>
  TL_DEVICE explicit fp8_e8_t(T x) : v(__tl_cvt_integral_to_e8m0(x)) {}

  template <typename T,
            std::enable_if_t<!std::is_same_v<std::decay_t<T>, fp8_e8_t> &&
                                 !std::is_same_v<std::decay_t<T>, half_t> &&
                                 !std::is_same_v<std::decay_t<T>, bfloat16_t> &&
                                 !std::is_same_v<std::decay_t<T>, fp8_e4_t> &&
                                 !std::is_same_v<std::decay_t<T>, fp8_e5_t> &&
                                 !std::is_arithmetic_v<std::decay_t<T>> &&
                                 std::is_convertible_v<T, float>,
                             int> = 0>
  TL_DEVICE explicit fp8_e8_t(T x)
      : v(__tl_cvt_float_to_e8m0(static_cast<float>(x))) {}

  TL_DEVICE operator float() const { return __tl_cvt_e8m0_to_float(v); }
  TL_DEVICE operator half_t() const { return half_t(float(*this)); }
  TL_DEVICE operator bfloat16_t() const { return bfloat16_t(float(*this)); }
};

TL_DEVICE bool operator==(fp8_e8_t lhs, fp8_e8_t rhs) {
  return static_cast<float>(lhs) == static_cast<float>(rhs);
}

TL_DEVICE bool operator!=(fp8_e8_t lhs, fp8_e8_t rhs) {
  return static_cast<float>(lhs) != static_cast<float>(rhs);
}

struct __MACA_ALIGN__(2) fp8_e4_2_t {
  fp8_e4_t x;
  fp8_e4_t y;
};

struct __MACA_ALIGN__(4) fp8_e4_4_t {
  fp8_e4_t x;
  fp8_e4_t y;
  fp8_e4_t z;
  fp8_e4_t w;
};

struct __MACA_ALIGN__(8) fp8_e4_8_t {
  fp8_e4_4_t x;
  fp8_e4_4_t y;
};

struct __MACA_ALIGN__(16) fp8_e4_16_t {
  fp8_e4_8_t x;
  fp8_e4_8_t y;
};

struct __MACA_ALIGN__(32) fp8_e4_32_t {
  fp8_e4_16_t x;
  fp8_e4_16_t y;

  TL_DEVICE fp8_e4_32_t &operator=(const ulonglong4 &rhs) {
    x.x = *(fp8_e4_8_t *)&rhs.x;
    x.y = *(fp8_e4_8_t *)&rhs.y;
    y.x = *(fp8_e4_8_t *)&rhs.z;
    y.y = *(fp8_e4_8_t *)&rhs.w;
    return *this;
  }
};

struct __MACA_ALIGN__(2) fp8_e5_2_t {
  fp8_e5_t x;
  fp8_e5_t y;
};

struct __MACA_ALIGN__(4) fp8_e5_4_t {
  fp8_e5_t x;
  fp8_e5_t y;
  fp8_e5_t z;
  fp8_e5_t w;
};

struct __MACA_ALIGN__(8) fp8_e5_8_t {
  fp8_e5_4_t x;
  fp8_e5_4_t y;
};

struct __MACA_ALIGN__(16) fp8_e5_16_t {
  fp8_e5_8_t x;
  fp8_e5_8_t y;
};

struct __MACA_ALIGN__(32) fp8_e5_32_t {
  fp8_e5_16_t x;
  fp8_e5_16_t y;

  TL_DEVICE fp8_e5_32_t &operator=(const ulonglong4 &rhs) {
    x.x = *(fp8_e5_8_t *)&rhs.x;
    x.y = *(fp8_e5_8_t *)&rhs.y;
    y.x = *(fp8_e5_8_t *)&rhs.z;
    y.y = *(fp8_e5_8_t *)&rhs.w;
    return *this;
  }
};

struct __MACA_ALIGN__(2) fp8_e8_2_t {
  fp8_e8_t x;
  fp8_e8_t y;
};

struct __MACA_ALIGN__(4) fp8_e8_4_t {
  fp8_e8_t x;
  fp8_e8_t y;
  fp8_e8_t z;
  fp8_e8_t w;
};

struct __MACA_ALIGN__(8) fp8_e8_8_t {
  fp8_e8_4_t x;
  fp8_e8_4_t y;
};

struct __MACA_ALIGN__(16) fp8_e8_16_t {
  fp8_e8_8_t x;
  fp8_e8_8_t y;
};

struct __MACA_ALIGN__(32) fp8_e8_32_t {
  fp8_e8_16_t x;
  fp8_e8_16_t y;

  TL_DEVICE fp8_e8_32_t &operator=(const ulonglong4 &rhs) {
    x.x = *(fp8_e8_8_t *)&rhs.x;
    x.y = *(fp8_e8_8_t *)&rhs.y;
    y.x = *(fp8_e8_8_t *)&rhs.z;
    y.y = *(fp8_e8_8_t *)&rhs.w;
    return *this;
  }
};

// Pack two fp8_e4_t values.
TL_DEVICE fp8_e4_2_t make_fp8_e4_2_t(fp8_e4_t x, fp8_e4_t y) {
  fp8_e4_2_t result;
  result.x = x;
  result.y = y;
  return result;
}

// Pack four fp8_e4_t values.
TL_DEVICE fp8_e4_4_t make_fp8_e4_4_t(fp8_e4_t x0, fp8_e4_t x1, fp8_e4_t x2,
                                     fp8_e4_t x3) {
  fp8_e4_4_t result;
  result.x = x0;
  result.y = x1;
  result.z = x2;
  result.w = x3;
  return result;
}

// Pack eight fp8_e4_t values.
TL_DEVICE fp8_e4_8_t make_fp8_e4_8_t(fp8_e4_t x0, fp8_e4_t x1, fp8_e4_t x2,
                                     fp8_e4_t x3, fp8_e4_t x4, fp8_e4_t x5,
                                     fp8_e4_t x6, fp8_e4_t x7) {
  fp8_e4_8_t result;
  result.x = make_fp8_e4_4_t(x0, x1, x2, x3);
  result.y = make_fp8_e4_4_t(x4, x5, x6, x7);
  return result;
}

// Pack sixteen fp8_e4_t values.
TL_DEVICE fp8_e4_16_t make_fp8_e4_16_t(fp8_e4_t x0, fp8_e4_t x1, fp8_e4_t x2,
                                       fp8_e4_t x3, fp8_e4_t x4, fp8_e4_t x5,
                                       fp8_e4_t x6, fp8_e4_t x7, fp8_e4_t y0,
                                       fp8_e4_t y1, fp8_e4_t y2, fp8_e4_t y3,
                                       fp8_e4_t y4, fp8_e4_t y5, fp8_e4_t y6,
                                       fp8_e4_t y7) {
  fp8_e4_16_t result;
  result.x = make_fp8_e4_8_t(x0, x1, x2, x3, x4, x5, x6, x7);
  result.y = make_fp8_e4_8_t(y0, y1, y2, y3, y4, y5, y6, y7);
  return result;
}

// Pack thirty-two fp8_e4_t values.
TL_DEVICE fp8_e4_32_t make_fp8_e4_32_t(
    fp8_e4_t x0, fp8_e4_t x1, fp8_e4_t x2, fp8_e4_t x3, fp8_e4_t x4,
    fp8_e4_t x5, fp8_e4_t x6, fp8_e4_t x7, fp8_e4_t x8, fp8_e4_t x9,
    fp8_e4_t x10, fp8_e4_t x11, fp8_e4_t x12, fp8_e4_t x13, fp8_e4_t x14,
    fp8_e4_t x15, fp8_e4_t y0, fp8_e4_t y1, fp8_e4_t y2, fp8_e4_t y3,
    fp8_e4_t y4, fp8_e4_t y5, fp8_e4_t y6, fp8_e4_t y7, fp8_e4_t y8,
    fp8_e4_t y9, fp8_e4_t y10, fp8_e4_t y11, fp8_e4_t y12, fp8_e4_t y13,
    fp8_e4_t y14, fp8_e4_t y15) {
  fp8_e4_32_t result;
  result.x = make_fp8_e4_16_t(x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11,
                              x12, x13, x14, x15);
  result.y = make_fp8_e4_16_t(y0, y1, y2, y3, y4, y5, y6, y7, y8, y9, y10, y11,
                              y12, y13, y14, y15);
  return result;
}

// Pack two fp8_e5_t values.
TL_DEVICE fp8_e5_2_t make_fp8_e5_2_t(fp8_e5_t x, fp8_e5_t y) {
  fp8_e5_2_t result;
  result.x = x;
  result.y = y;
  return result;
}

// Pack four fp8_e5_t values.
TL_DEVICE fp8_e5_4_t make_fp8_e5_4_t(fp8_e5_t x0, fp8_e5_t x1, fp8_e5_t x2,
                                     fp8_e5_t x3) {
  fp8_e5_4_t result;
  result.x = x0;
  result.y = x1;
  result.z = x2;
  result.w = x3;
  return result;
}

// Pack eight fp8_e5_t values.
TL_DEVICE fp8_e5_8_t make_fp8_e5_8_t(fp8_e5_t x0, fp8_e5_t x1, fp8_e5_t x2,
                                     fp8_e5_t x3, fp8_e5_t x4, fp8_e5_t x5,
                                     fp8_e5_t x6, fp8_e5_t x7) {
  fp8_e5_8_t result;
  result.x = make_fp8_e5_4_t(x0, x1, x2, x3);
  result.y = make_fp8_e5_4_t(x4, x5, x6, x7);
  return result;
}

// Pack sixteen fp8_e5_t values.
TL_DEVICE fp8_e5_16_t make_fp8_e5_16_t(fp8_e5_t x0, fp8_e5_t x1, fp8_e5_t x2,
                                       fp8_e5_t x3, fp8_e5_t x4, fp8_e5_t x5,
                                       fp8_e5_t x6, fp8_e5_t x7, fp8_e5_t y0,
                                       fp8_e5_t y1, fp8_e5_t y2, fp8_e5_t y3,
                                       fp8_e5_t y4, fp8_e5_t y5, fp8_e5_t y6,
                                       fp8_e5_t y7) {
  fp8_e5_16_t result;
  result.x = make_fp8_e5_8_t(x0, x1, x2, x3, x4, x5, x6, x7);
  result.y = make_fp8_e5_8_t(y0, y1, y2, y3, y4, y5, y6, y7);
  return result;
}

// Pack thirty-two fp8_e5_t values.
TL_DEVICE fp8_e5_32_t make_fp8_e5_32_t(
    fp8_e5_t x0, fp8_e5_t x1, fp8_e5_t x2, fp8_e5_t x3, fp8_e5_t x4,
    fp8_e5_t x5, fp8_e5_t x6, fp8_e5_t x7, fp8_e5_t x8, fp8_e5_t x9,
    fp8_e5_t x10, fp8_e5_t x11, fp8_e5_t x12, fp8_e5_t x13, fp8_e5_t x14,
    fp8_e5_t x15, fp8_e5_t y0, fp8_e5_t y1, fp8_e5_t y2, fp8_e5_t y3,
    fp8_e5_t y4, fp8_e5_t y5, fp8_e5_t y6, fp8_e5_t y7, fp8_e5_t y8,
    fp8_e5_t y9, fp8_e5_t y10, fp8_e5_t y11, fp8_e5_t y12, fp8_e5_t y13,
    fp8_e5_t y14, fp8_e5_t y15) {
  fp8_e5_32_t result;
  result.x = make_fp8_e5_16_t(x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11,
                              x12, x13, x14, x15);
  result.y = make_fp8_e5_16_t(y0, y1, y2, y3, y4, y5, y6, y7, y8, y9, y10, y11,
                              y12, y13, y14, y15);
  return result;
}

// Pack two fp8_e8_t values.
TL_DEVICE fp8_e8_2_t make_fp8_e8_2_t(fp8_e8_t x, fp8_e8_t y) {
  fp8_e8_2_t result;
  result.x = x;
  result.y = y;
  return result;
}

// Pack four fp8_e8_t values.
TL_DEVICE fp8_e8_4_t make_fp8_e8_4_t(fp8_e8_t x0, fp8_e8_t x1, fp8_e8_t x2,
                                     fp8_e8_t x3) {
  fp8_e8_4_t result;
  result.x = x0;
  result.y = x1;
  result.z = x2;
  result.w = x3;
  return result;
}

// Pack eight fp8_e8_t values.
TL_DEVICE fp8_e8_8_t make_fp8_e8_8_t(fp8_e8_t x0, fp8_e8_t x1, fp8_e8_t x2,
                                     fp8_e8_t x3, fp8_e8_t x4, fp8_e8_t x5,
                                     fp8_e8_t x6, fp8_e8_t x7) {
  fp8_e8_8_t result;
  result.x = make_fp8_e8_4_t(x0, x1, x2, x3);
  result.y = make_fp8_e8_4_t(x4, x5, x6, x7);
  return result;
}

// Pack sixteen fp8_e8_t values.
TL_DEVICE fp8_e8_16_t make_fp8_e8_16_t(fp8_e8_t x0, fp8_e8_t x1, fp8_e8_t x2,
                                       fp8_e8_t x3, fp8_e8_t x4, fp8_e8_t x5,
                                       fp8_e8_t x6, fp8_e8_t x7, fp8_e8_t y0,
                                       fp8_e8_t y1, fp8_e8_t y2, fp8_e8_t y3,
                                       fp8_e8_t y4, fp8_e8_t y5, fp8_e8_t y6,
                                       fp8_e8_t y7) {
  fp8_e8_16_t result;
  result.x = make_fp8_e8_8_t(x0, x1, x2, x3, x4, x5, x6, x7);
  result.y = make_fp8_e8_8_t(y0, y1, y2, y3, y4, y5, y6, y7);
  return result;
}

// Pack thirty-two fp8_e8_t values.
TL_DEVICE fp8_e8_32_t make_fp8_e8_32_t(
    fp8_e8_t x0, fp8_e8_t x1, fp8_e8_t x2, fp8_e8_t x3, fp8_e8_t x4,
    fp8_e8_t x5, fp8_e8_t x6, fp8_e8_t x7, fp8_e8_t x8, fp8_e8_t x9,
    fp8_e8_t x10, fp8_e8_t x11, fp8_e8_t x12, fp8_e8_t x13, fp8_e8_t x14,
    fp8_e8_t x15, fp8_e8_t y0, fp8_e8_t y1, fp8_e8_t y2, fp8_e8_t y3,
    fp8_e8_t y4, fp8_e8_t y5, fp8_e8_t y6, fp8_e8_t y7, fp8_e8_t y8,
    fp8_e8_t y9, fp8_e8_t y10, fp8_e8_t y11, fp8_e8_t y12, fp8_e8_t y13,
    fp8_e8_t y14, fp8_e8_t y15) {
  fp8_e8_32_t result;
  result.x = make_fp8_e8_16_t(x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11,
                              x12, x13, x14, x15);
  result.y = make_fp8_e8_16_t(y0, y1, y2, y3, y4, y5, y6, y7, y8, y9, y10, y11,
                              y12, y13, y14, y15);
  return result;
}

TL_DEVICE float __tl_decode_fp8_e4m3_to_float(unsigned char bits) {
  const float sign = (bits & 0x80) ? -1.0f : 1.0f;
  const int exponent = (bits >> 3) & 0x0f;
  const int mantissa = bits & 0x07;

  if (exponent == 0) {
    if (mantissa == 0) {
      return (bits & 0x80) ? MACART_NEG_ZERO_F : 0.0f;
    }
    return sign * ldexpf(static_cast<float>(mantissa), -9);
  }
  if (exponent == 0x0f && mantissa == 0x07) {
    return MACART_NAN_F;
  }

  return sign * ldexpf(1.0f + static_cast<float>(mantissa) * (1.0f / 8.0f),
                       exponent - 7);
}

TL_DEVICE float __tl_decode_fp8_e5m2_to_float(unsigned char bits) {
  const float sign = (bits & 0x80) ? -1.0f : 1.0f;
  const int exponent = (bits >> 2) & 0x1f;
  const int mantissa = bits & 0x03;
  if (exponent == 0) {
    if (mantissa == 0) {
      return (bits & 0x80) ? MACART_NEG_ZERO_F : 0.0f;
    }
    return sign * ldexpf(static_cast<float>(mantissa), -16);
  }
  if (exponent == 0x1f) {
    if (mantissa == 0) {
      return (bits & 0x80) ? MACART_NEGINF_F : MACART_INF_F;
    }
    return MACART_NAN_F;
  }
  return sign *
         ldexpf(1.0f + static_cast<float>(mantissa) * 0.25f, exponent - 15);
}

// e4m3x2 -> float2
TL_DEVICE float2
__tl_cvt_fp8x2_to_float2(const __maca_fp8x2_storage_t x,
                         const __maca_fp8_interpretation_t fp8_interpretation) {
  const unsigned char lo = static_cast<unsigned char>(x & 0xff);
  const unsigned char hi = static_cast<unsigned char>((x >> 8) & 0xff);
  float2 result;
  if (fp8_interpretation == __MACA_E4M3) {
    result.x = __tl_decode_fp8_e4m3_to_float(lo);
    result.y = __tl_decode_fp8_e4m3_to_float(hi);
  } else {
    result.x = __tl_decode_fp8_e5m2_to_float(lo);
    result.y = __tl_decode_fp8_e5m2_to_float(hi);
  }
  return result;
}

// Helper: E4M3FN byte -> IEEE-754 FP16 raw bits.
// The MACA SDK's __maca_cvt_fp8*_to_halfraw* mishandles E4M3FN subnormals and
// 0x7F/0xFF NaN encodings, so all E4M3FN -> FP16/BF16 paths decode in software.
static TL_DEVICE uint16_t __tl_cvt_e4m3_bits_to_half_bits(unsigned char bits) {
  uint16_t sign = (bits & 0x80U) ? 0x8000U : 0U;
  uint16_t exp4 = (bits >> 3U) & 0x0FU;
  uint16_t man3 = bits & 0x07U;

  if ((bits & 0x7FU) == 0x7FU) {
    return 0x7FFFU; // FP16 canonical quiet NaN
  }

  if (exp4 == 0U) {
    if (man3 == 0U) {
      return sign;
    }
    uint16_t scale = static_cast<uint16_t>(man3 << 6U);
    int msb_pos = 0;
    uint16_t temp = scale;
    while (temp > 1U) {
      temp >>= 1U;
      msb_pos++;
    }
    uint16_t fp16_exp = static_cast<uint16_t>(msb_pos);
    uint16_t fp16_man =
        static_cast<uint16_t>(((scale - (1U << msb_pos)) * 1024U) >> msb_pos);
    return static_cast<uint16_t>(sign | (fp16_exp << 10U) |
                                 (fp16_man & 0x03FFU));
  }

  uint16_t fp16_exp = static_cast<uint16_t>(exp4 + 8U);
  uint16_t fp16_man = static_cast<uint16_t>(man3 << 7U);
  if (fp16_exp >= 31U) {
    return static_cast<uint16_t>(sign | 0x7C00U);
  }
  return static_cast<uint16_t>(sign | (fp16_exp << 10U) | fp16_man);
}

// Helper: E5M2 byte -> IEEE-754 FP16 raw bits.
static TL_DEVICE uint16_t __tl_cvt_e5m2_bits_to_half_bits(unsigned char bits) {
  uint16_t sign = (bits & 0x80U) ? 0x8000U : 0U;
  uint16_t be = static_cast<uint16_t>(static_cast<uint16_t>(bits) << 8U);
  uint16_t exponent = be & 0x7C00U;
  uint16_t mantissa = be & 0x0300U;
  if (exponent == 0x7C00U && mantissa != 0U) {
    mantissa |= 0x0200U; // Quiet NaN
  }
  return static_cast<uint16_t>(sign | exponent | mantissa);
}

// e4m3x2 / e5m2x2 -> half2
TL_DEVICE half2
__tl_cvt_fp8x2_to_half2(const __maca_fp8x2_storage_t x,
                        const __maca_fp8_interpretation_t fp8_interpretation) {
  const unsigned char lo = static_cast<unsigned char>(x & 0xff);
  const unsigned char hi = static_cast<unsigned char>((x >> 8) & 0xff);

  __half2_raw raw;
  if (fp8_interpretation == __MACA_E4M3) {
    raw.x = __tl_cvt_e4m3_bits_to_half_bits(lo);
    raw.y = __tl_cvt_e4m3_bits_to_half_bits(hi);
  } else {
    raw.x = __tl_cvt_e5m2_bits_to_half_bits(lo);
    raw.y = __tl_cvt_e5m2_bits_to_half_bits(hi);
  }
  half2 out;
  __builtin_memcpy(&out, &raw, sizeof(out));
  return out;
}

// Helper: Convert a single FP16 (as uint16_t bits) to E4M3FN byte.
// This follows the standard E4M3FN specification compatible with PyTorch:
// - No infinities (saturate to max finite value)
// - NaN encoded as 0x7F (exponent=15, mantissa=7)
// - Round-to-nearest-even rounding
static TL_DEVICE unsigned char __tl_cvt_half_bits_to_e4m3_fn(uint16_t h) {
  const uint16_t sign = h & 0x8000U;
  const uint16_t exp_h = (h >> 10) & 0x1FU;
  const uint16_t man_h = h & 0x03FFU;

  // Handle zero and denormals in FP16
  if (exp_h == 0) {
    // FP16 denormal/zero -> FP8 denormal/zero (with possible underflow to zero)
    // FP16 denormal range: 2^-24 to 2^-15 * (2 - 2^-10)
    // FP8 E4M3 denormal range: 2^-9 to 2^-7 * (1 + 7/8)
    // Very small FP16 denormals underflow to FP8 zero
    if (man_h == 0) {
      return static_cast<unsigned char>(sign >> 8); // Preserve sign of zero
    }
    // FP16 denormal to float, then convert
    // This is slow but correct for edge cases
    half h_val;
    __builtin_memcpy(&h_val, &h, sizeof(h_val));
    float f = __half2float(h_val);
    // Convert via float
    uint32_t bits;
    __builtin_memcpy(&bits, &f, sizeof(bits));
    int32_t exp_f = static_cast<int32_t>((bits >> 23) & 0xFF) - 127;
    uint32_t man_f = bits & 0x007FFFFFU;

    if (exp_f < -9) {
      // Underflow to zero
      return static_cast<unsigned char>(sign >> 8);
    }
    // Compute E4M3 representation
    // Target: value = (-1)^s * 2^(exp4-7) * (1 + man3/8)
    int exp4 = exp_f + 7;
    uint32_t man3 = (man_f >> 20) & 0x7; // Take top 3 bits of mantissa
    // Handle rounding for denormals
    uint32_t round_bit = (man_f >> 19) & 1;
    uint32_t sticky = (man_f & 0x7FFFF) != 0 ? 1 : 0;
    if (round_bit && (sticky || (man3 & 1))) {
      man3++;
      if (man3 > 7) {
        man3 = 0;
        exp4++;
      }
    }
    if (exp4 <= 0) {
      return static_cast<unsigned char>(sign >> 8);
    }
    if (exp4 > 15 || (exp4 == 15 && man3 >= 7)) {
      // Saturate to max finite value (no infinity in E4M3FN; 0x7F/0xFF is NaN)
      return static_cast<unsigned char>((sign >> 8) | 0x7E);
    }
    return static_cast<unsigned char>((sign >> 8) | ((exp4 << 3) & 0x78) |
                                      man3);
  }

  // Handle infinity/NaN in FP16
  if (exp_h == 31) {
    if (man_h == 0) {
      // FP16 infinity -> saturate to max finite E4M3FN value
      return static_cast<unsigned char>((sign >> 8) | 0x7E);
    }
    // FP16 NaN -> E4M3FN NaN (0x7F)
    return 0x7F;
  }

  // Normal FP16 number
  // FP16: value = (-1)^s * 2^(exp_h-15) * (1 + man_h/1024)
  // E4M3FN: value = (-1)^s * 2^(exp4-7) * (1 + man3/8)
  // exp4 = exp_h - 15 + 7 = exp_h - 8
  int exp4 = static_cast<int>(exp_h) - 8;

  if (exp4 <= 0) {
    // Underflow: try to represent as denormal or zero
    // E4M3FN denormal range: 2^-9 to 2^-7 * (1 + 7/8)
    // Denormal E4M3FN uses effective exponent of -8 (exp4=0)
    // Value = man3/8 * 2^-9 = man3 * 2^-12
    // FP16 value = 2^(exp_h-15) * (1 + man_h/1024)

    if (exp_h < 4) {
      // Too small to represent even as denormal, round to zero
      return static_cast<unsigned char>(sign >> 8);
    }

    // Convert to denormal E4M3
    // We need: man3/8 * 2^-9 = 2^(exp_h-15) * (1 + man_h/1024)
    // man3 = (1 + man_h/1024) * 2^(exp_h-15+9) * 8
    //      = (1024 + man_h) * 2^(exp_h-15+9-10) = (1024 + man_h) * 2^(exp_h-16)
    // But for exp_h=6: man3 = (1024 + man_h) * 2^-10 = (1024 + man_h) / 1024 ≈
    // 1 For exp_h=7: man3 = (1024 + man_h) / 512 ≈ 2-4 So we need to shift
    // right by (16 - exp_h) bits to get mantissa

    int shift_right =
        16 - static_cast<int>(exp_h); // Number of bits to shift right
    // Extended mantissa: 11 bits (implicit 1 + 10 explicit)
    uint32_t extended_m = (1U << 10) | man_h;
    // We need 3 bits + guard bits for rounding
    // Shift right to get the final 3-bit mantissa
    uint32_t shifted =
        extended_m >> (shift_right - 1); // Keep 1 extra bit for rounding

    uint32_t man3 = (shifted >> 1) & 0x7;
    uint32_t guard_bit = shifted & 1;
    uint32_t sticky =
        (extended_m & ((1U << (shift_right - 1)) - 1)) != 0 ? 1 : 0;

    // Round to nearest even
    if (guard_bit && (sticky || (man3 & 1))) {
      man3++;
      if (man3 > 7) {
        // Rounding caused overflow to normal number
        exp4 = 1;
        man3 = 0;
        if (exp4 >= 15) {
          return static_cast<unsigned char>((sign >> 8) | 0x7E);
        }
        return static_cast<unsigned char>((sign >> 8) | ((exp4 << 3) & 0x78) |
                                          man3);
      }
    }

    return static_cast<unsigned char>((sign >> 8) | man3);
  }

  // Normal case: exp4 >= 1
  // Need to convert mantissa from 10 bits to 3 bits with rounding
  uint32_t man3 = (man_h >> 7) & 0x7; // Top 3 bits
  uint32_t round_bit = (man_h >> 6) & 1;
  uint32_t sticky = (man_h & 0x3F) != 0 ? 1 : 0;

  // Round to nearest even
  if (round_bit && (sticky || (man3 & 1))) {
    man3++;
    if (man3 > 7) {
      man3 = 0;
      exp4++;
    }
  }

  // Check for overflow after rounding.
  // In E4M3FN, exp4 == 15 with man3 in [0, 6] encodes valid finite normals
  // [256, 448]; only (exp4 == 15 && man3 == 7) or exp4 > 15 saturates to 448.
  if (exp4 > 15 || (exp4 == 15 && man3 >= 7)) {
    // Saturate to max finite value (no infinity in E4M3FN)
    return static_cast<unsigned char>((sign >> 8) | 0x7E);
  }

  return static_cast<unsigned char>((sign >> 8) | ((exp4 << 3) & 0x78) | man3);
}

// Helper: Convert a single FP16 (as uint16_t bits) to E5M2 byte.
// E5M2 format: 1 sign, 5 exp, 2 mantissa (same bias as FP16 = 15)
// - Has infinities and NaN
// - Round-to-nearest-even rounding
static TL_DEVICE unsigned char __tl_cvt_half_bits_to_e5m2(uint16_t h) {
  const uint16_t sign = h & 0x8000U;
  const uint16_t exp_h = (h >> 10) & 0x1FU;
  const uint16_t man_h = h & 0x03FFU;

  // Handle zero and denormals in FP16
  if (exp_h == 0) {
    // FP16 denormal/zero -> FP8 E5M2 denormal/zero
    // E5M2 denormal: value = man2 * 2^-16 (exp=0)
    // FP16 denormal: value = man10 * 2^-24
    if (man_h == 0) {
      return static_cast<unsigned char>(sign >> 8); // Zero
    }
    // Convert FP16 denormal to E5M2 denormal with RNE rounding:
    // man_h in [1, 128] rounds to 0 (128 is the half-way tie to even 0),
    // while man_h in [129, 255] (> 0.5 * 2^-16) rounds up to man2 = 1 (2^-16).
    uint32_t man2 = man_h >> 8;
    uint32_t round_bit = (man_h >> 7) & 1;
    uint32_t sticky = (man_h & 0x7F) != 0 ? 1 : 0;
    if (round_bit && (sticky || (man2 & 1))) {
      man2++;
      if (man2 > 3) {
        man2 = 0;
        // Would become normal with exp=1
        return static_cast<unsigned char>((sign >> 8) | (1 << 2));
      }
    }
    return static_cast<unsigned char>((sign >> 8) | man2);
  }

  // Handle infinity/NaN in FP16
  if (exp_h == 31) {
    if (man_h == 0) {
      // FP16 infinity -> E5M2 infinity (exp=31, mant=0)
      return static_cast<unsigned char>((sign >> 8) | 0x7C);
    }
    // FP16 NaN -> E5M2 NaN (exp=31, mant!=0)
    return static_cast<unsigned char>((sign >> 8) | 0x7D); // Quiet NaN
  }

  // Normal FP16 number
  // FP16: value = (-1)^s * 2^(exp_h-15) * (1 + man_h/1024)
  // E5M2: value = (-1)^s * 2^(exp5-15) * (1 + man2/4)
  // Since bias is the same, exp5 = exp_h for normal numbers
  // man2 = man_h >> 8 (take top 2 bits of mantissa)
  uint32_t exp5 = exp_h;
  uint32_t man2 = (man_h >> 8) & 0x3;
  uint32_t round_bit = (man_h >> 7) & 1;
  uint32_t sticky = (man_h & 0x7F) != 0 ? 1 : 0;

  // Round to nearest even
  if (round_bit && (sticky || (man2 & 1))) {
    man2++;
    if (man2 > 3) {
      man2 = 0;
      exp5++;
    }
  }

  // Check for overflow
  if (exp5 >= 31) {
    // Overflow to infinity
    return static_cast<unsigned char>((sign >> 8) | 0x7C);
  }

  return static_cast<unsigned char>((sign >> 8) | ((exp5 << 2) & 0x7C) | man2);
}

// half2 -> fp8x2 (software implementation for E4M3FN and E5M2 compatibility)
TL_DEVICE __maca_fp8x2_storage_t __tl_cvt_half2_to_fp8x2(
    const half2 src, const __maca_fp8_interpretation_t fp8_interpretation) {
  __half2_raw raw;
  __builtin_memcpy(&raw, &src, sizeof(raw));

  if (fp8_interpretation == __MACA_E4M3) {
    // Use software conversion for E4M3FN to match PyTorch semantics
    unsigned char lo = __tl_cvt_half_bits_to_e4m3_fn(raw.x);
    unsigned char hi = __tl_cvt_half_bits_to_e4m3_fn(raw.y);
    return static_cast<__maca_fp8x2_storage_t>(lo) |
           (static_cast<__maca_fp8x2_storage_t>(hi) << 8);
  } else {
    // E5M2: also use software conversion for consistency
    unsigned char lo = __tl_cvt_half_bits_to_e5m2(raw.x);
    unsigned char hi = __tl_cvt_half_bits_to_e5m2(raw.y);
    return static_cast<__maca_fp8x2_storage_t>(lo) |
           (static_cast<__maca_fp8x2_storage_t>(hi) << 8);
  }
}

// Scalar fp8 -> half.
// E4M3FN uses software decoding so subnormals and NaN (0x7F/0xFF) match OCP.
TL_DEVICE half
__tl_cvt_fp8_to_half(const __maca_fp8_storage_t x,
                     const __maca_fp8_interpretation_t fp8_interpretation) {
  if (fp8_interpretation == __MACA_E4M3) {
    uint16_t bits = __tl_cvt_e4m3_bits_to_half_bits(x);
    half out;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
  }
  __half_raw raw = __maca_cvt_fp8_to_halfraw(x, fp8_interpretation);
  half out;
  __builtin_memcpy(&out, &raw, sizeof(out));
  return out;
}

// Scalar half -> fp8 (software implementation for E4M3FN and E5M2
// compatibility).
TL_DEVICE __maca_fp8_storage_t __tl_cvt_half_to_fp8(
    const half src, const __maca_fp8_interpretation_t fp8_interpretation) {
  __half_raw raw;
  __builtin_memcpy(&raw, &src, sizeof(raw));
  if (fp8_interpretation == __MACA_E4M3) {
    return __tl_cvt_half_bits_to_e4m3_fn(raw.x);
  } else {
    return __tl_cvt_half_bits_to_e5m2(raw.x);
  }
}

// Scalar bfloat16 -> fp8 (native MACA intrinsic; single cvt on supported HW).
TL_DEVICE __maca_fp8_storage_t
__tl_cvt_bfloat16_to_fp8(const __maca_bfloat16 src,
                         const __maca_fp8_interpretation_t fp8_interpretation) {
  __maca_bfloat16_raw raw;
  __builtin_memcpy(&raw, &src, sizeof(raw));
  return __maca_cvt_bfloat16raw_to_fp8(raw, __MACA_SATFINITE,
                                       fp8_interpretation);
}

// Scalar fp8 -> bfloat16.
TL_DEVICE __maca_bfloat16
__tl_cvt_fp8_to_bfloat16(const __maca_fp8_storage_t x,
                         const __maca_fp8_interpretation_t fp8_interpretation) {
  if (fp8_interpretation == __MACA_E4M3) {
    __maca_fp8_e4m3 e4;
    e4.__x = x;
    return __float2bfloat16(tl::__cvt_fp8_e4m3_to_float(e4));
  }
  __half_raw hr = __maca_cvt_fp8_to_halfraw(x, fp8_interpretation);
  half h;
  __builtin_memcpy(&h, &hr, sizeof(h));
  return __float2bfloat16(__half2float(h));
}

// e4m3x2 -> bfloat162
TL_DEVICE __maca_bfloat162
__tl_cvt_e4m3x2_to_bfloat162(const __maca_fp8x2_storage_t x) {
  __maca_fp8_e4m3 lo_e4, hi_e4;
  lo_e4.__x = static_cast<unsigned char>(x & 0xFFU);
  hi_e4.__x = static_cast<unsigned char>((x >> 8U) & 0xFFU);
  return __floats2bfloat162_rn(tl::__cvt_fp8_e4m3_to_float(lo_e4),
                               tl::__cvt_fp8_e4m3_to_float(hi_e4));
}

// e5m2x2 -> bfloat162
TL_DEVICE __maca_bfloat162
__tl_cvt_e5m2x2_to_bfloat162(const __maca_fp8x2_storage_t x) {
  half2 tmp = __maca_cvt_fp8x2_to_halfraw2(x, __MACA_E5M2);
  return __float22bfloat162_rn(make_float2((float)tmp.x, (float)tmp.y));
}

// bfloat162 -> e4m3x2 / e5m2x2
TL_DEVICE __maca_fp8x2_storage_t __tl_cvt_bfloat162_to_fp8x2(
    const __maca_bfloat162 src,
    const __maca_fp8_interpretation_t fp8_interpretation) {
  __maca_bfloat162_raw raw;
  __builtin_memcpy(&raw, &src, sizeof(raw));
  return __maca_cvt_bfloat16raw2_to_fp8x2(raw, __MACA_SATFINITE,
                                          fp8_interpretation);
}

// ==========================================================================
// FP8 E8M0 Related Conversions
// ==========================================================================

// e8m0 -> float
TL_DEVICE float __tl_cvt_e8m0_to_float(const unsigned char src) {
  uint32_t bits;
  if (src == 0xFFU) {
    bits = 0x7FC00000U; // Quiet NaN
  } else if (src == 0x00U) {
    bits = 0x00400000U; // 2^-127 (float32 subnormal)
  } else {
    bits = static_cast<uint32_t>(src) << 23U;
  }
  float out;
  __builtin_memcpy(&out, &bits, sizeof(out));
  return out;
}

// e8m0 -> bfloat16
TL_DEVICE bfloat16_t __tl_cvt_e8m0_to_bfloat16(const unsigned char src) {
  return static_cast<bfloat16_t>(__tl_cvt_e8m0_to_float(src));
}

// e8m0x2 -> bfloat16x2
TL_DEVICE __maca_bfloat162
__tl_cvt_e8m0x2_to_bfloat162(const __maca_fp8x2_storage_t src) {
  unsigned char lo = static_cast<unsigned char>(src & 0xFF);
  unsigned char hi = static_cast<unsigned char>((src >> 8) & 0xFF);
  float f_lo = __tl_cvt_e8m0_to_float(lo);
  float f_hi = __tl_cvt_e8m0_to_float(hi);
  return __floats2bfloat162_rn(f_lo, f_hi);
}

// int8 -> e8m0
TL_DEVICE unsigned char __tl_cvt_int8_to_e8m0(const int8_t src) {
  return __tl_cvt_integral_to_e8m0(src);
}

// int -> e8m0
TL_DEVICE unsigned char __tl_cvt_int_to_e8m0(const int src) {
  return __tl_cvt_integral_to_e8m0(src);
}

// float -> e8m0 (round |src| towards +infinity, saturate to 2^127, NaN -> 0xFF)
TL_DEVICE unsigned char __tl_cvt_float_to_e8m0(const float src) {
  uint32_t bits;
  __builtin_memcpy(&bits, &src, sizeof(bits));
  uint32_t exponent = (bits >> 23U) & 0xFFU;
  uint32_t mantissa = bits & 0x7FFFFFU;
  if (exponent == 0xFFU && mantissa != 0U) {
    return 0xFFU;
  }
  // Subnormals up to 2^-127 (mantissa <= 2^22) clip to exponent 0 (2^-127).
  if (exponent != 0xFFU && mantissa != 0U &&
      (exponent != 0U || mantissa > 0x400000U)) {
    ++exponent;
  }
  return static_cast<unsigned char>(exponent == 0xFFU ? 0xFEU : exponent);
}

// float2 -> e8m0x2
TL_DEVICE __maca_fp8x2_storage_t __tl_cvt_float2_to_e8m0x2(const float2 src) {
  unsigned char lo = __tl_cvt_float_to_e8m0(src.x);
  unsigned char hi = __tl_cvt_float_to_e8m0(src.y);
  return static_cast<__maca_fp8x2_storage_t>(lo) |
         (static_cast<__maca_fp8x2_storage_t>(hi) << 8);
}

// double -> e8m0 (convert binary64 directly without narrowing through float32)
TL_DEVICE unsigned char __tl_cvt_double_to_e8m0(const double src) {
  uint64_t bits;
  __builtin_memcpy(&bits, &src, sizeof(bits));
  int exponent = static_cast<int>((bits >> 52U) & 0x7FFULL);
  bool inexact = (bits & 0xFFFFFFFFFFFFFULL) != 0ULL;
  if (exponent == 0x7FF && inexact) {
    return 0xFFU;
  }
  int e8 = (exponent == 0) ? 0 : (exponent - 1023 + 127 + (inexact ? 1 : 0));
  return static_cast<unsigned char>(
      (exponent == 0x7FF || e8 > 254) ? 0xFE : (e8 < 0 ? 0 : e8));
}

// double2 -> e8m0x2
TL_DEVICE __maca_fp8x2_storage_t __tl_cvt_double2_to_e8m0x2(const double2 src) {
  unsigned char lo = __tl_cvt_double_to_e8m0(src.x);
  unsigned char hi = __tl_cvt_double_to_e8m0(src.y);
  return static_cast<__maca_fp8x2_storage_t>(lo) |
         (static_cast<__maca_fp8x2_storage_t>(hi) << 8);
}

// bfloat16 -> e8m0
TL_DEVICE unsigned char __tl_cvt_bfloat16_to_e8m0(const bfloat16_t src) {
  return __tl_cvt_float_to_e8m0(static_cast<float>(src));
}

// bfloat162 -> e8m0x2
TL_DEVICE __maca_fp8x2_storage_t
__tl_cvt_bfloat162_to_e8m0x2(const __maca_bfloat162 src) {
  const bfloat16_t *val_ptr = reinterpret_cast<const bfloat16_t *>(&src);

  float low_f = static_cast<float>(val_ptr[0]);
  float high_f = static_cast<float>(val_ptr[1]);

  unsigned char lo = __tl_cvt_float_to_e8m0(low_f);
  unsigned char hi = __tl_cvt_float_to_e8m0(high_f);

  return static_cast<__maca_fp8x2_storage_t>(lo) |
         (static_cast<__maca_fp8x2_storage_t>(hi) << 8);
}
