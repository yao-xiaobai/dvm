/**
 * Copyright 2024 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef BFLOAT16_H
#define BFLOAT16_H

// This file contains code from
// https://gitlab.com/libeigen/eigen/-/blob/ff174f79264d3f8dc0115dea7a288f98208b694f/Eigen/src/Core/arch/Default/BFloat16.h
// and https://github.com/oneapi-src/oneDNN/blob/2e4732679f0211bb311780d0f383cf2dce9baca7/src/common/bfloat16.hpp
// which are all licensed under the Apache License, Version 2.0

#include <array>
#include <cstdint>
#include <cmath>
#include <cfloat>
#include <cstring>
#include <type_traits>

namespace {
#define LOG2E 1.442695040888963407359924681001892137426645954152985934135449406931109219L

template <typename T, typename U>
static T bit_cast(const U &u) {
  static_assert(sizeof(T) == sizeof(U), "Bit-casting must preserve size.");
  static_assert(std::is_trivially_copyable<T>::value, "T must be trivially copyable.");
  static_assert(std::is_trivially_copyable<U>::value, "U must be trivially copyable.");

  T t;
  std::memcpy(&t, &u, sizeof(U));
  return t;
}
}  // namespace

namespace dvm {
class bfloat16 {
 private:
  using uint16_t = std::uint16_t;
  using uint32_t = std::uint32_t;

  uint16_t raw_bits_;

  // Converts the 32 bits of a normal float or zero to the bits of a bfloat16.
  static constexpr uint16_t convert_bits_of_normal_or_zero(const uint32_t bits) {
    return uint32_t{bits + uint32_t{0x7FFFU + (uint32_t{bits >> 16} & 1U)}} >> 16;
  }

 public:
  bfloat16() = default;

  explicit bfloat16(const uint16_t r) : raw_bits_(r) {}

  inline uint16_t value() { return raw_bits_; }

  bfloat16(float f) { (*this) = f; }

  bfloat16(double d) { (*this) = float(d); }

  template <typename IntegerType, typename SFINAE = typename std::enable_if<std::is_integral<IntegerType>::value>::type>
  explicit bfloat16(const IntegerType i)
      : raw_bits_{convert_bits_of_normal_or_zero(bit_cast<uint32_t>(static_cast<float>(i)))} {}

  template <typename IntegerType, typename SFINAE = typename std::enable_if<std::is_integral<IntegerType>::value>::type>
  bfloat16 &operator=(const IntegerType i) {
    // Call the converting constructor that is optimized for integer types,
    // followed by the fast defaulted move-assignment operator.
    return (*this) = bfloat16{i};
  }

  operator float() const {
    std::array<uint16_t, 2> iraw = {{0, raw_bits_}};
    return bit_cast<float>(iraw);
  }

  bfloat16 &operator+=(const float a) {
    (*this) = bfloat16{float{*this} + a};
    return *this;
  }

  bfloat16 &operator=(float f) {
    auto iraw = bit_cast<std::array<uint16_t, 2>>(f);
    switch (std::fpclassify(f)) {
      case FP_SUBNORMAL:
      case FP_ZERO:
        // sign preserving zero (denormal go to zero)
        raw_bits_ = iraw[1];
        raw_bits_ &= 0x8000;
        break;
      case FP_INFINITE:
        raw_bits_ = iraw[1];
        break;
      case FP_NAN:
        // truncate and set MSB of the mantissa force QNAN
        raw_bits_ = iraw[1];
        raw_bits_ |= 1 << 6;
        break;
      case FP_NORMAL:
        // round to nearest even and truncate
        const uint32_t rounding_bias = 0x00007FFF + (iraw[1] & 0x1);
        const uint32_t int_raw = bit_cast<uint32_t>(f) + rounding_bias;
        iraw = bit_cast<std::array<uint16_t, 2>>(int_raw);
        raw_bits_ = iraw[1];
        break;
    }

    return *this;
  }
};

static_assert(sizeof(bfloat16) == 2, "bfloat must be 2 bytes");

// Definitions for CPUs, mostly working through conversion
// to/from fp32.

inline bfloat16 operator+(const bfloat16 &a, const bfloat16 &b) { return bfloat16(float(a) + float(b)); }
inline bfloat16 operator+(const bfloat16 &a, const int &b) { return bfloat16(float(a) + static_cast<float>(b)); }
inline bfloat16 operator+(const int &a, const bfloat16 &b) { return bfloat16(static_cast<float>(a) + float(b)); }
inline bfloat16 operator*(const bfloat16 &a, const bfloat16 &b) { return bfloat16(float(a) * float(b)); }
inline bfloat16 operator-(const bfloat16 &a, const bfloat16 &b) { return bfloat16(float(a) - float(b)); }
inline bfloat16 operator/(const bfloat16 &a, const bfloat16 &b) { return bfloat16(float(a) / float(b)); }
inline bfloat16 operator-(const bfloat16 &a) {
  uint16_t x = bit_cast<uint16_t>(a) ^ 0x8000;
  return bit_cast<bfloat16>(x);
}
inline bfloat16 &operator+=(bfloat16 &a, const bfloat16 &b) {
  a = bfloat16(float(a) + float(b));
  return a;
}
inline bfloat16 &operator*=(bfloat16 &a, const bfloat16 &b) {
  a = bfloat16(float(a) * float(b));
  return a;
}
inline bfloat16 &operator-=(bfloat16 &a, const bfloat16 &b) {
  a = bfloat16(float(a) - float(b));
  return a;
}
inline bfloat16 &operator/=(bfloat16 &a, const bfloat16 &b) {
  a = bfloat16(float(a) / float(b));
  return a;
}
inline bfloat16 operator++(bfloat16 &a) {
  a += bfloat16(1);
  return a;
}
inline bfloat16 operator--(bfloat16 &a) {
  a -= bfloat16(1);
  return a;
}
inline bfloat16 operator++(bfloat16 &a, int) {
  bfloat16 original_value = a;
  ++a;
  return original_value;
}
inline bfloat16 operator--(bfloat16 &a, int) {
  bfloat16 original_value = a;
  --a;
  return original_value;
}
inline bool operator==(const bfloat16 &a, const bfloat16 &b) { return float(a) == float(b); }
inline bool operator!=(const bfloat16 &a, const bfloat16 &b) { return !(a == b); }
inline bool operator<(const bfloat16 &a, const bfloat16 &b) { return float(a) < float(b); }
inline bool operator<=(const bfloat16 &a, const bfloat16 &b) { return float(a) <= float(b); }
inline bool operator>(const bfloat16 &a, const bfloat16 &b) { return float(a) > float(b); }
inline bool operator>=(const bfloat16 &a, const bfloat16 &b) { return float(a) >= float(b); }

// --- standard functions ---

inline bool(isinf)(const bfloat16 &a) {
  using std::isinf;
  return (isinf)(float(a));
}
inline bool(isnan)(const bfloat16 &a) {
  using std::isnan;
  return (isnan)(float(a));
}
inline bool(isfinite)(const bfloat16 &a) { return !(isinf(a)) && !(isnan(a)); }

inline bfloat16 abs(const bfloat16 &a) {
  uint16_t x = bit_cast<uint16_t>(a) & 0x7FFF;
  return bit_cast<bfloat16>(x);
}
inline bfloat16 exp(const bfloat16 &a) { return bfloat16(::expf(float(a))); }
inline bfloat16 expm1(const bfloat16 &a) { return bfloat16(float(::expm1(float(a)))); }
inline bfloat16 log(const bfloat16 &a) { return bfloat16(::logf(float(a))); }
inline bfloat16 log1p(const bfloat16 &a) { return bfloat16(float(::log1p(float(a)))); }
inline bfloat16 log10(const bfloat16 &a) { return bfloat16(::log10f(float(a))); }
inline bfloat16 log2(const bfloat16 &a) { return bfloat16(static_cast<float>(LOG2E) * ::logf(float(a))); }
inline bfloat16 sqrt(const bfloat16 &a) { return bfloat16(::sqrtf(float(a))); }
inline bfloat16 pow(const bfloat16 &a, const bfloat16 &b) { return bfloat16(::powf(float(a), float(b))); }
inline bfloat16 atan2(const bfloat16 &a, const bfloat16 &b) { return bfloat16(::atan2f(float(a), float(b))); }
inline bfloat16 sin(const bfloat16 &a) { return bfloat16(::sinf(float(a))); }
inline bfloat16 cos(const bfloat16 &a) { return bfloat16(::cosf(float(a))); }
inline bfloat16 tan(const bfloat16 &a) { return bfloat16(::tanf(float(a))); }
inline bfloat16 asin(const bfloat16 &a) { return bfloat16(::asinf(float(a))); }
inline bfloat16 acos(const bfloat16 &a) { return bfloat16(::acosf(float(a))); }
inline bfloat16 atan(const bfloat16 &a) { return bfloat16(::atanf(float(a))); }
inline bfloat16 sinh(const bfloat16 &a) { return bfloat16(::sinhf(float(a))); }
inline bfloat16 cosh(const bfloat16 &a) { return bfloat16(::coshf(float(a))); }
inline bfloat16 tanh(const bfloat16 &a) { return bfloat16(::tanhf(float(a))); }
inline bfloat16 asinh(const bfloat16 &a) { return bfloat16(::asinhf(float(a))); }
inline bfloat16 acosh(const bfloat16 &a) { return bfloat16(::acoshf(float(a))); }
inline bfloat16 atanh(const bfloat16 &a) { return bfloat16(::atanhf(float(a))); }
inline bfloat16 floor(const bfloat16 &a) { return bfloat16(::floorf(float(a))); }
inline bfloat16 ceil(const bfloat16 &a) { return bfloat16(::ceilf(float(a))); }
inline bfloat16 rint(const bfloat16 &a) { return bfloat16(::rintf(float(a))); }
inline bfloat16 round(const bfloat16 &a) { return bfloat16(::roundf(float(a))); }
inline bfloat16 trunc(const bfloat16 &a) { return bfloat16(::truncf(float(a))); }
inline bfloat16 fmod(const bfloat16 &a, const bfloat16 &b) { return bfloat16(::fmodf(float(a), float(b))); }

inline bfloat16(min)(const bfloat16 &a, const bfloat16 &b) {
  const float f1 = static_cast<float>(a);
  const float f2 = static_cast<float>(b);
  return f2 < f1 ? b : a;
}

inline bfloat16(max)(const bfloat16 &a, const bfloat16 &b) {
  const float f1 = static_cast<float>(a);
  const float f2 = static_cast<float>(b);
  return f1 < f2 ? b : a;
}

inline bfloat16 fmin(const bfloat16 &a, const bfloat16 &b) {
  const float f1 = static_cast<float>(a);
  const float f2 = static_cast<float>(b);
  return bfloat16(::fminf(f1, f2));
}

inline bfloat16 fmax(const bfloat16 &a, const bfloat16 &b) {
  const float f1 = static_cast<float>(a);
  const float f2 = static_cast<float>(b);
  return bfloat16(::fmaxf(f1, f2));
}

inline std::ostream &operator<<(std::ostream &os, const bfloat16 &v) {
  os << static_cast<float>(v);
  return os;
}

}  // namespace dvm

#endif
