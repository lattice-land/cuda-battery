// Copyright 2021 Pierre Talbot

#include <gtest/gtest.h>
#include "battery/utility.hpp"
#include "battery/vector.hpp"
#include <climits>
#include <cmath>
#include <functional>
#include <vector>

using namespace battery;

TEST(Utility, Swap) {
  int i = 0;
  int j = 1;
  battery::swap(i, j);
  EXPECT_EQ(i, 1);
  EXPECT_EQ(j, 0);
  int *ip = &i;
  int *jp = &j;
  battery::swap(ip, jp);
  EXPECT_EQ(ip, &j);
  EXPECT_EQ(jp, &i);
  battery::swap(*ip, *jp);
  EXPECT_EQ(i, 0);
  EXPECT_EQ(j, 1);
}

TEST(Utility, Limits) {
  EXPECT_EQ(limits<int>::neg_inf(), -INT_MAX - 1);
  EXPECT_EQ(limits<int>::inf(), INT_MAX);
  EXPECT_EQ(limits<float>::neg_inf(), -INFINITY);
  EXPECT_EQ(limits<float>::inf(), INFINITY);
}

TEST(Utility, Strlen) {
  EXPECT_EQ(battery::strlen("abc"), 3);
  EXPECT_EQ(battery::strlen(""), 0);
  EXPECT_EQ(battery::strlen("1"), 1);
}

// Saturating arithmetic.

static_assert(battery::saturating_add(INT_MAX, 1) == INT_MAX);
static_assert(battery::saturating_sub(INT_MIN, 1) == INT_MIN);
static_assert(battery::saturating_mul(INT_MIN, -1) == INT_MAX);
static_assert(battery::saturating_sub(0u, 1u) == 0u);
static_assert(battery::saturating_mul(LLONG_MAX, -2LL) == LLONG_MIN);
static_assert(battery::impl::saturating_add(INT_MAX, 1) == INT_MAX);
static_assert(battery::impl::saturating_sub(INT_MIN, 1) == INT_MIN);
static_assert(battery::impl::saturating_mul(INT_MIN, -1) == INT_MAX);
static_assert(battery::impl::saturating_sub(0u, 1u) == 0u);
static_assert(battery::impl::saturating_mul(LLONG_MAX, -2LL) == LLONG_MIN);

#ifdef __SIZEOF_INT128__

/** Reference implementation: exact computation on 128-bit integers, then clamping. */
template<class T, class Op>
T expected_saturating(T x, T y, Op op) {
  using W = std::conditional_t<std::is_signed_v<T>, __int128, unsigned __int128>;
  // Unsigned subtraction is performed on signed integers to detect the underflow.
  using V = std::conditional_t<std::is_same_v<Op, std::minus<>>, __int128, W>;
  const V r = op(static_cast<V>(x), static_cast<V>(y));
  if(r > static_cast<V>(std::numeric_limits<T>::max())) { return std::numeric_limits<T>::max(); }
  if(r < static_cast<V>(std::numeric_limits<T>::min())) { return std::numeric_limits<T>::min(); }
  return static_cast<T>(r);
}

/** All pairs of values around the bounds of `T`, around the square root of its bounds (where the multiplication starts overflowing), and some pseudo-random values. */
template<class T>
void test_saturating() {
  using L = std::numeric_limits<T>;
  const T lsqrt = static_cast<T>(T{1} << (L::digits / 2));
  const T usqrt = static_cast<T>(T{1} << ((L::digits + 1) / 2));
  std::vector<T> values = {T{0}, T{1}, T{2}, T{3}, L::max(), static_cast<T>(L::max() - 1),
    static_cast<T>(L::max() / 2), static_cast<T>(L::max() / 2 + 1),
    lsqrt, static_cast<T>(lsqrt - 1), static_cast<T>(lsqrt + 1),
    usqrt, static_cast<T>(usqrt - 1), static_cast<T>(usqrt + 1)};
  if constexpr(std::is_signed_v<T>) {
    for(T v : std::vector<T>(values.begin(), values.end())) {
      values.push_back(static_cast<T>(-v));
    }
    values.insert(values.end(), {L::min(), static_cast<T>(L::min() + 1), static_cast<T>(L::min() / 2), static_cast<T>(L::min() / 2 - 1)});
  }
  unsigned long long seed = 42;
  for(int i = 0; i < 10; ++i) {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    values.push_back(static_cast<T>(seed >> (64 - sizeof(T) * CHAR_BIT)));
  }
  for(T x : values) {
    for(T y : values) {
      const T add = expected_saturating(x, y, std::plus<>{});
      const T sub = expected_saturating(x, y, std::minus<>{});
      const T mul = expected_saturating(x, y, std::multiplies<>{});
      EXPECT_EQ(battery::saturating_add(x, y), add) << +x << " + " << +y;
      EXPECT_EQ(battery::saturating_sub(x, y), sub) << +x << " - " << +y;
      EXPECT_EQ(battery::saturating_mul(x, y), mul) << +x << " * " << +y;
      EXPECT_EQ(battery::impl::saturating_add(x, y), add) << +x << " + " << +y;
      EXPECT_EQ(battery::impl::saturating_sub(x, y), sub) << +x << " - " << +y;
      EXPECT_EQ(battery::impl::saturating_mul(x, y), mul) << +x << " * " << +y;
    }
  }
}

TEST(Utility, Saturating) {
  test_saturating<signed char>();
  test_saturating<unsigned char>();
  test_saturating<short>();
  test_saturating<unsigned short>();
  test_saturating<int>();
  test_saturating<unsigned int>();
  test_saturating<long int>();
  test_saturating<unsigned long int>();
  test_saturating<long long int>();
  test_saturating<unsigned long long int>();
}

#endif
