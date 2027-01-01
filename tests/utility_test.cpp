// Copyright 2021 Pierre Talbot

#include <gtest/gtest.h>
#include "battery/utility.hpp"
#include "battery/vector.hpp"
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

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

TEST(Utility, Saturating) {
  EXPECT_EQ(battery::saturating_add(INT_MAX, 2), INT_MAX);
  EXPECT_EQ(battery::saturating_add(INT_MIN, -1), INT_MIN);
  EXPECT_EQ(battery::saturating_sub(INT_MIN, 2), INT_MIN);
  EXPECT_EQ(battery::saturating_sub(1u, 2u), 0u);
  EXPECT_EQ(battery::saturating_mul(INT_MIN, -1), INT_MAX);
  EXPECT_EQ(battery::saturating_mul(1LL << 32, 1LL << 31), LLONG_MAX);
  EXPECT_EQ(battery::saturating_mul(LLONG_MAX, -2LL), LLONG_MIN);
  EXPECT_EQ(battery::saturating_add(3, 4), 7);
}

TEST(Utility, IntegerRoots) {
  for(int r = 1; r <= 4; ++r) {
    for(int x = 0; x <= 2000; ++x) {
      int l = battery::iroots_down(x, r);
      EXPECT_LE(battery::ipow(l, r), x);
      EXPECT_GT(battery::ipow(l + 1, r), x);
      int u = battery::iroots_up(x, r);
      EXPECT_EQ(u, battery::ipow(l, r) == x ? l : l + 1);
    }
  }
  // The square (or the cube) of the root does not fit in the type, or the root is not exactly computed by `pow`.
  EXPECT_EQ(battery::iroots_up(46340 * 46340, 2), 46340);
  EXPECT_EQ(battery::iroots_up(1292 * 1292, 2), 1292);
  EXPECT_EQ(battery::iroots_down(INT_MAX, 2), 46340);
  EXPECT_EQ(battery::iroots_up(INT_MAX, 2), 46341);
  EXPECT_EQ(battery::iroots_up(1LL << 62, 2), 1LL << 31);
  EXPECT_EQ(battery::iroots_up((1LL << 62) + 1, 2), (1LL << 31) + 1);
  EXPECT_EQ(battery::iroots_up(3037000499LL * 3037000499LL, 2), 3037000499LL);
  EXPECT_EQ(battery::iroots_down(3037000499LL * 3037000499LL - 1, 2), 3037000498LL);
  EXPECT_EQ(battery::iroots_down(LLONG_MAX, 3), 2097151LL);
}

template <class T>
std::string printed(T x) {
  ::testing::internal::CaptureStdout();
  battery::print(x);
  return ::testing::internal::GetCapturedStdout();
}

/** The text printed is exactly the floating-point number: more digits do not change it, and it is read back to the same value. */
template <class T>
void exact_print_test(T x) {
  std::string s = printed(x);
  EXPECT_EQ(static_cast<T>(std::strtold(s.c_str(), nullptr)), x) << s;
  char more[2000];
  std::snprintf(more, sizeof(more), "%.1500g", static_cast<double>(x));
  EXPECT_EQ(s, more);
}

TEST(Utility, PrintExactFloatingPoint) {
  EXPECT_EQ(printed(0.5), "0.5");
  EXPECT_EQ(printed(-2.0), "-2");
  EXPECT_EQ(printed(-2.0f), "-2");
  EXPECT_EQ(printed(0.1), "0.1000000000000000055511151231257827021181583404541015625");
  EXPECT_EQ(printed(0.1f), "0.100000001490116119384765625");
  EXPECT_EQ(printed(16777215.0f), "16777215");
  EXPECT_EQ(printed(9007199254740991.0), "9007199254740991");
  for(double x : {0.1, 1e-7, 1e-60, -1.0/3.0, std::numeric_limits<double>::denorm_min(), std::numeric_limits<double>::min(),
    std::nextafter(std::numeric_limits<double>::min() * 2, 0.0), std::nextafter(std::numeric_limits<double>::min(), 0.0), std::numeric_limits<double>::max()})
  {
    exact_print_test<double>(x);
  }
  for(float x : {0.1f, 1e-7f, 1e-30f, -1.0f/3.0f, std::numeric_limits<float>::denorm_min(), std::numeric_limits<float>::min(),
    std::nextafter(std::numeric_limits<float>::min() * 2, 0.0f), std::nextafter(std::numeric_limits<float>::min(), 0.0f), std::numeric_limits<float>::max()})
  {
    exact_print_test<float>(x);
  }
}
