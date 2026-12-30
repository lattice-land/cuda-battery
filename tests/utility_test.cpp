// Copyright 2021 Pierre Talbot

#include <gtest/gtest.h>
#include "battery/utility.hpp"
#include "battery/vector.hpp"
#include <climits>
#include <cmath>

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
