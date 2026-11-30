// Copyright 2026 Pierre Talbot

#include <gtest/gtest.h>
#include "battery/span.hpp"
#include "battery/vector.hpp"

using namespace battery;

TEST(Span, OverVector) {
  vector<int> v = {1, 2, 3, 4};
  span<int> s(v.data(), v.size());
  EXPECT_EQ(s.size(), 4);
  EXPECT_EQ(s.data(), v.data());
  for(size_t i = 0; i < s.size(); ++i) {
    EXPECT_EQ(s[i], v[i]);
  }
  // Writing through the span writes in the vector.
  s[2] = 30;
  EXPECT_EQ(v[2], 30);
  int sum = 0;
  for(int x : s) {
    sum += x;
  }
  EXPECT_EQ(sum, 1 + 2 + 30 + 4);
}

TEST(Span, ToConst) {
  vector<int> v = {5, 6, 7};
  span<int> s(v.data(), v.size());
  span<const int> c = s;
  EXPECT_EQ(c.size(), 3);
  EXPECT_EQ(c[1], 6);
  const vector<int>& cv = v;
  span<const int> c2(cv.data(), cv.size());
  EXPECT_EQ(c2.data(), c.data());
}

TEST(Span, Subspan) {
  vector<int> v = {0, 1, 2, 3, 4, 5};
  span<const int> s(v.data(), v.size());
  auto sub = s.subspan(2, 3);
  EXPECT_EQ(sub.size(), 3);
  EXPECT_EQ(sub[0], 2);
  EXPECT_EQ(sub[2], 4);
  EXPECT_EQ(s.subspan(4).size(), 2);
  EXPECT_EQ(s.first(2).back(), 1);
  EXPECT_EQ(s.last(1).front(), 5);
}

TEST(Span, Empty) {
  span<int> s;
  EXPECT_TRUE(s.empty());
  EXPECT_EQ(s.size(), 0);
  vector<int> v;
  span<int> s2(v.data(), v.size());
  EXPECT_TRUE(s2.empty());
}
