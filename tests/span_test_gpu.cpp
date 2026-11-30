// Copyright 2026 Pierre Talbot

#include <cassert>
#include <cstdio>
#include "battery/allocator.hpp"
#include "battery/span.hpp"
#include "battery/unique_ptr.hpp"
#include "battery/utility.hpp"
#include "battery/vector.hpp"

using namespace battery;

/** Each thread reads the element `i` of `in` and writes `2 * in[i] + i` in `out[i]`, through spans. */
__global__ void double_kernel(span<const int> in, span<int> out) {
  size_t i = threadIdx.x;
  if(i < in.size()) {
    out[i] = 2 * in[i] + static_cast<int>(i);
  }
}

/** A span built on the device, over a part of a vector. */
__global__ void subspan_kernel(vector<int, managed_allocator>* v, int* sum) {
  span<const int> s(v->data(), v->size());
  span<const int> sub = s.subspan(1, s.size() - 2);
  int total = 0;
  for(int x : sub) {
    total += x;
  }
  *sum = total;
}

void span_kernel_test() {
  const int n = 32;
  auto in = make_unique<vector<int, managed_allocator>, managed_allocator>(n);
  auto out = make_unique<vector<int, managed_allocator>, managed_allocator>(n);
  for(int i = 0; i < n; ++i) {
    (*in)[i] = i * 10;
  }
  double_kernel<<<1, n>>>(span<const int>(in->data(), in->size()), span<int>(out->data(), out->size()));
  CUDAEX(cudaDeviceSynchronize());
  for(int i = 0; i < n; ++i) {
    if((*out)[i] != 2 * i * 10 + i) {
      printf("out[%d] = %d, expected %d\n", i, (*out)[i], 2 * i * 10 + i);
      assert(false);
    }
  }
}

void span_built_on_device_test() {
  auto v = make_unique<vector<int, managed_allocator>, managed_allocator>(5);
  for(int i = 0; i < 5; ++i) {
    (*v)[i] = i + 1;
  }
  auto sum = make_unique<int, managed_allocator>(0);
  subspan_kernel<<<1, 1>>>(v.get(), sum.get());
  CUDAEX(cudaDeviceSynchronize());
  if(*sum != 2 + 3 + 4) {
    printf("sum = %d, expected 9\n", *sum);
    assert(false);
  }
}

int main() {
  span_kernel_test();
  span_built_on_device_test();
  return 0;
}
