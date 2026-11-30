// Copyright 2026 Pierre Talbot

#ifndef CUDA_BATTERY_SPAN_HPP
#define CUDA_BATTERY_SPAN_HPP

/** `battery::span` is a non-owning view on a contiguous sequence, usable on the host and on the device.
 * It is `cuda::std::span` when compiling with NVCC, and `std::span` otherwise (as `battery::tuple`).
 * Note that `battery::vector` has no iterators, so a span over a vector is built with `span(v.data(), v.size())`. */

#ifdef __NVCC__
  #include <cuda/std/span>
#else
  #include <span>
#endif

namespace battery {
#ifdef __NVCC__
  using cuda::std::span;
  using cuda::std::dynamic_extent;
#else
  using std::span;
  using std::dynamic_extent;
#endif
}

#endif
