// Copyright 2021 Pierre Talbot, Frédéric Pinel

#ifndef CUDA_BATTERY_UTILITY_HPP
#define CUDA_BATTERY_UTILITY_HPP

#include <cstdio>
#include <cassert>
#include <limits>
#include <climits>
#include <algorithm>
#include <cstring>
#include <cmath>
#include <cfenv>
#include <bit>

#ifdef __NVCC__
  #include <cuda/std/bit>
  #include <cuda/std/numeric>
#else
  #include <numeric>
#endif

namespace battery {
#ifdef __NVCC__
  using cuda::std::midpoint;
  using cuda::std::saturating_add;
  using cuda::std::saturating_sub;
  using cuda::std::saturating_mul;
#else
  using std::midpoint;
  using std::saturating_add;
  using std::saturating_sub;
  using std::saturating_mul;
#endif
}

namespace battery {
#ifdef __NVCC__
  using cuda::std::has_single_bit;
#else
  using std::has_single_bit;
#endif
}

#ifdef __CUDACC__
  #define CUDA_GLOBAL __global__

  #ifdef REDUCE_PTX_SIZE
    /** `NI` stands for noinline, to hint `nvcc` the function should not be inlined. */
    #define NI __noinline__
  #else
    #define NI
  #endif

  /** Request a function to be inlined. */
  #define INLINE __forceinline__

  /** `CUDA` is a macro indicating that a function can be executed on a GPU. It is defined to `__device__ __host__` when the code is compiled with `nvcc`. */
  #define CUDA __device__ __host__

  namespace battery {
  namespace impl {
    CUDA NI inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true) {
      if (code != cudaSuccess) {
        printf("%s:%d CUDA runtime error %s\n", file, line, cudaGetErrorString(code));
        if (abort) {
          #ifdef __CUDA_ARCH__
            assert(0);
          #else
            exit(code);
          #endif
        }
      }
    }
  }}

  /** A macro checking the result of a CUDA API call.
   * It prints an error message if an error occured.
  */
  #define CUDAE(result) { ::battery::impl::gpuAssert((result), __FILE__, __LINE__, false); }

  /** Similar to CUDAE but abort the computation in addition, either with `assert` (GPU) or `exit` (CPU).
  */
  #define CUDAEX(result) { ::battery::impl::gpuAssert((result), __FILE__, __LINE__, true); }

#else
  #define CUDA_GLOBAL
  #define CUDA
  #define CUDAE(S) S
  #define CUDAEX(S) S
  #define NI
  #define INLINE inline
#endif

namespace battery {

namespace impl {
  template<class T> CUDA constexpr inline void swap(T& a, T& b) {
    T c(std::move(a));
    a = std::move(b);
    b = std::move(c);
  }

  CUDA constexpr inline size_t strlen(const char* str) {
    size_t n = 0;
    while(str[n] != '\0') { ++n; }
    return n;
  }

  /** See https://stackoverflow.com/a/34873406/2231159 */
  CUDA constexpr inline int strcmp(const char* s1, const char* s2) {
    while(*s1 && (*s1 == *s2)) {
      s1++;
      s2++;
    }
    return static_cast<unsigned char>(*s1) - static_cast<unsigned char>(*s2);
  }
}

template<class T> CUDA constexpr inline void swap(T& a, T& b) {
  #ifdef __CUDA_ARCH__
    impl::swap(a, b);
  #else
    std::swap(a, b);
  #endif
}

CUDA inline size_t strlen(const char* str) {
  #ifdef __CUDA_ARCH__
    return impl::strlen(str);
  #else
    return std::strlen(str);
  #endif
}

/** See https://stackoverflow.com/a/34873406/2231159 */
CUDA inline int strcmp(const char* s1, const char* s2) {
  #ifdef __CUDA_ARCH__
    return impl::strcmp(s1, s2);
  #else
    return std::strcmp(s1, s2);
  #endif
}

template<class T> CUDA INLINE constexpr T min(T a, T b) {
  #ifdef __CUDA_ARCH__
    // When C++23 is available
    // if !consteval { return ::min(a, b); }
    // else { return std::min(a, b); }
    // return  a < b ? a : b;
    return ::min(a, b);
  #else
    return std::min(a, b);
  #endif
}

template<class T> CUDA INLINE constexpr T max(T a, T b) {
  #ifdef __CUDA_ARCH__
    // When C++23 is available
    // if !consteval { return ::max(a, b); }
    // else { return std::max(a, b); }
    // return a > b ? a : b;
    return ::max(a, b); // a > b ? a : b;
  #else
    return std::max(a, b);
  #endif
}

template<class T> CUDA constexpr T isnan(T a) {
  #ifdef __CUDA_ARCH__
    return ::isnan(a);
  #else
    return std::isnan(a);
  #endif
}

CUDA constexpr double pow(double a, double b) {
  #ifdef __CUDA_ARCH__
    return ::pow(a, b);
  #else
    return std::pow(a, b);
  #endif
}

#ifdef _MSC_VER
// MSVC omits constexpr for nextafter (officially not available until C++23)
# define CONSTEXPR_NEXTAFTER
#else
# define CONSTEXPR_NEXTAFTER constexpr
#endif

CUDA CONSTEXPR_NEXTAFTER inline float nextafter(float f, float dir) {
  #ifdef __CUDA_ARCH__
    return ::nextafterf(f, dir);
  #else
    return std::nextafterf(f, dir);
  #endif
}

CUDA CONSTEXPR_NEXTAFTER inline double nextafter(double f, double dir) {
  #ifdef __CUDA_ARCH__
    return ::nextafter(f, dir);
  #else
    return std::nextafter(f, dir);
  #endif
}

/** `limits` is a structure to get "infinity points" of primitive types including integers.
 * For floating-point numbers, we use their built-in representation of infinity.
 * For integers, we use the minimal and maximal values of the underlying type to represent infinities.
 * When converting using `ru_cast` and `rd_cast`, the infinities will be preserved across types.
 */
template<class T>
struct limits {
  static constexpr T neg_inf() {
    if constexpr (std::is_floating_point<T>()) {
      return -std::numeric_limits<T>::infinity();
    }
    return std::numeric_limits<T>::min();
  }
  static constexpr T inf() {
    if constexpr (std::is_floating_point<T>()) {
      return std::numeric_limits<T>::infinity();
    }
    return std::numeric_limits<T>::max();
  }
};

#define MAP_LIMITS(x, From, To) \
  if(x == 0) { return 0; } \
  if(x == limits<From>::neg_inf()) {\
    return limits<To>::neg_inf();   \
  }                             \
  if(x == limits<From>::inf()) {\
    return limits<To>::inf();   \
  }

/** Cast the variable `x` from type `From` to type `To` following upper rounding rule (cast in the direction of infinity).
  Minimal and maximal values of `From` are interpreted as infinities, and are therefore mapped to the infinities of the new types accordingly (e.g., float INF maps to int MAX_INT).

  - On CPU: Rounding mode is UPWARD after this operation.
  - On GPU: CUDA intrinsics are used.

  Overflow: Nothing is done to prevent overflow, it mostly behaves as with `static_cast`. */
template<class To, class From, bool map_limits = true>
CUDA NI constexpr To ru_cast(From x) {
  static_assert(std::is_integral_v<From> || std::is_floating_point_v<From>);
  static_assert(std::is_integral_v<To> || std::is_floating_point_v<To>);
  if constexpr(std::is_same_v<To, From>) {
    return x;
  }
  if constexpr(map_limits) {
    MAP_LIMITS(x, From, To)
  }
  #ifdef __CUDA_ARCH__
    // Integer to floating-point number cast.
    if constexpr(std::is_integral_v<From> && std::is_floating_point_v<To>) {
      if constexpr(std::is_same_v<From, unsigned long long>) {
        if constexpr(std::is_same_v<To, float>) {
          return __ull2float_ru(x);
        }
        else if constexpr(std::is_same_v<To, double>) {
          return __ull2double_ru(x);
        }
        else {
          static_assert(std::is_same_v<To, float>, "Unsupported combination of types in ru_cast.");
        }
      }
      else if constexpr(std::is_same_v<From, int>) {
        if constexpr(std::is_same_v<To, float>) {
          return __int2float_ru(x);
        }
        else if constexpr(std::is_same_v<To, double>) {
          return __int2double_rn(x);
        }
        else {
          static_assert(std::is_same_v<To, float>, "Unsupported combination of types in ru_cast.");
        }
      }
      else {
        static_assert(sizeof(long long int) >= sizeof(From));
        if constexpr(std::is_same_v<To, float>) {
          return __ll2float_ru(x);
        }
        else if constexpr(std::is_same_v<To, double>) {
          return __ll2double_ru(x);
        }
        else {
          static_assert(std::is_same_v<To, float>, "Unsupported combination of types in ru_cast.");
        }
      }
    }
    // Floating-point number to integer number.
    else if constexpr(std::is_floating_point_v<From> && std::is_integral_v<To>) {
      if constexpr(std::is_same_v<From, float>) {
        return static_cast<To>(__float2ll_ru(x));
      }
      else if constexpr(std::is_same_v<From, double>) {
        return static_cast<To>(__double2ll_ru(x));
      }
      else {
        static_assert(std::is_same_v<From, float>, "Unsupported combination of types in ru_cast.");
      }
    }
    // Floating-point to floating-point.
    else if constexpr(std::is_same_v<From, double> && std::is_same_v<To, float>) {
      return __double2float_ru(x);
    }
  #else
    // Integer to floating-point number cast.
    if constexpr(std::is_integral_v<From> && std::is_floating_point_v<To>) {
      #if !defined(__GNUC__) && !defined(_MSC_VER)
        #pragma STDC FENV_ACCESS ON
      #endif
      int r = std::fesetround(FE_UPWARD);
      assert(r == 0);
      return static_cast<To>(x);
    }
    // Floating-point number to integer number.
    else if constexpr(std::is_floating_point_v<From> && std::is_integral_v<To>) {
      return static_cast<To>(std::ceil(x));
    }
    // Floating-point to floating-point.
    else if constexpr(std::is_same_v<From, double> && std::is_same_v<To, float>) {
      #if !defined(__GNUC__) && !defined(_MSC_VER)
        #pragma STDC FENV_ACCESS ON
      #endif
      int r = std::fesetround(FE_UPWARD);
      assert(r == 0);
      return static_cast<To>(x);
    }
  #endif
  return static_cast<To>(x);
}

/** Cast the variable `x` from type `From` to type `To` following down rounding rule (cast in the direction of negative infinity).
  Minimal and maximal values of `From` are interpreted as infinities, and are therefore mapped to the infinities of the new types accordingly (e.g., float INF maps to int MAX_INT).

  - On CPU: Rounding mode is DOWNWARD after this operation.
  - On GPU: CUDA intrinsics are used.

  Overflow: Nothing is done to prevent overflow, it mostly behaves as with `static_cast`. */
template<class To, class From, bool map_limits=true>
CUDA NI constexpr To rd_cast(From x) {
  static_assert(std::is_integral_v<From> || std::is_floating_point_v<From>);
  static_assert(std::is_integral_v<To> || std::is_floating_point_v<To>);
  if constexpr(std::is_same_v<To, From>) {
    return x;
  }
  if constexpr(map_limits) {
    MAP_LIMITS(x, From, To)
  }
  #ifdef __CUDA_ARCH__
    // Integer to floating-point number cast.
    if constexpr(std::is_integral_v<From> && std::is_floating_point_v<To>) {
      if constexpr(std::is_same_v<From, unsigned long long>) {
        if constexpr(std::is_same_v<To, float>) {
          return __ull2float_rd(x);
        }
        else if constexpr(std::is_same_v<To, double>) {
          return __ull2double_rd(x);
        }
        else {
          static_assert(std::is_same_v<To, float>, "Unsupported combination of types in rd_cast.");
        }
      }
      else if constexpr(std::is_same_v<From, int>) {
        if constexpr(std::is_same_v<To, float>) {
          return __int2float_rd(x);
        }
        else if constexpr(std::is_same_v<To, double>) {
          return __int2double_rn(x);
        }
        else {
          static_assert(std::is_same_v<To, float>, "Unsupported combination of types in rd_cast.");
        }
      }
      else {
        static_assert(sizeof(long long int) >= sizeof(From));
        if constexpr(std::is_same_v<To, float>) {
          return __ll2float_rd(x);
        }
        else if constexpr(std::is_same_v<To, double>) {
          return __ll2double_rd(x);
        }
        else {
          static_assert(std::is_same_v<To, float>, "Unsupported combination of types in rd_cast.");
        }
      }
    }
    // Floating-point number to integer number.
    else if constexpr(std::is_floating_point_v<From> && std::is_integral_v<To>) {
      if constexpr(std::is_same_v<From, float>) {
        return static_cast<To>(__float2ll_rd(x));
      }
      else if constexpr(std::is_same_v<From, double>) {
        return static_cast<To>(__double2ll_rd(x));
      }
      else {
        static_assert(std::is_same_v<To, float>, "Unsupported combination of types in rd_cast.");
      }
    }
    // Floating-point to floating-point.
    else if constexpr(std::is_same_v<From, double> && std::is_same_v<To, float>) {
      return __double2float_rd(x);
    }
  #else
    // Integer to floating-point number cast.
    if constexpr(std::is_integral_v<From> && std::is_floating_point_v<To>) {
      #if !defined(__GNUC__) && !defined(_MSC_VER)
        #pragma STDC FENV_ACCESS ON
      #endif
      int r = std::fesetround(FE_DOWNWARD);
      assert(r == 0);
      return static_cast<To>(x);
    }
    // Floating-point number to integer number.
    else if constexpr(std::is_floating_point_v<From> && std::is_integral_v<To>) {
      return static_cast<To>(std::floor(x));
    }
    // Floating-point to floating-point.
    else if constexpr(std::is_same_v<From, double> && std::is_same_v<To, float>) {
      #if !defined(__GNUC__) && !defined(_MSC_VER)
        #pragma STDC FENV_ACCESS ON
      #endif
      int r = std::fesetround(FE_DOWNWARD);
      assert(r == 0);
      return static_cast<To>(x);
    }
  #endif
  return static_cast<To>(x);
}

template<class T>
CUDA NI constexpr int popcount(T x) {
  static_assert(std::is_integral_v<T> && std::is_unsigned_v<T>, "popcount only works on unsigned integers");
  #ifdef __CUDA_ARCH__
    if constexpr(std::is_same_v<T, unsigned int>) {
      return __popc(x);
    }
    else if constexpr(std::is_same_v<T, unsigned long long>) {
      return __popcll(x);
    }
    else {
      return __popcll(static_cast<unsigned long long>(x));
    }
  #elif __cpp_lib_bitops
    return std::popcount(x);
  #else
    int c = 0;
    for(int i = 0; i < sizeof(T) * CHAR_BIT && x != 0; ++i) {
      c += (x & 1);
      x >>= 1;
    }
    return c;
  #endif
}

template<class T>
CUDA NI constexpr int countl_zero(T x) {
  static_assert(std::is_integral_v<T> && std::is_unsigned_v<T>, "countl_zero only works on unsigned integers");
  #ifdef __CUDA_ARCH__
    // If the size of `T` is smaller than `int` or `long long int` we must remove the extra zeroes that are added after conversion.
    if constexpr(sizeof(T) <= sizeof(int)) {
      return __clz(x) - ((sizeof(int) - sizeof(T)) * CHAR_BIT);
    }
    else if constexpr(sizeof(T) <= sizeof(long long int)) {
      return __clzll(x) - ((sizeof(long long int) - sizeof(T)) * CHAR_BIT);
    }
    else {
      static_assert(sizeof(T) < sizeof(long long int), "countX_Y (CUDA version) only supports types smaller than long long int.");
    }
  #elif __cpp_lib_bitops
    return std::countl_zero(x);
  #else
    int c = 0;
    constexpr int bits = sizeof(T) * CHAR_BIT;
    constexpr T mask = (T)1 << (bits - 1);
    for(int i = 0; i < bits && (x & mask) == 0; ++i) {
      c += (x & mask) == 0;
      x <<= 1;
    }
    return c;
  #endif
}

template<class T>
CUDA NI constexpr int countl_one(T x) {
  static_assert(std::is_integral_v<T> && std::is_unsigned_v<T>, "countl_one only works on unsigned integers");
  #ifdef __CUDA_ARCH__
    return countl_zero((T)~x);
  #elif __cpp_lib_bitops
    return std::countl_one(x);
  #else
    int c = 0;
    constexpr int bits = sizeof(T) * CHAR_BIT;
    constexpr T mask = (T)1 << (bits - 1);
    for(int i = 0; i < bits && (x & mask) > 0; ++i) {
      c += (x & mask) > 0;
      x <<= 1;
    }
    return c;
  #endif
}

template<class T>
CUDA NI constexpr int countr_zero(T x) {
  static_assert(std::is_integral_v<T> && std::is_unsigned_v<T>, "countl_zero only works on unsigned integers");
  #ifdef __CUDA_ARCH__
    if(x == 0) {
      return sizeof(T) * CHAR_BIT;
    }
    if constexpr(sizeof(T) <= sizeof(int)) {
      return __ffs(x) - 1;
    }
    else if constexpr(sizeof(T) <= sizeof(long long int)) {
      return __ffsll(x) - 1;
    }
    else {
      static_assert(sizeof(T) < sizeof(long long int), "countr_zero (CUDA version) only supports types smaller or equal to long long int.");
    }
  #elif __cpp_lib_bitops
    return std::countr_zero(x);
  #else
    int c = 0;
    constexpr int bits = sizeof(T) * CHAR_BIT;
    constexpr T mask = 1;
    for(int i = 0; i < bits && (x & mask) == 0; ++i) {
      c += (x & mask) == 0;
      x >>= 1;
    }
    return c;
  #endif
}

template<class T>
CUDA NI constexpr int countr_one(T x) {
  static_assert(std::is_integral_v<T> && std::is_unsigned_v<T>, "countr_one only works on unsigned integers");
  #ifdef __CUDA_ARCH__
    return countr_zero((T)~x);
  #elif __cpp_lib_bitops
    return std::countr_one(x);
  #else
    int c = 0;
    constexpr int bits = sizeof(T) * CHAR_BIT;
    constexpr T mask = 1;
    for(int i = 0; i < bits && (x & mask) > 0; ++i) {
      c += (x & mask) > 0;
      x >>= 1;
    }
    return c;
  #endif
}

/** Signum function, https://stackoverflow.com/a/4609795/2231159 */
template <class T>
CUDA INLINE constexpr int signum(T val) {
  return (T(0) < val) - (val < T(0));
}

template <class T>
CUDA INLINE constexpr bool same_sign(T x, T y) {
  return (x < T(0)) == (y < T(0));
}

/** Precondition: T is an integer with b >= 0.*/
template <class T>
CUDA NI constexpr T ipow(T a, T b) {
  static_assert(std::is_integral_v<T>, "ipow is only working on integer value.");
  assert(b >= 0);
  if(b == 2) {
    return a*a;
  }
  // Code taken from GeCode implementation.
  T p = 1;
  do {
    if (b % 2 == 0) {
      a *= a;
      b >>= 1;
    } else {
      p *= a;
      b--;
    }
  } while (b > 0);
  return p;
}

namespace impl {
  /** \return `true` if `b^r <= x`, without computing `b^r` if it overflows.
   * \pre `b > 0` and `x >= 0`. */
  template <class T>
  CUDA constexpr bool ipow_leq(T b, int r, T x) {
    T p = 1;
    for(int i = 0; i < r; ++i) {
      if(p > x / b) { return false; } // p * b > x
      p *= b;
    }
    return true;
  }
}

/** The `r`-th root of `x` rounded down: the largest `l` such that `l^r <= x`.
 * The result is exact for all `x`, and no intermediate computation overflows.
 * \pre `x >= 0` and `r >= 1`. */
template <class T>
CUDA constexpr T iroots_down(T x, int r) {
  static_assert(std::is_integral_v<T>, "iroots_down is only working on integer value.");
  assert(x >= T{0} && r >= 1);
  // Invariant: `l^r <= x` and `(u+1)^r > x`.
  T l = 0;
  T u = x;
  while(l < u) {
    T m = u - (u - l) / 2; // l < m <= u
    if(impl::ipow_leq(m, r, x)) { l = m; }
    else { u = m - 1; }
  }
  return l;
}

/** The `r`-th root of `x` rounded up: the smallest `u` such that `u^r >= x`.
 * \pre `x >= 0` and `r >= 1`. */
template <class T>
CUDA constexpr T iroots_up(T x, int r) {
  static_assert(std::is_integral_v<T>, "iroots_up is only working on integer value.");
  if(x == T{0}) { return 0; }
  return iroots_down<T>(x - 1, r) + 1;
}

#define FLOAT_ARITHMETIC_CUDA_IMPL(name, cudaname)   \
  if constexpr(std::is_same_v<T, float>) {           \
    return __f ## cudaname(x, y);                    \
  }                                                  \
  else if constexpr(std::is_same_v<T, double>) {     \
    return __d ## cudaname(x, y);                    \
  }                                                  \
  else {                                             \
    static_assert(std::is_same_v<T, float>, #name " (CUDA version) only support float or double types."); \
  }

#define FLOAT_ARITHMETIC_CPP_IMPL(cppop, cppround) \
  int r = std::fesetround(cppround);              \
  assert(r == 0);                                  \
  return x cppop y;

template <class T>
CUDA constexpr T add_up(T x, T y) {
  #ifdef __CUDA_ARCH__
    FLOAT_ARITHMETIC_CUDA_IMPL(add_up, add_ru)
  #else
    #if !defined(__GNUC__) && !defined(_MSC_VER)
      #pragma STDC FENV_ACCESS ON
    #endif
    FLOAT_ARITHMETIC_CPP_IMPL(+, FE_UPWARD)
  #endif
}

template <class T>
CUDA constexpr T add_down(T x, T y) {
  #ifdef __CUDA_ARCH__
    FLOAT_ARITHMETIC_CUDA_IMPL(add_down, add_rd)
  #else
    #if !defined(__GNUC__) && !defined(_MSC_VER)
      #pragma STDC FENV_ACCESS ON
    #endif
    FLOAT_ARITHMETIC_CPP_IMPL(+, FE_DOWNWARD)
  #endif
}

template <class T>
CUDA constexpr T sub_up(T x, T y) {
  #ifdef __CUDA_ARCH__
    FLOAT_ARITHMETIC_CUDA_IMPL(sub_up, sub_ru)
  #else
    #if !defined(__GNUC__) && !defined(_MSC_VER)
      #pragma STDC FENV_ACCESS ON
    #endif
    FLOAT_ARITHMETIC_CPP_IMPL(-, FE_UPWARD)
  #endif
}

template <class T>
CUDA constexpr T sub_down(T x, T y) {
  #ifdef __CUDA_ARCH__
    FLOAT_ARITHMETIC_CUDA_IMPL(sub_down, sub_rd)
  #else
    #if !defined(__GNUC__) && !defined(_MSC_VER)
      #pragma STDC FENV_ACCESS ON
    #endif
    FLOAT_ARITHMETIC_CPP_IMPL(-, FE_DOWNWARD)
  #endif
}

template <class T>
CUDA constexpr T mul_up(T x, T y) {
  #ifdef __CUDA_ARCH__
    FLOAT_ARITHMETIC_CUDA_IMPL(mul_up, mul_ru)
  #else
    #if !defined(__GNUC__) && !defined(_MSC_VER)
      #pragma STDC FENV_ACCESS ON
    #endif
    FLOAT_ARITHMETIC_CPP_IMPL(*, FE_UPWARD)
  #endif
}

template <class T>
CUDA constexpr T mul_down(T x, T y) {
  #ifdef __CUDA_ARCH__
    FLOAT_ARITHMETIC_CUDA_IMPL(mul_down, mul_rd)
  #else
    #if !defined(__GNUC__) && !defined(_MSC_VER)
      #pragma STDC FENV_ACCESS ON
    #endif
    FLOAT_ARITHMETIC_CPP_IMPL(*, FE_DOWNWARD)
  #endif
}

template <class T>
CUDA constexpr T div_up(T x, T y) {
  #ifdef __CUDA_ARCH__
    FLOAT_ARITHMETIC_CUDA_IMPL(div_up, div_ru)
  #else
    #if !defined(__GNUC__) && !defined(_MSC_VER)
      #pragma STDC FENV_ACCESS ON
    #endif
    FLOAT_ARITHMETIC_CPP_IMPL(/, FE_UPWARD)
  #endif
}

template <class T>
CUDA constexpr T div_down(T x, T y) {
  #ifdef __CUDA_ARCH__
    FLOAT_ARITHMETIC_CUDA_IMPL(div_down, div_rd)
  #else
    #if !defined(__GNUC__) && !defined(_MSC_VER)
      #pragma STDC FENV_ACCESS ON
    #endif
    FLOAT_ARITHMETIC_CPP_IMPL(/, FE_DOWNWARD)
  #endif
}

// Truncated division and modulus, by default in C++.
template <class T>
CUDA INLINE constexpr T tdiv(T x, T y) {
  if constexpr(std::is_same_v<T, float>) {
    #ifdef __CUDA_ARCH__
      return ::truncf(x / y);
    #else
      return std::trunc(x / y);
    #endif
  }
  else if constexpr(std::is_same_v<T, double>) {
    #ifdef __CUDA_ARCH__
      return ::trunc(x / y);
    #else
      return std::trunc(x / y);
    #endif
  }
  else {
    return x / y;
  }
}

// Truncated modulus: `x % y` for integers.
// Floating-point numbers have no `%`, so it is computed as `x - y * tdiv(x, y)`.
// No intermediate overflow there: |y * tdiv(x, y)| <= |x|.
template <class T>
CUDA INLINE constexpr T tmod(T x, T y) {
  if constexpr(std::is_integral_v<T>) {
    return x % y;
  }
  else {
    return x - y * tdiv(x, y);
  }
}

// Floor division and modulus, see (Leijen D. (2003). Division and Modulus for Computer Scientists).
template <class T>
CUDA INLINE constexpr T fdiv(T x, T y) {
  if constexpr(std::is_same_v<T, float>) {
    #ifdef __CUDA_ARCH__
      return ::floorf(x / y);
    #else
      return std::floor(x / y);
    #endif
  }
  else if constexpr(std::is_same_v<T, double>) {
    #ifdef __CUDA_ARCH__
      return ::floor(x / y);
    #else
      return std::floor(x / y);
    #endif
  }
  else {
    return x / y - (battery::signum(tmod(x, y)) == -battery::signum(y));
  }
}

// The floor modulus has the sign of `y`: the truncated modulus is shifted by `y` when their signs differ.
template <class T>
CUDA INLINE constexpr T fmod(T x, T y) {
  T r = tmod(x, y);
  return r + y * (battery::signum(r) == -battery::signum(y));
}

// Ceil division and modulus.
template <class T>
CUDA INLINE constexpr T cdiv(T x, T y) {
  if constexpr(std::is_same_v<T, float>) {
    #ifdef __CUDA_ARCH__
      return ::ceilf(x / y);
    #else
      return std::ceil(x / y);
    #endif
  }
  else if constexpr(std::is_same_v<T, double>) {
    #ifdef __CUDA_ARCH__
      return ::ceil(x / y);
    #else
      return std::ceil(x / y);
    #endif
  }
  else {
    return x / y + (battery::signum(tmod(x, y)) == battery::signum(y));
  }
}

// The ceiling modulus has the sign of `-y`: the truncated modulus is shifted by `-y` when it has the sign of `y`.
template <class T>
CUDA INLINE constexpr T cmod(T x, T y) {
  T r = tmod(x, y);
  return r - y * (battery::signum(r) == battery::signum(y));
}

// Euclidean division and modulus, see (Leijen D. (2003). Division and Modulus for Computer Scientists).
template <class T>
CUDA INLINE constexpr T ediv(T x, T y) {
  if constexpr(std::is_same_v<T, float> || std::is_same_v<T, double>) {
    return y > 0 ? fdiv(x, y) : cdiv(x, y);
  }
  else {
    return x / y - ((tmod(x, y) >= 0) ? 0 : battery::signum(y));
  }
}

// The Euclidean modulus is non-negative: a negative truncated modulus is shifted by `|y|`.
// `r - y` avoids computing `-y`, which overflows when `y` is the smallest integer.
template <class T>
CUDA INLINE constexpr T emod(T x, T y) {
  T r = tmod(x, y);
  return r >= T(0) ? r : (y > T(0) ? r + y : r - y);
}

/** The largest number of significant decimal digits needed to represent exactly any finite value of the floating-point type `T` (IEEE-754 single and double precision).
 * It is reached by values close to the smallest normal number.
 * Note that `std::numeric_limits<T>::max_digits10` (9 and 17) is only enough to read back the same value: the decimal number can be smaller or greater than the floating-point number. */
template <class T>
inline constexpr int exact_digits10 = std::is_same_v<T, float> ? 112 : 767;

template<typename T>
CUDA NI void print(const T& t) {
  t.print();
}
template<> CUDA NI inline void print(const bool &x) { x ? printf("true") : printf("false"); }
template<> CUDA NI inline void print(const char &x) { printf("%c", x); }
template<> CUDA NI inline void print(const short &x) { printf("%d", (int)x); }
template<> CUDA NI inline void print(const int &x) { printf("%d", x); }
template<> CUDA NI inline void print(const long long int &x) { printf("%lld", x); }
template<> CUDA NI inline void print(const long int &x) { printf("%ld", x); }
template<> CUDA NI inline void print(const unsigned char &x) { printf("%d", (int)x); }
template<> CUDA NI inline void print(const unsigned short &x) { printf("%d", (int)x); }
template<> CUDA NI inline void print(const unsigned int &x) { printf("%u", x); }
template<> CUDA NI inline void print(const unsigned long &x) { printf("%lu", x); }
template<> CUDA NI inline void print(const unsigned long long &x) { printf("%llu", x); }
template<> CUDA NI inline void print(const float &x) { printf("%.112g", x); } // see `exact_digits10`.
template<> CUDA NI inline void print(const double &x) { printf("%.767g", x); } // see `exact_digits10`.
template<> CUDA NI inline void print(char const* const &x) { printf("%s", x); }

} // namespace battery

#endif // UTILITY_HPP
