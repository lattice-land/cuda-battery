// Copyright 2022 Pierre Talbot

#ifndef CUDA_BATTERY_MEMORY_HPP
#define CUDA_BATTERY_MEMORY_HPP

/** \file memory.hpp
 *  An abstraction of memory load and store useful to write a single version of an algorithm working either sequentially or in parallel, and on CPU or GPU.
 * Note that these classes are mainly designed to work with a relaxed memory ordering; we are unsure of their applicability to other kinds of memory ordering.
 */

#include <cassert>
#include <type_traits>
#include <utility>

#ifdef __CUDACC__
  #include <cuda/atomic>
#else
  #include <atomic>
#endif

#ifdef WITH_MPI
  #include <mpi.h>
  #include <vector>
#endif

#include "utility.hpp"

namespace battery {

/** This is to be deleted in the future, just there because atomic in CUDA 12.4 does not support ::value_type. */
namespace impl {
  template <class T>
  struct value_type_of {
    using type = typename T::value_type;
  };
#ifdef __CUDACC__
  template <class V, cuda::thread_scope Scope>
  struct value_type_of<cuda::atomic<V, Scope>> {
    using type = V;
  };
#endif
}


template <class A>
class copyable_atomic: public A {
public:
  using value_type = typename impl::value_type_of<A>::type;
  copyable_atomic() = default;
  CUDA copyable_atomic(value_type x): A(x) {}
  copyable_atomic(const copyable_atomic& other): A(other.load()) {}
  copyable_atomic(copyable_atomic&& other): A(other.load()) {}
  copyable_atomic& operator=(const copyable_atomic& other) {
    this->store(other.load());
    return *this;
  }
  copyable_atomic& operator=(copyable_atomic&& other) {
    this->store(other.load());
    return *this;
  }
};

/** Represent the memory of a variable that cannot be accessed by multiple threads. */
template <bool read_only>
class memory {
public:
  template <class T> using atomic_type = T;

  /** Indicate this memory is written by a single thread. */
  constexpr static const bool sequential = true;

public:
  template <class T>
  CUDA INLINE static constexpr T load(const atomic_type<T>& a) {
    return a;
  }

  template <class T>
  CUDA INLINE static constexpr std::enable_if_t<!read_only, void> store(atomic_type<T>& a, T v) {
    a = v;
  }

  template <class T>
  CUDA INLINE static constexpr std::enable_if_t<!read_only, T> exchange(atomic_type<T>& a, T v) {
    return std::exchange(a, std::move(v));
  }
};

using local_memory = memory<false>;
using read_only_memory = memory<true>;

#ifdef __CUDACC__

/** Memory load and store operations relative to a cuda scope (per-thread, block, grid, ...) and given a certain memory order (by default relaxed). */
template <cuda::thread_scope scope, cuda::memory_order mem_order = cuda::memory_order_relaxed>
class atomic_memory_scoped {
public:
  template <class T> using atomic_type = copyable_atomic<cuda::atomic<T, scope>>;
  constexpr static const bool sequential = false;

  template <class T>
  CUDA INLINE static T load(const atomic_type<T>& a) {
    return a.load(mem_order);
  }

  template <class T>
  CUDA INLINE static void store(atomic_type<T>& a, T v) {
    a.store(v, mem_order);
  }

  template <class T>
  CUDA INLINE static T exchange(atomic_type<T>& a, T v) {
    return a.exchange(v, mem_order);
  }
};

using atomic_memory_block = atomic_memory_scoped<cuda::thread_scope_block>;
using atomic_memory_grid = atomic_memory_scoped<cuda::thread_scope_device>;
using atomic_memory_multi_grid = atomic_memory_scoped<cuda::thread_scope_system>;

#endif // __CUDACC__

#ifdef __CUDACC__
  /// @private
  namespace impl {
    template <class T>
    using atomic_t = cuda::std::atomic<T>;
  }
  /// @private
  using memory_order = cuda::std::memory_order;
  /// @private
  constexpr memory_order memory_order_relaxed = cuda::std::memory_order_relaxed;
  /// @private
  constexpr memory_order memory_order_seq_cst = cuda::std::memory_order_seq_cst;
#else
  /// @private
  namespace impl {
    template <class T>
    using atomic_t = std::atomic<T>;
  }
  /// @private
  using memory_order = std::memory_order;
  /// @private
  constexpr memory_order memory_order_relaxed = std::memory_order_relaxed;
  /// @private
  constexpr memory_order memory_order_seq_cst = std::memory_order_seq_cst;
#endif

/** Use the standard C++ atomic type, either provided by libcudacxx if we compile with a CUDA compiler, or through the STL otherwise. */
template <memory_order mem_order = memory_order_relaxed>
class atomic_memory {
public:
  template <class T> using atomic_type = copyable_atomic<impl::atomic_t<T>>;
  constexpr static const bool sequential = false;

  template <class T>
  CUDA INLINE static T load(const atomic_type<T>& a) {
    return a.load(mem_order);
  }

  template <class T>
  CUDA INLINE static void store(atomic_type<T>& a, T v) {
    a.store(v, mem_order);
  }

  template <class T>
  CUDA INLINE static T exchange(atomic_type<T>& a, T v) {
    return a.exchange(v, mem_order);
  }
};

#ifdef WITH_MPI

// Memories shared among MPI processes, relying on MPI one-sided communication (RMA).

/** A value of type `T` with one replica per node.
 * On each node, the process of lowest rank stores the replica in an MPI window created over `MPI_COMM_WORLD`, and `load` and `exchange` target the replica of the current node. */
template <class T>
class distributed_atomic {
  MPI_Win win;
  MPI_Datatype type;
  std::vector<int> homes;
  int current;

  T fetch_and_op(T v, MPI_Op op, int home) const {
    T x;
    MPI_Fetch_and_op(&v, &x, type, home, 0, op, win);
    MPI_Win_flush(home, win);
    return x;
  }

public:
  distributed_atomic(T v) {
    static_assert(std::is_arithmetic_v<T>);
    MPI_Type_match_size(std::is_floating_point_v<T> ? MPI_TYPECLASS_REAL : MPI_TYPECLASS_INTEGER, sizeof(T), &type);
    int rank, size, home;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm node_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);
    MPI_Allreduce(&rank, &home, 1, MPI_INT, MPI_MIN, node_comm);
    MPI_Comm_free(&node_comm);
    std::vector<int> all_homes(size);
    MPI_Allgather(&home, 1, MPI_INT, all_homes.data(), 1, MPI_INT, MPI_COMM_WORLD);
    for(int r = 0; r < size; ++r) {
      if(all_homes[r] == r) {
        if(r == home) {
          current = homes.size();
        }
        homes.push_back(r);
      }
    }
    T* replica;
    MPI_Win_allocate(rank == home ? sizeof(T) : 0, sizeof(T), MPI_INFO_NULL, MPI_COMM_WORLD, &replica, &win);
    MPI_Win_lock_all(0, win);
    if(rank == home) {
      exchange(v);
    }
    MPI_Barrier(MPI_COMM_WORLD);
  }

  distributed_atomic(const distributed_atomic&) = delete;
  distributed_atomic& operator=(const distributed_atomic&) = delete;

  ~distributed_atomic() {
    MPI_Win_unlock_all(win);
    MPI_Win_free(&win);
  }

  int nodes() const {
    return homes.size();
  }

  int node() const {
    return current;
  }

  T load() const {
    return load(current);
  }

  T load(int i) const {
    return fetch_and_op(T{}, MPI_NO_OP, homes[i]);
  }

  T exchange(T v) {
    return fetch_and_op(v, MPI_REPLACE, homes[current]);
  }
};

/** Memory load and store operations on the replica of the current node of a value. */
class distributed_memory {
public:
  template <class T> using atomic_type = distributed_atomic<T>;
  constexpr static const bool sequential = false;

  template <class T>
  static T load(const atomic_type<T>& a) {
    return a.load();
  }

  template <class T>
  static void store(atomic_type<T>& a, T v) {
    a.exchange(v);
  }

  template <class T>
  static T exchange(atomic_type<T>& a, T v) {
    return a.exchange(v);
  }
};

/** A value of type `T` stored once for all the processes, by the process of rank 0, in an MPI window created over `MPI_COMM_WORLD`. */
template <class T>
class centralized_atomic {
  MPI_Win win;
  MPI_Datatype type;

  T fetch_and_op(T v, MPI_Op op) const {
    T x;
    MPI_Fetch_and_op(&v, &x, type, 0, 0, op, win);
    MPI_Win_flush(0, win);
    return x;
  }

public:
  centralized_atomic(T v) {
    static_assert(std::is_arithmetic_v<T>);
    MPI_Type_match_size(std::is_floating_point_v<T> ? MPI_TYPECLASS_REAL : MPI_TYPECLASS_INTEGER, sizeof(T), &type);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    T* replica;
    MPI_Win_allocate(rank == 0 ? sizeof(T) : 0, sizeof(T), MPI_INFO_NULL, MPI_COMM_WORLD, &replica, &win);
    MPI_Win_lock_all(0, win);
    if(rank == 0) {
      exchange(v);
    }
    MPI_Barrier(MPI_COMM_WORLD);
  }

  centralized_atomic(const centralized_atomic&) = delete;
  centralized_atomic& operator=(const centralized_atomic&) = delete;

  ~centralized_atomic() {
    MPI_Win_unlock_all(win);
    MPI_Win_free(&win);
  }

  T load() const {
    return fetch_and_op(T{}, MPI_NO_OP);
  }

  T exchange(T v) {
    return fetch_and_op(v, MPI_REPLACE);
  }
};

/** Memory load and store operations on a value stored by the process of rank 0. */
class centralized_memory {
public:
  template <class T> using atomic_type = centralized_atomic<T>;
  constexpr static const bool sequential = false;

  template <class T>
  static T load(const atomic_type<T>& a) {
    return a.load();
  }

  template <class T>
  static void store(atomic_type<T>& a, T v) {
    a.exchange(v);
  }

  template <class T>
  static T exchange(atomic_type<T>& a, T v) {
    return a.exchange(v);
  }
};

#endif // WITH_MPI

}

#endif
