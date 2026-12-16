// A stand-in for HIP's <hip/hip_runtime.h> that lets a host compiler build the
// kernel source for the CPU warp emulator. It provides only what device code
// uses; host-side HIP calls (hipMalloc, kernel<<<...>>> launches, streams) are
// deliberately absent, so only kernel files can be compiled against it.
#ifndef WARP_EMULATOR_FAKE_HIP_RUNTIME_H
#define WARP_EMULATOR_FAKE_HIP_RUNTIME_H

#include <cmath>
#include <cstdint>
#include <cstdio>

#include "emulator/tracked_float.hpp"
#include "emulator/warp_launch.hpp" // also declares threadIdx and blockIdx

// Everything below has a name that HIP chose and the kernel uses. Names with two
// underscores are otherwise reserved for the compiler, hence:
// NOLINTBEGIN(bugprone-reserved-identifier)

// Function qualifiers: on the CPU every function is an ordinary function.
#define __device__
#define __global__
#define __host__
#define __forceinline__ inline

// `__shared__ T array[N];` becomes a function-local static, i.e. one array
// that all logical threads see. The marker object declared just before it
// tells the emulator where the array is, so that the emulator can make it
// undefined again at the start of every block and check its bounds (see
// SharedMemoryDeclarationMarker). With plain float elements the array is still
// shared, but it is neither reset per block nor bounds-checked.
#define WARP_EMULATOR_JOIN_TOKENS_AFTER_EXPANSION(left, right) left##right
#define WARP_EMULATOR_JOIN_TOKENS(left, right) WARP_EMULATOR_JOIN_TOKENS_AFTER_EXPANSION(left, right)
#define __shared__                                                                                               \
  static ::warp_emulator::SharedMemoryDeclarationMarker WARP_EMULATOR_JOIN_TOKENS(shared_memory_marker_on_line_, \
                                                                                  __LINE__);                     \
  static

// Warp shuffles. Each call is a synchronisation point of the whole warp. The
// two trailing parameters are never passed by the kernel; their defaults
// capture where the call is, so the emulator can check that all threads are at
// the same one.
template <typename Value>
Value __shfl_up(const Value &value, unsigned lane_delta, int width = ::warp_emulator::shuffle_width_of_whole_warp,
                const char *calling_file = __builtin_FILE(), int calling_line = __builtin_LINE())
{
  return ::warp_emulator::exchange_through_shuffle(::warp_emulator::ShuffleDirection::up, value, lane_delta, width,
                                                   calling_file, calling_line);
}

template <typename Value>
Value __shfl_down(const Value &value, unsigned lane_delta, int width = ::warp_emulator::shuffle_width_of_whole_warp,
                  const char *calling_file = __builtin_FILE(), int calling_line = __builtin_LINE())
{
  return ::warp_emulator::exchange_through_shuffle(::warp_emulator::ShuffleDirection::down, value, lane_delta, width,
                                                   calling_file, calling_line);
}

// Device math for plain floats, defined as HIP defines it (fminf, fmaxf and a
// correctly rounded fused multiply-add). The TrackedFloat versions are in
// emulator/tracked_float.hpp.
inline float min(float first, float second) { return std::fmin(first, second); }
inline float max(float first, float second) { return std::fmax(first, second); }
inline float __fmaf_rn(float multiplicand, float multiplier, float addend)
{
  return std::fma(multiplicand, multiplier, addend);
}

// float4, as written by HIP_DEBUG builds of the kernel.
using float4 = ::warp_emulator::EmulatedFloat4;
inline float4 make_float4(const ::warp_emulator::TrackedFloat &x_component,
                          const ::warp_emulator::TrackedFloat &y_component,
                          const ::warp_emulator::TrackedFloat &z_component,
                          const ::warp_emulator::TrackedFloat &w_component)
{
  return ::warp_emulator::make_emulated_float4(x_component, y_component, z_component, w_component);
}

// NOLINTEND(bugprone-reserved-identifier)

#endif
