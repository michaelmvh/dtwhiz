// On a real HIP installation this header defines __device__, __global__,
// __shared__ and friends. The CPU warp emulator defines them in its
// hip/hip_runtime.h, so this stand-in only forwards to it.
#ifndef WARP_EMULATOR_FAKE_HIP_HOST_DEFINES_H
#define WARP_EMULATOR_FAKE_HIP_HOST_DEFINES_H
#include "hip/hip_runtime.h"
#endif
