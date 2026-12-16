// Exact comparison of float values, used wherever the tests say "bit for bit".
#ifndef WARP_EMULATOR_HARNESS_FLOAT_BITS_HPP
#define WARP_EMULATOR_HARNESS_FLOAT_BITS_HPP

#include <bit>
#include <cstdint>

// True if the two floats are the same 32 bits. Unlike `==`, this tells +0 from
// -0 and calls a NaN equal to the same NaN.
inline bool have_the_same_bits(float first, float second)
{
  return std::bit_cast<std::uint32_t>(first) == std::bit_cast<std::uint32_t>(second);
}

#endif
