#ifndef REFERENCE_REARRANGEMENT_HPP
#define REFERENCE_REARRANGEMENT_HPP

// Reordering of the reference signal for the DTW kernel. This header needs neither
// HIP nor the data_dims.hpp macros, so that the GPU driver (main.cpp), the host unit
// tests and a CPU emulation of the kernel can all share this one implementation.

#include <cstddef>

// The kernel handles the reference one tile of segment_size * warp_size values at a time.
// Within a tile, thread t of the warp owns the segment_size neighbouring values
// tile[t * segment_size + 0], ..., tile[t * segment_size + segment_size - 1].
// So that the whole warp can load "value number s of every thread" from warp_size
// adjacent memory locations (a coalesced read), each tile is stored as segment_size
// groups of warp_size values, and group s holds value number s of threads 0, 1, 2, ...
//
// Example with warp_size 4 and segment_size 2, one tile:
//   signal order:    r0 r1 r2 r3 r4 r5 r6 r7     (thread 0 owns r0 r1, thread 1 owns r2 r3, ...)
//   coalesced order: r0 r2 r4 r6 r1 r3 r5 r7
//
// reference_length must be a whole number of tiles; values after the last whole tile
// are not copied. The two buffers must not overlap.
template <typename value_type>
inline void rearrangeReferenceForCoalescedReads(const value_type *reference_in_signal_order,
                                                value_type *reference_in_coalesced_order,
                                                size_t reference_length, size_t segment_size, size_t warp_size)
{
  const size_t tile_size = segment_size * warp_size;
  // Without threads or without values per thread there is nothing to rearrange.
  if (tile_size == 0)
  {
    return;
  }
  const size_t tile_count = reference_length / tile_size;
  size_t coalesced_index = 0;
  for (size_t tile = 0; tile < tile_count; tile++)
  {
    for (size_t position_in_segment = 0; position_in_segment < segment_size; position_in_segment++)
    {
      for (size_t thread = 0; thread < warp_size; thread++)
      {
        reference_in_coalesced_order[coalesced_index++] =
            reference_in_signal_order[tile * tile_size + thread * segment_size + position_in_segment];
      }
    }
  }
}

#endif // REFERENCE_REARRANGEMENT_HPP
