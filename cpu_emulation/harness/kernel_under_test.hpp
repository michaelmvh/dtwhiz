// What one compiled copy of the kernel tells the (shape-independent) test
// harness about itself. The kernel's sizes are compile-time macros, so every
// test shape and build variant is a separate compilation of
// kernel_under_test.cpp, each linked into its own test program.
#ifndef CPU_EMULATION_KERNEL_UNDER_TEST_HPP
#define CPU_EMULATION_KERNEL_UNDER_TEST_HPP

#include "emulator/tracked_float.hpp"

struct KernelUnderTest
{
  const char *shape_name;   // e.g. "tiles5_batches2_segment3_batchsize64_reads3"
  const char *variant_name; // "default", "no_ref_del", "debug" or "debug_no_ref_del"

  // The macros of the generated data_dims.hpp, by their names there.
  int warp_size;            // WARP_SIZE: logical threads per block
  int query_batch_size;     // QUERY_BATCH_SIZE: query values (matrix rows) per query batch
  int segment_size;         // SEGMENT_SIZE: reference values (matrix columns) per thread
  int reference_length;     // REF_LEN
  int query_length;         // QUERY_LEN
  int read_count;           // NUM_READS: one block per read
  int reference_tile_size;  // REF_TILE_SIZE: reference values covered by one pass of the warp
  int reference_tile_count; // REF_BATCH
  int query_batch_count;    // QUERY_BATCH

  bool forbids_reference_deletion; // built with NO_REF_DEL
  bool records_debug_matrix;       // built with HIP_DEBUG

  // Each runs the kernel function for the logical thread the emulator has
  // currently selected. `debug_data` is ignored unless records_debug_matrix.
  void (*call_with_tracked_values)(warp_emulator::TrackedFloat *ref, warp_emulator::TrackedFloat *query,
                                   warp_emulator::TrackedFloat *dist, int num_entries,
                                   warp_emulator::TrackedFloat *device_last_row,
                                   warp_emulator::EmulatedFloat4 *debug_data);
  // The instantiation the real program uses (val_t = float). It has none of
  // the TrackedFloat checks, so the harness only runs it as a cross-check
  // after the tracked run has shown that the kernel stays inside its buffers.
  void (*call_with_plain_floats)(float *ref, float *query, float *dist, int num_entries, float *device_last_row,
                                 warp_emulator::EmulatedFloat4 *debug_data);
};

extern const KernelUnderTest kernel_under_test;

#endif
