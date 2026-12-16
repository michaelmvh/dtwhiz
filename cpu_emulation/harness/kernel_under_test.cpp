// Compiles the UNMODIFIED kernel source (src/include/DTW.cpp) for the CPU warp
// emulator. Built once per test shape and build variant; the Makefile supplies
//   * a data_dims.hpp generated for the shape, on the include path;
//   * -DHIP_DEBUG and/or -DNO_REF_DEL for the variant;
//   * EXPECTED_... macros restating the shape, and the two names below.

// Special case: the generated data_dims.hpp is included first. The kernel
// includes "data_dims.hpp" itself, and the compiler would look next to DTW.cpp
// first, where a stale copy from a real GPU build may lie. Both copies use the
// same include guard, so whichever is included first wins.
#include "data_dims.hpp"

static_assert(WARP_SIZE == EXPECTED_WARP_SIZE && QUERY_BATCH_SIZE == EXPECTED_QUERY_BATCH_SIZE &&
                  SEGMENT_SIZE == EXPECTED_SEGMENT_SIZE && REF_LEN == EXPECTED_REF_LEN &&
                  QUERY_LEN == EXPECTED_QUERY_LEN && NUM_READS == EXPECTED_NUM_READS,
              "data_dims.hpp is not the one generated for this test shape");

// The constraints on the dimensions, checked with the functions src/main.cpp
// uses for its own static_asserts.
#include "data_dimension_checks.hpp"

static_assert(queryBatchSizeIsNoLargerThanQueryLength(QUERY_LEN, QUERY_BATCH_SIZE),
              "QUERY_BATCH_SIZE must be no larger than QUERY_LEN");
static_assert(queryLengthIsWholeNumberOfQueryBatches(QUERY_LEN, QUERY_BATCH_SIZE),
              "QUERY_LEN must be a multiple of QUERY_BATCH_SIZE");
static_assert(queryBatchSizeIsWholeNumberOfWarps(QUERY_BATCH_SIZE, WARP_SIZE),
              "QUERY_BATCH_SIZE must be a multiple of WARP_SIZE");
static_assert(referenceHoldsAtLeastOneTile(REF_LEN, SEGMENT_SIZE, WARP_SIZE) &&
                  referenceLengthIsWholeNumberOfTiles(REF_LEN, SEGMENT_SIZE, WARP_SIZE),
              "REF_LEN must be a multiple of WARP_SIZE * SEGMENT_SIZE");

// What src/main.cpp and src/include/DTW.hpp include before the kernel.
#include <cmath>
#include <cstdint>

#include <hip/hip_runtime.h>

#include "common.hpp"
#include "datatypes.hpp"

#include <hip/amd_detail/host_defines.h>
#include <hip/hip_cooperative_groups.h>

// The kernel source is compiled with the same warnings, as errors, as the rest
// of this directory. The one relaxation, for g++ only, is in the Makefile.

// As in src/include/DTW.hpp, which cannot itself be compiled here because it
// launches the kernel with HIP's `<<< >>>` syntax.
namespace FullDTW
{
#include "DTW.cpp" // NOLINT(bugprone-suspicious-include): on purpose, as DTW.hpp does
} // namespace FullDTW

#include "harness/kernel_under_test.hpp"

namespace
{

  // The type arguments are those of the real launch in DTW.hpp, DTW<idx_t, val_t>
  // with idx_t = idxt, except that here val_t is also instantiated as TrackedFloat.
  void call_kernel_with_tracked_values(warp_emulator::TrackedFloat *ref, warp_emulator::TrackedFloat *query,
                                       warp_emulator::TrackedFloat *dist, int num_entries,
                                       warp_emulator::TrackedFloat *device_last_row,
                                       [[maybe_unused]] warp_emulator::EmulatedFloat4 *debug_data)
  {
    FullDTW::DTW<idxt, warp_emulator::TrackedFloat>(ref, query, dist, num_entries, device_last_row
#ifdef HIP_DEBUG
                                                    ,
                                                    debug_data
#endif
    );
  }

  void call_kernel_with_plain_floats(float *ref, float *query, float *dist, int num_entries, float *device_last_row,
                                     [[maybe_unused]] warp_emulator::EmulatedFloat4 *debug_data)
  {
    FullDTW::DTW<idxt, value_ht>(ref, query, dist, num_entries, device_last_row
#ifdef HIP_DEBUG
                                 ,
                                 debug_data
#endif
    );
  }

#ifdef NO_REF_DEL
  constexpr bool built_with_no_ref_del = true;
#else
  constexpr bool built_with_no_ref_del = false;
#endif
#ifdef HIP_DEBUG
  constexpr bool built_with_hip_debug = true;
#else
  constexpr bool built_with_hip_debug = false;
#endif

} // namespace

const KernelUnderTest kernel_under_test = {
    .shape_name = SHAPE_NAME,
    .variant_name = VARIANT_NAME,
    .warp_size = WARP_SIZE,
    .query_batch_size = QUERY_BATCH_SIZE,
    .segment_size = SEGMENT_SIZE,
    .reference_length = REF_LEN,
    .query_length = QUERY_LEN,
    .read_count = NUM_READS,
    .reference_tile_size = REF_TILE_SIZE,
    .reference_tile_count = REF_BATCH,
    .query_batch_count = QUERY_BATCH,
    .forbids_reference_deletion = built_with_no_ref_del,
    .records_debug_matrix = built_with_hip_debug,
    .call_with_tracked_values = &call_kernel_with_tracked_values,
    .call_with_plain_floats = &call_kernel_with_plain_floats,
};
