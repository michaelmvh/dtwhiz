// One launch of the kernel under test on the CPU warp emulator: prepares the
// device buffers the way src/main.cpp does, launches, and collects everything
// the kernel wrote.
#ifndef CPU_EMULATION_EMULATED_KERNEL_RUN_HPP
#define CPU_EMULATION_EMULATED_KERNEL_RUN_HPP

#include <array>
#include <map>
#include <string>
#include <vector>

#include "emulator/finding_log.hpp"
#include "emulator/warp_launch.hpp"
#include "harness/kernel_under_test.hpp"
#include "harness/test_signals.hpp"

// A value the kernel produced, together with whether it is a real value or
// was never written / was computed from uninitialised memory.
struct KernelOutputValue
{
  float value = 0.0f;
  bool is_initialised = false;

  // Bit-for-bit equality (and both initialised, or both not).
  bool operator==(const KernelOutputValue &other) const;
};

// What a HIP_DEBUG build records for one matrix cell: the cost it computed
// and the three neighbouring costs it computed it from.
struct MatrixCellSeenByKernel
{
  KernelOutputValue cost, cost_to_the_left, cost_above, cost_on_the_diagonal;

  bool operator==(const MatrixCellSeenByKernel &other) const = default;
};

struct KernelRunResult
{
  std::string schedule_name;
  bool every_block_ran_to_completion = false;
  std::vector<KernelOutputValue> distances; // one per read: dist[] after the launch
  // Only for HIP_DEBUG builds, else empty. Indexed as the kernel indexes
  // debug_data: (read * QUERY_LEN + query index) * REF_LEN + reference index.
  std::vector<MatrixCellSeenByKernel> debug_matrix_cells;
  std::map<std::string, warp_emulator::Finding> issues; // empty for plain-float runs
  std::map<std::string, warp_emulator::Finding> notes;

  bool has_same_outputs_as(const KernelRunResult &other) const
  {
    return distances == other.distances && debug_matrix_cells == other.debug_matrix_cells;
  }
};

// The checked run: the kernel instantiated with TrackedFloat values.
KernelRunResult run_kernel_with_tracked_values(const KernelUnderTest &kernel, const TestSignals &signals,
                                               const warp_emulator::Schedule &schedule);

// The cross-check run: the kernel instantiated with float, as the real program
// does. Nothing guards its memory accesses, so only call it for a kernel and
// data set whose tracked run reported no out-of-bounds access.
KernelRunResult run_kernel_with_plain_floats(const KernelUnderTest &kernel, const TestSignals &signals,
                                             const warp_emulator::Schedule &schedule);

// The "memory coalescing" rearrangement src/main.cpp applies to the reference
// before uploading it. Exposed for the harness's own tests.
std::vector<float> rearrange_reference_as_main_does(const std::vector<float> &reference_in_natural_order,
                                                    int reference_tile_count, int reference_tile_size,
                                                    int segment_size, int warp_size);

#endif
