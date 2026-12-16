#include "emulated_kernel_run.hpp"

#include <cstring>

#include "emulator/memory_checker.hpp"

using warp_emulator::EmulatedFloat4;
using warp_emulator::MemoryChecker;
using warp_emulator::TrackedFloat;

bool KernelOutputValue::operator==(const KernelOutputValue &other) const
{
  return is_initialised == other.is_initialised && std::memcmp(&value, &other.value, sizeof(float)) == 0;
}

// COPIED FROM src/main.cpp ("Rearrange the reference values for memory
// coalescing on the device"): within each reference tile, the values that the
// 64 threads need as their first column come first, then the values they need
// as their second column, and so on. The loop is main.cpp's, with its macros
// turned into parameters. A later change can make both use one function.
std::vector<float> rearrange_reference_as_main_does(const std::vector<float> &reference_in_natural_order,
                                                    int reference_tile_count, int reference_tile_size,
                                                    int segment_size, int warp_size)
{
  std::vector<float> host_ref(reference_in_natural_order.size());
  std::size_t k = 0;
  for (int ref_batch = 0; ref_batch < reference_tile_count; ref_batch++)
  {
    for (int i = 0; i < segment_size; i++)
    {
      for (int j = 0; j < warp_size; j++)
      {
        host_ref[k++] =
            reference_in_natural_order[static_cast<std::size_t>((ref_batch * reference_tile_size) + (j * segment_size) + i)];
      }
    }
  }
  return host_ref;
}

namespace
{

  // How many values on each side of a tracked device buffer are watched for
  // out-of-bounds accesses.
  constexpr std::size_t guard_value_count = 4096;

  // Device memory holding `element_count` elements, with a guard band of
  // elements the kernel must never touch on both sides. Elements start out
  // uninitialised for TrackedFloat (as on the GPU) and zero for float.
  template <typename Element>
  class DeviceBuffer
  {
  public:
    DeviceBuffer(std::size_t element_count, std::size_t guard_element_count)
        : element_count_(element_count), guard_element_count_(guard_element_count),
          storage_(guard_element_count + element_count + guard_element_count)
    {
    }

    Element *data() { return storage_.data() + guard_element_count_; }
    std::size_t size() const { return element_count_; }
    Element &operator[](std::size_t index) { return data()[index]; }

  private:
    std::size_t element_count_;
    std::size_t guard_element_count_;
    std::vector<Element> storage_;
  };

  // The buffers src/main.cpp allocates on the device for one stream, and what it
  // uploads into them. Sizes follow main.cpp with its BLOCK_NUM (reads per
  // launch) replaced by this launch's read count, so the buffers are exactly as
  // large as the kernel is entitled to use:
  //   device_ref       REF_LEN                           the rearranged reference
  //   device_query     reads * QUERY_LEN + WARP_SIZE     queries, then WARP_SIZE zeros
  //   device_dist      reads                             not initialised
  //   device_last_row  reads * REF_LEN                   not initialised
  //   d_debug_data     reads * REF_LEN * QUERY_LEN       not initialised (HIP_DEBUG only)
  template <typename Value>
  struct DeviceBuffersOfOneLaunch
  {
    DeviceBuffer<Value> reference;
    DeviceBuffer<Value> queries;
    DeviceBuffer<Value> distances;
    DeviceBuffer<Value> last_rows;
    DeviceBuffer<EmulatedFloat4> debug_matrix_cells;

    DeviceBuffersOfOneLaunch(const KernelUnderTest &kernel, const TestSignals &signals, std::size_t guard_count)
        : reference(static_cast<std::size_t>(kernel.reference_length), guard_count),
          queries(static_cast<std::size_t>(kernel.read_count) * static_cast<std::size_t>(kernel.query_length) +
                      static_cast<std::size_t>(kernel.warp_size),
                  guard_count),
          distances(static_cast<std::size_t>(kernel.read_count), guard_count),
          last_rows(static_cast<std::size_t>(kernel.read_count) * static_cast<std::size_t>(kernel.reference_length),
                    guard_count),
          debug_matrix_cells(kernel.records_debug_matrix
                                 ? static_cast<std::size_t>(kernel.read_count) *
                                       static_cast<std::size_t>(kernel.reference_length) *
                                       static_cast<std::size_t>(kernel.query_length)
                                 : 0,
                             guard_count)
    {
      const std::vector<float> rearranged_reference =
          rearrange_reference_as_main_does(signals.reference, kernel.reference_tile_count, kernel.reference_tile_size,
                                           kernel.segment_size, kernel.warp_size);
      for (std::size_t index = 0; index < rearranged_reference.size(); index++)
      {
        reference[index] = Value(rearranged_reference[index]);
      }

      std::size_t next_query_index = 0;
      for (const std::vector<float> &query : signals.queries)
      {
        for (const float query_value : query)
        {
          queries[next_query_index++] = Value(query_value);
        }
      }
      // COPIED FROM src/main.cpp ("Pad the remaining WARP_SIZE elements with
      // zeros"): the kernel reads up to WARP_SIZE values past the last query.
      for (int i = 0; i < kernel.warp_size; i++)
      {
        queries[next_query_index++] = Value(0.0f);
      }
    }
  };

  KernelOutputValue output_value_of(const TrackedFloat &tracked)
  {
    return KernelOutputValue{tracked.raw_value(), tracked.is_initialised()};
  }

  std::vector<MatrixCellSeenByKernel> collect_debug_matrix_cells(DeviceBuffer<EmulatedFloat4> &device_cells)
  {
    std::vector<MatrixCellSeenByKernel> cells(device_cells.size());
    for (std::size_t index = 0; index < cells.size(); index++)
    {
      // The order of the kernel's make_float4(cost here, left, top, diagonal).
      const EmulatedFloat4 &device_cell = device_cells[index];
      cells[index] = MatrixCellSeenByKernel{output_value_of(device_cell.x), output_value_of(device_cell.y),
                                            output_value_of(device_cell.z), output_value_of(device_cell.w)};
    }
    return cells;
  }

  warp_emulator::WarpLaunchSettings launch_settings_for(const KernelUnderTest &kernel,
                                                        const warp_emulator::Schedule &schedule)
  {
    // As DTW.hpp launches it: DTW<<<num_entries, WARP_SIZE>>>, one block per read.
    warp_emulator::WarpLaunchSettings settings;
    settings.warp_size = kernel.warp_size;
    settings.block_count = kernel.read_count;
    settings.schedule = schedule;
    return settings;
  }

} // namespace

KernelRunResult run_kernel_with_tracked_values(const KernelUnderTest &kernel, const TestSignals &signals,
                                               const warp_emulator::Schedule &schedule)
{
  DeviceBuffersOfOneLaunch<TrackedFloat> buffers(kernel, signals, guard_value_count);

  MemoryChecker memory_checker;
  memory_checker.watch_buffer("ref", buffers.reference.data(), buffers.reference.size(), guard_value_count);
  memory_checker.watch_buffer("query", buffers.queries.data(), buffers.queries.size(), guard_value_count);
  memory_checker.watch_buffer("dist", buffers.distances.data(), buffers.distances.size(), guard_value_count);
  memory_checker.watch_buffer("device_last_row", buffers.last_rows.data(), buffers.last_rows.size(),
                              guard_value_count);
  if (kernel.records_debug_matrix)
  {
    // A float4 is four TrackedFloat values in a row.
    static_assert(sizeof(EmulatedFloat4) == 4 * sizeof(TrackedFloat));
    memory_checker.watch_buffer("debug_data", &buffers.debug_matrix_cells.data()->x,
                                4 * buffers.debug_matrix_cells.size(), 4 * guard_value_count, 4);
  }

  const warp_emulator::WarpLaunchOutcome outcome =
      warp_emulator::launch_emulated_kernel(launch_settings_for(kernel, schedule), memory_checker, [&]
                                            { kernel.call_with_tracked_values(
                                                  buffers.reference.data(), buffers.queries.data(),
                                                  buffers.distances.data(), kernel.read_count,
                                                  buffers.last_rows.data(), buffers.debug_matrix_cells.data()); });

  KernelRunResult result;
  result.schedule_name = schedule.name();
  result.every_block_ran_to_completion = outcome.every_block_ran_to_completion;
  for (std::size_t read_index = 0; read_index < buffers.distances.size(); read_index++)
  {
    result.distances.push_back(output_value_of(buffers.distances[read_index]));
  }
  result.debug_matrix_cells = collect_debug_matrix_cells(buffers.debug_matrix_cells);
  result.issues = memory_checker.findings().issues();
  result.notes = memory_checker.findings().notes();
  return result;
}

KernelRunResult run_kernel_with_plain_floats(const KernelUnderTest &kernel, const TestSignals &signals,
                                             const warp_emulator::Schedule &schedule)
{
  // No guard bands: with plain floats nothing could notice an access to them,
  // whereas AddressSanitizer does notice an access outside an exact-size buffer.
  DeviceBuffersOfOneLaunch<float> buffers(kernel, signals, 0);

  // The debug buffer is made of TrackedFloat values even in this run, so it
  // still needs a checker; the float buffers are invisible to it.
  MemoryChecker memory_checker;
  if (kernel.records_debug_matrix)
  {
    memory_checker.watch_buffer("debug_data", &buffers.debug_matrix_cells.data()->x,
                                4 * buffers.debug_matrix_cells.size(), 0, 4);
  }
  const warp_emulator::WarpLaunchOutcome outcome =
      warp_emulator::launch_emulated_kernel(launch_settings_for(kernel, schedule), memory_checker, [&]
                                            { kernel.call_with_plain_floats(
                                                  buffers.reference.data(), buffers.queries.data(),
                                                  buffers.distances.data(), kernel.read_count,
                                                  buffers.last_rows.data(), buffers.debug_matrix_cells.data()); });

  KernelRunResult result;
  result.schedule_name = schedule.name();
  result.every_block_ran_to_completion = outcome.every_block_ran_to_completion;
  for (std::size_t read_index = 0; read_index < buffers.distances.size(); read_index++)
  {
    result.distances.push_back(KernelOutputValue{buffers.distances[read_index], true});
  }
  result.debug_matrix_cells = collect_debug_matrix_cells(buffers.debug_matrix_cells);
  return result;
}
