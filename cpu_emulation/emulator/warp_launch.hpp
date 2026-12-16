// Runs a kernel the way one GPU launch `kernel<<<block_count, warp_size>>>(...)`
// would, with every block being a single warp of logical threads.
//
// The model: between two shuffle calls a logical thread runs alone and
// undisturbed. A shuffle call is a synchronisation point: the thread stops
// there until every other thread of its warp has reached the same call, then
// all of them exchange values exactly as the GPU instruction does, and the
// next "step" begins. In which order the threads run within a step is chosen
// by the Schedule; a kernel without data races gives the same result for all.
#ifndef WARP_EMULATOR_WARP_LAUNCH_HPP
#define WARP_EMULATOR_WARP_LAUNCH_HPP

#include <cstdint>
#include <functional>
#include <string>
#include <typeinfo>

#include "memory_checker.hpp"

namespace warp_emulator
{

  // The order in which the logical threads of a warp (and the blocks of a
  // launch) get to run within each step.
  struct Schedule
  {
    enum class Order : std::uint8_t
    {
      ascending_thread_index,
      descending_thread_index,
      seeded_random, // a fresh random order for every step, reproducible from the seed
    };
    Order order = Order::ascending_thread_index;
    std::uint64_t random_seed = 0; // only used by seeded_random

    [[nodiscard]] std::string name() const;
  };

  // The warp size of the AMD GPUs the kernel is written for (WARP_SIZE in the kernel's headers).
  constexpr int warp_size_of_amd_gpus = 64;

  struct WarpLaunchSettings
  {
    int warp_size = warp_size_of_amd_gpus; // threads per block; every block is exactly one warp
    int block_count = 1;                   // the launch's grid size
    Schedule schedule;
  };

  struct WarpLaunchOutcome
  {
    // False if the emulator had to stop a block, e.g. because its threads
    // disagreed about which shuffle call they were at. The kernel's outputs are
    // then meaningless.
    bool every_block_ran_to_completion = true;
    long shuffle_count = 0; // synchronisation points executed, over all blocks
  };

  // Runs `kernel_call` once on each logical thread of each block. Issues and
  // notes are recorded in `memory_checker`, which also checks all TrackedFloat
  // accesses for the duration of the launch.
  WarpLaunchOutcome launch_emulated_kernel(const WarpLaunchSettings &settings, MemoryChecker &memory_checker,
                                           const std::function<void()> &kernel_call);

  // HIP's built-in coordinates; `.x` is all a one-dimensional launch uses.
  struct EmulatedCoordinates
  {
    std::uint32_t x = 0, y = 0, z = 0;
  };

  enum class ShuffleDirection : std::uint8_t
  {
    up,   // thread t receives the value of thread t - lane_delta
    down, // thread t receives the value of thread t + lane_delta
  };

  // One logical thread's side of a shuffle call, type-erased so that the
  // launcher can move values of any type between threads.
  struct PendingShuffle
  {
    ShuffleDirection direction;
    unsigned lane_delta;
    int width;
    const char *calling_file;
    int calling_line;
    const std::type_info *value_type;
    const void *offered_value; // what this thread passed in
    void *received_value;      // where this thread's result goes; preset to its own value
    void (*copy_value)(const void *source, void *destination);
    bool offered_value_is_initialised;
  };

  // Suspends the calling logical thread until the whole warp has arrived at the
  // same shuffle call and the values have been exchanged.
  void synchronise_at_shuffle(PendingShuffle &pending_shuffle);

  // Meaning "the whole warp", the default of HIP's `width` parameter.
  constexpr int shuffle_width_of_whole_warp = -1;

  inline bool value_is_initialised(const TrackedFloat &value) { return value.is_initialised(); }
  template <typename Value>
  bool value_is_initialised(const Value & /*value*/) { return true; } // plain types carry no such knowledge

  template <typename Value>
  Value exchange_through_shuffle(ShuffleDirection direction, const Value &offered_value, unsigned lane_delta, int width,
                                 const char *calling_file, int calling_line)
  {
    // A thread with no source thread (shuffling past the edge of the warp) keeps its own value.
    Value received_value = offered_value;
    PendingShuffle pending_shuffle{direction,
                                   lane_delta,
                                   width,
                                   calling_file,
                                   calling_line,
                                   &typeid(Value),
                                   &offered_value,
                                   &received_value,
                                   [](const void *source, void *destination)
                                   { *static_cast<Value *>(destination) = *static_cast<const Value *>(source); },
                                   value_is_initialised(offered_value)};
    synchronise_at_shuffle(pending_shuffle);
    return received_value;
  }

} // namespace warp_emulator

// Named and placed as the kernel expects them. The launcher sets them before
// it lets a logical thread run, so they always describe the running thread.
extern warp_emulator::EmulatedCoordinates threadIdx;
extern warp_emulator::EmulatedCoordinates blockIdx;

#endif
