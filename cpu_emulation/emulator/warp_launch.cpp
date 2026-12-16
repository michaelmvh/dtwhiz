#include "warp_launch.hpp"

#include <algorithm>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "logical_thread_fibers.hpp"

warp_emulator::EmulatedCoordinates threadIdx;
warp_emulator::EmulatedCoordinates blockIdx;

namespace warp_emulator
{

  namespace
  {

    // A small fixed random number generator (SplitMix64). The standard library's
    // distributions and std::shuffle may differ between platforms, and a schedule
    // must be the same on every machine for a given seed.
    class ReproducibleRandomNumbers
    {
    public:
      explicit ReproducibleRandomNumbers(std::uint64_t seed) : state_(seed) {}

      // NOLINTBEGIN(readability-magic-numbers): the constants are those of the published SplitMix64 algorithm.
      std::uint64_t next()
      {
        state_ += std::uint64_t{0x9E3779B97F4A7C15};
        std::uint64_t mixed = state_;
        mixed = (mixed ^ (mixed >> 30)) * std::uint64_t{0xBF58476D1CE4E5B9};
        mixed = (mixed ^ (mixed >> 27)) * std::uint64_t{0x94D049BB133111EB};
        return mixed ^ (mixed >> 31);
      }
      // NOLINTEND(readability-magic-numbers)

    private:
      std::uint64_t state_;
    };

    // Fills `order` with the indices 0..size-1 in the order the schedule asks for.
    void choose_order(const Schedule &schedule, ReproducibleRandomNumbers &random_numbers, std::vector<int> &order)
    {
      std::iota(order.begin(), order.end(), 0);
      switch (schedule.order)
      {
      case Schedule::Order::ascending_thread_index:
        break;
      case Schedule::Order::descending_thread_index:
        std::ranges::reverse(order);
        break;
      case Schedule::Order::seeded_random:
        // Fisher-Yates shuffle.
        for (std::size_t remaining = order.size(); remaining > 1; remaining--)
        {
          const auto chosen = static_cast<std::size_t>(random_numbers.next() % remaining);
          std::swap(order[remaining - 1], order[chosen]);
        }
        break;
      }
    }

    std::string describe(const PendingShuffle &shuffle)
    {
      return std::string(shuffle.direction == ShuffleDirection::up ? "__shfl_up" : "__shfl_down") + "(…, " +
             std::to_string(shuffle.lane_delta) + ") at " + describe_source_line(shuffle.calling_file, shuffle.calling_line);
    }

    bool are_the_same_call(const PendingShuffle &first, const PendingShuffle &second)
    {
      return first.direction == second.direction && first.lane_delta == second.lane_delta &&
             first.width == second.width && first.calling_line == second.calling_line &&
             std::string(first.calling_file) == second.calling_file && *first.value_type == *second.value_type;
    }

    // The shuffle each suspended thread of the running warp is waiting at
    // (nullptr for a thread that is running or has finished).
    std::vector<PendingShuffle *> *pending_shuffles_of_running_warp = nullptr;

    // Runs one block. Returns false if the block had to be stopped.
    bool run_one_block(const WarpLaunchSettings &settings, int block_index, MemoryChecker &memory_checker,
                       const std::function<void()> &kernel_call, ReproducibleRandomNumbers &random_numbers,
                       WarpLaunchOutcome &outcome)
    {
      const auto warp_size = static_cast<std::size_t>(settings.warp_size);
      MemoryChecker::reset_shared_memory_for_new_block();
      memory_checker.begin_next_step("the start of the kernel");

      LogicalThreadFibers logical_threads(settings.warp_size, kernel_call);
      std::vector<PendingShuffle *> pending_shuffles(warp_size, nullptr);
      pending_shuffles_of_running_warp = &pending_shuffles;
      std::vector<int> thread_order(warp_size);

      bool block_completed = false;
      while (true)
      {
        // One step: every thread runs, alone, up to its next shuffle call (or to the end of the kernel).
        choose_order(settings.schedule, random_numbers, thread_order);
        for (const int thread_index : thread_order)
        {
          threadIdx.x = static_cast<std::uint32_t>(thread_index);
          blockIdx.x = static_cast<std::uint32_t>(block_index);
          pending_shuffles[static_cast<std::size_t>(thread_index)] = nullptr;
          memory_checker.set_running_thread(block_index, thread_index, logical_threads.first_byte_of_stack(thread_index),
                                            LogicalThreadFibers::byte_count_of_each_stack());
          logical_threads.run_until_next_suspension(thread_index);
          memory_checker.clear_running_thread();
        }

        // All threads must now agree: either every one has returned from the
        // kernel, or every one waits at the very same shuffle call.
        int finished_thread_count = 0;
        int first_waiting_thread = -1;
        int first_disagreeing_thread = -1;
        for (int thread_index = 0; thread_index < settings.warp_size; thread_index++)
        {
          if (logical_threads.has_finished(thread_index))
          {
            finished_thread_count += 1;
          }
          else if (first_waiting_thread < 0)
          {
            first_waiting_thread = thread_index;
          }
          else if (first_disagreeing_thread < 0 &&
                   !are_the_same_call(*pending_shuffles[static_cast<std::size_t>(first_waiting_thread)],
                                      *pending_shuffles[static_cast<std::size_t>(thread_index)]))
          {
            first_disagreeing_thread = thread_index;
          }
        }
        if (finished_thread_count == settings.warp_size)
        {
          block_completed = true;
          break;
        }
        const PendingShuffle &shuffle = *pending_shuffles[static_cast<std::size_t>(first_waiting_thread)];
        if (finished_thread_count > 0)
        {
          memory_checker.findings().record_issue("shuffle_mismatch", [&]
                                                 { return "block " + std::to_string(block_index) + ": " +
                                                          std::to_string(finished_thread_count) +
                                                          " thread(s) returned from the kernel while thread " +
                                                          std::to_string(first_waiting_thread) + " waits at " +
                                                          describe(shuffle); });
          break;
        }
        if (first_disagreeing_thread >= 0)
        {
          memory_checker.findings().record_issue(
              "shuffle_mismatch", [&]
              { return "block " + std::to_string(block_index) + ": thread " + std::to_string(first_waiting_thread) +
                       " is at " + describe(shuffle) + " but thread " + std::to_string(first_disagreeing_thread) +
                       " is at " + describe(*pending_shuffles[static_cast<std::size_t>(first_disagreeing_thread)]); });
          break;
        }
        if (shuffle.width != shuffle_width_of_whole_warp && shuffle.width != settings.warp_size)
        {
          memory_checker.findings().record_issue("shuffle_mismatch", [&]
                                                 { return describe(shuffle) + " uses width " +
                                                          std::to_string(shuffle.width) +
                                                          "; the emulator only supports shuffles across the whole warp"; });
          break;
        }

        // The exchange. Every thread's offered value is still untouched on its
        // own stack, so the copies can be made one after another in any order.
        for (int receiving_thread = 0; receiving_thread < settings.warp_size; receiving_thread++)
        {
          const PendingShuffle &receiver = *pending_shuffles[static_cast<std::size_t>(receiving_thread)];
          const long lane_delta = static_cast<long>(shuffle.lane_delta);
          const long source_thread = (shuffle.direction == ShuffleDirection::up) ? receiving_thread - lane_delta
                                                                                 : receiving_thread + lane_delta;
          if (source_thread < 0 || source_thread >= settings.warp_size)
          {
            continue; // special case: no source thread, so the receiver keeps its own value
          }
          const PendingShuffle &source = *pending_shuffles[static_cast<std::size_t>(source_thread)];
          receiver.copy_value(source.offered_value, receiver.received_value);
          if (!source.offered_value_is_initialised)
          {
            memory_checker.findings().record_note(
                "uninitialised_value_shuffled/" + describe_source_line(shuffle.calling_file, shuffle.calling_line), [&]
                { return "block " + std::to_string(block_index) + ": thread " + std::to_string(source_thread) +
                         " passes an uninitialised value to " + describe(shuffle); });
          }
        }
        outcome.shuffle_count += 1;
        memory_checker.begin_next_step(describe(shuffle));
      }

      pending_shuffles_of_running_warp = nullptr;
      // If the block was stopped, its unfinished fibers are simply dropped here.
      return block_completed;
    }

  } // namespace

  std::string Schedule::name() const
  {
    switch (order)
    {
    case Order::ascending_thread_index:
      return "ascending";
    case Order::descending_thread_index:
      return "descending";
    case Order::seeded_random:
      return "random_seed_" + std::to_string(random_seed);
    }
    return "unknown";
  }

  void synchronise_at_shuffle(PendingShuffle &pending_shuffle)
  {
    (*pending_shuffles_of_running_warp)[threadIdx.x] = &pending_shuffle;
    LogicalThreadFibers::suspend_running_thread();
  }

  WarpLaunchOutcome launch_emulated_kernel(const WarpLaunchSettings &settings, MemoryChecker &memory_checker,
                                           const std::function<void()> &kernel_call)
  {
    // The limits of what AccessHistory can record (see memory_checker.hpp).
    constexpr int largest_warp_size = AccessHistory::no_thread - 1;
    constexpr int largest_block_count = AccessHistory::no_block - 1;
    if (settings.warp_size < 1 || settings.warp_size > largest_warp_size || settings.block_count < 1 ||
        settings.block_count > largest_block_count)
    {
      throw std::invalid_argument("the warp emulator supports 1.." + std::to_string(largest_warp_size) +
                                  " threads per block and 1.." + std::to_string(largest_block_count) + " blocks");
    }
    WarpLaunchOutcome outcome;
    ReproducibleRandomNumbers random_numbers(settings.schedule.random_seed);
    active_memory_checker = &memory_checker;

    // On a GPU the blocks run concurrently and independently; here they run one
    // after another, in the order the schedule gives.
    std::vector<int> block_order(static_cast<std::size_t>(settings.block_count));
    choose_order(settings.schedule, random_numbers, block_order);
    for (const int block_index : block_order)
    {
      if (!run_one_block(settings, block_index, memory_checker, kernel_call, random_numbers, outcome))
      {
        outcome.every_block_ran_to_completion = false;
      }
    }

    close_shared_memory_declaration();
    active_memory_checker = nullptr;
    return outcome;
  }

} // namespace warp_emulator
