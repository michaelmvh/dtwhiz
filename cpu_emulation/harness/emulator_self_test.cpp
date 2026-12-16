// Tests of the emulator and harness themselves, independent of the DTW
// kernel: tiny kernels written here, each with a known property (a known
// shuffle result, a deliberate race, a deliberate out-of-bounds access, ...)
// that the emulator must report exactly. If these pass, a finding reported
// for the real kernel can be believed.
#include <cmath>
#include <cstdint>
#include <array>
#include <exception>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "emulator/memory_checker.hpp"
#include "emulator/warp_launch.hpp"
#include "harness/emulated_kernel_run.hpp"
#include "harness/float_bits.hpp"
#include "harness/reference_dtw.hpp"
#include "harness/test_signals.hpp"

using warp_emulator::MemoryChecker;
using warp_emulator::Schedule;
using warp_emulator::TrackedFloat;
using warp_emulator::WarpLaunchOutcome;
using warp_emulator::WarpLaunchSettings;

namespace
{

  int failed_expectation_count = 0;

  void expect(bool condition, const std::string &what_is_expected)
  {
    if (!condition)
    {
      failed_expectation_count += 1;
      std::cout << "  FAILED: expected " << what_is_expected << "\n";
    }
  }

  // Exact equality of two floats, bit for bit. (`==` on floats is rejected by
  // -Wfloat-equal, and exact is what these tests mean.)
  bool is_exactly(float actual, float expected)
  {
    return have_the_same_bits(actual, expected);
  }

  // Returns its argument in a way the compiler cannot see through, so that it
  // does not reject the deliberately out-of-bounds indices below at compile time.
  int not_known_at_compile_time(int value)
  {
    volatile int hidden_value = value;
    return hidden_value;
  }

  constexpr std::array<Schedule, 3> all_schedules = {{
      {.order = Schedule::Order::ascending_thread_index, .random_seed = 0},
      {.order = Schedule::Order::descending_thread_index, .random_seed = 0},
      {.order = Schedule::Order::seeded_random, .random_seed = 1},
  }};

  WarpLaunchSettings settings_for(const Schedule &schedule, int block_count = 1)
  {
    WarpLaunchSettings settings;
    settings.warp_size = 64;
    settings.block_count = block_count;
    settings.schedule = schedule;
    return settings;
  }

  bool has_issue(const MemoryChecker &checker, const std::string &issue_id)
  {
    return checker.findings().issues().contains(issue_id);
  }

  // A TrackedFloat buffer of `value_count` values with 8 guard values on each
  // side, every value (guards too) initialised to `initial_value`.
  struct SmallWatchedBuffer
  {
    static constexpr std::size_t guard_value_count = 8;
    std::vector<TrackedFloat> storage;

    SmallWatchedBuffer(MemoryChecker &checker, const std::string &name, std::size_t value_count, float initial_value)
        : storage(guard_value_count + value_count + guard_value_count, TrackedFloat(initial_value))
    {
      checker.watch_buffer(name, data(), value_count, guard_value_count);
    }
    TrackedFloat *data() { return storage.data() + guard_value_count; }
  };

  void test_shuffles_move_values_as_on_the_gpu()
  {
    std::cout << "shuffles move values as on the GPU" << std::endl;
    for (const Schedule &schedule : all_schedules)
    {
      std::vector<float> received_from_three_below(64);
      std::vector<float> received_from_three_above(64);
      MemoryChecker checker;
      const WarpLaunchOutcome outcome = warp_emulator::launch_emulated_kernel(settings_for(schedule), checker, [&]
                                                                              {
      const auto own_value = static_cast<float>(threadIdx.x);
      received_from_three_below[threadIdx.x] = __shfl_up(own_value, 3);
      received_from_three_above[threadIdx.x] = __shfl_down(own_value, 3); });
      expect(outcome.every_block_ran_to_completion && outcome.shuffle_count == 2, "two shuffles and a normal end");
      for (int thread = 0; thread < 64; thread++)
      {
        // Threads with no source thread keep their own value.
        const auto expected_from_below = static_cast<float>(thread < 3 ? thread : thread - 3);
        const auto expected_from_above = static_cast<float>(thread > 60 ? thread : thread + 3);
        expect(is_exactly(received_from_three_below[static_cast<std::size_t>(thread)], expected_from_below),
               "__shfl_up(v, 3) to give thread " + std::to_string(thread) + " the value of thread t-3 (" +
                   schedule.name() + ")");
        expect(is_exactly(received_from_three_above[static_cast<std::size_t>(thread)], expected_from_above),
               "__shfl_down(v, 3) to give thread " + std::to_string(thread) + " the value of thread t+3 (" +
                   schedule.name() + ")");
      }
    }
  }

  void test_threads_at_different_shuffles_stop_the_block()
  {
    std::cout << "threads that are not at the same shuffle call stop the block" << std::endl;
    {
      MemoryChecker checker;
      const WarpLaunchOutcome outcome = warp_emulator::launch_emulated_kernel(settings_for(all_schedules[0]), checker, []
                                                                              {
                                                                                if (threadIdx.x % 2 == 0)
                                                                                {
                                                                                  (void)__shfl_up(1.0f, 1);
                                                                                  return;
                                                                                }
                                                                                (void)__shfl_up(1.0f, 1); // the same call, but on another line
                                                                              });
      expect(!outcome.every_block_ran_to_completion && has_issue(checker, "shuffle_mismatch"),
             "a shuffle_mismatch when even and odd threads shuffle on different lines");
    }
    {
      MemoryChecker checker;
      const WarpLaunchOutcome outcome = warp_emulator::launch_emulated_kernel(settings_for(all_schedules[0]), checker, []
                                                                              {
      float value = 1.0f;
      if (threadIdx.x != 7)
      {
        value = __shfl_down(value, 1);
      } });
      expect(!outcome.every_block_ran_to_completion && has_issue(checker, "shuffle_mismatch"),
             "a shuffle_mismatch when one thread returns without shuffling");
    }
    {
      MemoryChecker checker;
      const WarpLaunchOutcome outcome = warp_emulator::launch_emulated_kernel(settings_for(all_schedules[0]), checker, []
                                                                              {
      float value = 1.0f;
      value = __shfl_down(value, threadIdx.x == 0 ? 2u : 1u); });
      expect(!outcome.every_block_ran_to_completion && has_issue(checker, "shuffle_mismatch"),
             "a shuffle_mismatch when threads pass different lane deltas");
    }
  }

  void test_out_of_bounds_accesses_are_reported_and_not_carried_out()
  {
    std::cout << "out-of-bounds accesses are reported and not carried out" << std::endl;
    MemoryChecker checker;
    SmallWatchedBuffer buffer(checker, "test_buffer", 4, 1.0f);
    bool value_read_past_the_end_was_initialised = true;
    warp_emulator::launch_emulated_kernel(settings_for(all_schedules[0]), checker, [&]
                                          {
    if (threadIdx.x == 0)
    {
      TrackedFloat *device_pointer = buffer.data();
      const TrackedFloat read_past_the_end = device_pointer[not_known_at_compile_time(4)];
      value_read_past_the_end_was_initialised = read_past_the_end.is_initialised();
      device_pointer[not_known_at_compile_time(-1)] = 99.0f;
      device_pointer[3] = 5.0f; // in bounds
    } });
    expect(has_issue(checker, "out_of_bounds_read/test_buffer"), "an out_of_bounds_read issue");
    expect(has_issue(checker, "out_of_bounds_write/test_buffer"), "an out_of_bounds_write issue");
    expect(!value_read_past_the_end_was_initialised, "an out-of-bounds read to yield an uninitialised value");
    expect(is_exactly(buffer.data()[-1].raw_value(), 1.0f), "the out-of-bounds write to be dropped");
    expect(is_exactly(buffer.data()[3].raw_value(), 5.0f), "the in-bounds write to happen");
    expect(checker.findings().issues().size() == 2, "no other issue");
  }

  void test_shared_memory_is_shared_within_a_block_and_fresh_for_each_block()
  {
    std::cout << "__shared__ memory is shared within a block and undefined at the start of each block" << std::endl;
    const int block_count = 3;
    for (const Schedule &schedule : all_schedules)
    {
      std::vector<int> value_was_initialised_at_block_start(block_count, -1);
      std::vector<float> value_seen_by_thread_five(block_count, -1.0f);
      MemoryChecker checker;
      warp_emulator::launch_emulated_kernel(settings_for(schedule, block_count), checker, [&]
                                            {
      __shared__ TrackedFloat shared_values[4];
      if (threadIdx.x == 0)
      {
        const TrackedFloat left_by_previous_block = shared_values[3];
        value_was_initialised_at_block_start[blockIdx.x] = left_by_previous_block.is_initialised() ? 1 : 0;
        shared_values[3] = 10.0f + static_cast<float>(blockIdx.x);
      }
      // A shuffle only to start a new step, so that the read below does not race with the write above.
      (void)__shfl_up(0.0f, 1);
      if (threadIdx.x == 5)
      {
        const TrackedFloat written_by_thread_zero = shared_values[3];
        value_seen_by_thread_five[blockIdx.x] = written_by_thread_zero.raw_value();
        const TrackedFloat read_past_the_end = shared_values[not_known_at_compile_time(4)];
        (void)read_past_the_end;
      } });
      for (int block = 0; block < block_count; block++)
      {
        expect(value_was_initialised_at_block_start[static_cast<std::size_t>(block)] == 0,
               "shared memory to be uninitialised when block " + std::to_string(block) + " starts (" + schedule.name() + ")");
        expect(is_exactly(value_seen_by_thread_five[static_cast<std::size_t>(block)], 10.0f + static_cast<float>(block)),
               "thread 5 to see what thread 0 of its own block wrote (" + schedule.name() + ")");
      }
      expect(has_issue(checker, "out_of_bounds_read/shared_memory"), "an out_of_bounds_read issue for shared memory");
      expect(checker.findings().issues().size() == 1, "no other issue (" + schedule.name() + ")");
    }
  }

  void test_shared_array_of_plain_floats_does_not_confuse_the_emulator()
  {
    std::cout << "a __shared__ array of plain floats leaves later TrackedFloat values alone" << std::endl;
    MemoryChecker first_checker;
    float value_seen_by_thread_five = 0.0f;
    warp_emulator::launch_emulated_kernel(settings_for(all_schedules[0]), first_checker, [&]
                                          {
    __shared__ float shared_plain_values[4];
    if (threadIdx.x == 0)
    {
      shared_plain_values[0] = 1.0f;
    }
    (void)__shfl_up(0.0f, 1);
    if (threadIdx.x == 5)
    {
      value_seen_by_thread_five = shared_plain_values[0];
    } });
    expect(is_exactly(value_seen_by_thread_five, 1.0f), "thread 5 to see what thread 0 wrote to the plain shared array");

    // Values created after that launch are ordinary memory, not a shared array:
    // the next launch must not make them uninitialised when its block starts.
    std::vector<TrackedFloat> ordinary_values(4);
    for (TrackedFloat &value : ordinary_values)
    {
      value = 3.0f;
    }
    MemoryChecker second_checker;
    warp_emulator::launch_emulated_kernel(settings_for(all_schedules[0]), second_checker, [] {});
    expect(ordinary_values[0].is_initialised() && ordinary_values[3].is_initialised(),
           "values created after the launch to keep their contents");
  }

  // Thread 0 reads a value that thread 63 overwrites. With `shuffle_between`
  // the two accesses are in different steps and all is well; without it they
  // race, and which value thread 0 sees depends on the schedule.
  float run_read_and_write_of_one_value(const Schedule &schedule, bool shuffle_between, MemoryChecker &checker)
  {
    SmallWatchedBuffer buffer(checker, "test_buffer", 1, 1.0f);
    float value_seen_by_thread_zero = 0.0f;
    warp_emulator::launch_emulated_kernel(settings_for(schedule), checker, [&]
                                          {
    if (threadIdx.x == 63)
    {
      buffer.data()[0] = 7.0f;
    }
    if (shuffle_between)
    {
      (void)__shfl_up(0.0f, 1);
    }
    if (threadIdx.x == 0)
    {
      const TrackedFloat seen = buffer.data()[0];
      value_seen_by_thread_zero = seen.raw_value();
    } });
    return value_seen_by_thread_zero;
  }

  void test_data_races_are_reported_under_every_schedule()
  {
    std::cout << "a write and a read of one value by two threads in one step is a data race" << std::endl;
    for (const Schedule &schedule : all_schedules)
    {
      MemoryChecker racing_checker;
      run_read_and_write_of_one_value(schedule, false, racing_checker);
      expect(has_issue(racing_checker, "data_race/test_buffer"), "a data_race issue (" + schedule.name() + ")");

      MemoryChecker orderly_checker;
      const float seen = run_read_and_write_of_one_value(schedule, true, orderly_checker);
      expect(orderly_checker.findings().issues().empty() && is_exactly(seen, 7.0f),
             "no issue, and the new value, when a shuffle separates write and read (" + schedule.name() + ")");
    }
    MemoryChecker ascending_checker;
    MemoryChecker descending_checker;
    expect(is_exactly(run_read_and_write_of_one_value(all_schedules[0], false, ascending_checker), 1.0f),
           "thread 0 to read the old value when it runs first (ascending)");
    expect(is_exactly(run_read_and_write_of_one_value(all_schedules[1], false, descending_checker), 7.0f),
           "thread 0 to read the new value when it runs last (descending)");
  }

  void test_blocks_touching_the_same_value_are_reported()
  {
    std::cout << "two blocks writing one value is a cross-block conflict" << std::endl;
    MemoryChecker checker;
    SmallWatchedBuffer buffer(checker, "test_buffer", 2, 1.0f);
    warp_emulator::launch_emulated_kernel(settings_for(all_schedules[0], 2), checker, [&]
                                          {
    if (threadIdx.x == 0)
    {
      buffer.data()[0] = 2.0f;                                 // every block writes the same value
      const TrackedFloat only_read = buffer.data()[1];         // every block reads the same value: fine
      (void)only_read;
    } });
    expect(has_issue(checker, "cross_block_conflict/test_buffer") && checker.findings().issues().size() == 1,
           "exactly a cross_block_conflict issue");
  }

  void test_uninitialised_values_are_followed()
  {
    std::cout << "uninitialised values are followed through arithmetic" << std::endl;
    const TrackedFloat uninitialised;
    const TrackedFloat one = 1.0f;
    expect(!uninitialised.is_initialised() && one.is_initialised(), "a default-constructed value to be uninitialised");
    expect(!(uninitialised + one).is_initialised() && !(one - uninitialised).is_initialised() &&
               !min(one, uninitialised).is_initialised() && !__fmaf_rn(one, one, uninitialised).is_initialised(),
           "results computed from an uninitialised value to be uninitialised");
    expect((one + one).is_initialised() && min(one, one).is_initialised() && __fmaf_rn(one, one, one).is_initialised(),
           "results computed from initialised values to be initialised");

    MemoryChecker checker;
    warp_emulator::launch_emulated_kernel(settings_for(all_schedules[0]), checker, []
                                          {
    TrackedFloat never_assigned;
    never_assigned = __shfl_up(never_assigned, 1);
    if (threadIdx.x == 0 && never_assigned < TrackedFloat(1.0f))
    {
      never_assigned = 0.0f;
    } });
    expect(has_issue(checker, "uninitialised_comparison"), "an uninitialised_comparison issue");
    expect(checker.findings().notes().size() == 1 &&
               checker.findings().notes().begin()->first.starts_with("uninitialised_value_shuffled/"),
           "a note that an uninitialised value was shuffled");
  }

  std::vector<int> record_thread_order(const Schedule &schedule)
  {
    std::vector<int> order;
    MemoryChecker checker;
    warp_emulator::launch_emulated_kernel(settings_for(schedule), checker, [&]
                                          {
    for (int step = 0; step < 3; step++)
    {
      order.push_back(static_cast<int>(threadIdx.x));
      (void)__shfl_up(0.0f, 1);
    } });
    return order;
  }

  void test_schedules_are_deterministic()
  {
    std::cout << "schedules run the threads one at a time in the promised, reproducible order" << std::endl;
    const std::vector<int> ascending = record_thread_order(all_schedules[0]);
    const std::vector<int> descending = record_thread_order(all_schedules[1]);
    bool orders_are_as_promised = ascending.size() == std::size_t{3} * 64 && descending.size() == std::size_t{3} * 64;
    for (std::size_t position = 0; orders_are_as_promised && position < ascending.size(); position++)
    {
      const int thread_expected_at_this_position = static_cast<int>(position % 64);
      orders_are_as_promised = ascending[position] == thread_expected_at_this_position &&
                               descending[position] == 63 - thread_expected_at_this_position;
    }
    expect(orders_are_as_promised, "ascending and descending schedules to run threads 0..63 and 63..0 in every step");

    const Schedule seed_five{.order = Schedule::Order::seeded_random, .random_seed = 5};
    const Schedule seed_six{.order = Schedule::Order::seeded_random, .random_seed = 6};
    const std::vector<int> random_order = record_thread_order(seed_five);
    expect(random_order == record_thread_order(seed_five), "the same seed to give the same order");
    expect(random_order != record_thread_order(seed_six), "another seed to give another order");
    expect(random_order != ascending && random_order != descending, "a random order to be neither of the fixed ones");
    for (std::size_t step = 0; step < 3; step++)
    {
      std::vector<bool> thread_ran(64, false);
      for (std::size_t position = 0; position < 64; position++)
      {
        thread_ran[static_cast<std::size_t>(random_order[step * 64 + position])] = true;
      }
      expect(std::vector<bool>(64, true) == thread_ran, "every thread to run exactly once per step in a random order");
    }
  }

  void test_tracked_arithmetic_is_float_arithmetic()
  {
    std::cout << "TrackedFloat arithmetic is bit-for-bit float arithmetic" << std::endl;
    const auto same_bits = [](const TrackedFloat &tracked, float plain)
    { return have_the_same_bits(tracked.raw_value(), plain); };
    std::uint64_t state = 12345;
    const auto next_float = [&state]
    {
      state = state * std::uint64_t{6364136223846793005} + std::uint64_t{1442695040888963407};
      return static_cast<float>(static_cast<double>(state >> 11) / 9007199254740992.0 * 20.0 - 10.0);
    };
    bool all_equal = true;
    for (int repetition = 0; repetition < 10000; repetition++)
    {
      const float plain_a = next_float();
      const float plain_b = next_float();
      const float plain_c = next_float();
      const TrackedFloat tracked_a = plain_a;
      const TrackedFloat tracked_b = plain_b;
      const TrackedFloat tracked_c = plain_c;
      all_equal = all_equal && same_bits(tracked_a + tracked_b, plain_a + plain_b) &&
                  same_bits(tracked_a - tracked_b, plain_a - plain_b) &&
                  same_bits(tracked_a * tracked_b, plain_a * plain_b) &&
                  same_bits(tracked_a / tracked_b, plain_a / plain_b) &&
                  same_bits(min(tracked_a, tracked_b), min(plain_a, plain_b)) &&
                  same_bits(max(tracked_a, tracked_b), max(plain_a, plain_b)) &&
                  same_bits(__fmaf_rn(tracked_a, tracked_b, tracked_c), __fmaf_rn(plain_a, plain_b, plain_c)) &&
                  same_bits(__fmaf_rn(tracked_a, tracked_b, tracked_c), std::fmaf(plain_a, plain_b, plain_c));
    }
    expect(all_equal, "identical bits from TrackedFloat and float operations");
    const float infinity = std::numeric_limits<float>::infinity();
    expect(same_bits(min(TrackedFloat(infinity), TrackedFloat(2.0f)), 2.0f) &&
               same_bits(__fmaf_rn(TrackedFloat(3.0f), TrackedFloat(1.0f), TrackedFloat(infinity)), infinity),
           "infinity to behave as in float arithmetic");
  }

  void test_reference_dtw_on_cases_worked_out_by_hand()
  {
    std::cout << "the reference DTW gives the values worked out by hand" << std::endl;
    const float infinity = std::numeric_limits<float>::infinity();
    // reference (columns) 1 3, query (rows) 1 2 3. Squared differences:
    //   0 4        costs, deletions allowed:  0 4     forbidden:  0 inf
    //   1 1                                   1 1                 1 1
    //   4 0                                   5 1                 5 1
    const std::vector<float> reference = {1.0f, 3.0f};
    const std::vector<float> query = {1.0f, 2.0f, 3.0f};
    const ReferenceAlignment allowed = align_with_reference_dtw(reference, query, false);
    const ReferenceAlignment forbidden = align_with_reference_dtw(reference, query, true);
    expect(is_exactly(allowed.cost(0, 0), 0.0f) && is_exactly(allowed.cost(0, 1), 4.0f) && is_exactly(allowed.cost(1, 0), 1.0f) &&
               is_exactly(allowed.cost(1, 1), 1.0f) && is_exactly(allowed.cost(2, 0), 5.0f) && is_exactly(allowed.cost(2, 1), 1.0f) &&
               is_exactly(allowed.distance(), 1.0f),
           "the hand-computed matrix when reference deletions are allowed");
    expect(is_exactly(forbidden.cost(0, 0), 0.0f) && is_exactly(forbidden.cost(0, 1), infinity) && is_exactly(forbidden.cost(1, 0), 1.0f) &&
               is_exactly(forbidden.cost(1, 1), 1.0f) && is_exactly(forbidden.cost(2, 0), 5.0f) && is_exactly(forbidden.cost(2, 1), 1.0f),
           "the hand-computed matrix when reference deletions are forbidden");
    expect(is_exactly(allowed.cost_on_the_diagonal(0, 0), 0.0f) && is_exactly(allowed.cost_on_the_diagonal(0, 1), infinity) &&
               is_exactly(allowed.cost_on_the_diagonal(1, 0), infinity) && is_exactly(allowed.cost_to_the_left(1, 0), infinity) &&
               is_exactly(allowed.cost_above(0, 1), infinity) && is_exactly(allowed.cost_on_the_diagonal(2, 1), 1.0f),
           "the border values the kernel must use");

    // Global alignment: a spike in a corner cell cannot be avoided, so it costs (5 - 1)^2 = 16.
    for (const TestSignals &signals : make_all_test_signals(128, 192, 2))
    {
      if (signals.name.starts_with("spike_"))
      {
        for (const std::vector<float> &spiked_query : signals.queries)
        {
          expect(is_exactly(align_with_reference_dtw(signals.reference, spiked_query, false).distance(), 16.0f),
                 "distance 16 for " + signals.name);
        }
      }
    }
  }

} // namespace

// Returns the number of expectations that were not met.
static int run_all_self_tests()
{
  test_shuffles_move_values_as_on_the_gpu();
  test_threads_at_different_shuffles_stop_the_block();
  test_out_of_bounds_accesses_are_reported_and_not_carried_out();
  test_shared_memory_is_shared_within_a_block_and_fresh_for_each_block();
  test_shared_array_of_plain_floats_does_not_confuse_the_emulator();
  test_data_races_are_reported_under_every_schedule();
  test_blocks_touching_the_same_value_are_reported();
  test_uninitialised_values_are_followed();
  test_schedules_are_deterministic();
  test_tracked_arithmetic_is_float_arithmetic();
  test_reference_dtw_on_cases_worked_out_by_hand();
  return failed_expectation_count;
}

int main()
{
  int unmet_expectation_count = 0;
  try
  {
    unmet_expectation_count = run_all_self_tests();
  }
  catch (const std::exception &error)
  {
    std::cout << "\nFAILED: a test stopped with an error: " << error.what() << "\n";
    return 1;
  }
  if (unmet_expectation_count > 0)
  {
    std::cout << "\nFAILED: " << unmet_expectation_count << " expectation(s) not met\n";
    return 1;
  }
  std::cout << "\nPASSED: the emulator behaves as documented\n";
  return 0;
}
