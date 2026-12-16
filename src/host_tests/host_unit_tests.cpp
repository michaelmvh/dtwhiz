// Unit tests for the host-side logic that needs no GPU. They are compiled with a plain
// host compiler (no HIP, no ROCm) by `make host-test` and run in CI.
//
// There is no test framework: CHECK records a failure and carries on, each test is a
// function called from main, and the exit code is 1 if any CHECK failed.

#include "../include/reference_rearrangement.hpp"

#include <cstddef>
#include <cstdio>
#include <exception>
#include <vector>

namespace
{
  int failed_check_count = 0;
  int passed_check_count = 0;

  void recordCheck(bool passed, const char *checked_expression, const char *file, int line)
  {
    if (passed)
    {
      passed_check_count++;
      return;
    }
    failed_check_count++;
    fprintf(stderr, "FAILED %s:%d: %s\n", file, line, checked_expression);
  }

#define CHECK(condition) recordCheck((condition), #condition, __FILE__, __LINE__)

  // ~~~ Reference rearrangement ~~~

  void testRearrangementOfTheDocumentedExample()
  {
    // warp_size 4, segment_size 2: thread 0 owns values 0 and 1, thread 1 owns 2 and 3, ...
    const std::vector<int> signal_order = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<int> coalesced_order(signal_order.size(), -1);
    rearrangeReferenceForCoalescedReads(signal_order.data(), coalesced_order.data(), signal_order.size(), 2, 4);
    CHECK((coalesced_order == std::vector<int>{0, 2, 4, 6, 1, 3, 5, 7}));
  }

  void testRearrangementWithSegmentSizeOneChangesNothing()
  {
    const std::vector<int> signal_order = {10, 11, 12, 13, 14, 15, 16, 17};
    std::vector<int> coalesced_order(signal_order.size(), -1);
    rearrangeReferenceForCoalescedReads(signal_order.data(), coalesced_order.data(), signal_order.size(), 1, 4);
    CHECK(coalesced_order == signal_order);
  }

  // For every shape: group s of a tile must hold value number s of each thread, in thread
  // order, and every input value must appear exactly once in the output.
  void testRearrangementForManyShapes()
  {
    for (const size_t warp_size : {size_t{4}, size_t{64}})
    {
      for (size_t segment_size = 1; segment_size <= 4; segment_size++)
      {
        for (size_t tile_count = 1; tile_count <= 3; tile_count++)
        {
          const size_t tile_size = segment_size * warp_size;
          const size_t reference_length = tile_count * tile_size;
          // Each value is its own position in signal order.
          std::vector<size_t> signal_order(reference_length);
          for (size_t position = 0; position < reference_length; position++)
          {
            signal_order[position] = position;
          }
          std::vector<size_t> coalesced_order(reference_length, reference_length);
          rearrangeReferenceForCoalescedReads(signal_order.data(), coalesced_order.data(), reference_length, segment_size, warp_size);

          bool every_value_is_where_the_kernel_reads_it = true;
          std::vector<int> times_seen(reference_length, 0);
          for (size_t tile = 0; tile < tile_count; tile++)
          {
            for (size_t position_in_segment = 0; position_in_segment < segment_size; position_in_segment++)
            {
              for (size_t thread = 0; thread < warp_size; thread++)
              {
                const size_t stored = coalesced_order[tile * tile_size + position_in_segment * warp_size + thread];
                const size_t expected = tile * tile_size + thread * segment_size + position_in_segment;
                every_value_is_where_the_kernel_reads_it = every_value_is_where_the_kernel_reads_it && (stored == expected);
                if (stored < reference_length)
                {
                  times_seen[stored]++;
                }
              }
            }
          }
          CHECK(every_value_is_where_the_kernel_reads_it);
          CHECK(times_seen == std::vector<int>(reference_length, 1));
        }
      }
    }
  }

  void runAllTests()
  {
    testRearrangementOfTheDocumentedExample();
    testRearrangementWithSegmentSizeOneChangesNothing();
    testRearrangementForManyShapes();
  }
} // namespace

int main()
{
  // A test that throws (for example when memory runs out) is a failed run, not a crash.
  try
  {
    runAllTests();
  }
  catch (const std::exception &error)
  {
    fprintf(stderr, "FAILED: a test threw an exception: %s\n", error.what());
    return 1;
  }
  catch (...)
  {
    fprintf(stderr, "FAILED: a test threw something that is not a std::exception\n");
    return 1;
  }

  printf("%d checks passed, %d failed\n", passed_check_count, failed_check_count);
  return failed_check_count == 0 ? 0 : 1;
}
