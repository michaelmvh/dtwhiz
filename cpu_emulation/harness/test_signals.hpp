// The reference and query signals the kernel is tested on.
#ifndef CPU_EMULATION_TEST_SIGNALS_HPP
#define CPU_EMULATION_TEST_SIGNALS_HPP

#include <string>
#include <vector>

struct TestSignals
{
  std::string name;                        // e.g. "random_float"
  std::vector<float> reference;            // in its natural order
  std::vector<std::vector<float>> queries; // one per read
};

// Every data set the harness runs for a shape, each reproducible bit for bit
// on any platform:
//   random_float              uniform values in [-2, 2)
//   random_binary             each value 0 or 1
//   spike_at_query_start      all ones, except that every query starts with 5
//   spike_at_query_end        all ones, except that every query ends with 5
//   spike_at_reference_start  all ones, except that the reference starts with 5
//   spike_at_reference_end    all ones, except that the reference ends with 5
// The four spike cases check that the alignment is global: the spike sits in
// a corner cell that every path must pass through, so the distance is exactly
// (5 - 1)^2 = 16 (when reference deletions are allowed).
std::vector<TestSignals> make_all_test_signals(int reference_length, int query_length, int read_count);

#endif
