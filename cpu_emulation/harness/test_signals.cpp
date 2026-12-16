#include "test_signals.hpp"

#include <cstdint>

namespace
{

  // SplitMix64, written out so that the test data does not depend on any
  // standard library's random number distributions.
  class ReproducibleRandomNumbers
  {
  public:
    explicit ReproducibleRandomNumbers(std::uint64_t seed) : state_(seed) {}

    std::uint64_t next()
    {
      state_ += std::uint64_t{0x9E3779B97F4A7C15};
      std::uint64_t mixed = state_;
      mixed = (mixed ^ (mixed >> 30)) * std::uint64_t{0xBF58476D1CE4E5B9};
      mixed = (mixed ^ (mixed >> 27)) * std::uint64_t{0x94D049BB133111EB};
      return mixed ^ (mixed >> 31);
    }

    // Uniform in [-2, 2). Built from 24 random bits, so the value is exact in float.
    float next_float_between_minus_two_and_two()
    {
      const std::uint64_t twenty_four_bits = next() >> 40;
      return static_cast<float>(twenty_four_bits) / 16777216.0f * 4.0f - 2.0f;
    }

    float next_zero_or_one() { return static_cast<float>(next() >> 63); }

  private:
    std::uint64_t state_;
  };

  template <typename NextValue>
  TestSignals make_random_signals(const std::string &name, int reference_length, int query_length, int read_count,
                                  NextValue next_value)
  {
    TestSignals signals;
    signals.name = name;
    signals.reference.reserve(static_cast<std::size_t>(reference_length));
    for (int reference_index = 0; reference_index < reference_length; reference_index++)
    {
      signals.reference.push_back(next_value());
    }
    for (int read_index = 0; read_index < read_count; read_index++)
    {
      std::vector<float> query;
      query.reserve(static_cast<std::size_t>(query_length));
      for (int query_index = 0; query_index < query_length; query_index++)
      {
        query.push_back(next_value());
      }
      signals.queries.push_back(query);
    }
    return signals;
  }

  TestSignals make_all_ones(const std::string &name, int reference_length, int query_length, int read_count)
  {
    TestSignals signals;
    signals.name = name;
    signals.reference.reserve(static_cast<std::size_t>(reference_length));
    signals.reference.assign(static_cast<std::size_t>(reference_length), 1.0f);
    signals.queries.assign(static_cast<std::size_t>(read_count),
                           std::vector<float>(static_cast<std::size_t>(query_length), 1.0f));
    return signals;
  }

} // namespace

std::vector<TestSignals> make_all_test_signals(int reference_length, int query_length, int read_count)
{
  // The seed depends on the lengths so that different shapes see different data.
  const std::uint64_t seed = std::uint64_t{20261216} + std::uint64_t{1000003} * static_cast<std::uint64_t>(reference_length) +
                             static_cast<std::uint64_t>(query_length);
  ReproducibleRandomNumbers float_numbers(seed);
  ReproducibleRandomNumbers binary_numbers(seed + 1);

  std::vector<TestSignals> all_signals;
  all_signals.push_back(make_random_signals("random_float", reference_length, query_length, read_count, [&]
                                            { return float_numbers.next_float_between_minus_two_and_two(); }));
  all_signals.push_back(make_random_signals("random_binary", reference_length, query_length, read_count, [&]
                                            { return binary_numbers.next_zero_or_one(); }));

  const float spike = 5.0f;
  TestSignals spike_at_query_start = make_all_ones("spike_at_query_start", reference_length, query_length, read_count);
  TestSignals spike_at_query_end = make_all_ones("spike_at_query_end", reference_length, query_length, read_count);
  for (int read_index = 0; read_index < read_count; read_index++)
  {
    spike_at_query_start.queries[static_cast<std::size_t>(read_index)].front() = spike;
    spike_at_query_end.queries[static_cast<std::size_t>(read_index)].back() = spike;
  }
  TestSignals spike_at_reference_start =
      make_all_ones("spike_at_reference_start", reference_length, query_length, read_count);
  spike_at_reference_start.reference.front() = spike;
  TestSignals spike_at_reference_end =
      make_all_ones("spike_at_reference_end", reference_length, query_length, read_count);
  spike_at_reference_end.reference.back() = spike;

  all_signals.push_back(spike_at_query_start);
  all_signals.push_back(spike_at_query_end);
  all_signals.push_back(spike_at_reference_start);
  all_signals.push_back(spike_at_reference_end);
  return all_signals;
}
