// The test program of ONE compiled kernel (one shape, one build variant).
//
// For every data set it runs the kernel on the CPU warp emulator under each
// schedule, compares the outputs bit for bit with the reference DTW and with
// each other, and prints what it found as tab-separated lines:
//
//   test   <test id>
//   issue  <test id>  <issue id>  <description of the first occurrence>
//   note   <test id>  <note id>   <description of the first occurrence>
//
// where <test id> is <shape>/<variant>/<data set>. It does not decide whether
// an issue is acceptable; check_results_against_expected_failures does.
//
// Usage: test_kernel [random schedule seed]
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "harness/emulated_kernel_run.hpp"
#include "harness/float_bits.hpp"
#include "harness/kernel_under_test.hpp"
#include "harness/reference_dtw.hpp"
#include "harness/test_signals.hpp"

namespace
{

  std::string format_float(float value)
  {
    char text[64];
    std::snprintf(text, sizeof(text), "%.9g", static_cast<double>(value));
    return text;
  }

  std::string format_output_value(const KernelOutputValue &output)
  {
    return output.is_initialised ? format_float(output.value) : std::string("an uninitialised value");
  }

  bool is_exactly(const KernelOutputValue &kernel_value, float reference_value)
  {
    return kernel_value.is_initialised && have_the_same_bits(kernel_value.value, reference_value);
  }

  // Describes the first place where a run's outputs differ from the reference
  // alignments (one per read), or returns nothing if they are identical.
  std::optional<std::string> describe_first_difference_from_reference(
      const KernelUnderTest &kernel, const KernelRunResult &run, const std::vector<ReferenceAlignment> &references)
  {
    // With a debug matrix, go through the cells in row order. In the first cell
    // that differs, everything the cell was computed from lies in cells that
    // were already found correct, so the component named here is where the
    // kernel went wrong.
    if (kernel.records_debug_matrix)
    {
      for (int read_index = 0; read_index < kernel.read_count; read_index++)
      {
        const ReferenceAlignment &reference = references[static_cast<std::size_t>(read_index)];
        for (int query_index = 0; query_index < kernel.query_length; query_index++)
        {
          for (int reference_index = 0; reference_index < kernel.reference_length; reference_index++)
          {
            const MatrixCellSeenByKernel &cell =
                run.debug_matrix_cells[(static_cast<std::size_t>(read_index) * static_cast<std::size_t>(kernel.query_length) +
                                        static_cast<std::size_t>(query_index)) *
                                           static_cast<std::size_t>(kernel.reference_length) +
                                       static_cast<std::size_t>(reference_index)];
            struct ComparedComponent
            {
              const char *name;
              const KernelOutputValue &kernel_value;
              float reference_value;
              bool is_used_by_this_build;
            };
            const ComparedComponent components[] = {
                // Special case: a NO_REF_DEL build records the cost to the left
                // but never uses it, so it is not required to be right.
                {.name = "cost to the left", .kernel_value = cell.cost_to_the_left, .reference_value = reference.cost_to_the_left(query_index, reference_index), .is_used_by_this_build = !kernel.forbids_reference_deletion},
                {.name = "cost above", .kernel_value = cell.cost_above, .reference_value = reference.cost_above(query_index, reference_index), .is_used_by_this_build = true},
                {.name = "cost on the diagonal", .kernel_value = cell.cost_on_the_diagonal, .reference_value = reference.cost_on_the_diagonal(query_index, reference_index), .is_used_by_this_build = true},
                {.name = "cost", .kernel_value = cell.cost, .reference_value = reference.cost(query_index, reference_index), .is_used_by_this_build = true},
            };
            for (const ComparedComponent &component : components)
            {
              if (component.is_used_by_this_build && !is_exactly(component.kernel_value, component.reference_value))
              {
                const int column_within_tile = reference_index % kernel.reference_tile_size;
                return "read " + std::to_string(read_index) + ", first differing matrix cell is query index " +
                       std::to_string(query_index) + ", reference index " + std::to_string(reference_index) +
                       " (query batch " + std::to_string(query_index / kernel.query_batch_size) + " row " +
                       std::to_string(query_index % kernel.query_batch_size) + ", reference tile " +
                       std::to_string(reference_index / kernel.reference_tile_size) + ", thread " +
                       std::to_string(column_within_tile / kernel.segment_size) + ", segment column " +
                       std::to_string(column_within_tile % kernel.segment_size) + "): the kernel's " + component.name +
                       " is " + format_output_value(component.kernel_value) + ", the reference has " +
                       format_float(component.reference_value);
              }
            }
          }
        }
      }
    }
    for (int read_index = 0; read_index < kernel.read_count; read_index++)
    {
      const KernelOutputValue &kernel_distance = run.distances[static_cast<std::size_t>(read_index)];
      const float reference_distance = references[static_cast<std::size_t>(read_index)].distance();
      if (!is_exactly(kernel_distance, reference_distance))
      {
        return "read " + std::to_string(read_index) + ": the kernel's distance is " +
               format_output_value(kernel_distance) + ", the reference distance is " + format_float(reference_distance);
      }
    }
    return std::nullopt;
  }

  // Describes the first output on which two runs of the same kernel and data differ.
  std::string describe_first_difference_between_runs(const KernelUnderTest &kernel, const KernelRunResult &first,
                                                     const KernelRunResult &second)
  {
    for (std::size_t cell_index = 0; cell_index < first.debug_matrix_cells.size(); cell_index++)
    {
      if (!(first.debug_matrix_cells[cell_index] == second.debug_matrix_cells[cell_index]))
      {
        const std::size_t cells_per_read =
            static_cast<std::size_t>(kernel.query_length) * static_cast<std::size_t>(kernel.reference_length);
        const std::size_t index_within_read = cell_index % cells_per_read;
        return "read " + std::to_string(cell_index / cells_per_read) + ", matrix cell at query index " +
               std::to_string(index_within_read / static_cast<std::size_t>(kernel.reference_length)) +
               ", reference index " + std::to_string(index_within_read % static_cast<std::size_t>(kernel.reference_length));
      }
    }
    for (std::size_t read_index = 0; read_index < first.distances.size(); read_index++)
    {
      if (!(first.distances[read_index] == second.distances[read_index]))
      {
        return "read " + std::to_string(read_index) + ": distance " + format_output_value(first.distances[read_index]) +
               " versus " + format_output_value(second.distances[read_index]);
      }
    }
    return "no difference";
  }

  // True if the plain-float run produced the same numbers as the tracked run.
  // Whether a value is initialised is only known to the tracked run, so it is
  // not compared.
  bool plain_float_run_matches(const KernelRunResult &tracked, const KernelRunResult &plain)
  {
    const auto same_bits = [](const KernelOutputValue &tracked_value, const KernelOutputValue &plain_value)
    { return have_the_same_bits(tracked_value.value, plain_value.value); };
    for (std::size_t read_index = 0; read_index < tracked.distances.size(); read_index++)
    {
      if (!same_bits(tracked.distances[read_index], plain.distances[read_index]))
      {
        return false;
      }
    }
    for (std::size_t cell_index = 0; cell_index < tracked.debug_matrix_cells.size(); cell_index++)
    {
      if (!same_bits(tracked.debug_matrix_cells[cell_index].cost, plain.debug_matrix_cells[cell_index].cost))
      {
        return false;
      }
    }
    return true;
  }

  void print_line(const char *kind, const std::string &test_id, const std::string &finding_id = "",
                  const std::string &description = "")
  {
    std::printf("%s\t%s", kind, test_id.c_str());
    if (!finding_id.empty())
    {
      std::printf("\t%s\t%s", finding_id.c_str(), description.c_str());
    }
    std::printf("\n");
  }

  void test_one_data_set(const KernelUnderTest &kernel, const TestSignals &signals,
                         const std::vector<warp_emulator::Schedule> &schedules)
  {
    const std::string test_id = std::string(kernel.shape_name) + "/" + kernel.variant_name + "/" + signals.name;
    std::map<std::string, std::string> issues; // issue id -> description
    std::map<std::string, std::string> notes;

    std::vector<ReferenceAlignment> references;
    bool every_reference_distance_is_infinite = true;
    for (const std::vector<float> &query : signals.queries)
    {
      references.push_back(align_with_reference_dtw(signals.reference, query, kernel.forbids_reference_deletion));
      every_reference_distance_is_infinite =
          every_reference_distance_is_infinite && std::isinf(references.back().distance());
    }
    if (every_reference_distance_is_infinite)
    {
      notes.emplace("reference_distance_is_infinite",
                    "no alignment exists (reference deletions are forbidden and the reference is longer than the "
                    "query), so comparing distances only checks that the kernel also reports infinity");
    }

    std::vector<KernelRunResult> runs;
    runs.reserve(schedules.size());
    for (const warp_emulator::Schedule &schedule : schedules)
    {
      runs.push_back(run_kernel_with_tracked_values(kernel, signals, schedule));
    }

    // What the emulator itself noticed (out-of-bounds accesses, races, ...).
    bool every_run_completed = true;
    bool some_access_was_out_of_bounds = false;
    for (const KernelRunResult &run : runs)
    {
      every_run_completed = every_run_completed && run.every_block_ran_to_completion;
      for (const auto &[issue_id, finding] : run.issues)
      {
        some_access_was_out_of_bounds = some_access_was_out_of_bounds || issue_id.starts_with("out_of_bounds");
        issues.emplace(issue_id, "[" + run.schedule_name + " schedule, " + std::to_string(finding.occurrence_count) +
                                     " occurrence(s)] first: " + finding.first_example);
      }
      for (const auto &[note_id, finding] : run.notes)
      {
        notes.emplace(note_id, "[" + run.schedule_name + " schedule, " + std::to_string(finding.occurrence_count) +
                                   " occurrence(s)] first: " + finding.first_example);
      }
    }

    // The kernel's outputs. (Meaningless if the emulator had to stop a block;
    // that is already reported above as a shuffle_mismatch issue.)
    if (every_run_completed)
    {
      std::string schedules_matching_reference;
      std::string schedules_differing_from_reference;
      std::optional<std::string> first_difference_from_reference;
      for (const KernelRunResult &run : runs)
      {
        const std::optional<std::string> difference = describe_first_difference_from_reference(kernel, run, references);
        std::string &list = difference ? schedules_differing_from_reference : schedules_matching_reference;
        list += (list.empty() ? "" : ", ") + run.schedule_name;
        if (difference && !first_difference_from_reference)
        {
          first_difference_from_reference = "[" + run.schedule_name + " schedule] " + *difference;
        }
      }

      for (std::size_t run_index = 1; run_index < runs.size(); run_index++)
      {
        if (!runs[run_index].has_same_outputs_as(runs[0]))
        {
          issues.emplace("order_dependent",
                         "the outputs depend on the order in which the logical threads run, so the kernel has an "
                         "intra-warp data race. Schedules equal to the reference: " +
                             (schedules_matching_reference.empty() ? "none" : schedules_matching_reference) +
                             "; schedules that differ from it: " + schedules_differing_from_reference + ". " +
                             runs[0].schedule_name + " and " + runs[run_index].schedule_name + " first differ at " +
                             describe_first_difference_between_runs(kernel, runs[0], runs[run_index]) +
                             ". First difference from the reference: " +
                             first_difference_from_reference.value_or("none"));
          break;
        }
      }
      // wrong_value means wrong whatever the schedule.
      if (schedules_matching_reference.empty())
      {
        issues.emplace("wrong_value", first_difference_from_reference.value_or("no difference was recorded"));
      }
      for (const KernelRunResult &run : runs)
      {
        for (std::size_t read_index = 0; read_index < run.distances.size(); read_index++)
        {
          if (!run.distances[read_index].is_initialised)
          {
            issues.emplace("uninitialised_result",
                           "[" + run.schedule_name + " schedule] the distance of read " + std::to_string(read_index) +
                               " was never written or was computed from an uninitialised value");
          }
        }
      }
    }

    // Cross-check: the kernel as the real program instantiates it (plain float
    // values) must compute the same numbers as the tracked instantiation.
    // Special case: skipped when the tracked run saw an out-of-bounds access,
    // because the plain run would really perform that access on this machine.
    if (every_run_completed && !some_access_was_out_of_bounds)
    {
      const KernelRunResult plain_run = run_kernel_with_plain_floats(kernel, signals, schedules[0]);
      if (!plain_run.every_block_ran_to_completion || !plain_float_run_matches(runs[0], plain_run))
      {
        issues.emplace("plain_float_run_differs",
                       "under the " + schedules[0].name() +
                           " schedule the kernel instantiated with float computes different numbers than the "
                           "instantiation with TrackedFloat");
      }
    }
    else
    {
      notes.emplace("plain_float_cross_check_skipped",
                    "the kernel was not also run with plain float values, because the tracked run was stopped or "
                    "accessed memory out of bounds");
    }

    print_line("test", test_id);
    for (const auto &[issue_id, description] : issues)
    {
      print_line("issue", test_id, issue_id, description);
    }
    for (const auto &[note_id, description] : notes)
    {
      print_line("note", test_id, note_id, description);
    }
  }

} // namespace

// Runs every test of this kernel and prints one result line per finding.
static void run_all_tests(int argument_count, char **arguments)
{
  const std::uint64_t random_schedule_seed = (argument_count > 1) ? std::strtoull(arguments[1], nullptr, 10) : 1;

  using Order = warp_emulator::Schedule::Order;
  const std::vector<warp_emulator::Schedule> schedules = {
      {.order = Order::ascending_thread_index, .random_seed = 0},
      {.order = Order::descending_thread_index, .random_seed = 0},
      {.order = Order::seeded_random, .random_seed = random_schedule_seed},
  };

  const KernelUnderTest &kernel = kernel_under_test;
  for (const TestSignals &signals :
       make_all_test_signals(kernel.reference_length, kernel.query_length, kernel.read_count))
  {
    test_one_data_set(kernel, signals, schedules);
  }
}

int main(int argument_count, char **arguments)
{
  try
  {
    run_all_tests(argument_count, arguments);
    return 0;
  }
  catch (const std::exception &error)
  {
    // Special case: the emulator itself gave up (for example on a shape it cannot
    // represent). That is a failure of the test program, not a finding about the kernel.
    std::cerr << "test_kernel stopped with an error: " << error.what() << "\n";
    return 2;
  }
}
