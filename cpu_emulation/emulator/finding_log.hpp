// What the emulator noticed while a kernel ran.
//
// An "issue" is something a correct kernel must never do (out-of-bounds access,
// data race, ...). A "note" is worth knowing but harmless on its own (for
// example an uninitialised value that is passed around but never used).
#ifndef WARP_EMULATOR_FINDING_LOG_HPP
#define WARP_EMULATOR_FINDING_LOG_HPP

#include <map>
#include <string>

namespace warp_emulator
{

  struct Finding
  {
    long occurrence_count = 0;
    std::string first_example; // human-readable description of the first occurrence
  };

  // Findings keyed by identifier, e.g. "out_of_bounds_read/shared_memory".
  // Only the first occurrence of each identifier is described; the rest are counted.
  class FindingLog
  {
  public:
    template <typename DescribeFirstExample>
    void record_issue(const std::string &identifier, DescribeFirstExample describe_first_example)
    {
      record(issues_, identifier, describe_first_example);
    }

    template <typename DescribeFirstExample>
    void record_note(const std::string &identifier, DescribeFirstExample describe_first_example)
    {
      record(notes_, identifier, describe_first_example);
    }

    [[nodiscard]] const std::map<std::string, Finding> &issues() const { return issues_; }
    [[nodiscard]] const std::map<std::string, Finding> &notes() const { return notes_; }

  private:
    template <typename DescribeFirstExample>
    static void record(std::map<std::string, Finding> &findings, const std::string &identifier,
                       DescribeFirstExample describe_first_example)
    {
      Finding &finding = findings[identifier];
      if (finding.occurrence_count == 0)
      {
        finding.first_example = describe_first_example();
      }
      finding.occurrence_count += 1;
    }

    std::map<std::string, Finding> issues_;
    std::map<std::string, Finding> notes_;
  };

} // namespace warp_emulator

#endif
