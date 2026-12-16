// Decides whether a whole test run is acceptable.
//
// Reads the result lines printed by every test program (see
// test_kernel_under_test.cpp) and the list of expected failures, and insists
// that the two agree EXACTLY:
//   * an issue that is not on the list fails the run;
//   * a listed issue that did not occur also fails the run, so that whoever
//     fixes the kernel has to remove the entry;
//   * a list entry that matches no test at all fails the run (a typo, or a
//     shape that no longer exists). Only this last check is dropped by
//     --only-some-tests-ran, for runs that deliberately leave shapes out.
//
// Usage: check_results_against_expected_failures [--only-some-tests-ran] <expected failures file> <results file>
#include <fnmatch.h>

#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace
{

  struct ExpectedFailure
  {
    std::string test_id_pattern; // shell-style wildcards, matched against the whole test id
    std::string issue_id;
    int line_number = 0;
    int matching_test_count = 0;
  };

  std::vector<std::string> split_at_tabs(const std::string &line)
  {
    std::vector<std::string> fields;
    std::stringstream stream(line);
    std::string field;
    while (std::getline(stream, field, '\t'))
    {
      fields.push_back(field);
    }
    return fields;
  }

  // Each non-comment line: <test id pattern> <whitespace> <issue id>
  bool read_expected_failures(const std::string &file_name, std::vector<ExpectedFailure> &expected_failures)
  {
    std::ifstream file(file_name);
    if (!file)
    {
      std::cerr << "Error: cannot read " << file_name << "\n";
      return false;
    }
    std::string line;
    int line_number = 0;
    while (std::getline(file, line))
    {
      line_number += 1;
      const std::string without_comment = line.substr(0, line.find('#'));
      std::stringstream stream(without_comment);
      ExpectedFailure expected_failure;
      std::string unexpected_extra_word;
      if (!(stream >> expected_failure.test_id_pattern))
      {
        continue; // blank or comment-only line
      }
      if (!(stream >> expected_failure.issue_id) || (stream >> unexpected_extra_word))
      {
        std::cerr << "Error: " << file_name << ":" << line_number
                  << ": expected '<test id pattern> <issue id>', got: " << line << "\n";
        return false;
      }
      expected_failure.line_number = line_number;
      expected_failures.push_back(expected_failure);
    }
    return true;
  }

} // namespace

// Returns the exit status: 0 if the results agree with the expectations, 1 if not, 2 if it could not tell.
static int compare_results_with_expectations(int argument_count, char **arguments)
{
  const bool only_some_tests_ran = argument_count == 4 && std::string(arguments[1]) == "--only-some-tests-ran";
  if (argument_count != 3 && !only_some_tests_ran)
  {
    std::cerr << "Usage: " << arguments[0] << " [--only-some-tests-ran] <expected failures file> <results file>\n";
    return 2;
  }
  const std::string expected_failures_file_name = arguments[argument_count - 2];
  const std::string results_file_name = arguments[argument_count - 1];
  std::vector<ExpectedFailure> expected_failures;
  if (!read_expected_failures(expected_failures_file_name, expected_failures))
  {
    return 2;
  }

  std::set<std::string> test_ids;
  std::map<std::pair<std::string, std::string>, std::string> observed_issues; // (test id, issue id) -> description
  std::map<std::string, std::pair<int, std::string>> notes;                   // note id -> (test count, an example)
  std::ifstream results_file(results_file_name);
  if (!results_file)
  {
    std::cerr << "Error: cannot read " << results_file_name << "\n";
    return 2;
  }
  std::string line;
  while (std::getline(results_file, line))
  {
    const std::vector<std::string> fields = split_at_tabs(line);
    if (fields.size() == 2 && fields[0] == "test")
    {
      test_ids.insert(fields[1]);
    }
    else if (fields.size() == 4 && fields[0] == "issue")
    {
      observed_issues[{fields[1], fields[2]}] = fields[3];
    }
    else if (fields.size() == 4 && fields[0] == "note")
    {
      std::pair<int, std::string> &note = notes[fields[2]];
      if (note.first == 0)
      {
        note.second = fields[1] + ": " + fields[3];
      }
      note.first += 1;
    }
    else
    {
      std::cerr << "Error: unrecognised result line: " << line << "\n";
      return 2;
    }
  }

  // Every (test, issue) pair that the list says must occur.
  std::map<std::pair<std::string, std::string>, int> expected_issues; // -> line number of the entry
  for (ExpectedFailure &expected_failure : expected_failures)
  {
    for (const std::string &test_id : test_ids)
    {
      if (fnmatch(expected_failure.test_id_pattern.c_str(), test_id.c_str(), 0) == 0)
      {
        expected_failure.matching_test_count += 1;
        expected_issues.emplace(std::make_pair(test_id, expected_failure.issue_id), expected_failure.line_number);
      }
    }
  }

  int problem_count = 0;
  std::set<std::string> tests_with_issues;
  std::map<std::string, std::pair<int, std::string>> expected_issue_summary; // issue id -> (test count, an example)
  for (const auto &[test_and_issue, description] : observed_issues)
  {
    tests_with_issues.insert(test_and_issue.first);
    if (!expected_issues.contains(test_and_issue))
    {
      problem_count += 1;
      std::cout << "UNEXPECTED FAILURE  " << test_and_issue.first << "  " << test_and_issue.second << "\n    "
                << description << "\n";
    }
    else
    {
      std::pair<int, std::string> &summary = expected_issue_summary[test_and_issue.second];
      if (summary.first == 0)
      {
        summary.second = test_and_issue.first + ": " + description;
      }
      summary.first += 1;
    }
  }
  for (const auto &[test_and_issue, line_number] : expected_issues)
  {
    if (!observed_issues.contains(test_and_issue))
    {
      problem_count += 1;
      std::cout << "EXPECTED FAILURE DID NOT HAPPEN  " << test_and_issue.first << "  " << test_and_issue.second
                << "\n    listed at " << expected_failures_file_name << ":" << line_number
                << "; if the kernel was fixed, remove or narrow that entry\n";
    }
  }
  for (const ExpectedFailure &expected_failure : expected_failures)
  {
    if (expected_failure.matching_test_count == 0 && !only_some_tests_ran)
    {
      problem_count += 1;
      std::cout << "EXPECTED FAILURE MATCHES NO TEST  " << expected_failure.test_id_pattern << "\n    listed at "
                << expected_failures_file_name << ":" << expected_failure.line_number << "\n";
    }
  }

  std::cout << "\n"
            << test_ids.size() << " tests: " << (test_ids.size() - tests_with_issues.size()) << " without any issue, "
            << tests_with_issues.size() << " with issues\n";
  if (!expected_issue_summary.empty())
  {
    std::cout << "\nExpected failures that occurred (tests affected, issue, one example):\n";
    for (const auto &[issue_id, summary] : expected_issue_summary)
    {
      std::printf("  %5d  %s\n         e.g. %s\n", summary.first, issue_id.c_str(), summary.second.c_str());
    }
  }
  if (!notes.empty())
  {
    std::cout << "\nNotes (tests affected, note, one example); these never fail the run:\n";
    for (const auto &[note_id, note] : notes)
    {
      std::printf("  %5d  %s\n         e.g. %s\n", note.first, note_id.c_str(), note.second.c_str());
    }
  }

  if (test_ids.empty())
  {
    std::cout << "\nFAILED: the results contain no tests\n";
    return 1;
  }
  if (problem_count > 0)
  {
    std::cout << "\nFAILED: " << problem_count << " disagreement(s) between the results and "
              << expected_failures_file_name << "\n";
    return 1;
  }
  std::cout << "\nPASSED: the results agree exactly with " << expected_failures_file_name << "\n";
  return 0;
}

int main(int argument_count, char **arguments)
{
  try
  {
    return compare_results_with_expectations(argument_count, arguments);
  }
  catch (const std::exception &error)
  {
    std::cerr << "check_results_against_expected_failures stopped with an error: " << error.what() << "\n";
    return 2;
  }
}
