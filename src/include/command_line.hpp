#ifndef COMMAND_LINE_HPP
#define COMMAND_LINE_HPP

// The command line of the DTWax driver. This header needs neither HIP nor the
// data_dims.hpp macros, so the parsing can be unit tested on any machine.

#include <optional>
#include <string>
#include <vector>

// Exit codes of the driver, besides 0 for success.
// The input files could not be read or do not hold what the build expects.
constexpr int exit_code_for_unusable_input = 1;
// The command line itself is wrong. The usage text is printed.
constexpr int exit_code_for_wrong_command_line = 2;

struct CommandLineArguments
{
  std::string reference_file;
  std::string query_file;
};

// Either the parsed arguments, or the reason why the command line is not valid.
struct CommandLineParseResult
{
  std::optional<CommandLineArguments> arguments;
  // Only set when arguments is empty.
  std::string error_message;
};

inline std::string commandLineUsage(const std::string &program_name)
{
  return "Usage: " + program_name + " <reference_file> <query_file>\n"
                                    "  <reference_file>  text: one line of REF_LEN space separated values\n"
                                    "  <query_file>      binary: NUM_READS * QUERY_LEN raw float32 values\n";
}

// arguments_after_program_name is argv without argv[0].
inline CommandLineParseResult parseCommandLine(const std::vector<std::string> &arguments_after_program_name)
{
  if (arguments_after_program_name.size() != 2)
  {
    return {.arguments = std::nullopt,
            .error_message = "expected 2 file names (reference, then queries) but got " + std::to_string(arguments_after_program_name.size())};
  }
  return {.arguments = CommandLineArguments{.reference_file = arguments_after_program_name[0],
                                            .query_file = arguments_after_program_name[1]},
          .error_message = ""};
}

#endif // COMMAND_LINE_HPP
