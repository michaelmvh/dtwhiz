#ifndef COMMAND_LINE_HPP
#define COMMAND_LINE_HPP

// The command line of the DTWax driver. This header needs neither HIP nor the
// data_dims.hpp macros, so the parsing can be unit tested on any machine.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

// Exit codes of the driver, besides 0 for success.
// The input files could not be read or do not hold what the build expects.
constexpr int exit_code_for_unusable_input = 1;
// The command line itself is wrong. The usage text is printed.
constexpr int exit_code_for_wrong_command_line = 2;

// How the query file stores the queries.
enum class QueryFileFormat : std::uint8_t
{
  // One query per line, QUERY_LEN space separated values each (read_from_txt.hpp).
  text,
  // NUM_READS * QUERY_LEN raw float32 values, query after query (read_from_binary.hpp).
  binary
};

struct CommandLineArguments
{
  std::string reference_file;
  std::string query_file;
  // Binary unless --query-format says otherwise, as it was before the option existed.
  QueryFileFormat query_file_format = QueryFileFormat::binary;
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
  return "Usage: " + program_name + " <reference_file> <query_file> [--query-format text|binary]\n"
                                    "  <reference_file>       text: one line of REF_LEN space separated values\n"
                                    "  <query_file>           the NUM_READS queries, stored as --query-format says\n"
                                    "  --query-format binary  NUM_READS * QUERY_LEN raw float32 values, query after query (the default)\n"
                                    "  --query-format text    one query per line, QUERY_LEN space separated values each\n";
}

inline std::optional<QueryFileFormat> parseQueryFileFormat(const std::string &format_name)
{
  if (format_name == "text")
  {
    return QueryFileFormat::text;
  }
  if (format_name == "binary")
  {
    return QueryFileFormat::binary;
  }
  return std::nullopt;
}

inline std::string messageForUnknownQueryFileFormat(const std::string &format_name)
{
  return "unknown value '" + format_name + "' for --query-format: it must be text or binary";
}

// arguments_after_program_name is argv without argv[0]. The option may come before,
// between or after the two file names, as "--query-format text" or "--query-format=text".
inline CommandLineParseResult parseCommandLine(const std::vector<std::string> &arguments_after_program_name)
{
  const std::string query_format_option = "--query-format";
  const std::string query_format_option_with_equals = query_format_option + "=";

  std::vector<std::string> file_names;
  QueryFileFormat query_file_format = QueryFileFormat::binary;

  for (size_t argument_index = 0; argument_index < arguments_after_program_name.size(); argument_index++)
  {
    const std::string &argument = arguments_after_program_name[argument_index];

    // Anything that does not start with a dash is a file name. So is a lone dash.
    if (!argument.starts_with("-") || argument == "-")
    {
      file_names.push_back(argument);
      continue;
    }

    std::string format_name;
    if (argument == query_format_option)
    {
      // The value is the next argument.
      if (argument_index + 1 >= arguments_after_program_name.size())
      {
        return {.arguments = std::nullopt, .error_message = query_format_option + " needs a value: text or binary"};
      }
      argument_index++;
      format_name = arguments_after_program_name[argument_index];
    }
    else if (argument.starts_with(query_format_option_with_equals))
    {
      format_name = argument.substr(query_format_option_with_equals.size());
    }
    else
    {
      return {.arguments = std::nullopt, .error_message = "unknown option '" + argument + "'"};
    }

    const std::optional<QueryFileFormat> parsed_format = parseQueryFileFormat(format_name);
    if (!parsed_format.has_value())
    {
      return {.arguments = std::nullopt, .error_message = messageForUnknownQueryFileFormat(format_name)};
    }
    query_file_format = *parsed_format;
  }

  if (file_names.size() != 2)
  {
    return {.arguments = std::nullopt,
            .error_message = "expected 2 file names (reference, then queries) but got " + std::to_string(file_names.size())};
  }
  return {.arguments = CommandLineArguments{.reference_file = file_names[0],
                                            .query_file = file_names[1],
                                            .query_file_format = query_file_format},
          .error_message = ""};
}

#endif // COMMAND_LINE_HPP
