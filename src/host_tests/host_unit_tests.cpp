// Unit tests for the host-side logic that needs no GPU. They are compiled with a plain
// host compiler (no HIP, no ROCm) by `make host-test` and run in CI.
//
// There is no test framework: CHECK records a failure and carries on, each test is a
// function called from main, and the exit code is 1 if any CHECK failed.

#include "../include/batch_plan.hpp"
#include "../include/command_line.hpp"
#include "../include/data_dimension_checks.hpp"
#include "../include/device_buffer_layout.hpp"
#include "../include/read_from_binary.hpp"
#include "../include/read_from_txt.hpp"
#include "../include/reference_rearrangement.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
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

  // True if the action throws a std::runtime_error whose message contains the given text.
  template <typename Action>
  bool throwsRuntimeErrorMentioning(const Action &action, const std::string &expected_text_in_message)
  {
    try
    {
      action();
    }
    catch (const std::runtime_error &error)
    {
      const bool message_is_as_expected = std::string(error.what()).find(expected_text_in_message) != std::string::npos;
      if (!message_is_as_expected)
      {
        fprintf(stderr, "  the message was: %s\n", error.what());
      }
      return message_is_as_expected;
    }
    return false;
  }

  // A directory for the input files that the reader tests write; removed with its contents at the end.
  class TemporaryDirectory
  {
  public:
    TemporaryDirectory() : path_(std::filesystem::temp_directory_path() / ("dtwhiz_host_unit_tests_" + std::to_string(getpid())))
    {
      std::filesystem::create_directories(path_);
    }
    ~TemporaryDirectory()
    {
      // The error code overload does not throw, which a destructor must not do.
      std::error_code ignored_error;
      std::filesystem::remove_all(path_, ignored_error);
    }
    TemporaryDirectory(const TemporaryDirectory &) = delete;
    TemporaryDirectory &operator=(const TemporaryDirectory &) = delete;
    TemporaryDirectory(TemporaryDirectory &&) = delete;
    TemporaryDirectory &operator=(TemporaryDirectory &&) = delete;

    // Writes a file with exactly these bytes and returns its path.
    [[nodiscard]] std::string writeFile(const std::string &file_name, const std::string &contents) const
    {
      const std::string file_path = (path_ / file_name).string();
      std::ofstream file(file_path, std::ios::binary);
      file.write(contents.data(), static_cast<std::streamsize>(contents.size()));
      return file_path;
    }

    [[nodiscard]] std::string pathOfMissingFile() const
    {
      return (path_ / "this_file_does_not_exist").string();
    }

  private:
    std::filesystem::path path_;
  };

  // The bytes of these values as a raw float32 file holds them.
  std::string bytesOfFloat32Values(const std::vector<float> &values)
  {
    return {reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float)};
  }

  // A value that no test file contains, to recognise places a reader did not write to.
  constexpr value_t untouched = -999.0f;

  // ~~~ Command line ~~~

  void testCommandLineWithTwoFileNames()
  {
    const CommandLineParseResult result = parseCommandLine({"reference.txt", "queries.bin"});
    CHECK(result.arguments.has_value());
    if (result.arguments.has_value())
    {
      CHECK(result.arguments->reference_file == "reference.txt");
      CHECK(result.arguments->query_file == "queries.bin");
      // Without the option the query file is binary, as before the option existed.
      CHECK(result.arguments->query_file_format == QueryFileFormat::binary);
    }
    CHECK(result.error_message.empty());
  }

  void testCommandLineQueryFormatOption()
  {
    struct AcceptedCommandLine
    {
      std::vector<std::string> arguments;
      QueryFileFormat expected_format;
    };
    const std::vector<AcceptedCommandLine> accepted_command_lines = {
        {.arguments = {"reference.txt", "queries", "--query-format", "text"}, .expected_format = QueryFileFormat::text},
        {.arguments = {"reference.txt", "queries", "--query-format", "binary"}, .expected_format = QueryFileFormat::binary},
        // The option may also come first or between the file names, or use an equals sign.
        {.arguments = {"--query-format", "text", "reference.txt", "queries"}, .expected_format = QueryFileFormat::text},
        {.arguments = {"reference.txt", "--query-format", "text", "queries"}, .expected_format = QueryFileFormat::text},
        {.arguments = {"reference.txt", "queries", "--query-format=text"}, .expected_format = QueryFileFormat::text},
        {.arguments = {"reference.txt", "queries", "--query-format=binary"}, .expected_format = QueryFileFormat::binary},
    };
    for (const AcceptedCommandLine &command_line : accepted_command_lines)
    {
      const CommandLineParseResult result = parseCommandLine(command_line.arguments);
      CHECK(result.arguments.has_value());
      if (result.arguments.has_value())
      {
        CHECK(result.arguments->reference_file == "reference.txt");
        CHECK(result.arguments->query_file == "queries");
        CHECK(result.arguments->query_file_format == command_line.expected_format);
      }
    }
  }

  void testCommandLineWithWrongOptions()
  {
    struct RejectedCommandLine
    {
      std::vector<std::string> arguments;
      std::string expected_text_in_message;
    };
    const std::vector<RejectedCommandLine> rejected_command_lines = {
        {.arguments = {"reference.txt", "queries", "--query-format", "csv"}, .expected_text_in_message = "unknown value 'csv'"},
        {.arguments = {"reference.txt", "queries", "--query-format=TEXT"}, .expected_text_in_message = "unknown value 'TEXT'"},
        {.arguments = {"reference.txt", "queries", "--query-format="}, .expected_text_in_message = "unknown value ''"},
        {.arguments = {"reference.txt", "queries", "--query-format"}, .expected_text_in_message = "needs a value"},
        {.arguments = {"reference.txt", "queries", "--format", "text"}, .expected_text_in_message = "unknown option '--format'"},
        {.arguments = {"reference.txt", "queries", "--query-formats=text"}, .expected_text_in_message = "unknown option '--query-formats=text'"},
        {.arguments = {"reference.txt", "queries", "-q"}, .expected_text_in_message = "unknown option '-q'"},
        // The option's value is not counted as a file name.
        {.arguments = {"reference.txt", "--query-format", "text"}, .expected_text_in_message = "expected 2 file names"},
    };
    for (const RejectedCommandLine &command_line : rejected_command_lines)
    {
      const CommandLineParseResult result = parseCommandLine(command_line.arguments);
      CHECK(!result.arguments.has_value());
      const bool message_is_as_expected = result.error_message.find(command_line.expected_text_in_message) != std::string::npos;
      CHECK(message_is_as_expected);
      if (!message_is_as_expected)
      {
        fprintf(stderr, "  the message was: %s\n", result.error_message.c_str());
      }
    }
  }

  void testCommandLineWithWrongNumberOfFileNames()
  {
    const std::vector<std::vector<std::string>> wrong_command_lines = {
        {},
        {"reference.txt"},
        {"reference.txt", "queries.bin", "one_too_many"},
    };
    for (const std::vector<std::string> &wrong_command_line : wrong_command_lines)
    {
      const CommandLineParseResult result = parseCommandLine(wrong_command_line);
      CHECK(!result.arguments.has_value());
      CHECK(result.error_message.find("expected 2 file names") != std::string::npos);
      CHECK(result.error_message.find("got " + std::to_string(wrong_command_line.size())) != std::string::npos);
    }
  }

  void testCommandLineUsageNamesTheProgramAndBothFiles()
  {
    const std::string usage = commandLineUsage("./main");
    CHECK(usage.starts_with("Usage: ./main <reference_file> <query_file> [--query-format text|binary]\n"));
    CHECK(usage.ends_with("\n"));
    // The exit codes are part of the interface that the test harness relies on.
    static_assert(exit_code_for_unusable_input == 1);
    static_assert(exit_code_for_wrong_command_line == 2);
  }

  // ~~~ Data dimension checks ~~~

  void testDataDimensionChecks()
  {
    // The shapes that CI builds: (segment size, reference length, query length, query batch size).
    struct ValidShape
    {
      long long segment_size;
      long long reference_length;
      long long query_length;
      long long query_batch_size;
    };
    const std::vector<ValidShape> valid_shapes = {
        {.segment_size = 1, .reference_length = 64, .query_length = 64, .query_batch_size = 64},
        {.segment_size = 1, .reference_length = 192, .query_length = 128, .query_batch_size = 64},
        {.segment_size = 2, .reference_length = 128, .query_length = 128, .query_batch_size = 64},
        {.segment_size = 2, .reference_length = 384, .query_length = 64, .query_batch_size = 64},
        {.segment_size = 3, .reference_length = 384, .query_length = 256, .query_batch_size = 128},
        {.segment_size = 4, .reference_length = 512, .query_length = 128, .query_batch_size = 128},
    };
    for (const ValidShape &shape : valid_shapes)
    {
      CHECK(queryBatchSizeIsNoLargerThanQueryLength(shape.query_length, shape.query_batch_size));
      CHECK(queryLengthIsWholeNumberOfQueryBatches(shape.query_length, shape.query_batch_size));
      CHECK(queryBatchSizeIsWholeNumberOfWarps(shape.query_batch_size, 64));
      CHECK(referenceHoldsAtLeastOneTile(shape.reference_length, shape.segment_size, 64));
      CHECK(referenceLengthIsWholeNumberOfTiles(shape.reference_length, shape.segment_size, 64));
    }

    CHECK(warpSizeIsPowerOfTwo(64));
    CHECK(warpSizeIsPowerOfTwo(32));
    CHECK(warpSizeIsPowerOfTwo(1));
    CHECK(!warpSizeIsPowerOfTwo(48));
    CHECK(!warpSizeIsPowerOfTwo(63));
    CHECK(!warpSizeIsPowerOfTwo(0));
    CHECK(!warpSizeIsPowerOfTwo(-64));

    CHECK(!queryBatchSizeIsNoLargerThanQueryLength(64, 128));
    CHECK(queryBatchSizeIsNoLargerThanQueryLength(128, 128));

    CHECK(!queryLengthIsWholeNumberOfQueryBatches(200, 128));
    CHECK(!queryLengthIsWholeNumberOfQueryBatches(128, 0));

    // 96 divides 192, so only this check catches a batch size that is not whole warps.
    CHECK(queryLengthIsWholeNumberOfQueryBatches(192, 96));
    CHECK(!queryBatchSizeIsWholeNumberOfWarps(96, 64));
    CHECK(!queryBatchSizeIsWholeNumberOfWarps(32, 64));
    CHECK(!queryBatchSizeIsWholeNumberOfWarps(0, 64));
    CHECK(queryBatchSizeIsWholeNumberOfWarps(192, 64));

    // One tile is segment_size * 64 values.
    CHECK(!referenceHoldsAtLeastOneTile(64, 2, 64));
    CHECK(referenceHoldsAtLeastOneTile(128, 2, 64));
    CHECK(!referenceHoldsAtLeastOneTile(128, 0, 64));
    CHECK(!referenceLengthIsWholeNumberOfTiles(192, 2, 64));
    CHECK(referenceLengthIsWholeNumberOfTiles(256, 2, 64));
    CHECK(!referenceLengthIsWholeNumberOfTiles(256, 0, 64));

    // The checks are usable in static_assert, which is how main.cpp uses them.
    static_assert(queryBatchSizeIsWholeNumberOfWarps(128, 64));
    static_assert(!queryBatchSizeIsWholeNumberOfWarps(96, 64));
  }

  // ~~~ Device buffer layout ~~~

  void testDeviceBufferOffsetsBeyondTheRangeOfInt()
  {
    constexpr std::size_t largest_int = 2147483647;

    // The case that was wrong when the kernel computed this in int: a 2048 x 4096 debug
    // matrix has 2^23 cells, so read 256 starts at cell 2^31, one past the largest int.
    constexpr std::size_t cells_of_one_read = matrixCellCountOfOneRead(2048, 4096);
    CHECK(cells_of_one_read == 8388608);
    CHECK(indexOfFirstValueOfRead(255, cells_of_one_read) == 2139095040);
    CHECK(indexOfFirstValueOfRead(255, cells_of_one_read) <= largest_int);
    CHECK(indexOfFirstValueOfRead(256, cells_of_one_read) == 2147483648);
    CHECK(indexOfFirstValueOfRead(256, cells_of_one_read) > largest_int);
    // The last read of a full launch (BLOCK_NUM = 1024 reads), and its last cell.
    CHECK(indexOfFirstValueOfRead(1023, cells_of_one_read) == 8581545984);
    CHECK(indexOfFirstValueOfRead(1023, cells_of_one_read) + indexOfMatrixCell(4095, 2047, 2048) == 8589934591);

    // A matrix that alone has more cells than an int can count.
    CHECK(matrixCellCountOfOneRead(100000, 100000) == 10000000000);
    CHECK(indexOfMatrixCell(99999, 99999, 100000) == 9999999999);

    // Queries and saved last rows: one read's values are counted by an int macro, but
    // the offset of a late read in a long launch is not.
    CHECK(indexOfFirstValueOfRead(1023, 4000000) == 4092000000);
    CHECK(indexOfFirstValueOfRead(0, 4000000) == 0);
    CHECK(indexOfFirstValueOfRead(3, 320) == 960);

    // Small cases, by hand: row 2, column 5 of a matrix with 10 columns.
    CHECK(indexOfMatrixCell(0, 0, 10) == 0);
    CHECK(indexOfMatrixCell(2, 5, 10) == 25);

    // Usable in constant expressions, which is also what lets device code call them.
    static_assert(indexOfFirstValueOfRead(256, matrixCellCountOfOneRead(2048, 4096)) == 2147483648);
  }

  // ~~~ Reference text reader ~~~

  void testReferenceTextReader(const TemporaryDirectory &directory)
  {
    {
      std::vector<value_t> reference(4, untouched);
      readRefFromTxt(directory.writeFile("reference.txt", "1.5 -2 3e2 4\n"), reference.data(), reference.size());
      CHECK((reference == std::vector<value_t>{1.5f, -2.0f, 300.0f, 4.0f}));
    }
    {
      // No newline at the end of the line, and only the first line is the reference.
      std::vector<value_t> reference(2, untouched);
      readRefFromTxt(directory.writeFile("reference.txt", "7 8"), reference.data(), reference.size());
      CHECK((reference == std::vector<value_t>{7.0f, 8.0f}));
      readRefFromTxt(directory.writeFile("reference.txt", "5 6\n9 9 9\n"), reference.data(), reference.size());
      CHECK((reference == std::vector<value_t>{5.0f, 6.0f}));
    }
    std::vector<value_t> reference(4, untouched);
    CHECK(throwsRuntimeErrorMentioning([&]
                                       { readRefFromTxt(directory.writeFile("reference.txt", "1 2 3\n"), reference.data(), 4); },
                                       "fewer numbers than the expected REF_LEN=4"));
    CHECK(throwsRuntimeErrorMentioning([&]
                                       { readRefFromTxt(directory.writeFile("reference.txt", "1 2 3 4 5\n"), reference.data(), 4); },
                                       "more numbers than the expected REF_LEN=4"));
    CHECK(throwsRuntimeErrorMentioning([&]
                                       { readRefFromTxt(directory.writeFile("reference.txt", ""), reference.data(), 4); },
                                       "Could not find reference data"));
    CHECK(throwsRuntimeErrorMentioning([&]
                                       { readRefFromTxt(directory.pathOfMissingFile(), reference.data(), 4); },
                                       "does not exist or cannot be opened"));
  }

  // ~~~ Query text reader ~~~

  void testQueryTextReader(const TemporaryDirectory &directory)
  {
    {
      // Two reads of three values; empty lines are skipped.
      std::vector<value_t> queries(6, untouched);
      readQueriesFromTxt(directory.writeFile("queries.txt", "1 2 3\n\n4 5 6\n\n"), queries.data(), 2, 3);
      CHECK((queries == std::vector<value_t>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}));
    }
    std::vector<value_t> queries(6, untouched);
    CHECK(throwsRuntimeErrorMentioning([&]
                                       { readQueriesFromTxt(directory.writeFile("queries.txt", "1 2 3\n4 5\n"), queries.data(), 2, 3); },
                                       "fewer numbers than the expected QUERY_LEN=3"));
    CHECK(throwsRuntimeErrorMentioning([&]
                                       { readQueriesFromTxt(directory.writeFile("queries.txt", "1 2 3 4\n5 6 7\n"), queries.data(), 2, 3); },
                                       "more numbers than the expected QUERY_LEN=3"));
    CHECK(throwsRuntimeErrorMentioning([&]
                                       { readQueriesFromTxt(directory.writeFile("queries.txt", "1 2 3\n"), queries.data(), 2, 3); },
                                       "does not match the expected NUM_READS=2"));
    CHECK(throwsRuntimeErrorMentioning([&]
                                       { readQueriesFromTxt(directory.pathOfMissingFile(), queries.data(), 2, 3); },
                                       "does not exist or cannot be opened"));
  }

  // The buffer has room for exactly the expected reads, so a reader that stores a line
  // beyond them writes outside the buffer, which the address sanitizer reports.
  void testQueryTextReaderRejectsTooManyLines(const TemporaryDirectory &directory)
  {
    std::vector<value_t> queries(6, untouched);
    CHECK(throwsRuntimeErrorMentioning([&]
                                       { readQueriesFromTxt(directory.writeFile("queries.txt", "1 2 3\n4 5 6\n7 8 9\n"), queries.data(), 2, 3); },
                                       "more query lines than the expected NUM_READS=2"));
    CHECK(throwsRuntimeErrorMentioning([&]
                                       { readQueriesFromTxt(directory.writeFile("queries.txt", "1 2 3\n4 5 6\n7 8 9\n1 2 3\n4 5 6\n7 8 9\n"), queries.data(), 2, 3); },
                                       "more query lines than the expected NUM_READS=2"));
  }

  // ~~~ Query binary reader ~~~

  void testQueryBinaryReader(const TemporaryDirectory &directory)
  {
    {
      // Two reads of three values, and one more element that the reader must leave alone.
      const std::vector<float> values_in_file = {1.0f, 2.5f, -3.0f, 4.0f, 5.0f, 6.25f};
      std::vector<value_t> queries(7, untouched);
      readQueriesFromBin(directory.writeFile("queries.bin", bytesOfFloat32Values(values_in_file)), queries.data(), 2, 3);
      CHECK((queries == std::vector<value_t>{1.0f, 2.5f, -3.0f, 4.0f, 5.0f, 6.25f, untouched}));
    }
    std::vector<value_t> queries(6, untouched);
    CHECK(throwsRuntimeErrorMentioning([&]
                                       { readQueriesFromBin(directory.pathOfMissingFile(), queries.data(), 2, 3); },
                                       "does not exist or cannot be opened"));
  }

  // 2 reads of 3 float32 values are 24 bytes. Any other file size is an error that
  // states both sizes, and nothing is read into the buffer.
  void testQueryBinaryReaderRejectsWrongFileSizes(const TemporaryDirectory &directory)
  {
    struct WrongFile
    {
      std::string contents;
      std::string expected_text_in_message;
    };
    const std::vector<WrongFile> wrong_files = {
        // One value short, one byte short, empty.
        {.contents = bytesOfFloat32Values({1.0f, 2.0f, 3.0f, 4.0f, 5.0f}), .expected_text_in_message = "holds 20 bytes, but 24 bytes were expected"},
        {.contents = bytesOfFloat32Values({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}).substr(0, 23), .expected_text_in_message = "holds 23 bytes, but 24 bytes were expected"},
        {.contents = "", .expected_text_in_message = "holds 0 bytes, but 24 bytes were expected"},
        // One value too many, one byte too many.
        {.contents = bytesOfFloat32Values({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f}), .expected_text_in_message = "holds 28 bytes, but 24 bytes were expected"},
        {.contents = bytesOfFloat32Values({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}) + "x", .expected_text_in_message = "holds 25 bytes, but 24 bytes were expected"},
    };
    for (const WrongFile &wrong_file : wrong_files)
    {
      // One element more than expected, so that a reader which reads a too long file anyway is caught.
      std::vector<value_t> queries(7, untouched);
      CHECK(throwsRuntimeErrorMentioning([&]
                                         { readQueriesFromBin(directory.writeFile("queries.bin", wrong_file.contents), queries.data(), 2, 3); },
                                         wrong_file.expected_text_in_message));
      CHECK(queries == std::vector<value_t>(7, untouched));
    }
    // The message says which way the size is wrong, and what the expected size is made of.
    std::vector<value_t> queries(6, untouched);
    CHECK(throwsRuntimeErrorMentioning([&]
                                       { readQueriesFromBin(directory.writeFile("queries.bin", "12345678"), queries.data(), 2, 3); },
                                       "too short"));
    CHECK(throwsRuntimeErrorMentioning([&]
                                       { readQueriesFromBin(directory.writeFile("queries.bin", std::string(32, 'x')), queries.data(), 2, 3); },
                                       "too long"));
    CHECK(throwsRuntimeErrorMentioning([&]
                                       { readQueriesFromBin(directory.writeFile("queries.bin", "12345678"), queries.data(), 2, 3); },
                                       "NUM_READS=2 queries of QUERY_LEN=3"));
  }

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

  // ~~~ Batch and stream planning ~~~

  struct ReadsSentToStream
  {
    size_t batch_index;
    size_t stream_index;
    size_t first_read_index;
    size_t read_count;
    bool operator==(const ReadsSentToStream &) const = default;
  };

  // The driver's loop as it was written before batch_plan.hpp existed (in main.cpp,
  // with int arithmetic), kept here as an independent statement of what is expected.
  std::vector<ReadsSentToStream> planWithTheOriginalDriverLoop(int number_of_reads, int reads_per_stream, int stream_count)
  {
    std::vector<ReadsSentToStream> launches;
    const int batch_count = (number_of_reads + (reads_per_stream * stream_count) - 1) / (reads_per_stream * stream_count);
    for (int batch_id = 0; batch_id < batch_count; batch_id += 1)
    {
      int reads_in_batch = reads_per_stream * stream_count;
      if (batch_id == batch_count - 1 && number_of_reads % (reads_per_stream * stream_count) != 0)
      {
        reads_in_batch = number_of_reads % (reads_per_stream * stream_count);
      }
      for (int stream_id = 0; (stream_id < stream_count) && (reads_in_batch != 0); stream_id += 1)
      {
        int reads_in_stream = 0;
        if (reads_in_batch >= reads_per_stream)
        {
          reads_in_stream = reads_per_stream;
          reads_in_batch -= reads_per_stream;
        }
        else
        {
          reads_in_stream = reads_in_batch;
          reads_in_batch = 0;
        }
        launches.push_back({.batch_index = static_cast<size_t>(batch_id),
                            .stream_index = static_cast<size_t>(stream_id),
                            .first_read_index = static_cast<size_t>((batch_id * stream_count * reads_per_stream) + (stream_id * reads_per_stream)),
                            .read_count = static_cast<size_t>(reads_in_stream)});
      }
    }
    return launches;
  }

  // The way main.cpp uses batch_plan.hpp: streams in order, stopping at the first empty one.
  std::vector<ReadsSentToStream> planWithBatchPlanHeader(size_t number_of_reads, size_t reads_per_stream, size_t stream_count)
  {
    std::vector<ReadsSentToStream> launches;
    const size_t batch_count = countBatches(number_of_reads, reads_per_stream, stream_count);
    for (size_t batch_index = 0; batch_index < batch_count; batch_index++)
    {
      for (size_t stream_index = 0; stream_index < stream_count; stream_index++)
      {
        const StreamWorkload workload = planStreamWorkload(batch_index, stream_index, number_of_reads, reads_per_stream, stream_count);
        if (workload.read_count == 0)
        {
          break;
        }
        launches.push_back({.batch_index = batch_index,
                            .stream_index = stream_index,
                            .first_read_index = workload.first_read_index,
                            .read_count = workload.read_count});
      }
    }
    return launches;
  }

  void testBatchPlanMatchesTheOriginalDriverLoop()
  {
    // A small configuration, for every read count up to a few batches.
    for (int number_of_reads = 0; number_of_reads <= 40; number_of_reads++)
    {
      CHECK(planWithBatchPlanHeader(static_cast<size_t>(number_of_reads), 4, 3) == planWithTheOriginalDriverLoop(number_of_reads, 4, 3));
    }
    // The driver's configuration (1024 reads per stream, 8 streams) around its boundaries.
    for (const int number_of_reads : {1, 4, 1023, 1024, 1025, 8191, 8192, 8193, 9000, 16384, 20000})
    {
      CHECK(planWithBatchPlanHeader(static_cast<size_t>(number_of_reads), 1024, 8) == planWithTheOriginalDriverLoop(number_of_reads, 1024, 8));
    }
  }

  // Independent of the original loop: every read is sent exactly once, in file order,
  // and no launch is empty or larger than a stream can take.
  void testBatchPlanSendsEveryReadExactlyOnce()
  {
    for (const size_t number_of_reads : {size_t{1}, size_t{7}, size_t{12}, size_t{13}, size_t{100}})
    {
      size_t next_expected_read = 0;
      bool every_launch_is_valid = true;
      for (const ReadsSentToStream &launch : planWithBatchPlanHeader(number_of_reads, 4, 3))
      {
        every_launch_is_valid = every_launch_is_valid && launch.first_read_index == next_expected_read && launch.read_count >= 1 && launch.read_count <= 4;
        next_expected_read += launch.read_count;
      }
      CHECK(every_launch_is_valid);
      CHECK(next_expected_read == number_of_reads);
    }
  }

  void testBatchPlanEdgeCases()
  {
    CHECK(countBatches(0, 1024, 8) == 0);
    CHECK(countBatches(1, 1024, 8) == 1);
    CHECK(countBatches(8192, 1024, 8) == 1);
    CHECK(countBatches(8193, 1024, 8) == 2);
    // No streams, or no room in a stream: nothing can be sent, and nothing divides by zero.
    CHECK(countBatches(5, 0, 8) == 0);
    CHECK(countBatches(5, 1024, 0) == 0);

    // 9000 reads: batch 0 is full; batch 1 has 808 reads, all on its first stream.
    CHECK(planStreamWorkload(0, 7, 9000, 1024, 8).first_read_index == 7168);
    CHECK(planStreamWorkload(0, 7, 9000, 1024, 8).read_count == 1024);
    CHECK(planStreamWorkload(1, 0, 9000, 1024, 8).first_read_index == 8192);
    CHECK(planStreamWorkload(1, 0, 9000, 1024, 8).read_count == 808);
    CHECK(planStreamWorkload(1, 1, 9000, 1024, 8).read_count == 0);

    // The plan is usable in constant expressions.
    static_assert(countBatches(9000, 1024, 8) == 2);
    static_assert(planStreamWorkload(1, 0, 9000, 1024, 8).read_count == 808);
  }

  // The largest workload of each stream, compared with the largest one found by going through every batch.
  void testLargestReadCountOfStream()
  {
    for (size_t number_of_reads = 0; number_of_reads <= 40; number_of_reads++)
    {
      std::vector<size_t> largest_read_count_seen(3, 0);
      for (const ReadsSentToStream &launch : planWithBatchPlanHeader(number_of_reads, 4, 3))
      {
        largest_read_count_seen[launch.stream_index] = std::max(largest_read_count_seen[launch.stream_index], launch.read_count);
      }
      bool every_stream_matches = true;
      for (size_t stream_index = 0; stream_index < 3; stream_index++)
      {
        every_stream_matches = every_stream_matches && largestReadCountOfStream(stream_index, number_of_reads, 4, 3) == largest_read_count_seen[stream_index];
      }
      CHECK(every_stream_matches);
    }
    // 4 reads with the driver's configuration: stream 0 needs room for 4 reads, not for 1024,
    // and the other seven streams need none.
    CHECK(largestReadCountOfStream(0, 4, 1024, 8) == 4);
    CHECK(largestReadCountOfStream(1, 4, 1024, 8) == 0);
    // 9000 reads: the first batch fills every stream, the second only adds 808 reads to stream 0.
    CHECK(largestReadCountOfStream(0, 9000, 1024, 8) == 1024);
    CHECK(largestReadCountOfStream(7, 9000, 1024, 8) == 1024);
    // 1500 reads: stream 1 gets the remaining 476.
    CHECK(largestReadCountOfStream(1, 1500, 1024, 8) == 476);
    CHECK(largestReadCountOfStream(2, 1500, 1024, 8) == 0);
  }

  // Three billion reads do not fit in an int; the plan must still be exact.
  void testBatchPlanDoesNotOverflowForHugeReadCounts()
  {
    const size_t number_of_reads = 3'000'000'000;
    const size_t batch_count = countBatches(number_of_reads, 1024, 8);
    CHECK(batch_count == 366'211);
    // 3'000'000'000 = 366'210 full batches of 8192 reads + 7'680 reads = 7 full streams + 512.
    const StreamWorkload last_workload = planStreamWorkload(batch_count - 1, 7, number_of_reads, 1024, 8);
    CHECK(last_workload.first_read_index == 2'999'999'488);
    CHECK(last_workload.read_count == 512);
  }

  void runAllTests()
  {
    testCommandLineWithTwoFileNames();
    testCommandLineQueryFormatOption();
    testCommandLineWithWrongOptions();
    testCommandLineWithWrongNumberOfFileNames();
    testCommandLineUsageNamesTheProgramAndBothFiles();

    testDataDimensionChecks();

    testDeviceBufferOffsetsBeyondTheRangeOfInt();

    const TemporaryDirectory directory_for_input_files;
    testReferenceTextReader(directory_for_input_files);
    testQueryTextReader(directory_for_input_files);
    testQueryTextReaderRejectsTooManyLines(directory_for_input_files);
    testQueryBinaryReader(directory_for_input_files);
    testQueryBinaryReaderRejectsWrongFileSizes(directory_for_input_files);

    testRearrangementOfTheDocumentedExample();
    testRearrangementWithSegmentSizeOneChangesNothing();
    testRearrangementForManyShapes();

    testBatchPlanMatchesTheOriginalDriverLoop();
    testBatchPlanSendsEveryReadExactlyOnce();
    testBatchPlanEdgeCases();
    testLargestReadCountOfStream();
    testBatchPlanDoesNotOverflowForHugeReadCounts();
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
