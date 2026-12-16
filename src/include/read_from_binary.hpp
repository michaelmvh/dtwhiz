#ifndef READ_FROM_BINARY_HPP
#define READ_FROM_BINARY_HPP

// Reader for the binary query file. This header needs neither HIP nor the data_dims.hpp
// macros (the expected sizes are arguments), so the reader can be unit tested on any machine.
// Every problem with the file is reported by throwing std::runtime_error.

#include <cstdint>

#include "common.hpp"
#include "datatypes.hpp"
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <sstream>
#include <stdexcept>
#include <utility>

// Reads the queries from raw float32 values in the byte order of this machine:
// number_of_reads * query_length values, query after query, with no header.
// queries must have room for that many values.
// The file must hold exactly that many values. A shorter file would leave the last
// queries unset, and a longer one was made for other dimensions than this build's,
// so both are errors, and in both cases nothing is read.
inline void readQueriesFromBin(const std::string &data_file, value_t *queries, size_t number_of_reads, size_t query_length)
{
  // Opened positioned at its end, so that the position is the size of the file.
  std::ifstream queriesFile(data_file, std::ios::binary | std::ios::ate);
  if (!queriesFile)
  {
    throw std::runtime_error("Error: File '" + data_file + "' does not exist or cannot be opened.");
  }

  const size_t expected_byte_count = number_of_reads * query_length * sizeof(value_t);
  const std::streamoff actual_byte_count = queriesFile.tellg();
  // Special case: something that can be opened but has no size, such as a pipe.
  if (actual_byte_count < 0)
  {
    throw std::runtime_error("Error: Could not determine the size of binary query file '" + data_file + "'.");
  }
  if (std::cmp_not_equal(actual_byte_count, expected_byte_count))
  {
    const std::string too_short_or_too_long = std::cmp_less(actual_byte_count, expected_byte_count) ? "too short" : "too long";
    throw std::runtime_error("Error: Binary query file '" + data_file + "' holds " + std::to_string(actual_byte_count) +
                             " bytes, but " + std::to_string(expected_byte_count) + " bytes were expected (NUM_READS=" +
                             std::to_string(number_of_reads) + " queries of QUERY_LEN=" + std::to_string(query_length) +
                             " float32 values of " + std::to_string(sizeof(value_t)) + " bytes each). The file is " +
                             too_short_or_too_long + ". If it is a text file, pass --query-format text.");
  }

  // Read the expected number of values
  queriesFile.seekg(0);
  queriesFile.read(reinterpret_cast<char *>(queries), static_cast<std::streamsize>(expected_byte_count));
  // Special case: the size was right but the read failed part way (an I/O error).
  if (!queriesFile || std::cmp_not_equal(queriesFile.gcount(), expected_byte_count))
  {
    throw std::runtime_error("Error: Could only read " + std::to_string(queriesFile.gcount()) + " of the " +
                             std::to_string(expected_byte_count) + " bytes of binary query file '" + data_file + "'.");
  }
}
#endif
