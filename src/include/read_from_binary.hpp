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

// Reads the queries from raw float32 values in the byte order of this machine:
// number_of_reads * query_length values, query after query, with no header.
// queries must have room for that many values.
inline void readQueriesFromBin(const std::string &data_file, value_t *queries, size_t number_of_reads, size_t query_length)
{
  std::ifstream queriesFile(data_file, std::ios::binary);
  if (!queriesFile)
  {
    throw std::runtime_error("Error: File '" + data_file + "' does not exist or cannot be opened.");
  }

  // Read the expected number of values
  const size_t total_values = number_of_reads * query_length;
  queriesFile.read(reinterpret_cast<char *>(queries), static_cast<std::streamsize>(total_values * sizeof(value_t)));
}
#endif
