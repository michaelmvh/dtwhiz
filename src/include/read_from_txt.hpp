#ifndef READ_FROM_TXT_HPP
#define READ_FROM_TXT_HPP

// Readers for the text input files. This header needs neither HIP nor the data_dims.hpp
// macros (the expected sizes are arguments), so the readers can be unit tested on any machine.
// Every problem with a file is reported by throwing std::runtime_error.

#include <cstdint>

#include "common.hpp"
#include "datatypes.hpp"
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <sstream>
#include <stdexcept>

// Reads the reference: the first line of the file, reference_length space separated values.
// ref must have room for reference_length values.
inline void readRefFromTxt(const std::string &data_file, value_t *ref, size_t reference_length)
{
  std::ifstream refFile(data_file);
  if (!refFile)
  {
    throw std::runtime_error("Error: File '" + data_file + "' does not exist or cannot be opened.");
  }

  std::string line;

  // Reference file should contain one line of space separated values
  if (!std::getline(refFile, line))
  {
    throw std::runtime_error("Error: Could not find reference data in file");
  }
  std::stringstream line_stream(line);
  float value;
  size_t index = 0;
  while (line_stream >> value)
  {
    if (index >= reference_length)
    {
      throw std::runtime_error("Error: Reference line contains more numbers than the expected REF_LEN=" + std::to_string(reference_length));
    }
    ref[index++] = value;
  }
  if (index != reference_length)
  {
    throw std::runtime_error("Error: Reference line contains fewer numbers than the expected REF_LEN=" + std::to_string(reference_length));
  }
}

// Reads the queries: one query per line, query_length space separated values each,
// number_of_reads lines (empty lines are skipped). Query q is stored at
// queries[q * query_length]; queries must have room for number_of_reads * query_length values.
inline void readQueriesFromTxt(const std::string &data_file, value_t *queries, size_t number_of_reads, size_t query_length)
{
  std::ifstream queriesFile(data_file);
  if (!queriesFile)
  {
    throw std::runtime_error("Error: File '" + data_file + "' does not exist or cannot be opened.");
  }

  std::string line;
  size_t query_num = 0;
  while (std::getline(queriesFile, line))
  {
    // Skip empty lines (e.g., trailing whitespace)
    if (line.empty())
    {
      continue;
    }
    // One line more than expected: stop before storing it, it would be written past the end of queries
    if (query_num >= number_of_reads)
    {
      throw std::runtime_error("Error: File '" + data_file + "' has more query lines than the expected NUM_READS=" + std::to_string(number_of_reads));
    }
    // Read each line of space separated values
    std::stringstream line_stream(line);
    float value;
    size_t index = 0;
    while (line_stream >> value)
    {
      if (index >= query_length)
      {
        throw std::runtime_error("Error: Query line has more numbers than the expected QUERY_LEN=" + std::to_string(query_length));
      }
      queries[query_num * query_length + index++] = value;
    }
    if (index != query_length)
    {
      throw std::runtime_error("Error: Query line has fewer numbers than the expected QUERY_LEN=" + std::to_string(query_length));
    }
    query_num++;
  }

  // Validate the number of query lines (more than expected was caught above, so this means fewer)
  if (query_num != number_of_reads)
  {
    throw std::runtime_error("Error: Number of query lines found in file does not match the expected NUM_READS=" + std::to_string(number_of_reads));
  }
}

#endif
