#ifndef DEVICE_BUFFER_LAYOUT_HPP
#define DEVICE_BUFFER_LAYOUT_HPP

// Where one read's values lie in the device buffers that hold something for every read
// of a launch: the queries, the saved last rows and, in HIP_DEBUG builds, the DTW
// matrices. The kernel uses these functions for all such offsets.
//
// Everything is computed in std::size_t. The data dimensions are int macros, and a
// product such as `read_index * REF_LEN * QUERY_LEN` evaluated in int overflows for
// realistic sizes: with a 2048 x 4096 matrix, read 256 starts at cell 2^31. That is why
// these are functions with size_t parameters: the arguments are widened before anything
// is multiplied. The host unit tests check them with values beyond the range of int.
//
// This header needs neither HIP nor data_dims.hpp. The functions are constexpr, which
// also makes them callable from device code.

#include <cstddef>
#include <cstdint>

static_assert(sizeof(std::size_t) >= sizeof(std::uint64_t), "buffer offsets need 64 bits");

// In a buffer that holds `values_per_read` values for each read, read after read:
// the index of the first value of read `read_index`.
constexpr std::size_t indexOfFirstValueOfRead(std::size_t read_index, std::size_t values_per_read)
{
  return read_index * values_per_read;
}

// The number of cells of one read's DTW matrix: a row for every query value and a
// column for every reference value.
constexpr std::size_t matrixCellCountOfOneRead(std::size_t reference_length, std::size_t query_length)
{
  return reference_length * query_length;
}

// The index of a cell within one read's DTW matrix, which is stored row after row.
// The row is the query index and the column is the reference index.
constexpr std::size_t indexOfMatrixCell(std::size_t row, std::size_t column, std::size_t reference_length)
{
  return row * reference_length + column;
}

#endif // DEVICE_BUFFER_LAYOUT_HPP
