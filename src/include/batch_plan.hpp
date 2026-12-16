#ifndef BATCH_PLAN_HPP
#define BATCH_PLAN_HPP

// Which reads go to which GPU stream in which batch. This header needs neither HIP nor
// the data_dims.hpp macros, so the arithmetic can be unit tested on any machine.
//
// The driver sends the reads to the GPU in their file order. One kernel launch on one
// stream takes up to reads_per_stream reads (one GPU block per read). A batch is one
// launch on each of the stream_count streams, so it takes up to
// reads_per_stream * stream_count reads. Streams are filled in order, so only the last
// used stream of the last batch can hold fewer than reads_per_stream reads, and the
// streams after it get none.
//
// Everything is computed in size_t: these numbers are multiplied by the query and
// reference lengths to give buffer offsets, which do not fit in an int for large inputs.

#include <algorithm>
#include <cstddef>

// The reads that one stream handles in one batch.
struct StreamWorkload
{
  // Position of this workload's first read among all reads (0 for the first read in the file).
  size_t first_read_index;
  // 0 when no reads are left for this stream in this batch.
  size_t read_count;
};

// The number of batches needed for all reads; the last one may be partly filled.
constexpr size_t countBatches(size_t number_of_reads, size_t reads_per_stream, size_t stream_count)
{
  const size_t reads_per_batch = reads_per_stream * stream_count;
  // Without streams or without reads per stream, no read can ever be sent.
  if (reads_per_batch == 0)
  {
    return 0;
  }
  // Division rounding up.
  return (number_of_reads + reads_per_batch - 1) / reads_per_batch;
}

constexpr StreamWorkload planStreamWorkload(size_t batch_index, size_t stream_index,
                                            size_t number_of_reads, size_t reads_per_stream, size_t stream_count)
{
  const size_t first_read_index = (batch_index * stream_count + stream_index) * reads_per_stream;
  // All reads were already given to earlier streams.
  if (first_read_index >= number_of_reads)
  {
    return {.first_read_index = number_of_reads, .read_count = 0};
  }
  return {.first_read_index = first_read_index,
          .read_count = std::min(reads_per_stream, number_of_reads - first_read_index)};
}

// The most reads that a stream handles in any one batch, which is what a per-read
// device buffer of that stream needs room for. Every stream is at its fullest in the
// first batch; a stream that gets nothing there never gets anything, and the answer is 0.
constexpr size_t largestReadCountOfStream(size_t stream_index, size_t number_of_reads, size_t reads_per_stream, size_t stream_count)
{
  return planStreamWorkload(0, stream_index, number_of_reads, reads_per_stream, stream_count).read_count;
}

#endif // BATCH_PLAN_HPP
