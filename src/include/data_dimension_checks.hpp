#ifndef DATA_DIMENSION_CHECKS_HPP
#define DATA_DIMENSION_CHECKS_HPP

// The constraints that the kernel puts on the data dimensions of a build (the macros in
// the generated data_dims.hpp). Each is a constexpr function, so that main.cpp can
// static_assert it, which stops a build with impossible dimensions, and so that the
// host unit tests can check the constraint itself. This header needs neither HIP nor
// data_dims.hpp. The arguments are signed so that a zero or negative macro value is
// answered with "false" instead of wrapping around.

// The kernel finds "every WARP_SIZE-th wave" with a bit mask (wave & (WARP_SIZE - 1)),
// which is only a remainder when WARP_SIZE is a power of two (64 on AMD, 32 on NVIDIA).
constexpr bool warpSizeIsPowerOfTwo(long long warp_size)
{
  return warp_size > 0 && (warp_size & (warp_size - 1)) == 0;
}

// The kernel processes QUERY_BATCH_SIZE query values per pass, so a query must hold at least one batch.
constexpr bool queryBatchSizeIsNoLargerThanQueryLength(long long query_length, long long query_batch_size)
{
  return query_batch_size <= query_length;
}

// The kernel has no code for a partial query batch at the end of a query.
constexpr bool queryLengthIsWholeNumberOfQueryBatches(long long query_length, long long query_batch_size)
{
  return query_batch_size > 0 && query_length % query_batch_size == 0;
}

// The kernel loads the query values of a batch one warp (WARP_SIZE values) at a time.
// With a batch size that is not a whole number of warps, the last load of a batch
// would reach past the end of the batch, and for the last batch of the last read
// past the end of the query buffer, which holds the queries and nothing after them.
constexpr bool queryBatchSizeIsWholeNumberOfWarps(long long query_batch_size, long long warp_size)
{
  return warp_size > 0 && query_batch_size > 0 && query_batch_size % warp_size == 0;
}

// A reference tile is SEGMENT_SIZE values for each of the WARP_SIZE threads (REF_TILE_SIZE).
// The reference must hold at least one tile (REF_TILE_COUNT >= 1).
constexpr bool referenceHoldsAtLeastOneTile(long long reference_length, long long segment_size, long long warp_size)
{
  const long long tile_size = segment_size * warp_size;
  return tile_size > 0 && reference_length >= tile_size;
}

// The kernel has no code for a partial tile at the end of the reference.
constexpr bool referenceLengthIsWholeNumberOfTiles(long long reference_length, long long segment_size, long long warp_size)
{
  const long long tile_size = segment_size * warp_size;
  return tile_size > 0 && reference_length % tile_size == 0;
}

#endif // DATA_DIMENSION_CHECKS_HPP
