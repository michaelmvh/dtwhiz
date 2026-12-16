// The DTW kernel: the code that runs on the GPU. DTW.hpp launches it, and the CPU
// emulation tests (cpu_emulation/) compile this same file against stand-in HIP headers.
//
// How the kernel works
// --------------------
// One block computes the DTW distance between one read (a query of QUERY_LEN values) and
// the reference (REF_LEN values). A block is exactly one warp of WARP_SIZE threads.
//
// The DTW matrix has one row per query value and one column per reference value. It is
// computed as a grid of rectangles: the reference is cut into REF_TILE_COUNT tiles of
// REF_TILE_SIZE columns, the query into QUERY_BATCH_COUNT batches of QUERY_BATCH_SIZE
// rows. The rectangles are computed one after another: query batch by query batch from
// the top, and within a batch tile by tile from the left.
//
// Inside a rectangle, thread t owns SEGMENT_SIZE neighbouring columns (columns
// t * SEGMENT_SIZE onwards of the tile) and keeps the newest cost of each of them in its
// registers penalty_here[]. Time is counted in waves, 1 to NUM_WAVES. On wave w, thread t
// computes row w - t - 1 of the rectangle, if there is such a row: thread t works on
// waves t + 1 to t + QUERY_BATCH_SIZE, and the last thread finishes row r on wave
// r + WARP_SIZE. The cells computed on one wave therefore lie on an anti-diagonal, and
// whatever a thread's first cell needs was computed on an earlier wave:
//   above     the thread's own penalty_here[0], from its previous wave;
//   left      the last cell thread t - 1 computed on the previous wave, which is in the
//             same row. It is handed up with __shfl_up after every wave (penalty_left);
//   diagonal  what penalty_left was one wave earlier (penalty_diag).
// The remaining cells of a segment only need the thread's own registers.
//
// Query values travel the same way. Each wave, every thread hands the query value it
// just used to thread t + 1 (query_val, __shfl_up), and thread 0 takes a new one from
// new_query_val. That is a buffer of the next WARP_SIZE query values, one per thread:
// loaded with a single coalesced read every WARP_SIZE waves, and moved down one thread
// per wave with __shfl_down so that thread 0 always holds the next value.
//
// The reference is stored rearranged (see reference_rearrangement.hpp): value i of
// thread t's segment in tile k is at ref[k * REF_TILE_SIZE + t + i * WARP_SIZE], so the
// warp loads a tile with SEGMENT_SIZE coalesced reads.
//
// What crosses the borders between rectangles:
//   * To the tile on the right: its thread 0 needs, as "left", the last column of this
//     tile. That column belongs to the last thread, which produces one row of it per
//     wave. It is saved in penalty_last_col, a __shared__ array with one entry per row
//     of the batch. The values ride down the warp in last_col_penalty_shuffled
//     (__shfl_down every wave), so that once every WARP_SIZE waves all threads together
//     store WARP_SIZE consecutive rows with one coalesced write.
//   * To the query batch below: the last row of every tile is written to device_last_row
//     (global memory, REF_LEN values per read, in the same rearranged order as the
//     reference) and loaded into penalty_here at the start of the same tile in the next
//     batch, where it serves as the row "above".
//   * The corner between four rectangles: the diagonal of thread 0's first cell, in a
//     tile that is not the first and a batch that is not the first, is the bottom-right
//     cell of the rectangle above and to the left. By then that tile has overwritten its
//     part of device_last_row. So when a tile loads its row "above", the last thread
//     holds that corner value for the tile to the right, and hands it to thread 0 with
//     one __shfl_down across the whole warp (corner_diagonal_for_next_tile).
//
// The result is the bottom-right cell of the whole matrix: the last thread's
// penalty_here[SEGMENT_SIZE - 1] after the last rectangle. It is written to dist[read_index].
#ifndef DTW_KERNEL_HPP
#define DTW_KERNEL_HPP

#include <hip/hip_runtime.h>

#include "common.hpp"
#include "datatypes.hpp"
#include "data_dims.hpp"
#include "data_dimension_checks.hpp"
#include "device_buffer_layout.hpp"

namespace FullDTW
{
  // Two properties of the data dimensions that the code below relies on directly.
  // (main.cpp checks these and the other dimensions with messages for the user.)
  // "Every WARP_SIZE-th wave" is found with the bit mask WARP_SIZE_MINUS_ONE:
  static_assert(warpSizeIsPowerOfTwo(WARP_SIZE), "WARP_SIZE must be a power of two");
  // The kernel loads query values, and stores the last column of a tile, WARP_SIZE rows
  // at a time, and has no code for a query batch that ends in a partial group:
  static_assert(queryBatchSizeIsWholeNumberOfWarps(QUERY_BATCH_SIZE, WARP_SIZE),
                "QUERY_BATCH_SIZE must be a multiple of WARP_SIZE");

  // The accumulated cost of one cell of the DTW matrix:
  //   (reference_value - query_value)^2 + the cheapest of the cells it can be reached from.
  // Those are the cell to the left (same query value, previous reference value), the cell
  // above (previous query value, same reference value) and the cell on the diagonal.
  // With NO_REF_DEL the step from the left is forbidden. That step advances along the
  // reference without using up a query value, which this code calls a reference deletion.
  //
  // The rounding is part of the kernel's contract and must not change: the squared
  // difference is rounded to a float first, and the sum is rounded second (two fused
  // multiply-adds, the first adding 0 and the second multiplying by 1). The emulator's
  // reference DTW and the tolerance of the Python test harness assume exactly this.
  template <typename val_t>
  __device__ __forceinline__ val_t
  cost_of_matrix_cell(const val_t &query_value, const val_t &reference_value,
                      // cost_left is not read when NO_REF_DEL is defined
                      [[maybe_unused]] const val_t &cost_left, const val_t &cost_above, const val_t &cost_diagonal)
  {
    const val_t difference = reference_value - query_value;
    const val_t squared_difference = __fmaf_rn(difference, difference, 0.0f);
#ifndef NO_REF_DEL
    const val_t cheapest_predecessor = min(cost_left, min(cost_above, cost_diagonal));
#else
    const val_t cheapest_predecessor = min(cost_above, cost_diagonal);
#endif
    return __fmaf_rn(squared_difference, 1.0f, cheapest_predecessor);
  }

#ifdef HIP_DEBUG
  // HIP_DEBUG builds only. Stores one cell of a read's DTW matrix for the host to write to
  // a file: the cell's cost and the three costs it was computed from, as the float4
  // (cost, left, above, diagonal). debug_matrix_of_this_read points to this read's
  // REF_LEN * QUERY_LEN cells, stored row after row; a row is a query index and a column
  // is a reference index. Neither is ever negative; the cell index is computed in size_t
  // because a matrix can have more cells than an int can count.
  template <typename val_t>
  __device__ __forceinline__ void
  record_matrix_cell_for_debugging(float4 *debug_matrix_of_this_read, int row, int column,
                                   const val_t &cost, const val_t &cost_left, const val_t &cost_above, const val_t &cost_diagonal)
  {
    debug_matrix_of_this_read[indexOfMatrixCell(static_cast<std::size_t>(row), static_cast<std::size_t>(column), REF_LEN)] = make_float4(cost, cost_left, cost_above, cost_diagonal);
  }
#endif

  // Compute SEGMENT_SIZE cells of the DTW matrix
  // Computes a SEGMENT_SIZE portion of a row, for which the query value is query_val
  // and the reference values are ref[]. To compute this, it is given
  // the penalty_left and penalty_diag for the first cell, and then the penalty_here values
  // of the previous row, used to compute the remaining cells.
  // [penalty_diag] [penalties]
  // [penalty_left] [penalties to compute]
  // It uses temporary buffers in order to do an inline replacement of the penalty_here array.
  template <typename val_t>
  __device__ __forceinline__ void
  compute_segment(val_t &query_val,
                  // penalty_left is not read when NO_REF_DEL is defined
                  val_t (&ref)[SEGMENT_SIZE], [[maybe_unused]] val_t &penalty_left,
                  val_t (&penalty_here)[SEGMENT_SIZE], val_t &penalty_diag,
                  // query_batch is only read when HIP_DEBUG is defined
                  val_t (&penalty_temp)[2], [[maybe_unused]] int query_batch
#ifdef HIP_DEBUG
                  ,
                  int wave, int thread_id, int ref_tile, float4 *debug_matrix_of_this_read
#endif
  )
  {
    penalty_temp[0] = penalty_here[0];

#ifdef HIP_DEBUG
    // Where this segment lies in the read's matrix: the row (query index) this thread
    // computes on this wave, and the column (reference index) of its first cell.
    const int row = query_batch * QUERY_BATCH_SIZE + wave - thread_id - 1;
    const int first_column = ref_tile * REF_TILE_SIZE + thread_id * SEGMENT_SIZE;
    // The cost of the cell above the one being computed, saved before it is overwritten
    val_t penalty_top = penalty_here[0];
#endif
    // The very first cell in this segment uses penalty_left and penalty_diag, and then the first value
    // of penalty_here (representing the penalty of the cell directly above this one)
    penalty_here[0] = cost_of_matrix_cell(query_val, ref[0], penalty_left,
                                          penalty_here[0], penalty_diag);
#ifdef HIP_DEBUG
    record_matrix_cell_for_debugging(debug_matrix_of_this_read, row, first_column, penalty_here[0], penalty_left, penalty_top, penalty_diag);
#endif

#if ((SEGMENT_SIZE % 2) == 0)
    for (int i = 1; i < SEGMENT_SIZE - 2; i += 2)
    {
#else
    for (int i = 1; i < SEGMENT_SIZE - 1; i += 2)
    {
#endif
      // Updates the new penalty_here values for indices i and i+1
      penalty_temp[1] = penalty_here[i];
#ifdef HIP_DEBUG
      penalty_top = penalty_here[i];
#endif
      penalty_here[i] =
          cost_of_matrix_cell(query_val, ref[i], penalty_here[i - 1],
                              penalty_here[i], penalty_temp[0]);
#ifdef HIP_DEBUG
      record_matrix_cell_for_debugging(debug_matrix_of_this_read, row, first_column + i, penalty_here[i], penalty_here[i - 1], penalty_top, penalty_temp[0]);
#endif

      penalty_temp[0] = penalty_here[i + 1];
#ifdef HIP_DEBUG
      penalty_top = penalty_here[i + 1];
#endif
      penalty_here[i + 1] =
          cost_of_matrix_cell(query_val, ref[i + 1], penalty_here[i],
                              penalty_here[i + 1], penalty_temp[1]);
#ifdef HIP_DEBUG
      record_matrix_cell_for_debugging(debug_matrix_of_this_read, row, first_column + i + 1, penalty_here[i + 1], penalty_here[i], penalty_top, penalty_temp[1]);
#endif
    }
#if ((SEGMENT_SIZE > 1) && ((SEGMENT_SIZE % 2) == 0))
#ifdef HIP_DEBUG
    penalty_top = penalty_here[SEGMENT_SIZE - 1];
#endif
    penalty_here[SEGMENT_SIZE - 1] =
        cost_of_matrix_cell(query_val, ref[SEGMENT_SIZE - 1], penalty_here[SEGMENT_SIZE - 2],
                            penalty_here[SEGMENT_SIZE - 1], penalty_temp[0]);
#ifdef HIP_DEBUG
    record_matrix_cell_for_debugging(debug_matrix_of_this_read, row, first_column + SEGMENT_SIZE - 1, penalty_here[SEGMENT_SIZE - 1], penalty_here[SEGMENT_SIZE - 2], penalty_top, penalty_temp[0]);
#endif
#endif
  }

  template <typename val_t>
  __global__ void DTW(val_t *ref, val_t *query, val_t *dist,
                      val_t *device_last_row
#ifdef HIP_DEBUG
                      ,
                      float4 *debug_data
#endif
  )
  {
    // One block per read, and one warp per block.
    const auto read_index = static_cast<std::size_t>(blockIdx.x);
    const int thread_id = static_cast<int>(threadIdx.x);

    // This read's part of each buffer that holds something for every read. The offsets
    // are computed once, in size_t (see device_buffer_layout.hpp). All later indices are
    // relative to these pointers and smaller than QUERY_LEN + WARP_SIZE or REF_LEN, so
    // they fit an int.
    const val_t *const query_of_this_read = query + indexOfFirstValueOfRead(read_index, QUERY_LEN);
    // Not used when there is a single query batch and a single reference tile
    [[maybe_unused]] val_t *const last_row_of_this_read = device_last_row + indexOfFirstValueOfRead(read_index, REF_LEN);
#ifdef HIP_DEBUG
    float4 *const debug_matrix_of_this_read = debug_data + indexOfFirstValueOfRead(read_index, matrixCellCountOfOneRead(REF_LEN, QUERY_LEN));
#endif

    // Penalties
    val_t penalty_temp[2];
    val_t penalty_here[SEGMENT_SIZE];
    val_t ref_segment[SEGMENT_SIZE];

#if REF_TILE_COUNT > 1
    // used to store last col of matrix (when reference is broken up into batches)
    __shared__ val_t penalty_last_col[QUERY_BATCH_SIZE];
    // Initialized only so that the first shuffles below do not read an indeterminate value.
    // No result depends on it: a value is stored into penalty_last_col from wave
    // TWICE_WARP_SIZE_MINUS_ONE on, and by then every thread holds a real penalty
    // that was shuffled down from the last thread.
    val_t last_col_penalty_shuffled = INFINITY;
    // Only meaningful on thread 0, in query batches after the first: the bottom-right cell
    // of the rectangle above the tile that was started last. That is the diagonal of the
    // first cell of the tile to its right (see "The corner" at the top of this file).
    // Initialized only so that no indeterminate value is ever copied; in the first query
    // batch it is not used.
    val_t corner_diagonal_for_next_tile = INFINITY;
#endif

#pragma unroll
    for (int query_batch = 0; query_batch < QUERY_BATCH_COUNT; query_batch++)
    {
      // ~~~~ The first reference tile ~~~~

      // This tile's reference values
#pragma unroll
      for (int i = 0; i < SEGMENT_SIZE; i++)
      {
        // The reference has been rearranged in ref for memory access optimizations
        // (Hence the striding by 'WARP_SIZE')
        ref_segment[i] = ref[thread_id + i * WARP_SIZE];
      }

      // The row above this rectangle, and with it the diagonal of each thread's first cell
      val_t penalty_diag = INFINITY;
      if (query_batch == 0)
      {
        for (int i = 0; i < SEGMENT_SIZE; i++)
        {
          penalty_here[i] = INFINITY;
        }
      }
      else
      {
#if QUERY_BATCH_COUNT > 1
#pragma unroll
        for (int i = 0; i < SEGMENT_SIZE; i++)
        {
          penalty_here[i] =
              last_row_of_this_read[thread_id + i * WARP_SIZE];
        }
        penalty_diag = __shfl_up(penalty_here[SEGMENT_SIZE - 1], 1);
#if REF_TILE_COUNT > 1
        // penalty_here is now the last row of the rectangle above this one. The last thread's
        // last value is the diagonal of the first cell of the next tile, which thread 0
        // computes. It has to be handed over now, because this tile overwrites its part of
        // device_last_row before the next tile starts. A shuffle down by WARP_SIZE - 1 gives
        // thread 0 the last thread's value; every other thread keeps its own, unused.
        corner_diagonal_for_next_tile = __shfl_down(penalty_here[SEGMENT_SIZE - 1], WARP_SIZE_MINUS_ONE);
#endif
#endif
      }
      if (thread_id == 0)
      {
        if (query_batch == 0)
        {
          // For the very first cell in the matrix, there is no penalty coming from the diagonal
          penalty_diag = 0.0f;
        }
        else
        {
          penalty_diag = INFINITY;
        }
      }

      // The first WARP_SIZE query values of the batch, one per thread
      val_t query_val = INFINITY;
      val_t new_query_val =
          query_of_this_read[(query_batch * QUERY_BATCH_SIZE) + thread_id];
      if (thread_id == 0)
      {
        // thread 0 will be using new_query_val right away (other threads will join in later waves)
        query_val = new_query_val;
      }
      new_query_val = __shfl_down(new_query_val, 1);

      // The cell to the left of each thread's first cell
      val_t penalty_left = INFINITY;

      // Fill in the matrix in wavefront parallel manner
      for (int wave = 1; wave <= NUM_WAVES; wave++)
      {
        // If thead_id is between (wave-QUERY_BATCH_SIZE) and (wave-1), it participates in this wave
        if (((wave - QUERY_BATCH_SIZE) <= thread_id) && (thread_id <= (wave - 1)))
        {
          compute_segment<val_t>(query_val, ref_segment,
                                 penalty_left, penalty_here, penalty_diag,
                                 penalty_temp, query_batch
#ifdef HIP_DEBUG
                                 ,
                                 wave, thread_id, 0, debug_matrix_of_this_read
#endif
          );
          penalty_diag = penalty_left;
        }

        // ~~~~ Update variables for next wave ~~~~

        // Every WARP_SIZE waves thread 0 has used up the WARP_SIZE query values that were
        // loaded into new_query_val (one per thread), so the next WARP_SIZE values of this
        // batch are loaded: thread t gets the value of row wave + t, and thread 0 uses row
        // `wave` on the next wave.
        // Special case: on wave QUERY_BATCH_SIZE the batch has no row left, so nothing is
        // loaded. A load here would fetch the WARP_SIZE values after the batch: the next
        // batch, the next read or, for the last read, memory past the end of the query
        // buffer. new_query_val then keeps stale values. They reach thread 0 only after its
        // last row, and a thread never uses a query value for a row that does not exist.
        if (((wave & WARP_SIZE_MINUS_ONE) == 0) && (wave < QUERY_BATCH_SIZE))
        {
          new_query_val = query_of_this_read[(query_batch * QUERY_BATCH_SIZE) + wave + thread_id];
        }

        // Pass next query_value to each thread
        query_val = __shfl_up(query_val, 1);
        if (thread_id == 0)
        {
          query_val = new_query_val;
        }
        new_query_val = __shfl_down(new_query_val, 1);

        // Transfer border cell info
        penalty_left = __shfl_up(penalty_here[SEGMENT_SIZE - 1], 1);
        if (thread_id == 0)
        {
          // There is no column to the left of the first tile
          penalty_left = INFINITY;
        }

#if REF_TILE_COUNT > 1
        // Save this tile's last column for the tile to the right. The last thread computes
        // one row of that column per wave: row wave - WARP_SIZE on wave `wave`. Instead of
        // that one thread storing one value every wave, the values travel down the warp,
        // one thread per wave: every thread takes the value of the thread above it, and
        // the last thread puts in the value it has just computed. After wave w, thread t
        // therefore holds the last column's value of row w - (2 * WARP_SIZE - 1) + t.
        last_col_penalty_shuffled = __shfl_down(last_col_penalty_shuffled, 1);
        if (thread_id == WARP_SIZE_MINUS_ONE)
        {
          last_col_penalty_shuffled = penalty_here[SEGMENT_SIZE - 1];
        }

        // Every WARP_SIZE waves, starting with wave 2 * WARP_SIZE - 1, the warp so holds
        // WARP_SIZE consecutive rows that are not stored yet (rows w - (2 * WARP_SIZE - 1)
        // onwards) and stores them with one coalesced write. The last wave, NUM_WAVES =
        // QUERY_BATCH_SIZE + WARP_SIZE - 1, is such a wave and stores the last WARP_SIZE rows,
        // because QUERY_BATCH_SIZE is a multiple of WARP_SIZE (static_assert above).
        if ((wave >= TWICE_WARP_SIZE_MINUS_ONE) && ((wave & WARP_SIZE_MINUS_ONE) == WARP_SIZE_MINUS_ONE))
        {
          penalty_last_col[(wave - TWICE_WARP_SIZE_MINUS_ONE) + thread_id] = last_col_penalty_shuffled;
        }
#endif
      }

      // Save this rectangle's last row for the query batch below
#if QUERY_BATCH_COUNT > 1
      for (int i = 0; i < SEGMENT_SIZE; i++)
      {
        last_row_of_this_read[thread_id + i * WARP_SIZE] =
            penalty_here[i];
      }
#endif

#if REF_TILE_COUNT > 1
      // ~~~~ The reference tiles between the first and the last ~~~~
      for (int ref_tile = 1; ref_tile < (REF_TILE_COUNT - 1); ref_tile++)
      {
        // This tile's reference values
        for (int i = 0; i < SEGMENT_SIZE; i++)
        {
          ref_segment[i] = ref[ref_tile * REF_TILE_SIZE + thread_id + i * WARP_SIZE];
        }

        // The row above this rectangle, and with it the diagonal of each thread's first cell
        penalty_diag = INFINITY;
        if (query_batch == 0)
        {
          for (int i = 0; i < SEGMENT_SIZE; i++)
          {
            penalty_here[i] = INFINITY;
          }
        }
        else
        {
          for (int i = 0; i < SEGMENT_SIZE; i++)
          {
            penalty_here[i] =
                last_row_of_this_read[ref_tile * REF_TILE_SIZE +
                                      thread_id + i * WARP_SIZE];
          }
          penalty_diag = __shfl_up(penalty_here[SEGMENT_SIZE - 1], 1);
          // Thread 0's diagonal comes from the previous tile: the corner value that tile
          // handed over when it loaded its own row above.
          if (thread_id == 0)
          {
            penalty_diag = corner_diagonal_for_next_tile;
          }
          // Now hand this tile's corner value to thread 0 for the next tile, as the first
          // tile does. Thread 0 has just used the old value, so it may be replaced.
          corner_diagonal_for_next_tile = __shfl_down(penalty_here[SEGMENT_SIZE - 1], WARP_SIZE_MINUS_ONE);
        }

        // The first WARP_SIZE query values of the batch, one per thread
        query_val = INFINITY;
        new_query_val = query_of_this_read[(query_batch * QUERY_BATCH_SIZE) + thread_id];
        if (thread_id == 0)
        {
          query_val = new_query_val;
        }
        new_query_val = __shfl_down(new_query_val, 1);

        // The cell to the left of each thread's first cell
        penalty_left = INFINITY;
        if (thread_id == 0)
        {
          // Row 0 of the last column of the tile to the left
          penalty_left = penalty_last_col[0];
        }

        // Calculate full matrix in wavefront parallel manner, multiple cells per thread
        for (int wave = 1; wave <= NUM_WAVES; wave++)
        {
          if (((wave - QUERY_BATCH_SIZE) <= thread_id) && (thread_id <= (wave - 1)))
          {
            compute_segment<val_t>(
                query_val, ref_segment, penalty_left,
                penalty_here, penalty_diag, penalty_temp, query_batch
#ifdef HIP_DEBUG
                ,
                wave, thread_id, ref_tile, debug_matrix_of_this_read
#endif
            );
            penalty_diag = penalty_left;
          }

          // ~~~~ Update variables for next wave ~~~~

          // Load the next WARP_SIZE query values of this batch, if it has any left
          // (explained at the same place in the first tile's loop above).
          if (((wave & WARP_SIZE_MINUS_ONE) == 0) && (wave < QUERY_BATCH_SIZE))
          {
            new_query_val = query_of_this_read[(query_batch * QUERY_BATCH_SIZE) + wave + thread_id];
          }

          // Pass next query_value to each thread
          query_val = __shfl_up(query_val, 1);
          if (thread_id == 0)
          {
            query_val = new_query_val;
          }
          new_query_val = __shfl_down(new_query_val, 1);

          // Transfer border cell info
          penalty_left = __shfl_up(penalty_here[SEGMENT_SIZE - 1], 1);
          // Thread 0's left neighbour is the last column of the tile to the left. The row
          // thread 0 computes on the next wave is row `wave`, and penalty_last_col has
          // one entry per row.
          // Special case: on wave QUERY_BATCH_SIZE and later there is no such row (thread 0
          // has finished the batch), so nothing is read. Thread 0's penalty_left then keeps
          // what the shuffle left in it, and is not used again in this tile.
          if (thread_id == 0 && wave < QUERY_BATCH_SIZE)
          {
            penalty_left = penalty_last_col[wave];
          }

          // Save this tile's last column for the tile to the right: the values travel down
          // the warp and are stored WARP_SIZE rows at a time (explained at the same place
          // in the first tile's loop above).
          // Special case: this tile also still reads penalty_last_col, which holds the last
          // column of the tile to its left. The two do not collide: thread 0 reads row
          // `wave` just above, and the rows stored here end at row wave - WARP_SIZE.
          last_col_penalty_shuffled = __shfl_down(last_col_penalty_shuffled, 1);
          if (thread_id == WARP_SIZE_MINUS_ONE)
          {
            last_col_penalty_shuffled = penalty_here[SEGMENT_SIZE - 1];
          }
          if ((wave >= TWICE_WARP_SIZE_MINUS_ONE) && ((wave & WARP_SIZE_MINUS_ONE) == WARP_SIZE_MINUS_ONE))
          {
            penalty_last_col[(wave - TWICE_WARP_SIZE_MINUS_ONE) + thread_id] = last_col_penalty_shuffled;
          }
        }

        // Save this rectangle's last row for the query batch below
#if QUERY_BATCH_COUNT > 1
        for (int i = 0; i < SEGMENT_SIZE; i++)
        {
          last_row_of_this_read[ref_tile * REF_TILE_SIZE +
                                thread_id + i * WARP_SIZE] = penalty_here[i];
        }
#endif
      }

      // ~~~~ The last reference tile ~~~~

      // This tile's reference values
      for (int i = 0; i < SEGMENT_SIZE; i++)
      {
        ref_segment[i] =
            ref[(REF_TILE_COUNT - 1) * REF_TILE_SIZE + thread_id + i * WARP_SIZE];
      }

      // The row above this rectangle, and with it the diagonal of each thread's first cell
      penalty_diag = INFINITY;
      if (query_batch == 0)
      {
        for (int i = 0; i < SEGMENT_SIZE; i++)
        {
          penalty_here[i] = INFINITY;
        }
      }
      else
      {
        for (int i = 0; i < SEGMENT_SIZE; i++)
        {
          penalty_here[i] =
              last_row_of_this_read[(REF_TILE_COUNT - 1) * REF_TILE_SIZE +
                                    thread_id + i * WARP_SIZE];
        }
        penalty_diag = __shfl_up(penalty_here[SEGMENT_SIZE - 1], 1);
        // Thread 0's diagonal comes from the previous tile: the corner value that tile
        // handed over when it loaded its own row above.
        if (thread_id == 0)
        {
          penalty_diag = corner_diagonal_for_next_tile;
        }
      }

      // The first WARP_SIZE query values of the batch, one per thread
      query_val = INFINITY;
      new_query_val =
          query_of_this_read[(query_batch * QUERY_BATCH_SIZE) + thread_id];
      if (thread_id == 0)
      {
        query_val = new_query_val;
      }
      new_query_val = __shfl_down(new_query_val, 1);

      // The cell to the left of each thread's first cell
      penalty_left = INFINITY;
      if (thread_id == 0)
      {
        // Row 0 of the last column of the tile to the left
        penalty_left = penalty_last_col[0];
      }

      // Calculate full matrix in wavefront parallel manner, multiple cells per thread
      for (int wave = 1; wave <= NUM_WAVES; wave++)
      {
        // If thread 'thread_id' is participating in this wave, compute it's segment
        if (((wave - QUERY_BATCH_SIZE) <= thread_id) && (thread_id <= (wave - 1)))
        {
          compute_segment<val_t>(
              query_val, ref_segment, penalty_left,
              penalty_here, penalty_diag, penalty_temp, query_batch
#ifdef HIP_DEBUG
              ,
              wave, thread_id, (REF_TILE_COUNT - 1), debug_matrix_of_this_read
#endif
          );
          // only update penalty_diag if you actually participated in the wave
          penalty_diag = penalty_left;
        }

        // ~~~~ Update variables for next wave ~~~~

        // Load the next WARP_SIZE query values of this batch, if it has any left
        // (explained at the same place in the first tile's loop above).
        if (((wave & WARP_SIZE_MINUS_ONE) == 0) && (wave < QUERY_BATCH_SIZE))
        {
          new_query_val = query_of_this_read[(query_batch * QUERY_BATCH_SIZE) + wave + thread_id];
        }

        // Pass next query_value to each thread
        query_val = __shfl_up(query_val, 1);
        if (thread_id == 0)
        {
          query_val = new_query_val;
        }
        new_query_val = __shfl_down(new_query_val, 1);

        // Transfer border cell info
        penalty_left = __shfl_up(penalty_here[SEGMENT_SIZE - 1], 1);
        // Thread 0's left neighbour is the last column of the tile to the left. The row
        // thread 0 computes on the next wave is row `wave`, and penalty_last_col has
        // one entry per row.
        // Special case: on wave QUERY_BATCH_SIZE and later there is no such row (thread 0
        // has finished the batch), so nothing is read. Thread 0's penalty_left then keeps
        // what the shuffle left in it, and is not used again in this tile.
        if (thread_id == 0 && wave < QUERY_BATCH_SIZE)
        {
          penalty_left = penalty_last_col[wave];
        }

        // The last tile has no tile to its right, so its last column is not saved.
      }

      // Save this rectangle's last row for the query batch below
#if QUERY_BATCH_COUNT > 1
      for (int i = 0; i < SEGMENT_SIZE; i++)
      {
        last_row_of_this_read[(REF_TILE_COUNT - 1) * REF_TILE_SIZE +
                              thread_id + i * WARP_SIZE] = penalty_here[i];
      }
#endif

#endif

    } // end of the query_batch loop

    // The result: the bottom-right cell of the whole matrix. This is the only access to dist.
    if (thread_id == WARP_SIZE_MINUS_ONE)
    {
      dist[read_index] = penalty_here[SEGMENT_SIZE - 1];
    }
  }

} // namespace FullDTW

#endif // DTW_KERNEL_HPP
