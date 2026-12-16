// The DTW kernel: the code that runs on the GPU. DTW.hpp launches it, and the CPU
// emulation tests (cpu_emulation/) compile this same file against stand-in HIP headers.
#ifndef DTW_KERNEL_HPP
#define DTW_KERNEL_HPP

#include <hip/hip_runtime.h>

#include "common.hpp"
#include "datatypes.hpp"
#include "data_dims.hpp"

namespace FullDTW
{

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
                  int wave, int thread_id, int block_id, int ref_batch, float4 *debug_data
#endif
  )
  {
    penalty_temp[0] = penalty_here[0];

// The very first cell in this segment uses penalty_left and penalty_diag, and then the first value
// of penalty_here (representing the penalty of the cell directly above this one)
#ifdef HIP_DEBUG
    int column = ref_batch * REF_TILE_SIZE + thread_id * SEGMENT_SIZE;
    int row = query_batch * QUERY_BATCH_SIZE + wave - thread_id - 1;
    val_t penalty_top = penalty_here[0];
#endif
    penalty_here[0] = cost_of_matrix_cell(query_val, ref[0], penalty_left,
                                          penalty_here[0], penalty_diag);
#ifdef HIP_DEBUG
    debug_data[(block_id * REF_LEN * QUERY_LEN) + (row * REF_LEN) + column] = make_float4(penalty_here[0], penalty_left, penalty_top, penalty_diag);
    // debug_data[(block_id * REF_LEN * QUERY_LEN) + (row * REF_LEN) + (column)] = make_float4(block_id, row, column, 5);
    // printf("[%0d,%0d,%0d]=(%.7f,%.7f,%.7f,%.7f)\n", block_id, row, column, penalty_here[0], penalty_left, penalty_top, penalty_diag);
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
      column = ref_batch * REF_TILE_SIZE + thread_id * SEGMENT_SIZE + i;
      penalty_top = penalty_here[i];
#endif
      penalty_here[i] =
          cost_of_matrix_cell(query_val, ref[i], penalty_here[i - 1],
                              penalty_here[i], penalty_temp[0]);
#ifdef HIP_DEBUG
      debug_data[(block_id * REF_LEN * QUERY_LEN) + (row * REF_LEN) + column] = make_float4(penalty_here[i], penalty_here[i - 1], penalty_top, penalty_temp[0]);
      // debug_data[(block_id * REF_LEN * QUERY_LEN) + (row * REF_LEN) + (column)] = make_float4(block_id, row, column, 5);
      // printf("[%0d,%0d,%0d]=(%.7f,%.7f,%.7f,%.7f)\n", block_id, row, column, penalty_here[i], penalty_here[i - 1], penalty_top, penalty_temp[0]);
#endif

      penalty_temp[0] = penalty_here[i + 1];
#ifdef HIP_DEBUG
      column = ref_batch * REF_TILE_SIZE + thread_id * SEGMENT_SIZE + i + 1;
      penalty_top = penalty_here[i + 1];
#endif
      penalty_here[i + 1] =
          cost_of_matrix_cell(query_val, ref[i + 1], penalty_here[i],
                              penalty_here[i + 1], penalty_temp[1]);
#ifdef HIP_DEBUG
      debug_data[(block_id * REF_LEN * QUERY_LEN) + (row * REF_LEN) + column] = make_float4(penalty_here[i + 1], penalty_here[i], penalty_top, penalty_temp[1]);
      // debug_data[(block_id * REF_LEN * QUERY_LEN) + (row * REF_LEN) + (column)] = make_float4(block_id, row, column, 5);
      // printf("[%0d,%0d,%0d]=(%.7f,%.7f,%.7f,%.7f)\n", block_id, row, column, penalty_here[i + 1], penalty_here[i], penalty_top, penalty_temp[1]);
#endif
    }
#if ((SEGMENT_SIZE > 1) && ((SEGMENT_SIZE % 2) == 0))
#ifdef HIP_DEBUG
    column = ref_batch * REF_TILE_SIZE + thread_id * SEGMENT_SIZE + SEGMENT_SIZE - 1;
    penalty_top = penalty_here[SEGMENT_SIZE - 1];
#endif
    penalty_here[SEGMENT_SIZE - 1] =
        cost_of_matrix_cell(query_val, ref[SEGMENT_SIZE - 1], penalty_here[SEGMENT_SIZE - 2],
                            penalty_here[SEGMENT_SIZE - 1], penalty_temp[0]);
#ifdef HIP_DEBUG
    debug_data[(block_id * REF_LEN * QUERY_LEN) + (row * REF_LEN) + column] = make_float4(penalty_here[SEGMENT_SIZE - 1], penalty_here[SEGMENT_SIZE - 2], penalty_top, penalty_temp[0]);
    // debug_data[(block_id * REF_LEN * QUERY_LEN) + (row * REF_LEN) + (column)] = make_float4(block_id, row, column, 5);
    // printf("[%0d,%0d,%0d]=(%.7f,%.7f,%.7f,%.7f)\n", block_id, row, column, penalty_here[SEGMENT_SIZE - 1], penalty_here[SEGMENT_SIZE - 2], penalty_top, penalty_temp[0]);
#endif
#endif
  }

  template <typename val_t>
  __global__ void DTW(val_t *ref, val_t *query, val_t *dist,
                      // device_last_row is only used when QUERY_BATCH > 1
                      [[maybe_unused]] val_t *device_last_row
#ifdef HIP_DEBUG
                      ,
                      float4 *debug_data
#endif
  )
  {
    // Indexing variables
    const int block_id = static_cast<int>(blockIdx.x);
    const int thread_id = static_cast<int>(threadIdx.x);

    // Penalties
    val_t penalty_temp[2];
    val_t penalty_here[SEGMENT_SIZE];
    val_t ref_segment[SEGMENT_SIZE];

#if REF_BATCH > 1
    // used to store last col of matrix (when reference is broken up into batches)
    __shared__ val_t penalty_last_col[QUERY_BATCH_SIZE];
    // Initialized only so that the first shuffles below do not read an indeterminate value.
    // No result depends on it: a value is stored into penalty_last_col from wave
    // TWICE_WARP_SIZE_MINUS_ONE on, and by then every thread holds a real penalty
    // that was shuffled down from the last thread.
    val_t last_col_penalty_shuffled = INFINITY;
#endif

#pragma unroll
    for (int query_batch = 0; query_batch < QUERY_BATCH; query_batch++)
    {
      // ~~~~ Initialization ~~~~
      val_t penalty_left = INFINITY;
      val_t penalty_diag = INFINITY;
      for (int i = 0; i < SEGMENT_SIZE; i++)
      {
        penalty_here[i] = INFINITY;
      }
      val_t query_val = INFINITY;
      val_t new_query_val =
          query[(block_id * QUERY_LEN) + (query_batch * QUERY_BATCH_SIZE) + thread_id];

#pragma unroll
      for (int i = 0; i < SEGMENT_SIZE; i++)
      {
        // The reference has been rearranged in ref for memory access optimizations
        // (Hence the striding by 'WARP_SIZE')
        ref_segment[i] = ref[thread_id + i * WARP_SIZE];
      }

// ~~~~ Special case initialization ~~~~
#if QUERY_BATCH > 1
      if (query_batch > 0)
      {
#pragma unroll
        for (int i = 0; i < SEGMENT_SIZE; i++)
        {
          penalty_here[i] =
              device_last_row[block_id * REF_LEN + thread_id + i * WARP_SIZE];
        }
        penalty_diag = __shfl_up(penalty_here[SEGMENT_SIZE - 1], 1);
        if (thread_id == WARP_SIZE_MINUS_ONE)
        {
          // When on query_batch > 0, we penalty_here is the last row of the submatrix above this one
          // The last element of this row will be the penalty_diag for the initial cell in the next submatrix
          // We save this value into dist for the next submatrix (we will overwrite last_row with our own values)
          dist[block_id] = penalty_here[SEGMENT_SIZE - 1];
        }
      }
#endif

      if (thread_id == 0)
      {
        // thread 0 will be using new_query_val right away (other threads will join in later waves)
        query_val = new_query_val;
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

      // Fill in the matrix in wavefront parallel manner
      new_query_val = __shfl_down(new_query_val, 1);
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
                                 wave, thread_id, block_id, 0, debug_data
#endif
          );
          penalty_diag = penalty_left;
        }

        // ~~~~ Update variables for next wave ~~~~
        query_val = __shfl_up(query_val, 1);
        // penalty_diag = penalty_left;
        penalty_left = __shfl_up(penalty_here[SEGMENT_SIZE - 1], 1);

        // ~~~~ Special case updates ~~~~
        // When wave is a multiple of WARP_SIZE (WARP_SIZE, 2*WARP_SIZE, ...)
        // we've processed through all the query values originally loaded into new_query_val
        // so we need to load the next set of query values.
        if ((wave & WARP_SIZE_MINUS_ONE) == 0)
        {
          new_query_val = query[(block_id * QUERY_LEN) + (query_batch * QUERY_BATCH_SIZE) + wave + thread_id];
        }

        if (thread_id == 0)
        {
          query_val = new_query_val;
          penalty_left = INFINITY;
        }
        new_query_val = __shfl_down(new_query_val, 1);

#if REF_BATCH > 1
        // Get the last column penalty from thread_id+1
        last_col_penalty_shuffled = __shfl_down(last_col_penalty_shuffled, 1);
        // If this is the last thread in the warp, use penalty_here[SEGMENT_SIZE - 1] instead
        if (thread_id == WARP_SIZE_MINUS_ONE)
        {
          last_col_penalty_shuffled = penalty_here[SEGMENT_SIZE - 1];
        }

        // If this wave is >= 2*warp-1, and is a multiple of WARP_SIZE_MINUS_ONE
        if ((wave >= TWICE_WARP_SIZE_MINUS_ONE) && ((wave & WARP_SIZE_MINUS_ONE) == WARP_SIZE_MINUS_ONE))
        {
          penalty_last_col[(wave - TWICE_WARP_SIZE_MINUS_ONE) + thread_id] = last_col_penalty_shuffled;
        }
        else if ((wave >= NUM_WAVES_BY_WARP_SIZE) && (thread_id == WARP_SIZE_MINUS_ONE))
        {
          penalty_last_col[wave - WARP_SIZE] = penalty_here[SEGMENT_SIZE - 1];
        }

#endif
      }

// write last row to shared memory
#if QUERY_BATCH > 1
      for (int i = 0; i < SEGMENT_SIZE; i++)
      {
        device_last_row[block_id * REF_LEN + thread_id + i * WARP_SIZE] =
            penalty_here[i];
      }
#endif

      // For all ref batches > 0, except the last one
#if REF_BATCH > 1
      for (int ref_batch = 1; ref_batch < REF_BATCH_MINUS_ONE; ref_batch++)
      {
        // Initialize penalties
        penalty_left = INFINITY;
        if (query_batch == 0)
        {
          for (int i = 0; i < SEGMENT_SIZE; i++)
          {
            penalty_here[i] = INFINITY;
          }
          penalty_diag = INFINITY;
        }
        else
        {
          for (int i = 0; i < SEGMENT_SIZE; i++)
          {
            penalty_here[i] =
                device_last_row[block_id * REF_LEN + ref_batch * REF_TILE_SIZE +
                                thread_id + i * WARP_SIZE];
          }
          penalty_diag = __shfl_up(penalty_here[SEGMENT_SIZE - 1], 1);
          // MQ: Attempt and getting the correct diag element
          if (thread_id == 0)
          {
            penalty_diag = dist[block_id];
            // MQ: INTENTIONALLY BREAKING THIS FOR PRODUCING DEBUG PLOTS
            // penalty_diag = INFINITY;
          }
          if (thread_id == WARP_SIZE_MINUS_ONE)
          {
            dist[block_id] = penalty_here[SEGMENT_SIZE - 1];
          }
        }

        // Load next WARP_SIZE query values from memory into new_query_val buffer
        query_val = INFINITY;
        new_query_val = query[(block_id * QUERY_LEN) + (query_batch * QUERY_BATCH_SIZE) + thread_id];

        // Initialize first thread's chunk
        if (thread_id == 0)
        {
          query_val = new_query_val;
          penalty_left = penalty_last_col[0];
        }
        new_query_val = __shfl_down(new_query_val, 1);
        for (int i = 0; i < SEGMENT_SIZE; i++)
        {
          ref_segment[i] = ref[ref_batch * REF_TILE_SIZE + thread_id + i * WARP_SIZE];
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
                wave, thread_id, block_id, ref_batch, debug_data
#endif
            );
            penalty_diag = penalty_left;
          }

          // new_query_val buffer is empty, reload
          // If wave is a multiple of WARP_SIZE
          // MQ: I don't know why it needs to load a new 'new_query_val' here...
          // MQ: Also, this goes beyond the length of the query...?
          if ((wave & WARP_SIZE_MINUS_ONE) == 0)
          {
            new_query_val = query[(block_id * QUERY_LEN) + wave + thread_id + (query_batch * QUERY_BATCH_SIZE)];
          }

          // Pass next query_value to each thread
          query_val = __shfl_up(query_val, 1);
          if (thread_id == 0)
          {
            query_val = new_query_val;
          }

          // MQ: I'm not sure what's happening here
          last_col_penalty_shuffled = __shfl_down(last_col_penalty_shuffled, 1);
          if (thread_id == WARP_SIZE_MINUS_ONE)
          {
            last_col_penalty_shuffled = penalty_here[RESULT_REG];
          }
          // If this wave is >= 2*warp-1, and is a multiple of WARP_SIZE_MINUS_ONE
          if ((wave >= TWICE_WARP_SIZE_MINUS_ONE) && ((wave & WARP_SIZE_MINUS_ONE) == WARP_SIZE_MINUS_ONE))
          {
            penalty_last_col[(wave - TWICE_WARP_SIZE_MINUS_ONE) + thread_id] = last_col_penalty_shuffled;
          }
          else if ((wave >= NUM_WAVES_BY_WARP_SIZE) && (thread_id == WARP_SIZE_MINUS_ONE))
          {
            // MQ: Changed from (wave - TWICE_WARP_SIZE_MINUS_ONE) to (wave - WARP_SIZE), differing from
            // the main branch, idk if still correct, but was getting out of bounds errors
            penalty_last_col[(wave - WARP_SIZE)] = penalty_here[RESULT_REG];
          }

          new_query_val = __shfl_down(new_query_val, 1);
          penalty_left = __shfl_up(penalty_here[SEGMENT_SIZE - 1], 1);
          if (thread_id == 0)
          {
            penalty_left = penalty_last_col[wave];
          }
        }

// write last row to smem
#if QUERY_BATCH > 1
        for (int i = 0; i < SEGMENT_SIZE; i++)
        {
          device_last_row[block_id * REF_LEN + ref_batch * REF_TILE_SIZE +
                          thread_id + i * WARP_SIZE] = penalty_here[i];
        }
#endif
      }

      // Last sub-matrix (ref batch) calculation for this query batch
      // Initialize penalties
      penalty_left = INFINITY;
      if (query_batch == 0)
      {
        for (int i = 0; i < SEGMENT_SIZE; i++)
        {
          penalty_here[i] = INFINITY;
        }
        penalty_diag = INFINITY;
      }
      else
      {
        for (int i = 0; i < SEGMENT_SIZE; i++)
        {
          penalty_here[i] =
              // device_last_row[block_id * REF_LEN + REF_LEN - REF_TILE_SIZE +
              //                 thread_id + i * WARP_SIZE];
              device_last_row[block_id * REF_LEN + REF_BATCH_MINUS_ONE * REF_TILE_SIZE +
                              thread_id + i * WARP_SIZE];
        }
        penalty_diag = __shfl_up(penalty_here[SEGMENT_SIZE - 1], 1);
        // MQ: Attempt at getting the correct diag element
        if (thread_id == 0)
        {
          penalty_diag = dist[block_id];
          // MQ: INTENTIONALLY BREAKING THIS FOR PRODUCING DEBUG PLOTS
          // penalty_diag = INFINITY;
        }
      }

      // Load next WARP_SIZE query values from memory into new_query_val buffer
      query_val = INFINITY;
      new_query_val =
          query[(block_id * QUERY_LEN) + (query_batch * QUERY_BATCH_SIZE) + thread_id];

      // Initialize first thread's chunk
      if (thread_id == 0)
      {
        query_val = new_query_val;
        // MQ: INTENTIONALLY BREAKING THIS FOR PRODUCING DEBUG PLOTS
        penalty_left = penalty_last_col[0];
      }
      new_query_val = __shfl_down(new_query_val, 1);
      for (int i = 0; i < SEGMENT_SIZE; i++)
      {
        ref_segment[i] =
            ref[REF_BATCH_MINUS_ONE * REF_TILE_SIZE + thread_id + i * WARP_SIZE];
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
              wave, thread_id, block_id, REF_BATCH_MINUS_ONE, debug_data
#endif
          );
          // only update penalty_diag if you actually participated in the wave
          penalty_diag = penalty_left;
        }

        // If wave is a multiple of WARP_SIZE
        // MQ: I don't know why it needs to load a new 'new_query_val' here...
        // MQ: Also, this goes beyond the length of the query...?
        if ((wave & WARP_SIZE_MINUS_ONE) == 0)
        {
          new_query_val = query[(block_id * QUERY_LEN) + wave + thread_id + (query_batch * QUERY_BATCH_SIZE)];
        }

        // Pass next query_value to each thread
        query_val = __shfl_up(query_val, 1);
        if (thread_id == 0)
        {
          query_val = new_query_val;
        }
        new_query_val = __shfl_down(new_query_val, 1);

        // Transfer border cell info
        // penalty_diag = penalty_left;
        penalty_left = __shfl_up(penalty_here[SEGMENT_SIZE - 1], 1);
        if (thread_id == 0)
        {
          penalty_left = penalty_last_col[wave];
        }
      }

      // write last row to smem
#if QUERY_BATCH > 1
      for (int i = 0; i < SEGMENT_SIZE; i++)
      {
        device_last_row[block_id * REF_LEN + REF_LEN - REF_TILE_SIZE + thread_id +
                        i * WARP_SIZE] = penalty_here[i];
      }

      // for (int i = 0; i < SEGMENT_SIZE; i++)
      // {
      //   device_last_row[block_id * REF_LEN + REF_BATCH_MINUS_ONE * REF_TILE_SIZE +
      //                   thread_id + i * WARP_SIZE] = penalty_here[i];
      // }
#endif

#endif

    } // end of the query_batch loop

    // return result
    if (thread_id == WARP_SIZE_MINUS_ONE)
    {
      dist[block_id] = penalty_here[SEGMENT_SIZE - 1];
    }
  }

} // namespace FullDTW

#endif // DTW_KERNEL_HPP
