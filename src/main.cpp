/*
// Not a contribution
// Changes made by NVIDIA CORPORATION & AFFILIATES enabling <XYZ> or otherwise
documented as
// NVIDIA-proprietary are not a contribution and subject to the following terms
and conditions:
 * SPDX-FileCopyrightText: Copyright (c) <year> NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
 * SPDX-License-Identifier: LicenseRef-NvidiaProprietary
 *
 * NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
 * property and proprietary rights in and to this material, related
 * documentation and any modifications thereto. Any use, reproduction,
 * disclosure or distribution of this material and related documentation
 * without an express license agreement from NVIDIA CORPORATION or
 * its affiliates is strictly prohibited.
 # SPDX-FileCopyrightText: Copyright (c) <year> NVIDIA CORPORATION & AFFILIATES.
#All rights reserved. # SPDX-License-Identifier: LicenseRef-NvidiaProprietary
 #
 # NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
 # property and proprietary rights in and to this material, related
 # documentation and any modifications thereto. Any use, reproduction,
 # disclosure or distribution of this material and related documentation
 # without an express license agreement from NVIDIA CORPORATION or
 # its affiliates is strictly prohibited.
 */
#include <hip/hip_runtime.h>
#include <hip/hip_runtime_api.h>

#include <cassert>
#include <cstdint>
#include <iostream>
#include <cstdio>
#include <string>
#include <unistd.h>
#include <chrono>
#include <exception>
#include <vector>

#include "include/batch_plan.hpp"
#include "include/command_line.hpp"
#include "include/common.hpp"
#include "include/datatypes.hpp"
#include "include/data_dims.hpp"
#include "include/data_dimension_checks.hpp"
#include "include/DTW.hpp"
#include "include/hpc_helpers.hpp"
#include "include/reference_rearrangement.hpp"
#include "include/read_from_txt.hpp"
#include "include/read_from_binary.hpp"

using namespace FullDTW;

// A number of important parameters are defined in data_dims.hpp, we sanity check them here.
// They are all compile-time constants, so a build with impossible dimensions fails
// (build/build_DTWax_v2.sh reports it) instead of producing a binary that can only refuse to run.
// The compiler prints the offending values next to the message.
// MQ: There are other ones I should be checking here, but I haven't teased them apart yet
static_assert(queryBatchSizeIsNoLargerThanQueryLength(QUERY_LEN, QUERY_BATCH_SIZE),
              "The QUERY_BATCH_SIZE must be no larger than QUERY_LEN");
static_assert(queryLengthIsWholeNumberOfQueryBatches(QUERY_LEN, QUERY_BATCH_SIZE),
              "QUERY_LEN does not divide evenly into batches of QUERY_BATCH_SIZE");
static_assert(queryBatchSizeIsWholeNumberOfWarps(QUERY_BATCH_SIZE, WARP_SIZE),
              "QUERY_BATCH_SIZE is not a multiple of WARP_SIZE. The kernel loads query values WARP_SIZE at a time and would read past the end of the query buffer");
static_assert(referenceHoldsAtLeastOneTile(REF_LEN, SEGMENT_SIZE, WARP_SIZE),
              "REF_BATCH <= 0: REF_LEN is smaller than one tile of REF_TILE_SIZE = SEGMENT_SIZE * WARP_SIZE values. Check REF_LEN and SEGMENT_SIZE");
static_assert(referenceLengthIsWholeNumberOfTiles(REF_LEN, SEGMENT_SIZE, WARP_SIZE),
              "REF_LEN is not divisible by REF_TILE_SIZE = SEGMENT_SIZE * WARP_SIZE. Check REF_LEN, SEGMENT_SIZE, and WARP_SIZE");

hipStream_t stream_var[STREAM_NUM];

// Loads the two input files, runs the DTW kernel on every query and prints the scores.
// Returns the exit code of the program. The readers report an unusable input file by
// throwing std::runtime_error, which main catches.
static int runDTWaxOnFiles(const std::string &ref_data_file, const std::string &query_data_file, QueryFileFormat query_file_format)
{
  auto start = std::chrono::high_resolution_clock::now();

#ifdef HIP_DEBUG
  printf("REF_LEN=%0d\n", REF_LEN);
  printf("QUERY_LEN=%0d\n", QUERY_LEN);
  printf("NUM_READS=%0d\n", NUM_READS);
  printf("REF_TILE_SIZE=%0d\n", REF_TILE_SIZE);
  printf("(REF_LEN / REF_TILE_SIZE)=%0d\n", (REF_LEN / REF_TILE_SIZE));
  printf("SEGMENT_SIZE=%0d\n", SEGMENT_SIZE);
  printf("WARP_SIZE=%0d\n", WARP_SIZE);
#endif
  // Storage on host (CPU) and device (GPU)
  value_ht *host_ref;                    // Reference squiggle on CPU
  value_ht *temp_host_ref;               // Reference will be temporarily stored here, prior to memory coalescing
  value_ht *host_query;                  // Queries on CPU
  value_ht *host_dist;                   // distance results on CPU
  value_ht *device_ref;                  // One reference across all streams
  value_ht *device_query[STREAM_NUM];    // One device_query per stream
  value_ht *device_dist[STREAM_NUM];     // One device_dist (distance results) per stream
  value_ht *device_last_row[STREAM_NUM]; // Last row of sub-matrix (one per stream)
// MQ Debugging
#ifdef HIP_DEBUG
  float4 *host_debug_data; // On the host side
  float4 *d_debug_data[STREAM_NUM];
#endif

  // ~~~
  // Memory Allocations
  // ~~~
  TIMERSTART(malloc)
  // On the host:
  // MQ: value_ht or raw_t...?
  ASSERT(hipHostMalloc(&host_ref, sizeof(value_ht) * REF_LEN));
  ASSERT(hipHostMalloc(&temp_host_ref, sizeof(value_ht) * REF_LEN));
  ASSERT(hipHostMalloc(&host_query, sizeof(value_ht) * (NUM_READS * QUERY_LEN + WARP_SIZE)));
  ASSERT(hipHostMalloc(&host_dist, sizeof(value_ht) * NUM_READS));
#ifdef HIP_DEBUG
  ASSERT(hipHostMalloc(&host_debug_data, sizeof(float4) * REF_LEN * QUERY_LEN * NUM_READS));
#endif
  // On the device:
  ASSERT(hipMalloc(&device_ref, sizeof(value_ht) * REF_LEN));
  for (int stream_id = 0; stream_id < STREAM_NUM; stream_id++)
  {
    ASSERT(hipMalloc(&device_query[stream_id], (sizeof(value_ht) * (BLOCK_NUM * QUERY_LEN + WARP_SIZE))));
    ASSERT(hipMalloc(&device_dist[stream_id], (sizeof(value_ht) * BLOCK_NUM)));
    ASSERT(hipMalloc(&device_last_row[stream_id], (sizeof(value_ht) * (REF_LEN * BLOCK_NUM))));
    // Create the stream (saving into global variable 'stream_var')
    ASSERT(hipStreamCreate(&stream_var[stream_id]));
// MQ Debugging
#ifdef HIP_DEBUG
    ASSERT(hipMalloc(&d_debug_data[stream_id], REF_LEN * QUERY_LEN * BLOCK_NUM * sizeof(float4)));
#endif
  }

  TIMERSTOP(malloc)

  TIMERSTART(load_data)

  readRefFromTxt(ref_data_file, temp_host_ref, REF_LEN);
  // The format of the query file is chosen on the command line (--query-format)
  switch (query_file_format)
  {
  case QueryFileFormat::text:
    readQueriesFromTxt(query_data_file, host_query, NUM_READS, QUERY_LEN);
    break;
  case QueryFileFormat::binary:
    readQueriesFromBin(query_data_file, host_query, NUM_READS, QUERY_LEN);
    break;
  }

#ifdef HIP_DEBUG
  // Output the data to verify it was read correctly
  std::cout << "Reference read from file:" << std::endl;
  for (index_t i = 0; i < REF_LEN; i++)
  {
    std::cout << temp_host_ref[i] << " ";
  }
  std::cout << std::endl;
  std::cout << "Queries read from file:" << std::endl;
  for (index_t i = 0; i < NUM_READS; i++)
  {
    for (index_t j = 0; j < QUERY_LEN; j++)
    {
      std::cout << host_query[i * QUERY_LEN + j] << " ";
    }
    std::cout << std::endl;
  }
#endif
  // Pad the remaining WARP_SIZE elements with zeros
  // MQ: Suuuuper not sure why we do this
  for (index_t i = 0; i < WARP_SIZE; i++)
  {
    host_query[NUM_READS * QUERY_LEN + i] = 0.0f;
  }

  // Rearrange the reference values for memory coalescing on the device
  // (optimization). Each WARP_SIZE length chunk of host_ref is populated
  // with values collected by taking strides of length SEGMENT_SIZE.
  rearrangeReferenceForCoalescedReads(temp_host_ref, host_ref, REF_LEN, SEGMENT_SIZE, WARP_SIZE);
#ifdef HIP_DEBUG
  std::cout << "host_ref after memory coalescing:" << std::endl;
  for (index_t i = 0; i < REF_LEN; i++)
  {
    std::cout << host_ref[i] << " ";
  }
  std::cout << std::endl;
#endif

  // Transfer this re-arranged reference onto the GPU device.
  // This copy is synchronous on purpose: it has finished when the call returns, so
  // host_ref may be freed right below, and every kernel launched later sees the
  // whole reference no matter which stream it runs on.
  ASSERT(hipMemcpy(
      device_ref,
      &host_ref[0],
      sizeof(value_ht) * REF_LEN, hipMemcpyHostToDevice));

  // Free the host memory
  ASSERT(hipHostFree(temp_host_ref));
  ASSERT(hipHostFree(host_ref));
  TIMERSTOP(load_data)

  TIMERSTART(concurrent_DTW_kernel_launch)
  // Ask the device (GPU) to prefer shared memory over cache memory
  // Shared memory size will be increased, L1 cache size will be decreased
  // (Optimization)
  ASSERT(hipDeviceSetCacheConfig(hipFuncCachePreferShared));
  // batch_plan.hpp decides which reads go to which stream in which batch
  // (the last batch may be partially filled).
  const size_t batch_count = countBatches(NUM_READS, BLOCK_NUM, STREAM_NUM);
  std::cout << "Batch count: " << batch_count << " num_reads:" << NUM_READS
            << "\n";
  // For each batch:
  for (size_t batch_id = 0; batch_id < batch_count; batch_id += 1)
  {
    std::cout << "Processing batch_id: " << batch_id << "\n";

    // Each batch will process using streams
    // It will use up to STREAM_NUM number of streams, or
    // as many as it takes to process the remaining reads (for a partially filled batch)
    for (size_t stream_id = 0; stream_id < STREAM_NUM; stream_id += 1)
    {
      // Each stream will process up to BLOCK_NUM amount of reads
      const StreamWorkload workload = planStreamWorkload(batch_id, stream_id, NUM_READS, BLOCK_NUM, STREAM_NUM);
      // Partially filled batch: this stream and the ones after it have nothing to do
      if (workload.read_count == 0)
      {
        break;
      }
      // Position in host_query of the first value of this stream's first read
      const size_t first_query_value_index = workload.first_read_index * QUERY_LEN;
      std::cout << "Issuing " << workload.read_count
                << " reads (blocks) from base addr:"
                << first_query_value_index
                << " to stream_id " << stream_id << "\n";
      // Copy host_query to device_query
      // Move the queries from CPU to GPU
      ASSERT(hipMemcpyAsync(
          device_query[stream_id],
          &host_query[first_query_value_index],
          (sizeof(value_ht) * (QUERY_LEN * workload.read_count + WARP_SIZE)),
          hipMemcpyHostToDevice, stream_var[stream_id]));

      // Launch the kernel
      distances<value_ht, idxt>(device_ref, device_query[stream_id],
                                device_dist[stream_id], static_cast<idxt>(workload.read_count),
                                stream_var[stream_id], device_last_row[stream_id]
// MQ Debugging
#ifdef HIP_DEBUG
                                ,
                                d_debug_data[stream_id]
#endif
      );

      // Copy the distance results back to the host
      // Move device_dist to host_dist
      ASSERT(hipMemcpyAsync(
          &host_dist[workload.first_read_index],
          device_dist[stream_id], (sizeof(value_ht) * workload.read_count),
          hipMemcpyDeviceToHost, stream_var[stream_id]));

#ifdef HIP_DEBUG
      // Copy the debug data back to the host
      ASSERT(hipMemcpyAsync(
          &host_debug_data[(stream_id * BLOCK_NUM * REF_LEN * QUERY_LEN)],
          d_debug_data[stream_id],
          (sizeof(float4) * REF_LEN * QUERY_LEN * workload.read_count),
          hipMemcpyDeviceToHost,
          stream_var[stream_id]));
      // 0));
#endif
    }
  }

  // Wait on all active streams
  ASSERT(hipDeviceSynchronize());
  TIMERSTOP(concurrent_DTW_kernel_launch)
  TIMERSTART(print_results)
  // Print final output
  std::cout << "Results:\n";
  std::cout << "QUERY_LEN\t"
            << "REF_LEN\t"
            << "DTW-score\n";
  for (index_t j = 0; j < NUM_READS; j++)
  {
    printf("%ld\t%d\t%d\t%.7f\n", j, QUERY_LEN, REF_LEN, static_cast<double>(host_dist[j]));
  }
  TIMERSTOP(print_results)

#ifdef HIP_DEBUG
  // for (int j = 0; j < NUM_READS; j++)
  // {
  //   std::string filename = "./debug_output/debug_matrices_" + std::to_string(REF_LEN) + "_" + std::to_string(QUERY_LEN) + "_" + std::to_string(j) + ".bin";
  //   std::ofstream file(filename, std::ios::binary);

  //   // Write the appropriate data from host_debug_data[j * REF_LEN * QUERY_LEN] to the file
  //   int start_index = j * REF_LEN * QUERY_LEN;
  //   file.write(reinterpret_cast<char*>(&host_debug_data[start_index]), sizeof(float4) * REF_LEN * QUERY_LEN);
  //   file.close();
  // }
  std::string filename = "./debug_output/debug_matrices_" + std::to_string(getpid()) + ".bin";
  printf("Writing debug data to %s\n", filename.c_str());
  std::ofstream file(filename, std::ios::binary);

  for (int j = 0; j < NUM_READS; j++)
  {
    // Calculate the appropriate start index for each read
    int start_index = j * REF_LEN * QUERY_LEN;

    // Write the appropriate data from host_debug_data[j * REF_LEN * QUERY_LEN] to the file
    file.write(reinterpret_cast<char *>(&host_debug_data[start_index]), sizeof(float4) * REF_LEN * QUERY_LEN);
  }

  file.close();
#endif

  // Free remaining memory
  TIMERSTART(free)
  // On the host (CPU):
  ASSERT(hipHostFree(host_query));
  ASSERT(hipHostFree(host_dist));
  // On the device (GPU):
  ASSERT(hipFree(device_ref));
  for (int stream_id = 0; stream_id < STREAM_NUM; stream_id++)
  {
    ASSERT(hipFree(device_dist[stream_id]));
    ASSERT(hipFree(device_query[stream_id]));
    ASSERT(hipFree(device_last_row[stream_id]));
  }
  TIMERSTOP(free)
  auto end = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double, std::milli> duration = end - start; // Output the results
  std::cout << "Execution time: " << duration.count() << " ms" << std::endl;
  return 0;
}

int main(int argc, char **argv)
{
  // Nothing may be thrown out of main: that would end the program with an abort
  // (and a core dump) instead of a message and an exit code.
  try
  {
    // argc is 0 only if the program was started without even its own name.
    const std::string program_name = argc > 0 ? argv[0] : "main";
    const std::vector<std::string> arguments_after_program_name(argv + (argc > 0 ? 1 : 0), argv + argc);

    const CommandLineParseResult parsed_command_line = parseCommandLine(arguments_after_program_name);
    if (!parsed_command_line.arguments.has_value())
    {
      std::cerr << "Error: " << parsed_command_line.error_message << "\n"
                << commandLineUsage(program_name);
      return exit_code_for_wrong_command_line;
    }
    return runDTWaxOnFiles(parsed_command_line.arguments->reference_file,
                           parsed_command_line.arguments->query_file,
                           parsed_command_line.arguments->query_file_format);
  }
  catch (const std::exception &error)
  {
    // The readers' messages already start with "Error: " and name the file.
    fprintf(stderr, "%s\n", error.what());
    return exit_code_for_unusable_input;
  }
  catch (...)
  {
    fprintf(stderr, "Error: stopped by an exception that is not a std::exception.\n");
    return exit_code_for_unusable_input;
  }
}
