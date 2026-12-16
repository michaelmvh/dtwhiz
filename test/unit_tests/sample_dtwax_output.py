"""Samples of DTWax's standard output, for the unit tests of the output parser.

These were written out by hand from the print statements in src/main.cpp and
the TIMERSTOP macro in src/include/hpc_helpers.hpp, with the four-column
header line of the driver change on stack/05-driver-fixes. They were NOT
captured from a run on a GPU, so they show what the code says it prints.
"""

from test_utils import DataShape

NORMAL_BUILD_SHAPE = DataShape(ref_len=128, query_len=64, num_queries=3, segment_size=2)
NORMAL_BUILD_SCORES = [12.3456789, 0.0, 1234567.125]
NORMAL_BUILD_STDOUT = (
    "TIMING: 0.412 ms (malloc)\n"
    "TIMING: 1.87 ms (load_data)\n"
    "Batch count: 1 num_reads:3\n"
    "Processing batch_id: 0\n"
    "Issuing 3 reads (blocks) from base addr:0 to stream_id 0\n"
    "TIMING: 35.25 ms (concurrent_DTW_kernel_launch)\n"
    "Results:\n"
    "read_index\tQUERY_LEN\tREF_LEN\tDTW-score\n"
    "0\t64\t128\t12.3456789\n"
    "1\t64\t128\t0.0000000\n"
    "2\t64\t128\t1234567.1250000\n"
    "TIMING: 0.031 ms (print_results)\n"
    "TIMING: 0.5 ms (free)\n"
    "Execution time: 412.7 ms\n"
)

DEBUG_BUILD_SHAPE = DataShape(ref_len=64, query_len=64, num_queries=2)
DEBUG_BUILD_SCORES = [16.0, 3.0]
# The debug build also prints its dimensions and echoes its input, as lines of
# numbers that end in a space. The signals are cut short here.
DEBUG_BUILD_STDOUT = (
    "REF_LEN=64\n"
    "QUERY_LEN=64\n"
    "NUM_READS=2\n"
    "REF_TILE_SIZE=64\n"
    "(REF_LEN / REF_TILE_SIZE)=1\n"
    "SEGMENT_SIZE=1\n"
    "WARP_SIZE=64\n"
    "TIMING: 0.4 ms (malloc)\n"
    "Reference read from file:\n"
    "5 1 1 1 \n"
    "Queries read from file:\n"
    "1 1 1 1 \n"
    "0 64 64 7 \n"
    "host_ref after memory coalescing:\n"
    "5 1 1 1 \n"
    "TIMING: 1.9 ms (load_data)\n"
    "Batch count: 1 num_reads:2\n"
    "Processing batch_id: 0\n"
    "Issuing 2 reads (blocks) from base addr:0 to stream_id 0\n"
    "TIMING: 950.5 ms (concurrent_DTW_kernel_launch)\n"
    "Results:\n"
    "read_index\tQUERY_LEN\tREF_LEN\tDTW-score\n"
    "0\t64\t64\t16.0000000\n"
    "1\t64\t64\t3.0000000\n"
    "TIMING: 0.03 ms (print_results)\n"
    "Writing debug data to ./debug_output/debug_matrices_48213.bin\n"
    "TIMING: 0.6 ms (free)\n"
    "Execution time: 1503.2 ms\n"
)
