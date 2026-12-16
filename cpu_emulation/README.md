# CPU emulation tests of the DTW kernel

The DTW kernel (`src/include/DTW.cpp`) only runs on an AMD GPU. This directory
compiles the **unmodified** kernel source with an ordinary host compiler, runs
it on a small emulator of one GPU warp, and compares everything it computes
with a plain reference DTW. It needs no GPU, HIP or ROCm, so it runs on a
laptop and in GitHub Actions.

## Running it

```sh
make -C cpu_emulation -j8 check
```

That builds everything, runs the emulator's own tests, runs every kernel test
and compares the outcome with `expected_failures.txt`. It prints a summary and
exits non-zero if anything disagrees. About one minute on a 10-core laptop.

```sh
make -C cpu_emulation -j8 check SANITIZE=1   # same, with AddressSanitizer + UBSan (about five minutes)
make -C cpu_emulation -j8 check SANITIZE=1 SHAPE_SET=reduced   # fewer shapes; what the sanitizer jobs in CI run
make -C cpu_emulation -j8 check RANDOM_SCHEDULE_SEED=7   # another random thread order
make -C cpu_emulation clean
```

Requirements: GNU Make (3.81 or newer), bash, and a **C++20** compiler. Tested
with Apple clang on arm64 macOS and with g++ and clang++ on x86-64 Ubuntu
(`.github/workflows/cpu-emulation.yml`). Python is not used.

## What is in here

| Path | What it is |
| --- | --- |
| `fake_hip_include/hip/` | Stand-ins for the HIP headers the kernel includes: `__device__`, `__global__`, `__shared__`, `threadIdx`, `blockIdx`, `__shfl_up`, `__shfl_down`, `__fmaf_rn`, `min`, `max`, `float4`. |
| `emulator/warp_launch.*` | Runs a kernel as blocks of one warp each; the schedules; the shuffle exchange. |
| `emulator/logical_thread_fibers.*` | The 64 logical threads of a warp, as fibers (one runs at a time). |
| `emulator/tracked_float.*` | `TrackedFloat`: a float that knows whether it is initialised and reports every access. |
| `emulator/memory_checker.*` | Bounds, data-race and cross-block checks on device memory. |
| `harness/kernel_under_test.cpp` | The one file that includes the kernel. Compiled once per shape and build variant. |
| `harness/emulated_kernel_run.*` | The host side of a launch: device buffers, the reference rearrangement (shared with `src/main.cpp`), query padding. |
| `harness/float_bits.hpp` | Bit-for-bit comparison of two floats. |
| `harness/reference_dtw.*` | The reference: full-matrix DTW, one cell at a time. |
| `harness/test_signals.*` | The data sets. |
| `harness/test_kernel_under_test.cpp` | The test program of one compiled kernel. |
| `harness/check_results_against_expected_failures.cpp` | Compares all results with `expected_failures.txt`, strictly. |
| `harness/emulator_self_test.cpp` | Tests of the emulator itself, on tiny kernels with known faults. |
| `harness/.clang-tidy` | The one clang-tidy exemption for the tests (literal numbers). |
| `generate_data_dims.sh` | Produces a shape's `data_dims.hpp` from the template inside `build/build_DTWax_v2.sh`. |
| `expected_failures.txt` | The issues the kernel is currently known to have. |
| `Makefile` | The list of shapes and variants, and all build rules. |

## The emulation model

**Blocks and threads.** `DTW.hpp` launches the kernel as
`DTW<<<num_entries, WARP_SIZE>>>`: one block per read, and each block is exactly
one warp of 64 threads. The emulator runs the blocks one after another. For
each block it creates 64 *logical threads*, each of which calls the real kernel
function with its own `threadIdx.x`. The logical threads are fibers: each has
its own stack, but only one of them executes at any time and nothing preempts
it, so every run is exactly reproducible.

**Shuffles are the synchronisation points.** A logical thread runs alone until
it calls `__shfl_up` or `__shfl_down`. There it stops. When all 64 threads have
stopped, the emulator checks that they are all at the *same* call (same source
line, direction, lane delta and value type), and then exchanges the values the
way the GPU instruction does:

* `__shfl_up(v, d)`: thread `t` receives the `v` of thread `t - d`, or keeps its own if `t - d < 0`;
* `__shfl_down(v, d)`: thread `t` receives the `v` of thread `t + d`, or keeps its own if `t + d > 63`.

The stretch of kernel code between two shuffles is called a *step*. If the
threads are not all at the same call, or some have returned while others
wait, the emulator stops the block and reports `shuffle_mismatch`. (In the
current kernel every shuffle is outside any `if (thread_id ...)`, so this does
not happen; it is checked on every single shuffle all the same.)

**Schedules.** Within a step, the order in which the 64 threads run is chosen
by a schedule: ascending thread index, descending, or a seeded random order
that is reshuffled for every step. On a GPU the threads of a warp advance
together, so a correct kernel cannot depend on this order. Every test runs
under all three and the outputs must be identical; if they are not, the test
reports `order_dependent`.

**Memory.** The kernel is a template over its value type, and the harness
instantiates it with `TrackedFloat` instead of `float`. A `TrackedFloat` does
exactly float arithmetic (the self-test checks this bit for bit) and adds two
things:

* It remembers whether it was ever given a value. Anything computed from an
  uninitialised value is itself uninitialised, so the harness can tell when
  garbage reaches a result.
* Every read and write of one is reported, by address, to the `MemoryChecker`.
  The device buffers (`ref`, `query`, `dist`, `device_last_row`, `debug_data`)
  are registered there with a guard band on each side. An access inside a
  buffer is recorded; an access in a guard band is an out-of-bounds access,
  which is reported and **not carried out** (a read yields an uninitialised
  value, a write is dropped).

Because each access is recorded with the thread and step it happened in, the
checker also reports a `data_race` directly: one thread writing a value that
another thread reads or writes in the same step. This is found under every
schedule, whether or not the race happens to change a result.

**`__shared__` memory** becomes a function-local `static` array, so all
threads see the same array. A marker object declared just in front of it (see
`__shared__` in `fake_hip_include/hip/hip_runtime.h`) tells the emulator where
the array is. The emulator makes it uninitialised again at the start of every
block, as it is on a GPU, and checks its bounds like any other buffer.

**The host side** follows `src/main.cpp`. Shared with it, by including the
same headers from `src/include/`: the reordering of the reference per tile
(`reference_rearrangement.hpp`) and the checks on the data dimensions
(`data_dimension_checks.hpp`). Copied from it, with comments saying so,
because main.cpp has them inline between HIP calls: padding the query buffer
with `WARP_SIZE` zeros, and the buffer sizes, with `dist` and
`device_last_row` starting uninitialised. The sizes are main.cpp's with the
number of reads per stream replaced by the number of reads in the launch,
which makes the bounds as tight as the kernel is entitled to.

**Sizes.** The kernel's sizes are macros in a generated `data_dims.hpp`, so
each shape is a separate compilation. `generate_data_dims.sh` takes the
header's text from the here-document inside `build/build_DTWax_v2.sh`, so the
derived constants are the ones a GPU build gets, and fails loudly if it can no
longer find that text.

**The reference** (`harness/reference_dtw.cpp`) fills the whole matrix cell by
cell with the kernel's formula, `(r - q)^2 + min(left, top, diagonal)`,
written with the same two fused multiply-adds, so results are compared for
exact, bit-for-bit equality. Everything is compiled with `-ffp-contract=off`
so that the compiler cannot fuse operations on its own.

## What a test is, and what it can report

A test is one **shape**, one **build variant** and one **data set**; its id is
`<shape>/<variant>/<data set>`.

* Shapes are named `tiles<T>_batches<B>_segment<S>_batchsize<Q>_reads<N>`:
  `T` reference tiles (`REF_BATCH`), `B` query batches (`QUERY_BATCH`),
  `SEGMENT_SIZE` `S`, `QUERY_BATCH_SIZE` `Q`, `N` reads. The list is at the top
  of the `Makefile`: the sweep tiles {1,2,5} x batches {1,2,5} x segment
  {1,2,3,4,8} (which contains reference 2560 / query 320 / segment 8), shapes
  with `QUERY_BATCH_SIZE` 128, 320 and 576, and one with `SEGMENT_SIZE` 32.
* Variants: `default`, `no_ref_del` (`-DNO_REF_DEL`), `debug` (`-DHIP_DEBUG`)
  and `debug_no_ref_del`. The debug variants make the kernel record every
  matrix cell, and the harness compares the whole matrix, including the
  left / top / diagonal values each cell was computed from.
* Data sets: `random_float`, `random_binary` (0/1 values, many ties) and four
  `spike_at_...` cases that check the alignment is global (all ones with a
  single 5 at the start or end of the query or of the reference; the distance
  must be 16).

Issues (each must be listed in `expected_failures.txt` or the run fails):

| Issue | Meaning |
| --- | --- |
| `wrong_value` | Under every schedule an output differs from the reference. The description names the first differing read, and in debug variants the first differing matrix cell and which of its inputs is wrong. |
| `order_dependent` | The outputs differ between schedules. The description says which schedules match the reference. |
| `data_race/<buffer>` | Two threads touch one value in the same step and at least one writes. |
| `out_of_bounds_read/<buffer>`, `out_of_bounds_write/<buffer>` | An access in a buffer's guard band. `<buffer>` is `ref`, `query`, `dist`, `device_last_row`, `debug_data` or `shared_memory`. |
| `cross_block_conflict/<buffer>` | Two blocks touch one value and at least one writes (blocks run concurrently on a GPU). |
| `uninitialised_result` | A distance was never written or was computed from an uninitialised value. |
| `uninitialised_comparison` | The kernel compared an uninitialised value. |
| `shuffle_mismatch` | The threads of a warp were not all at the same shuffle call. |
| `plain_float_run_differs` | See "Cross-check with plain floats" below. |

Notes are printed in the summary but never fail a run: uninitialised values
that are passed to a shuffle or read from a buffer (harmless unless they reach
a result), tests whose reference distance is infinite, and tests where the
plain-float cross-check was skipped.

**Cross-check with plain floats.** The real program instantiates the kernel
with `float`. To show that the `TrackedFloat` instantiation computes the same
thing, each test also runs the `float` instantiation once and compares the
numbers. That run has no memory checks, so it is skipped whenever the tracked
run saw an out-of-bounds access (the plain run would really perform it).

## Expected failures

The kernel is tested as it is; nothing here fixes it. Known issues are listed
in `expected_failures.txt`, one pattern and one issue per line, each with a
comment explaining it. The list is strict in both directions: an unlisted
issue fails the run, and so does a listed issue that no longer occurs. When
you fix the kernel, the run tells you which entries to delete.

At the time of writing the list has three groups (details in the file):

1. Every shape with more than one reference tile: thread 0 reads
   `penalty_last_col[wave]` up to 64 elements past the end. The values are not
   used.
2. Every shape with at least 3 reference tiles and 2 query batches: thread 0
   reads `dist[block_id]` and thread 63 writes it in the same step.
3. The tests in which that race changes an output. In ascending thread order
   every test matches the reference exactly.

## Limits: what this does not tell you about a real GPU

* **Order within a step.** A real warp executes statement by statement, all
  threads together; the emulator runs each thread through the whole step, one
  thread after another. For a kernel without data races the two are the same.
  For a kernel with one, the emulator proves the race and shows that results
  can differ, but it cannot say which result a particular GPU produces.
  (For the `dist` race: executing statement by statement puts thread 0's read
  before thread 63's write, which is what the ascending schedule does, and
  that schedule matches the reference.)
* **Only shuffles synchronise.** There is no `__syncthreads`, no atomics, no
  ballot / vote functions, no shuffle `width` other than the whole warp. A
  kernel that uses them will not compile or will be reported as unsupported.
* **One warp per block,** as this kernel is launched. Blocks run one after
  another; conflicting accesses by two blocks are reported, but blocks are
  never actually interleaved.
* **Arithmetic** is the host's IEEE float arithmetic with `fmaf` and `fminf`.
  These are the operations HIP documents for `__fmaf_rn` and `min`, but the
  GPU's own code generation (for example its contraction of expressions that
  do not go through the FMA macros) is not reproduced.
* **Out-of-bounds accesses** are recognised within 4096 values of a buffer.
  Further away, a tracked access looks like a local variable; the sanitizer
  build is the backstop for those.
* **The `float` instantiation** of the kernel keeps its `__shared__` array
  across blocks and has no bounds checks; see the cross-check above.
* **Uninitialised memory** is modelled by tracking, not by garbage values, so
  a kernel that only works because GPU memory happens to hold zeros is
  reported, not reproduced.
* **Nothing about performance**, memory coalescing efficiency or shared-memory
  size limits is modelled.
* The stack switch in `logical_thread_fibers.cpp` is a few lines of assembly
  and exists for x86-64 and 64-bit ARM only.

## Checks on this code

The emulator and harness are held to the same checks as the rest of the
repository, all run by CI with pinned tool versions (through `uvx`):

```sh
make -C src format-check                  # clang-format, with the repository's .clang-format
make -C src format                        # ... and to reformat
make -C cpu_emulation tidy                # clang-tidy, every finding an error
SDKROOT=$(xcrun --show-sdk-path) make -C cpu_emulation tidy   # the same on macOS
```

`tidy` analyses every source file here and, for one shape in all four build
variants, the kernel as this directory compiles it. `generate_data_dims.sh` is
checked with shellcheck and shfmt (the `formatting` job of
`.github/workflows/cpp.yml`).

clang-tidy exemptions, each written where it applies:

| Exemption | Where | Why |
| --- | --- | --- |
| `readability-magic-numbers` off | `harness/.clang-tidy`, so for the tests only | Test inputs and expected values are literal numbers on purpose, as in `src/host_tests`. |
| `NOLINT(bugprone-reserved-identifier)` | `fake_hip_include/hip/hip_runtime.h`, and `__fmaf_rn` in `emulator/tracked_float.hpp` | `__shared__`, `__shfl_up`, `__fmaf_rn`, ... are HIP's names; the kernel uses them. |
| `NOLINT(readability-magic-numbers)` | the random number generator in `emulator/warp_launch.cpp` | The constants are those of the published SplitMix64 algorithm. |
| `NOLINT(bugprone-suspicious-include)` | `#include "DTW.cpp"` in `harness/kernel_under_test.cpp` | Including the kernel source is the point; `src/include/DTW.hpp` has the same line. |

## Compiler warnings

All code here, and the kernel source it includes, is compiled with the
repository's strict warning set as errors: `WARNING_FLAGS` in
`src/warning_flags.mk`, the same list the GPU build uses. That list is written
for clang; for g++ the `Makefile` swaps three clang-only names for g++'s
equivalents (`-Wshadow-all` -> `-Wshadow`, `-Wmissing-prototypes` ->
`-Wmissing-declarations`, `-Wconditional-uninitialized` -> none).

What remains relaxed:

| Flag | Where | Why |
| --- | --- | --- |
| `-Wno-unknown-pragmas` (g++ only) | `Makefile`, for `kernel_under_test.cpp` | The kernel uses `#pragma unroll`, which clang (and so `hipcc`) knows and g++ does not. |
| `-Wfloat-equal` ignored for two functions | pragma in `emulator/tracked_float.cpp` | `operator==` and `operator!=` of `TrackedFloat` are the kernel's float comparisons, so they must compare floats. |
| `-fno-sanitize=bounds` | `Makefile`, sanitizer builds of `kernel_under_test.cpp` only | UBSan would abort at the known read past the end of `penalty_last_col`, which the emulator reports itself. Remove together with that expected failure. |
| `ASAN_OPTIONS=detect_stack_use_after_return=0` | `Makefile`, sanitizer runs | Not a relaxation for the kernel but for speed: that check gives each of the emulator's many short-lived stacks a large shadow stack. |

## Adding a shape, or reading a failure

Add a shape to one of the lists at the top of the `Makefile` as
`segment_size:query_batch_size:reference_tiles:query_batches:reads`.

Each test program can be run by hand; it prints its findings as tab-separated
lines:

```sh
cpu_emulation/build/plain/shapes/tiles5_batches2_segment3_batchsize64_reads3/debug/test_kernel
```
