# Builds and runs the CPU emulation tests of the DTW kernel. No GPU, HIP or
# ROCm is needed, only a C++20 compiler and GNU Make (3.81 or newer).
#
#   make -j8 check              build everything, run everything, compare with expected_failures.txt
#   make -j8 check SANITIZE=1   the same, built with AddressSanitizer and UndefinedBehaviorSanitizer
#   make -j8 check SANITIZE=1 SHAPE_SET=reduced   fewer shapes, as the sanitizer jobs in CI do
#   make clean
#
# See README.md for what is being emulated and how to read the results.

CXX ?= c++
SANITIZE ?= 0
# The seed of the random thread schedule (the third schedule every test runs under).
RANDOM_SCHEDULE_SEED ?= 1

repository_root := ..
kernel_include_directory := $(repository_root)/src/include
data_dims_template_source := $(repository_root)/build/build_DTWax_v2.sh

ifeq ($(SANITIZE),1)
build_directory := build/sanitized
sanitizer_flags := -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer
# AddressSanitizer's stack-use-after-return check (on by default on Linux)
# gives every stack a large shadow "fake stack". The emulator creates 64 fresh
# stacks for every block of every launch, which made the tests many times
# slower, so that one check is switched off for the test runs.
ASAN_OPTIONS ?= detect_stack_use_after_return=0
export ASAN_OPTIONS
else
build_directory := build/plain
sanitizer_flags :=
endif

# -ffp-contract=off: the compiler must not merge a multiplication and an
# addition into one fused multiply-add on its own. The kernel and the
# reference DTW ask for every fused operation explicitly, and results are
# compared bit for bit.
# -I$(kernel_include_directory): the harness uses host headers of the GPU driver, and one file includes the kernel.
common_flags := -std=c++20 -O1 -g -ffp-contract=off $(sanitizer_flags) -I. -I$(kernel_include_directory) -MMD -MP

# WARNING_FLAGS: the repository's strict warning set, every warning an error.
# All code here, and the kernel source it includes, is compiled with it.
include $(repository_root)/src/warning_flags.mk
# Special case: that list is written for clang. g++ rejects three of the names,
# so for g++ they are replaced by its own closest equivalents
# (-Wconditional-uninitialized has none beyond -Wall's -Wmaybe-uninitialized).
clang_warning_flags := $(WARNING_FLAGS)
compiler_is_clang := $(shell $(CXX) --version 2>/dev/null | grep -c clang)
ifeq ($(compiler_is_clang),0)
WARNING_FLAGS := $(filter-out -Wshadow-all -Wconditional-uninitialized -Wmissing-prototypes,$(WARNING_FLAGS)) \
                 -Wshadow -Wmissing-declarations
# The one warning relaxed for the kernel source, and only for g++: the kernel
# uses `#pragma unroll`, which clang (and so hipcc) knows and g++ does not.
kernel_warning_relaxations := -Wno-unknown-pragmas
else
kernel_warning_relaxations :=
endif
common_flags += $(WARNING_FLAGS)

# Extra flags for kernel_under_test.cpp, the one file that includes the kernel source.
kernel_flags := $(kernel_warning_relaxations) -Ifake_hip_include

# ---------------------------------------------------------------------------
# Test shapes. Each is segment_size:query_batch_size:reference_tiles:query_batches:reads, giving
#   REF_LEN   = reference_tiles * 64 * segment_size
#   QUERY_LEN = query_batches * query_batch_size
# ---------------------------------------------------------------------------

# The sweep: reference tiles {1,2,5} x query batches {1,2,5} x SEGMENT_SIZE {1,2,3,4,8}.
# It includes the shape closest to real use: 8:64:5:5:3 is reference 2560, query 320, SEGMENT_SIZE 8.
sweep_shapes := $(foreach tiles,1 2 5,$(foreach batches,1 2 5,$(foreach segment,1 2 3 4 8,$(segment):64:$(tiles):$(batches):3)))

# QUERY_BATCH_SIZE larger than the warp size (128 and 576).
large_query_batch_shapes := 1:128:1:1:2 2:128:2:2:2 3:128:3:2:2 1:576:1:1:2 4:576:2:1:2 2:576:3:2:2

# Reference 2560, query 320, SEGMENT_SIZE 8 again, but with the whole query as one batch;
# and a large SEGMENT_SIZE as used for full-length protein references.
other_shapes := 8:320:5:1:2 32:576:2:1:1

# Tile counts the sweep does not have. The kernel treats the first tile, the tiles in
# between and the last tile differently: with 3 tiles there is exactly one in between,
# with 4 there are two. Each with one query batch and with three (a first, a middle and
# a last batch), for SEGMENT_SIZE 1 and an odd one. Then two shapes that combine an odd
# SEGMENT_SIZE, or three tiles, with a QUERY_BATCH_SIZE of several warps.
tile_count_shapes := $(foreach tiles,3 4,$(foreach batches,1 3,$(foreach segment,1 5,$(segment):64:$(tiles):$(batches):2))) \
                     7:128:2:3:2 1:192:3:2:2

all_shapes := $(sweep_shapes) $(large_query_batch_shapes) $(other_shapes) $(tile_count_shapes)

# A smaller set for the sanitizer builds in CI, which run about six times slower:
# the sweep without SEGMENT_SIZE 4 and 8, two shapes with QUERY_BATCH_SIZE 128, and
# two of the tile count shapes (3 tiles with one batch, 4 tiles with three).
# It still has 1, odd and even SEGMENT_SIZE and every tile and batch count.
reduced_shapes := $(foreach tiles,1 2 5,$(foreach batches,1 2 5,$(foreach segment,1 2 3,$(segment):64:$(tiles):$(batches):3))) \
                  2:128:2:2:2 3:128:3:2:2 1:64:3:1:2 5:64:4:3:2

# SHAPE_SET=all (the default) or SHAPE_SET=reduced.
SHAPE_SET ?= all
ifeq ($(SHAPE_SET),all)
shapes_to_run := $(all_shapes)
results_checker_options :=
else ifeq ($(SHAPE_SET),reduced)
shapes_to_run := $(reduced_shapes)
# Expected failures of shapes that were left out are then not an error.
results_checker_options := --only-some-tests-ran
else
$(error SHAPE_SET must be "all" or "reduced", not "$(SHAPE_SET)")
endif

# Build variants of the kernel: name, then the macros a real build would define.
variant_flags_default :=
variant_flags_no_ref_del := -DNO_REF_DEL
variant_flags_debug := -DHIP_DEBUG
variant_flags_debug_no_ref_del := -DHIP_DEBUG -DNO_REF_DEL
all_variants := default no_ref_del debug debug_no_ref_del

# ---------------------------------------------------------------------------
# The shape-independent parts: emulator, harness, and the emulator's own tests.
# ---------------------------------------------------------------------------

emulator_sources := emulator/tracked_float.cpp emulator/memory_checker.cpp \
                    emulator/logical_thread_fibers.cpp emulator/warp_launch.cpp
harness_sources := harness/reference_dtw.cpp harness/test_signals.cpp harness/emulated_kernel_run.cpp
library_objects := $(patsubst %.cpp,$(build_directory)/%.o,$(emulator_sources) $(harness_sources))
test_program_main_object := $(build_directory)/harness/test_kernel_under_test.o
results_checker := $(build_directory)/check_results_against_expected_failures
emulator_self_test := $(build_directory)/emulator_self_test

.PHONY: check build clean
.DEFAULT_GOAL := check

# Every object also depends on this Makefile, so that a change of flags rebuilds it.
$(build_directory)/emulator/%.o: emulator/%.cpp Makefile
	@mkdir -p $(dir $@)
	$(CXX) $(common_flags) -c $< -o $@

$(build_directory)/harness/%.o: harness/%.cpp Makefile
	@mkdir -p $(dir $@)
	$(CXX) $(common_flags) -c $< -o $@

$(results_checker): $(build_directory)/harness/check_results_against_expected_failures.o
	$(CXX) $(common_flags) $^ -o $@

# The self-test contains small kernels of its own, written against the fake HIP headers.
$(build_directory)/harness/emulator_self_test.o: harness/emulator_self_test.cpp Makefile
	@mkdir -p $(dir $@)
	$(CXX) $(common_flags) -Ifake_hip_include -c $< -o $@

$(emulator_self_test): $(build_directory)/harness/emulator_self_test.o $(library_objects)
	$(CXX) $(common_flags) $^ -o $@

$(build_directory)/emulator_self_test.passed: $(emulator_self_test)
	$(emulator_self_test)
	@touch $@

# ---------------------------------------------------------------------------
# One compiled kernel and one test program per shape and variant.
# ---------------------------------------------------------------------------

all_result_files :=

# $(1) segment size, $(2) query batch size, $(3) reference tiles, $(4) query batches, $(5) reads,
# $(6) shape name, $(7) REF_LEN, $(8) QUERY_LEN
define rules_for_one_shape
$(build_directory)/shapes/$(6)/data_dims.hpp: generate_data_dims.sh $(data_dims_template_source)
	@mkdir -p $$(dir $$@)
	./generate_data_dims.sh $(data_dims_template_source) $(1) $(2) $(7) $(8) $(5) > $$@.partial
	mv $$@.partial $$@

$(foreach variant,$(all_variants),$(call rules_for_one_kernel,$(1),$(2),$(5),$(6),$(7),$(8),$(variant)))
endef

# $(1) segment size, $(2) query batch size, $(3) reads, $(4) shape name, $(5) REF_LEN, $(6) QUERY_LEN, $(7) variant
define rules_for_one_kernel

# The shape's own directory comes first on the include path, so that its data_dims.hpp
# is found before a stale one that a GPU build may have left in src/include.

$(build_directory)/shapes/$(4)/$(7)/kernel_under_test.o: harness/kernel_under_test.cpp $(build_directory)/shapes/$(4)/data_dims.hpp Makefile
	@mkdir -p $$(dir $$@)
	$(CXX) -I$(build_directory)/shapes/$(4) $(common_flags) $(kernel_flags) $(variant_flags_$(7)) \
	  -DSHAPE_NAME='"$(4)"' -DVARIANT_NAME='"$(7)"' \
	  -DEXPECTED_WARP_SIZE=64 -DEXPECTED_SEGMENT_SIZE=$(1) -DEXPECTED_QUERY_BATCH_SIZE=$(2) \
	  -DEXPECTED_REF_LEN=$(5) -DEXPECTED_QUERY_LEN=$(6) -DEXPECTED_NUM_READS=$(3) \
	  -c $$< -o $$@

$(build_directory)/shapes/$(4)/$(7)/test_kernel: $(build_directory)/shapes/$(4)/$(7)/kernel_under_test.o $(test_program_main_object) $(library_objects)
	$(CXX) $(common_flags) $$^ -o $$@

$(build_directory)/shapes/$(4)/$(7)/results.tsv: $(build_directory)/shapes/$(4)/$(7)/test_kernel
	$$< $(RANDOM_SCHEDULE_SEED) > $$@.partial
	mv $$@.partial $$@

all_result_files += $(build_directory)/shapes/$(4)/$(7)/results.tsv
-include $(build_directory)/shapes/$(4)/$(7)/kernel_under_test.d
endef

# Field number $(1) of the shape "segment:batchsize:tiles:batches:reads" given as $(2).
shape_field = $(word $(1),$(subst :, ,$(2)))
shape_name = tiles$(call shape_field,3,$(1))_batches$(call shape_field,4,$(1))_segment$(call shape_field,1,$(1))_batchsize$(call shape_field,2,$(1))_reads$(call shape_field,5,$(1))
reference_length = $(shell expr $(call shape_field,3,$(1)) '*' 64 '*' $(call shape_field,1,$(1)))
query_length = $(shell expr $(call shape_field,4,$(1)) '*' $(call shape_field,2,$(1)))

$(foreach shape,$(shapes_to_run),$(eval $(call rules_for_one_shape,$(call shape_field,1,$(shape)),$(call shape_field,2,$(shape)),$(call shape_field,3,$(shape)),$(call shape_field,4,$(shape)),$(call shape_field,5,$(shape)),$(call shape_name,$(shape)),$(call reference_length,$(shape)),$(call query_length,$(shape)))))

# ---------------------------------------------------------------------------
# Running everything.
# ---------------------------------------------------------------------------

build: $(emulator_self_test) $(results_checker) $(all_result_files:results.tsv=test_kernel)

# The results of every test program that was run, in one file (one per shape set).
combined_results := $(build_directory)/results_of_$(SHAPE_SET)_shapes.tsv

$(combined_results): $(all_result_files)
	cat $^ > $@

check: $(build_directory)/emulator_self_test.passed $(combined_results) $(results_checker) expected_failures.txt
	$(results_checker) $(results_checker_options) expected_failures.txt $(combined_results)

# ---------------------------------------------------------------------------
# Static analysis with the repository's ../.clang-tidy (and harness/.clang-tidy for the tests).
# ---------------------------------------------------------------------------

# The same pinned version as src/Makefile. On macOS it has to be told where the SDK is:
#   SDKROOT=$$(xcrun --show-sdk-path) make tidy
CLANG_TIDY ?= uvx clang-tidy@22.1.8
tidy_flags := -std=c++20 -I. -I$(kernel_include_directory) -Ifake_hip_include $(clang_warning_flags)
# Every source file except kernel_under_test.cpp, which needs a shape (below).
tidy_sources := $(emulator_sources) $(harness_sources) harness/test_kernel_under_test.cpp \
                harness/check_results_against_expected_failures.cpp harness/emulator_self_test.cpp
# The kernel is analysed as the emulator compiles it, for one shape that has several
# reference tiles and query batches (so that all of its #if branches are seen), once
# per build variant. `make tidy` in ../src analyses it as hipcc compiles it.
tidy_shape := tiles5_batches2_segment3_batchsize64_reads3
tidy_shape_flags := -I$(build_directory)/shapes/$(tidy_shape) $(tidy_flags) \
                    -DSHAPE_NAME='"$(tidy_shape)"' -DVARIANT_NAME='"tidy"' \
                    -DEXPECTED_WARP_SIZE=64 -DEXPECTED_SEGMENT_SIZE=3 -DEXPECTED_QUERY_BATCH_SIZE=64 \
                    -DEXPECTED_REF_LEN=960 -DEXPECTED_QUERY_LEN=128 -DEXPECTED_NUM_READS=3

.PHONY: tidy
tidy: $(build_directory)/shapes/$(tidy_shape)/data_dims.hpp
	$(CLANG_TIDY) --quiet $(tidy_sources) -- $(tidy_flags)
	$(foreach variant,$(all_variants),$(CLANG_TIDY) --quiet harness/kernel_under_test.cpp -- $(tidy_shape_flags) $(variant_flags_$(variant)) &&) true

clean:
	rm -rf build

# Header dependencies recorded by the compiler (-MMD) on earlier builds.
-include $(library_objects:.o=.d) $(wildcard $(build_directory)/harness/*.d)
