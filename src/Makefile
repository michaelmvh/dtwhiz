# The HIP compiler driver. Override to use a specific install: make HIPCC=/opt/rocm/bin/hipcc
HIPCC ?= hipcc
# The GPU architecture to generate kernel code for. gfx90a is the AMD MI200 series.
OFFLOAD_ARCH ?= gfx90a

# The C++ standard is set explicitly so the build does not depend on the compiler's default.
CXX_STANDARD ?= c++20

CXXFLAGS = -std=$(CXX_STANDARD) -fno-omit-frame-pointer -march=native
HIPCFLAGS = -O2 --offload-arch=$(OFFLOAD_ARCH)

# Every warning below is an error, in both the normal and the debug build.
# ROCm's own headers are system headers to hipcc, so they are not affected.
WARNING_FLAGS = -Werror -Wall -Wextra -Wpedantic
# Implicit conversions that can lose a value, its sign or its precision
WARNING_FLAGS += -Wconversion -Wsign-conversion -Wdouble-promotion -Wold-style-cast -Wcast-qual -Wcast-align
# Names that hide other names, and variables read before they are set
WARNING_FLAGS += -Wshadow-all -Wconditional-uninitialized -Wnull-dereference
# Mistakes with the preprocessor, printf formats and switch statements
WARNING_FLAGS += -Wundef -Wunused-macros -Wformat=2 -Wimplicit-fallthrough
# Comparing floating point numbers with ==, stray semicolons, undeclared non-static functions
WARNING_FLAGS += -Wfloat-equal -Wextra-semi -Wmissing-prototypes -Wnon-virtual-dtor
# Deliberately not used: -Weverything. It switches on warnings that contradict the
# chosen standard (-Wc++98-compat and friends, which reject C++11 features) and
# layout notes (-Wpadded), and its content changes with every compiler release.
CXXFLAGS += $(WARNING_FLAGS)

# NO_REF_DEL=1 compiles the cost function that forbids reference deletions.
# Make does not notice a changed flag, so run `make clean` when switching
# (build/build_DTWax_v2.sh always does).
NO_REF_DEL ?= 0
ifeq ($(NO_REF_DEL),1)
CXXFLAGS += -DNO_REF_DEL
endif

MAIN_FILE = main.cpp
# main.cpp is the only translation unit and it includes every file under include/
# (DTW.hpp includes DTW.cpp), so a change to any of them must trigger a rebuild.
# This also picks up data_dims.hpp, which build/build_DTWax_v2.sh generates.
INCLUDED_FILES = $(wildcard include/*.hpp include/*.cpp)

# Unit tests for the host-side logic that needs no GPU (the headers under include/ that
# do not use HIP). They are built with an ordinary clang, without ROCm, with the same
# warnings as the GPU build, and with the address and undefined behaviour sanitizers
# so that a read or write outside a buffer fails the test.
HOST_CXX ?= clang++
HOST_TEST_FILE = host_tests/host_unit_tests.cpp
HOST_TEST_COMPILER_FLAGS = -std=$(CXX_STANDARD) $(WARNING_FLAGS) -g
HOST_TEST_SANITIZER_FLAGS = -fsanitize=address,undefined -fno-sanitize-recover=all

# The formatter version is pinned so that everyone, and CI, gets identical output.
# uvx (from uv) downloads and runs exactly that version.
CLANG_FORMAT ?= uvx clang-format@23.1.8
FORMATTED_FILES = $(MAIN_FILE) include/*.hpp include/*.cpp $(HOST_TEST_FILE)
# The CPU emulation of the kernel (../cpu_emulation) follows the same style.
FORMATTED_FILES += ../cpu_emulation/emulator/*.hpp ../cpu_emulation/emulator/*.cpp \
	../cpu_emulation/harness/*.hpp ../cpu_emulation/harness/*.cpp \
	../cpu_emulation/fake_hip_include/hip/*.h ../cpu_emulation/fake_hip_include/hip/amd_detail/*.h

# clang-tidy has to parse the HIP code exactly as hipcc does, so it is given hipcc's own
# built-in headers (its "resource directory") and the ROCm install. Its major version
# is therefore kept equal to that of the clang inside ROCm (22 for ROCm 7.2).
CLANG_TIDY ?= uvx clang-tidy@22.1.8
ROCM_PATH ?= /opt/rocm
TIDY_COMPILER_FLAGS = -x hip --rocm-path=$(ROCM_PATH) -resource-dir $(shell $(HIPCC) -print-resource-dir) \
	--offload-arch=$(OFFLOAD_ARCH) $(CXXFLAGS)

.PHONY: all debug host-test host-tidy format format-check tidy clean

all: main

debug: main_debug

main: $(MAIN_FILE) $(INCLUDED_FILES)
	$(HIPCC) $(HIPCFLAGS) $(CXXFLAGS) $(MAIN_FILE) -o main

main_debug: $(MAIN_FILE) $(INCLUDED_FILES)
	$(HIPCC) $(HIPCFLAGS) -DHIP_DEBUG -g -O0 $(CXXFLAGS) $(MAIN_FILE) -o main_debug

host_tests/host_unit_tests: $(HOST_TEST_FILE) $(wildcard include/*.hpp)
	$(HOST_CXX) $(HOST_TEST_COMPILER_FLAGS) $(HOST_TEST_SANITIZER_FLAGS) $(HOST_TEST_FILE) -o $@

# Build and run the host unit tests. Needs no GPU, no hipcc and no data_dims.hpp.
host-test: host_tests/host_unit_tests
	./host_tests/host_unit_tests

# Static analysis of the unit tests and, through them, of the HIP-free headers they
# include. On macOS the pinned clang-tidy has to be told where the SDK is:
#   SDKROOT=$$(xcrun --show-sdk-path) make host-tidy
host-tidy:
	$(CLANG_TIDY) --quiet $(HOST_TEST_FILE) -- $(HOST_TEST_COMPILER_FLAGS)

# Rewrite the sources in place to match ../.clang-format.
format:
	$(CLANG_FORMAT) -i $(FORMATTED_FILES)

# Fail, without changing anything, if any source does not match ../.clang-format.
format-check:
	$(CLANG_FORMAT) --dry-run --Werror $(FORMATTED_FILES)

# Static analysis with ../.clang-tidy, once as the normal build sees the code and once
# as the debug build does. Like a build, it needs include/data_dims.hpp to exist.
tidy:
	$(CLANG_TIDY) --quiet $(MAIN_FILE) -- $(TIDY_COMPILER_FLAGS)
	$(CLANG_TIDY) --quiet $(MAIN_FILE) -- $(TIDY_COMPILER_FLAGS) -DHIP_DEBUG

clean:
	rm -rf main main_debug host_tests/host_unit_tests host_tests/host_unit_tests.dSYM