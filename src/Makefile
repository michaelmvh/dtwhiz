# The HIP compiler driver. Override to use a specific install: make HIPCC=/opt/rocm/bin/hipcc
HIPCC ?= hipcc
# The GPU architecture to generate kernel code for. gfx90a is the AMD MI200 series.
OFFLOAD_ARCH ?= gfx90a

# The C++ standard is set explicitly so the build does not depend on the compiler's default.
CXX_STANDARD ?= c++20

CXXFLAGS = -std=$(CXX_STANDARD) -fno-omit-frame-pointer -march=native
HIPCFLAGS = -O2 -Wall --offload-arch=$(OFFLOAD_ARCH)

# To avoid the warnings about ignoring the return value of functions declared with 'nodiscard' (want the return values checked)
# CXXFLAGS += -Wno-unused-result
# To avoid the warnings about unused parameters
CXXFLAGS += -Wno-unused-parameter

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

# The formatter version is pinned so that everyone, and CI, gets identical output.
# uvx (from uv) downloads and runs exactly that version.
CLANG_FORMAT ?= uvx clang-format@23.1.8
FORMATTED_FILES = $(MAIN_FILE) include/*.hpp include/*.cpp

.PHONY: all debug format format-check clean

all: main

debug: main_debug

main: $(MAIN_FILE) $(INCLUDED_FILES)
	$(HIPCC) $(HIPCFLAGS) $(CXXFLAGS) $(MAIN_FILE) -o main

main_debug: $(MAIN_FILE) $(INCLUDED_FILES)
	$(HIPCC) $(HIPCFLAGS) -DHIP_DEBUG -Wextra -Werror -g -O0 $(CXXFLAGS) -v $(MAIN_FILE) -o main_debug

# Rewrite the sources in place to match ../.clang-format.
format:
	$(CLANG_FORMAT) -i $(FORMATTED_FILES)

# Fail, without changing anything, if any source does not match ../.clang-format.
format-check:
	$(CLANG_FORMAT) --dry-run --Werror $(FORMATTED_FILES)

clean:
	rm -rf main main_debug