# The compiler warnings for all C++ in this repository, every one of them an error.
# Included by src/Makefile (GPU build, host unit tests) and by cpu_emulation/Makefile.
# The flags are clang's, because hipcc is a clang.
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
