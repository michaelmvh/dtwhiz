#include "logical_thread_fibers.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

// AddressSanitizer keeps its own picture of "the current stack" and has to be
// told about every switch to a different one.
#ifdef __SANITIZE_ADDRESS__
#define WARP_EMULATOR_BUILT_WITH_ADDRESS_SANITIZER 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define WARP_EMULATOR_BUILT_WITH_ADDRESS_SANITIZER 1
#endif
#endif

#ifdef WARP_EMULATOR_BUILT_WITH_ADDRESS_SANITIZER
#include <sanitizer/common_interface_defs.h>
#endif

// ---------------------------------------------------------------------------
// The stack switch.
//
//   warp_emulator_switch_stack(&where_to_save_my_stack_pointer, stack_pointer_to_continue_on)
//
// saves the registers that a function call must preserve on the current
// stack, stores the resulting stack pointer through the first argument, makes
// the second argument the stack pointer, restores the registers found there
// and returns -- into whichever function had called
// warp_emulator_switch_stack on THAT stack earlier.
//
// It is written in assembly because C++ has no way to change stacks. (The
// POSIX swapcontext() does the same job but makes a system call on every
// switch to save the signal mask, which made the test suite about a hundred
// times slower; a kernel test switches stacks many millions of times.)
// Only the two architectures below are supported.
// ---------------------------------------------------------------------------
extern "C" void warp_emulator_switch_stack(void **save_current_stack_pointer_here, void *stack_pointer_to_continue_on);

// Apple's object format prefixes C symbol names with an underscore.
#ifdef __APPLE__
#define WARP_EMULATOR_ASSEMBLY_NAME "_warp_emulator_switch_stack"
#else
#define WARP_EMULATOR_ASSEMBLY_NAME "warp_emulator_switch_stack"
#endif

#ifdef __x86_64__

// System V x86-64 calling convention: rbx, rbp and r12-r15 must be preserved.
// Arguments arrive in rdi and rsi.
asm(".text\n"
    ".globl " WARP_EMULATOR_ASSEMBLY_NAME "\n" WARP_EMULATOR_ASSEMBLY_NAME ":\n"
    "  pushq %rbp\n"
    "  pushq %rbx\n"
    "  pushq %r12\n"
    "  pushq %r13\n"
    "  pushq %r14\n"
    "  pushq %r15\n"
    "  movq %rsp, (%rdi)\n"
    "  movq %rsi, %rsp\n"
    "  popq %r15\n"
    "  popq %r14\n"
    "  popq %r13\n"
    "  popq %r12\n"
    "  popq %rbx\n"
    "  popq %rbp\n"
    "  ret\n");

namespace
{
  // Six saved registers, the return address, and one empty slot that keeps the
  // stack aligned the way a function expects on entry.
  constexpr std::size_t saved_frame_bytes = std::size_t{8} * 8;
  constexpr std::size_t return_address_offset_in_saved_frame = std::size_t{6} * 8;
} // namespace

#elif defined(__aarch64__)

// 64-bit ARM calling convention: x19-x28, the frame pointer x29, the return
// address x30 and the low halves of v8-v15 (d8-d15) must be preserved.
// Arguments arrive in x0 and x1.
asm(".text\n"
    ".globl " WARP_EMULATOR_ASSEMBLY_NAME "\n"
    ".p2align 2\n" WARP_EMULATOR_ASSEMBLY_NAME ":\n"
    "  sub sp, sp, #160\n"
    "  stp x19, x20, [sp, #0]\n"
    "  stp x21, x22, [sp, #16]\n"
    "  stp x23, x24, [sp, #32]\n"
    "  stp x25, x26, [sp, #48]\n"
    "  stp x27, x28, [sp, #64]\n"
    "  stp x29, x30, [sp, #80]\n"
    "  stp d8, d9, [sp, #96]\n"
    "  stp d10, d11, [sp, #112]\n"
    "  stp d12, d13, [sp, #128]\n"
    "  stp d14, d15, [sp, #144]\n"
    "  mov x9, sp\n"
    "  str x9, [x0]\n"
    "  mov sp, x1\n"
    "  ldp x19, x20, [sp, #0]\n"
    "  ldp x21, x22, [sp, #16]\n"
    "  ldp x23, x24, [sp, #32]\n"
    "  ldp x25, x26, [sp, #48]\n"
    "  ldp x27, x28, [sp, #64]\n"
    "  ldp x29, x30, [sp, #80]\n"
    "  ldp d8, d9, [sp, #96]\n"
    "  ldp d10, d11, [sp, #112]\n"
    "  ldp d12, d13, [sp, #128]\n"
    "  ldp d14, d15, [sp, #144]\n"
    "  add sp, sp, #160\n"
    "  ret\n");

namespace
{
  constexpr std::size_t saved_frame_bytes = 160;
  constexpr std::size_t return_address_offset_in_saved_frame = 88; // where x30 is kept
} // namespace

#else
#error "The CPU warp emulator has a stack switch for x86-64 and 64-bit ARM only; add one for this architecture."
#endif

namespace warp_emulator
{

  namespace
  {
    // Generous: the kernel's frame is small, but sanitizer builds enlarge every frame.
    constexpr std::size_t stack_bytes_per_logical_thread = std::size_t{512} * 1024;
    // What both supported processors require of the stack pointer at a call.
    constexpr std::uintptr_t stack_alignment_bytes = 16;
  } // namespace

  struct LogicalThreadFibers::Implementation
  {
    struct Fiber
    {
      // Deliberately not a std::vector: that would zero-fill every stack of every block.
      std::unique_ptr<char[]> stack{new char[stack_bytes_per_logical_thread]};
      void *saved_stack_pointer = nullptr; // valid while the fiber is not running
      bool has_finished = false;
      void *sanitizer_fake_stack = nullptr;
    };

    std::function<void()> thread_body;
    std::vector<Fiber> fibers;
    void *launcher_saved_stack_pointer = nullptr; // valid while a fiber is running
    void *launcher_sanitizer_fake_stack = nullptr;
    const void *launcher_stack_bottom = nullptr;
    std::size_t launcher_stack_size = 0;
    int running_thread_index = -1;

    // Only one set of fibers runs at a time, so the fiber entry function and
    // suspend_running_thread() find their owner here.
    static Implementation *running_set;

    // Where a fiber starts executing the first time it is switched to.
    static void fiber_entry_point()
    {
      Implementation &self = *running_set;
      Fiber &fiber = self.fibers[static_cast<std::size_t>(self.running_thread_index)];
#ifdef WARP_EMULATOR_BUILT_WITH_ADDRESS_SANITIZER
      __sanitizer_finish_switch_fiber(nullptr, &self.launcher_stack_bottom, &self.launcher_stack_size);
#endif
      self.thread_body();
      fiber.has_finished = true;
#ifdef WARP_EMULATOR_BUILT_WITH_ADDRESS_SANITIZER
      // nullptr tells the sanitizer that this fiber will never run again.
      __sanitizer_start_switch_fiber(nullptr, self.launcher_stack_bottom, self.launcher_stack_size);
#endif
      warp_emulator_switch_stack(&fiber.saved_stack_pointer, self.launcher_saved_stack_pointer);
      std::abort(); // a finished fiber is never switched to again; there is nothing to return to
    }

    // Lays out the top of a new fiber's stack as if the fiber had once called
    // warp_emulator_switch_stack from the very start of fiber_entry_point: all
    // saved registers zero, and the entry point as the address to return to.
    static void prepare_first_switch(Fiber &fiber)
    {
      char *const end_of_stack = fiber.stack.get() + stack_bytes_per_logical_thread;
      const std::uintptr_t bytes_past_an_aligned_address = reinterpret_cast<std::uintptr_t>(end_of_stack) % stack_alignment_bytes;
      char *const aligned_end_of_stack = end_of_stack - bytes_past_an_aligned_address;
      char *const saved_frame = aligned_end_of_stack - saved_frame_bytes;
      std::memset(saved_frame, 0, saved_frame_bytes);
      void (*entry_point)() = &fiber_entry_point;
      std::memcpy(saved_frame + return_address_offset_in_saved_frame, static_cast<const void *>(&entry_point), sizeof(entry_point));
      fiber.saved_stack_pointer = saved_frame;
    }
  };

  LogicalThreadFibers::Implementation *LogicalThreadFibers::Implementation::running_set = nullptr;

  LogicalThreadFibers::LogicalThreadFibers(int thread_count, std::function<void()> thread_body)
      : implementation_(std::make_unique<Implementation>())
  {
    implementation_->thread_body = std::move(thread_body);
    implementation_->fibers.resize(static_cast<std::size_t>(thread_count));
    for (Implementation::Fiber &fiber : implementation_->fibers)
    {
      Implementation::prepare_first_switch(fiber);
    }
  }

  LogicalThreadFibers::~LogicalThreadFibers() = default;

  void LogicalThreadFibers::run_until_next_suspension(int thread_index)
  {
    Implementation &self = *implementation_;
    Implementation::Fiber &fiber = self.fibers[static_cast<std::size_t>(thread_index)];
    if (fiber.has_finished)
    {
      return;
    }
    Implementation::running_set = &self;
    self.running_thread_index = thread_index;
#ifdef WARP_EMULATOR_BUILT_WITH_ADDRESS_SANITIZER
    __sanitizer_start_switch_fiber(&self.launcher_sanitizer_fake_stack, fiber.stack.get(), stack_bytes_per_logical_thread);
#endif
    warp_emulator_switch_stack(&self.launcher_saved_stack_pointer, fiber.saved_stack_pointer);
    // Execution continues here when the fiber suspends itself or finishes.
#ifdef WARP_EMULATOR_BUILT_WITH_ADDRESS_SANITIZER
    __sanitizer_finish_switch_fiber(self.launcher_sanitizer_fake_stack, nullptr, nullptr);
#endif
    self.running_thread_index = -1;
    Implementation::running_set = nullptr;
  }

  bool LogicalThreadFibers::has_finished(int thread_index) const
  {
    return implementation_->fibers[static_cast<std::size_t>(thread_index)].has_finished;
  }

  const void *LogicalThreadFibers::first_byte_of_stack(int thread_index) const
  {
    return implementation_->fibers[static_cast<std::size_t>(thread_index)].stack.get();
  }

  std::size_t LogicalThreadFibers::byte_count_of_each_stack() { return stack_bytes_per_logical_thread; }

  void LogicalThreadFibers::suspend_running_thread()
  {
    Implementation &self = *Implementation::running_set;
    Implementation::Fiber &fiber = self.fibers[static_cast<std::size_t>(self.running_thread_index)];
#ifdef WARP_EMULATOR_BUILT_WITH_ADDRESS_SANITIZER
    __sanitizer_start_switch_fiber(&fiber.sanitizer_fake_stack, self.launcher_stack_bottom, self.launcher_stack_size);
#endif
    warp_emulator_switch_stack(&fiber.saved_stack_pointer, self.launcher_saved_stack_pointer);
    // Execution continues here when the launcher next runs this thread.
#ifdef WARP_EMULATOR_BUILT_WITH_ADDRESS_SANITIZER
    __sanitizer_finish_switch_fiber(fiber.sanitizer_fake_stack, &self.launcher_stack_bottom, &self.launcher_stack_size);
#endif
  }

} // namespace warp_emulator
