// The logical threads of one emulated warp, as fibers.
//
// Each logical thread has its own stack, but all of them live on the one
// operating-system thread of the emulator and exactly one runs at a time: the
// launcher runs a chosen thread until that thread suspends itself (at a
// shuffle) or finishes. Nothing here is preemptive, so a run is fully
// deterministic.
#ifndef WARP_EMULATOR_LOGICAL_THREAD_FIBERS_HPP
#define WARP_EMULATOR_LOGICAL_THREAD_FIBERS_HPP

#include <cstddef>
#include <functional>
#include <memory>

namespace warp_emulator
{

  class LogicalThreadFibers
  {
  public:
    // `thread_body` is what every logical thread executes; it can find out which
    // thread it is from the launcher (threadIdx).
    LogicalThreadFibers(int thread_count, std::function<void()> thread_body);
    ~LogicalThreadFibers();
    LogicalThreadFibers(const LogicalThreadFibers &) = delete;
    LogicalThreadFibers &operator=(const LogicalThreadFibers &) = delete;

    // Called by the launcher: runs the thread until it next suspends or its body returns.
    void run_until_next_suspension(int thread_index);
    [[nodiscard]] bool has_finished(int thread_index) const;

    // The memory a thread's local variables live in.
    [[nodiscard]] const void *first_byte_of_stack(int thread_index) const;
    static std::size_t byte_count_of_each_stack();

    // Called from inside a thread body: hands control back to the launcher.
    static void suspend_running_thread();

  private:
    struct Implementation;
    std::unique_ptr<Implementation> implementation_;
  };

} // namespace warp_emulator

#endif
