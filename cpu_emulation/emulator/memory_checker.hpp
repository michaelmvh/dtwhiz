// Watches every read and write the emulated kernel makes to device memory.
//
// The harness registers each device buffer (`ref`, `query`, `dist`, ...) here.
// `__shared__` arrays register themselves (see SharedMemoryDeclarationMarker).
// For every TrackedFloat that a logical thread reads or writes, the checker
// decides from the value's ADDRESS whether it is
//   * inside a registered buffer: allowed, and remembered so that conflicting
//     accesses by another logical thread or block can be reported;
//   * just outside one (in its guard band): an out-of-bounds access, which is
//     reported and NOT carried out (a read yields an uninitialised value, a
//     write is dropped), so the emulator itself never touches memory it does
//     not own;
//   * anywhere else: a kernel local variable, which needs no checking.
#ifndef WARP_EMULATOR_MEMORY_CHECKER_HPP
#define WARP_EMULATOR_MEMORY_CHECKER_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "finding_log.hpp"
#include "tracked_float.hpp"

namespace warp_emulator
{

  // Who last touched one TrackedFloat of a buffer, and when. A "step" is the
  // stretch of kernel code between two consecutive shuffle calls; steps are
  // numbered from 1 across the whole launch, so 0 means "never".
  struct AccessHistory
  {
    // Kept small (16 bytes) because there is one per value of every buffer,
    // including the debug matrix: thread indices fit a byte and block indices
    // two (the launcher refuses larger launches).
    static constexpr std::uint8_t no_thread = 0xFF;
    static constexpr std::uint16_t no_block = 0xFFFF;

    std::uint32_t step_of_last_write = 0;
    std::uint32_t step_of_last_read = 0;
    std::uint16_t block_of_last_write = no_block;
    std::uint16_t block_of_last_read = no_block;
    std::uint8_t thread_of_last_write = no_thread;
    std::uint8_t first_reading_thread_in_step = no_thread;
    bool several_threads_read_in_step = false;
    bool several_blocks_read = false;
  };

  struct WatchedBuffer
  {
    std::string name;
    std::string declared_at; // only for `__shared__` arrays, e.g. "dtw_kernel.hpp:136"
    const TrackedFloat *first_value = nullptr;
    std::size_t value_count = 0;
    // Accesses this many values before or after the buffer are reported as out
    // of bounds. (Anything further away cannot be told apart from a local.)
    std::size_t guard_value_count = 0;
    // 4 for the float4 debug buffer, so that reports can use the kernel's index.
    std::size_t values_per_kernel_element = 1;
    std::vector<AccessHistory> access_histories; // one per value
  };

  class MemoryChecker
  {
  public:
    // How far past either end of a `__shared__` array an access is still
    // recognised as "out of bounds of that array".
    static constexpr std::size_t shared_memory_guard_value_count = 4096;

    // The buffer's owner must really own `guard_value_count` values on both
    // sides of it. (Not strictly needed, because out-of-bounds accesses are
    // never carried out, but it keeps the guard bands of two buffers apart.)
    void watch_buffer(const std::string &name, const TrackedFloat *first_value, std::size_t value_count,
                      std::size_t guard_value_count, std::size_t values_per_kernel_element = 1);

    // Called by the warp launcher.
    // Limits (see AccessHistory): thread indices below 255, block indices below 65535.
    // The stack range is only a shortcut: a value on the running thread's own
    // stack is a kernel local and is not looked up among the watched buffers.
    void set_running_thread(int block_index, int thread_index, const void *first_byte_of_its_stack,
                            std::size_t byte_count_of_its_stack);
    void clear_running_thread();
    void begin_next_step(const std::string &description_of_where_the_step_starts);
    // Makes every `__shared__` array undefined again, as it is when a block starts on a GPU.
    static void reset_shared_memory_for_new_block();

    // Called by TrackedFloat. Return false if the access is out of bounds and must not happen.
    bool permit_read(const TrackedFloat *address);
    bool permit_write(const TrackedFloat *address);
    void note_uninitialised_comparison();

    FindingLog &findings() { return findings_; }
    [[nodiscard]] const FindingLog &findings() const { return findings_; }

  private:
    struct Location
    {
      WatchedBuffer *buffer = nullptr; // nullptr: not in or near any watched buffer
      std::ptrdiff_t value_index = 0;  // may be negative or >= value_count when out of bounds
      bool is_in_bounds = false;
    };
    Location locate(const TrackedFloat *address);
    [[nodiscard]] static std::string describe(const Location &location);
    [[nodiscard]] std::string describe_running_thread() const;
    void record_out_of_bounds(const char *read_or_write, const Location &location);

    // Every watched buffer (device buffers and `__shared__` arrays) together
    // with its guard bands, as plain numbers, so that the common case -- the
    // address is a kernel local and lies in none of them -- is decided quickly.
    struct WatchedAddressRange
    {
      std::uintptr_t first_guard_byte;
      std::uintptr_t byte_count_including_guards;
      WatchedBuffer *buffer;
    };
    void rebuild_watched_address_ranges();

    std::vector<WatchedBuffer> device_buffers_;
    std::vector<WatchedAddressRange> watched_address_ranges_;
    // The value of shared_memory_layout_version() the ranges were built for.
    long shared_memory_layout_version_of_ranges_ = -1;
    std::uintptr_t running_thread_stack_start_ = 0;
    std::uintptr_t running_thread_stack_byte_count_ = 0;
    int running_block_index_ = -1;
    int running_thread_index_ = -1;
    std::uint32_t current_step_ = 0;
    std::string description_of_current_step_start_ = "the start of the kernel";
    FindingLog findings_;
  };

  // The checker of the kernel launch that is currently being emulated, or
  // nullptr when no kernel is running (then TrackedFloat checks nothing).
  // Special case: a plain global and not a function, because TrackedFloat
  // consults it on every single read and write.
  extern MemoryChecker *active_memory_checker;

  // Bookkeeping for `__shared__` declarations; see SharedMemoryDeclarationMarker.
  void open_shared_memory_declaration(const char *declaring_file, int declaring_line);
  // Ends a declaration that is still open. Called at the start of every block
  // and at the end of every launch, so that a marker whose array has no
  // TrackedFloat elements (a `__shared__` array of plain floats) can never make
  // TrackedFloat values that are created later look like shared memory.
  void close_shared_memory_declaration();
  void notice_default_constructed_value(const TrackedFloat *address);

  // "dtw_kernel.hpp:136" from a full path and a line number.
  std::string describe_source_line(const char *file, int line);

} // namespace warp_emulator

#endif
