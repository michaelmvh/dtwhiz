#include "memory_checker.hpp"

#include <cstring>
#include <limits>
#include <utility>

namespace warp_emulator
{

  namespace
  {

    // `__shared__` arrays are function-local statics of the kernel, so they exist
    // once per process and outlive every launch. They are therefore kept here and
    // not in any one MemoryChecker.
    std::vector<WatchedBuffer> &shared_memory_arrays()
    {
      static std::vector<WatchedBuffer> arrays;
      return arrays;
    }

    // Counts every change to where `__shared__` arrays are, so that a
    // MemoryChecker knows when its own table of address ranges is out of date.
    long shared_memory_layout_version = 0;

    // True from a SharedMemoryDeclarationMarker's construction until the first
    // default-constructed TrackedFloat that does not continue the array.
    bool a_shared_memory_declaration_is_open = false;

  } // namespace

  MemoryChecker *active_memory_checker = nullptr;

  std::string describe_source_line(const char *file, int line)
  {
    const char *last_slash = std::strrchr(file, '/');
    const char *file_name = (last_slash != nullptr) ? last_slash + 1 : file;
    return std::string(file_name) + ":" + std::to_string(line);
  }

  void open_shared_memory_declaration(const char *declaring_file, int declaring_line)
  {
    WatchedBuffer new_array;
    new_array.name = "shared_memory";
    new_array.declared_at = describe_source_line(declaring_file, declaring_line);
    new_array.guard_value_count = MemoryChecker::shared_memory_guard_value_count;
    shared_memory_arrays().push_back(new_array);
    shared_memory_layout_version += 1;
    a_shared_memory_declaration_is_open = true;
  }

  void close_shared_memory_declaration() { a_shared_memory_declaration_is_open = false; }

  void notice_default_constructed_value(const TrackedFloat *address)
  {
    if (!a_shared_memory_declaration_is_open)
    {
      return;
    }
    WatchedBuffer &array_being_declared = shared_memory_arrays().back();
    if (array_being_declared.value_count == 0)
    {
      array_being_declared.first_value = address;
      array_being_declared.value_count = 1;
      shared_memory_layout_version += 1;
    }
    else if (address == array_being_declared.first_value + array_being_declared.value_count)
    {
      array_being_declared.value_count += 1;
      shared_memory_layout_version += 1;
    }
    else
    {
      // Special case: the first value that is not adjacent to the array is an
      // ordinary kernel local declared after it, so the declaration has ended.
      a_shared_memory_declaration_is_open = false;
    }
  }

  void MemoryChecker::watch_buffer(const std::string &name, const TrackedFloat *first_value, std::size_t value_count,
                                   std::size_t guard_value_count, std::size_t values_per_kernel_element)
  {
    WatchedBuffer buffer;
    buffer.name = name;
    buffer.first_value = first_value;
    buffer.value_count = value_count;
    buffer.guard_value_count = guard_value_count;
    buffer.values_per_kernel_element = values_per_kernel_element;
    device_buffers_.push_back(buffer);
    shared_memory_layout_version_of_ranges_ = -1; // forces the address ranges to be rebuilt
  }

  void MemoryChecker::set_running_thread(int block_index, int thread_index, const void *first_byte_of_its_stack,
                                         std::size_t byte_count_of_its_stack)
  {
    running_thread_stack_start_ = reinterpret_cast<std::uintptr_t>(first_byte_of_its_stack);
    running_thread_stack_byte_count_ = byte_count_of_its_stack;
    running_block_index_ = block_index;
    running_thread_index_ = thread_index;
  }

  void MemoryChecker::clear_running_thread()
  {
    running_block_index_ = -1;
    running_thread_index_ = -1;
  }

  void MemoryChecker::begin_next_step(const std::string &description_of_where_the_step_starts)
  {
    current_step_ += 1;
    description_of_current_step_start_ = description_of_where_the_step_starts;
  }

  void MemoryChecker::reset_shared_memory_for_new_block()
  {
    close_shared_memory_declaration();
    for (WatchedBuffer &array : shared_memory_arrays())
    {
      for (std::size_t value_index = 0; value_index < array.value_count; value_index++)
      {
        // The registry only ever holds addresses of non-const static arrays.
        const_cast<TrackedFloat &>(array.first_value[value_index]).make_uninitialised();
      }
      array.access_histories.assign(array.value_count, AccessHistory{});
    }
  }

  void MemoryChecker::rebuild_watched_address_ranges()
  {
    watched_address_ranges_.clear();
    for (std::vector<WatchedBuffer> *buffers : {&device_buffers_, &shared_memory_arrays()})
    {
      for (WatchedBuffer &buffer : *buffers)
      {
        if (buffer.value_count == 0)
        {
          continue;
        }
        buffer.access_histories.resize(buffer.value_count);
        // Special case: addresses are handled as integers here because, for a
        // `__shared__` array, the guard band is memory the array does not own,
        // and pointer arithmetic outside an object is not allowed.
        const std::uintptr_t guard_bytes = buffer.guard_value_count * sizeof(TrackedFloat);
        const std::uintptr_t buffer_bytes = buffer.value_count * sizeof(TrackedFloat);
        watched_address_ranges_.push_back(WatchedAddressRange{
            .first_guard_byte = reinterpret_cast<std::uintptr_t>(buffer.first_value) - guard_bytes, .byte_count_including_guards = guard_bytes + buffer_bytes + guard_bytes, .buffer = &buffer});
      }
    }
    shared_memory_layout_version_of_ranges_ = shared_memory_layout_version;
  }

  MemoryChecker::Location MemoryChecker::locate(const TrackedFloat *address)
  {
    if (shared_memory_layout_version_of_ranges_ != shared_memory_layout_version)
    {
      rebuild_watched_address_ranges();
    }
    const auto address_as_integer = reinterpret_cast<std::uintptr_t>(address);
    if (address_as_integer - running_thread_stack_start_ < running_thread_stack_byte_count_)
    {
      return Location{}; // the common case: a local variable of the running thread
    }
    Location location_in_a_guard_band;
    for (const WatchedAddressRange &range : watched_address_ranges_)
    {
      // One unsigned comparison checks both ends: an address below the range wraps around to a huge offset.
      if (address_as_integer - range.first_guard_byte >= range.byte_count_including_guards)
      {
        continue;
      }
      const auto byte_offset = static_cast<std::ptrdiff_t>(
          address_as_integer - reinterpret_cast<std::uintptr_t>(range.buffer->first_value));
      const auto value_size = static_cast<std::ptrdiff_t>(sizeof(TrackedFloat));
      if (byte_offset >= 0 && byte_offset < static_cast<std::ptrdiff_t>(range.buffer->value_count) * value_size)
      {
        return Location{.buffer = range.buffer, .value_index = byte_offset / value_size, .is_in_bounds = true};
      }
      // In this buffer's guard band. Special case: keep looking, because the
      // address may still be inside a neighbouring buffer (two `__shared__`
      // arrays can lie closer together than a guard band is wide).
      if (location_in_a_guard_band.buffer == nullptr)
      {
        // Division that rounds towards minus infinity, so that one value before the buffer is index -1.
        const std::ptrdiff_t value_index =
            (byte_offset >= 0) ? byte_offset / value_size : -((-byte_offset + value_size - 1) / value_size);
        location_in_a_guard_band = Location{.buffer = range.buffer, .value_index = value_index, .is_in_bounds = false};
      }
    }
    return location_in_a_guard_band;
  }

  std::string MemoryChecker::describe(const Location &location)
  {
    const WatchedBuffer &buffer = *location.buffer;
    const auto values_per_element = static_cast<std::ptrdiff_t>(buffer.values_per_kernel_element);
    // Rounds towards minus infinity so that a negative value index gives a negative element index.
    const std::ptrdiff_t element_index = (location.value_index >= 0)
                                             ? location.value_index / values_per_element
                                             : -((-location.value_index + values_per_element - 1) / values_per_element);
    std::string text = buffer.name + "[" + std::to_string(element_index) + "]";
    text += " (" + buffer.name + " has " + std::to_string(buffer.value_count / buffer.values_per_kernel_element) + " elements";
    if (!buffer.declared_at.empty())
    {
      text += ", declared at " + buffer.declared_at;
    }
    text += ")";
    return text;
  }

  std::string MemoryChecker::describe_running_thread() const
  {
    return "block " + std::to_string(running_block_index_) + " thread " + std::to_string(running_thread_index_);
  }

  void MemoryChecker::record_out_of_bounds(const char *read_or_write, const Location &location)
  {
    findings_.record_issue(std::string("out_of_bounds_") + read_or_write + "/" + location.buffer->name, [&]
                           { return describe_running_thread() + " " + read_or_write + "s " + describe(location) +
                                    " in the step after " + description_of_current_step_start_; });
  }

  bool MemoryChecker::permit_read(const TrackedFloat *address)
  {
    if (running_thread_index_ < 0)
    {
      return true; // the harness itself, or the launcher moving shuffled values
    }
    const Location location = locate(address);
    if (location.buffer == nullptr)
    {
      return true; // a kernel local
    }
    if (!location.is_in_bounds)
    {
      record_out_of_bounds("read", location);
      return false;
    }
    WatchedBuffer &buffer = *location.buffer;
    AccessHistory &history = buffer.access_histories[static_cast<std::size_t>(location.value_index)];

    if (history.step_of_last_write == current_step_ && std::cmp_not_equal(history.thread_of_last_write, running_thread_index_))
    {
      findings_.record_issue("data_race/" + buffer.name, [&]
                             { return "block " + std::to_string(running_block_index_) + ": thread " +
                                      std::to_string(history.thread_of_last_write) + " writes and thread " +
                                      std::to_string(running_thread_index_) + " reads " + describe(location) +
                                      " in the same step, the one after " + description_of_current_step_start_; });
    }
    if (history.block_of_last_write != AccessHistory::no_block && std::cmp_not_equal(history.block_of_last_write, running_block_index_))
    {
      findings_.record_issue("cross_block_conflict/" + buffer.name, [&]
                             { return "block " + std::to_string(history.block_of_last_write) + " writes and block " +
                                      std::to_string(running_block_index_) + " reads " + describe(location); });
    }
    if (!address->is_initialised())
    {
      findings_.record_note("uninitialised_read/" + buffer.name, [&]
                            { return describe_running_thread() + " reads " + describe(location) +
                                     " before anything was written to it, in the step after " +
                                     description_of_current_step_start_; });
    }

    if (history.step_of_last_read != current_step_)
    {
      history.step_of_last_read = current_step_;
      history.first_reading_thread_in_step = static_cast<std::uint8_t>(running_thread_index_);
      history.several_threads_read_in_step = false;
    }
    else if (std::cmp_not_equal(history.first_reading_thread_in_step, running_thread_index_))
    {
      history.several_threads_read_in_step = true;
    }
    if (history.block_of_last_read != AccessHistory::no_block && std::cmp_not_equal(history.block_of_last_read, running_block_index_))
    {
      history.several_blocks_read = true;
    }
    history.block_of_last_read = static_cast<std::uint16_t>(running_block_index_);
    return true;
  }

  bool MemoryChecker::permit_write(const TrackedFloat *address)
  {
    if (running_thread_index_ < 0)
    {
      return true;
    }
    const Location location = locate(address);
    if (location.buffer == nullptr)
    {
      return true;
    }
    if (!location.is_in_bounds)
    {
      record_out_of_bounds("write", location);
      return false;
    }
    WatchedBuffer &buffer = *location.buffer;
    AccessHistory &history = buffer.access_histories[static_cast<std::size_t>(location.value_index)];

    const bool another_thread_wrote_in_this_step =
        history.step_of_last_write == current_step_ && std::cmp_not_equal(history.thread_of_last_write, running_thread_index_);
    const bool another_thread_read_in_this_step =
        history.step_of_last_read == current_step_ &&
        (std::cmp_not_equal(history.first_reading_thread_in_step, running_thread_index_) || history.several_threads_read_in_step);
    if (another_thread_wrote_in_this_step)
    {
      findings_.record_issue("data_race/" + buffer.name, [&]
                             { return "block " + std::to_string(running_block_index_) + ": threads " +
                                      std::to_string(history.thread_of_last_write) + " and " +
                                      std::to_string(running_thread_index_) + " both write " + describe(location) +
                                      " in the same step, the one after " + description_of_current_step_start_; });
    }
    else if (another_thread_read_in_this_step)
    {
      findings_.record_issue("data_race/" + buffer.name, [&]
                             { return "block " + std::to_string(running_block_index_) + ": thread " +
                                      std::to_string(running_thread_index_) + " writes and thread " +
                                      (history.several_threads_read_in_step
                                           ? std::string("several others")
                                           : std::to_string(history.first_reading_thread_in_step)) +
                                      " reads " + describe(location) + " in the same step, the one after " +
                                      description_of_current_step_start_; });
    }
    const bool another_block_wrote =
        history.block_of_last_write != AccessHistory::no_block && std::cmp_not_equal(history.block_of_last_write, running_block_index_);
    const bool another_block_read =
        history.several_blocks_read ||
        (history.block_of_last_read != AccessHistory::no_block && std::cmp_not_equal(history.block_of_last_read, running_block_index_));
    if (another_block_wrote || another_block_read)
    {
      findings_.record_issue("cross_block_conflict/" + buffer.name, [&]
                             { return "block " + std::to_string(running_block_index_) + " writes " + describe(location) +
                                      ", which another block also " + (another_block_wrote ? "writes" : "reads"); });
    }

    history.step_of_last_write = current_step_;
    history.thread_of_last_write = static_cast<std::uint8_t>(running_thread_index_);
    history.block_of_last_write = static_cast<std::uint16_t>(running_block_index_);
    return true;
  }

  void MemoryChecker::note_uninitialised_comparison()
  {
    if (running_thread_index_ < 0)
    {
      return;
    }
    findings_.record_issue("uninitialised_comparison", [&]
                           { return describe_running_thread() + " compares an uninitialised value in the step after " +
                                    description_of_current_step_start_; });
  }

} // namespace warp_emulator
