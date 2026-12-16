#include "tracked_float.hpp"

#include <cmath>
#include <limits>

#include "memory_checker.hpp"

namespace warp_emulator
{

  TrackedFloat tracked_result(float value, bool is_initialised)
  {
    return TrackedFloat(TrackedFloat::Observation{value, is_initialised});
  }

  TrackedFloat::TrackedFloat() : value_(std::numeric_limits<float>::quiet_NaN()), is_initialised_(false)
  {
    notice_default_constructed_value(this);
  }

  TrackedFloat::Observation TrackedFloat::observe() const
  {
    MemoryChecker *checker = active_memory_checker;
    if (checker != nullptr && !checker->permit_read(this))
    {
      // Special case: an out-of-bounds read. The memory is deliberately not
      // touched; the kernel gets an uninitialised NaN instead.
      return Observation{std::numeric_limits<float>::quiet_NaN(), false};
    }
    return Observation{value_, is_initialised_};
  }

  TrackedFloat::TrackedFloat(const TrackedFloat &source) : TrackedFloat(source.observe()) {}

  TrackedFloat &TrackedFloat::operator=(const TrackedFloat &source)
  {
    const Observation observation = source.observe();
    MemoryChecker *checker = active_memory_checker;
    if (checker != nullptr && !checker->permit_write(this))
    {
      return *this; // special case: an out-of-bounds write is reported and dropped
    }
    value_ = observation.value;
    is_initialised_ = observation.is_initialised;
    return *this;
  }

  void TrackedFloat::make_uninitialised()
  {
    value_ = std::numeric_limits<float>::quiet_NaN();
    is_initialised_ = false;
  }

  namespace
  {

    template <typename FloatOperation>
    TrackedFloat apply(const TrackedFloat &left, const TrackedFloat &right, FloatOperation float_operation)
    {
      const TrackedFloat::Observation left_seen = left.observe();
      const TrackedFloat::Observation right_seen = right.observe();
      return tracked_result(float_operation(left_seen.value, right_seen.value),
                            left_seen.is_initialised && right_seen.is_initialised);
    }

    template <typename FloatComparison>
    bool compare(const TrackedFloat &left, const TrackedFloat &right, FloatComparison float_comparison)
    {
      const TrackedFloat::Observation left_seen = left.observe();
      const TrackedFloat::Observation right_seen = right.observe();
      if (!(left_seen.is_initialised && right_seen.is_initialised) && active_memory_checker != nullptr)
      {
        active_memory_checker->note_uninitialised_comparison();
      }
      return float_comparison(left_seen.value, right_seen.value);
    }

  } // namespace

  TrackedFloat operator+(const TrackedFloat &left, const TrackedFloat &right)
  {
    return apply(left, right, [](float a, float b)
                 { return a + b; });
  }
  TrackedFloat operator-(const TrackedFloat &left, const TrackedFloat &right)
  {
    return apply(left, right, [](float a, float b)
                 { return a - b; });
  }
  TrackedFloat operator*(const TrackedFloat &left, const TrackedFloat &right)
  {
    return apply(left, right, [](float a, float b)
                 { return a * b; });
  }
  TrackedFloat operator/(const TrackedFloat &left, const TrackedFloat &right)
  {
    return apply(left, right, [](float a, float b)
                 { return a / b; });
  }
  TrackedFloat operator-(const TrackedFloat &operand)
  {
    const TrackedFloat::Observation seen = operand.observe();
    return tracked_result(-seen.value, seen.is_initialised);
  }

  bool operator<(const TrackedFloat &left, const TrackedFloat &right)
  {
    return compare(left, right, [](float a, float b)
                   { return a < b; });
  }
  bool operator>(const TrackedFloat &left, const TrackedFloat &right)
  {
    return compare(left, right, [](float a, float b)
                   { return a > b; });
  }
  bool operator<=(const TrackedFloat &left, const TrackedFloat &right)
  {
    return compare(left, right, [](float a, float b)
                   { return a <= b; });
  }
  bool operator>=(const TrackedFloat &left, const TrackedFloat &right)
  {
    return compare(left, right, [](float a, float b)
                   { return a >= b; });
  }
  // Special case: -Wfloat-equal is switched off for the next two functions.
  // They ARE the kernel's `==` and `!=` on float values, so a float comparison
  // is exactly what they have to perform.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wfloat-equal"
  bool operator==(const TrackedFloat &left, const TrackedFloat &right)
  {
    return compare(left, right, [](float a, float b)
                   { return a == b; });
  }
  bool operator!=(const TrackedFloat &left, const TrackedFloat &right)
  {
    return compare(left, right, [](float a, float b)
                   { return a != b; });
  }
#pragma GCC diagnostic pop

  // HIP defines the device functions min/max(float, float) as fminf/fmaxf and
  // __fmaf_rn as fmaf; the same calls are used here and for plain floats in
  // hip/hip_runtime.h.
  TrackedFloat min(const TrackedFloat &first, const TrackedFloat &second)
  {
    // Special case: the result counts as uninitialised if EITHER operand is,
    // even when the initialised one is the smaller, because which one "won"
    // was decided by looking at garbage.
    return apply(first, second, [](float a, float b)
                 { return std::fmin(a, b); });
  }
  TrackedFloat max(const TrackedFloat &first, const TrackedFloat &second)
  {
    return apply(first, second, [](float a, float b)
                 { return std::fmax(a, b); });
  }
  TrackedFloat __fmaf_rn(const TrackedFloat &multiplicand, const TrackedFloat &multiplier, const TrackedFloat &addend)
  {
    const TrackedFloat::Observation multiplicand_seen = multiplicand.observe();
    const TrackedFloat::Observation multiplier_seen = multiplier.observe();
    const TrackedFloat::Observation addend_seen = addend.observe();
    return tracked_result(std::fma(multiplicand_seen.value, multiplier_seen.value, addend_seen.value),
                          multiplicand_seen.is_initialised && multiplier_seen.is_initialised &&
                              addend_seen.is_initialised);
  }
  TrackedFloat sqrtf(const TrackedFloat &operand)
  {
    const TrackedFloat::Observation seen = operand.observe();
    return tracked_result(std::sqrt(seen.value), seen.is_initialised);
  }

  SharedMemoryDeclarationMarker::SharedMemoryDeclarationMarker(const char *declaring_file, int declaring_line)
  {
    open_shared_memory_declaration(declaring_file, declaring_line);
  }

} // namespace warp_emulator
