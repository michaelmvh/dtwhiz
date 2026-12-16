// A float that knows whether it was ever given a value, and whose every read
// and write is reported to the MemoryChecker of the running emulated kernel.
//
// The kernel is a template over its value type, so the harness instantiates
// the unmodified kernel source with TrackedFloat in place of float. The
// arithmetic is exactly float arithmetic (see tracked_float.cpp); the extra
// state only observes:
//   * "initialised" is false for a default-constructed value and for the
//     result of any operation with an uninitialised operand, so the harness
//     can tell when garbage reaches a result;
//   * the address of every value that is read or written is checked against
//     the registered device buffers (bounds, races between logical threads).
#ifndef WARP_EMULATOR_TRACKED_FLOAT_HPP
#define WARP_EMULATOR_TRACKED_FLOAT_HPP

namespace warp_emulator
{

  class TrackedFloat
  {
  public:
    // Leaves the value uninitialised, like `float x;` in the kernel.
    // Special case: deliberately not inline and not constexpr. It must run at
    // run time for every element of a `__shared__` array so that the emulator
    // can learn where that array lives (see SharedMemoryDeclarationMarker).
    TrackedFloat();

    // Implicit on purpose: the kernel writes `val_t penalty_left = INFINITY;`.
    TrackedFloat(float initial_value) : value_(initial_value), is_initialised_(true) {}

    TrackedFloat(const TrackedFloat &source);
    TrackedFloat &operator=(const TrackedFloat &source);

    // For the harness (host side) only: look at the value without it counting as
    // a read by a logical thread.
    [[nodiscard]] float raw_value() const { return value_; }
    [[nodiscard]] bool is_initialised() const { return is_initialised_; }
    // For the harness only: forget the value, as when a block's shared memory starts out undefined.
    void make_uninitialised();

    struct Observation
    {
      float value;
      bool is_initialised;
    };
    // A checked read: what a logical thread sees when it loads this value.
    [[nodiscard]] Observation observe() const;

  private:
    TrackedFloat(Observation observation) : value_(observation.value), is_initialised_(observation.is_initialised) {}
    friend TrackedFloat tracked_result(float value, bool is_initialised);

    float value_;
    bool is_initialised_;
  };

  // Arithmetic. Each forwards to the same float operation the GPU would execute.
  TrackedFloat operator+(const TrackedFloat &left, const TrackedFloat &right);
  TrackedFloat operator-(const TrackedFloat &left, const TrackedFloat &right);
  TrackedFloat operator*(const TrackedFloat &left, const TrackedFloat &right);
  TrackedFloat operator/(const TrackedFloat &left, const TrackedFloat &right);
  TrackedFloat operator-(const TrackedFloat &operand);

  // Comparisons. Comparing an uninitialised value is recorded as an issue,
  // because the kernel is then deciding something based on garbage.
  bool operator<(const TrackedFloat &left, const TrackedFloat &right);
  bool operator>(const TrackedFloat &left, const TrackedFloat &right);
  bool operator<=(const TrackedFloat &left, const TrackedFloat &right);
  bool operator>=(const TrackedFloat &left, const TrackedFloat &right);
  bool operator==(const TrackedFloat &left, const TrackedFloat &right);
  bool operator!=(const TrackedFloat &left, const TrackedFloat &right);

  // The HIP device math functions the kernel uses (found by argument-dependent
  // lookup when the kernel calls them with TrackedFloat arguments).
  TrackedFloat min(const TrackedFloat &first, const TrackedFloat &second);
  TrackedFloat max(const TrackedFloat &first, const TrackedFloat &second);
  // NOLINTNEXTLINE(bugprone-reserved-identifier): the name is HIP's, and the kernel calls it.
  TrackedFloat __fmaf_rn(const TrackedFloat &multiplicand, const TrackedFloat &multiplier, const TrackedFloat &addend);
  TrackedFloat sqrtf(const TrackedFloat &operand);

  // Put in front of every `__shared__` declaration by the fake HIP header (see
  // hip/hip_runtime.h). Its constructor runs immediately before the constructors
  // of the shared array's elements and tells the emulator that the TrackedFloat
  // values default-constructed next, at consecutive addresses, form one
  // `__shared__` array.
  class SharedMemoryDeclarationMarker
  {
  public:
    SharedMemoryDeclarationMarker(const char *declaring_file = __builtin_FILE(), int declaring_line = __builtin_LINE());
  };

  // The emulated float4 that HIP_DEBUG builds of the kernel write per matrix cell.
  struct EmulatedFloat4
  {
    TrackedFloat x, y, z, w;
  };

  inline EmulatedFloat4 make_emulated_float4(const TrackedFloat &x_component, const TrackedFloat &y_component,
                                             const TrackedFloat &z_component, const TrackedFloat &w_component)
  {
    return EmulatedFloat4{.x = x_component, .y = y_component, .z = z_component, .w = w_component};
  }

} // namespace warp_emulator

#endif
