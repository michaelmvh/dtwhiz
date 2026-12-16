// The plain, one-cell-at-a-time dynamic time warping that the kernel's results
// are compared against.
#ifndef CPU_EMULATION_REFERENCE_DTW_HPP
#define CPU_EMULATION_REFERENCE_DTW_HPP

#include <span>
#include <vector>

// The whole cost matrix of one global alignment. Rows are query values,
// columns are reference values, as in the kernel's debug output.
class ReferenceAlignment
{
public:
  ReferenceAlignment(int reference_length, int query_length);

  [[nodiscard]] int reference_length() const { return reference_length_; }
  [[nodiscard]] int query_length() const { return query_length_; }

  // The cost of the best path from cell (0, 0) to this cell.
  [[nodiscard]] float cost(int query_index, int reference_index) const;
  // The three neighbours a cell is computed from, with the values the kernel
  // must use where the neighbour is outside the matrix: infinity, except for
  // the diagonal neighbour of cell (0, 0), which is 0 (the alignment is
  // global, so every path starts there).
  [[nodiscard]] float cost_to_the_left(int query_index, int reference_index) const;
  [[nodiscard]] float cost_above(int query_index, int reference_index) const;
  [[nodiscard]] float cost_on_the_diagonal(int query_index, int reference_index) const;

  // The alignment's result: the bottom-right cell.
  [[nodiscard]] float distance() const { return cost(query_length_ - 1, reference_length_ - 1); }

  void set_cost(int query_index, int reference_index, float new_cost);

private:
  int reference_length_;
  int query_length_;
  std::vector<float> costs_; // row by row
};

// cost(q, r) = (reference[r] - query[q])^2 + min(left, above, diagonal), or
// without `left` when reference deletions are forbidden (the kernel's
// NO_REF_DEL build). `reference` is in its natural order.
ReferenceAlignment align_with_reference_dtw(std::span<const float> reference, std::span<const float> query,
                                            bool forbid_reference_deletion);

#endif
