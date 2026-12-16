#include "reference_dtw.hpp"

#include <cmath>
#include <limits>

namespace
{
  constexpr float infinity = std::numeric_limits<float>::infinity();
}

ReferenceAlignment::ReferenceAlignment(int reference_length, int query_length)
    : reference_length_(reference_length), query_length_(query_length),
      costs_(static_cast<std::size_t>(reference_length) * static_cast<std::size_t>(query_length), infinity)
{
}

float ReferenceAlignment::cost(int query_index, int reference_index) const
{
  return costs_[static_cast<std::size_t>(query_index) * static_cast<std::size_t>(reference_length_) +
                static_cast<std::size_t>(reference_index)];
}

void ReferenceAlignment::set_cost(int query_index, int reference_index, float new_cost)
{
  costs_[static_cast<std::size_t>(query_index) * static_cast<std::size_t>(reference_length_) +
         static_cast<std::size_t>(reference_index)] = new_cost;
}

float ReferenceAlignment::cost_to_the_left(int query_index, int reference_index) const
{
  return (reference_index == 0) ? infinity : cost(query_index, reference_index - 1);
}

float ReferenceAlignment::cost_above(int query_index, int reference_index) const
{
  return (query_index == 0) ? infinity : cost(query_index - 1, reference_index);
}

float ReferenceAlignment::cost_on_the_diagonal(int query_index, int reference_index) const
{
  if (query_index == 0 && reference_index == 0)
  {
    return 0.0f; // special case: where every global alignment starts
  }
  if (query_index == 0 || reference_index == 0)
  {
    return infinity;
  }
  return cost(query_index - 1, reference_index - 1);
}

ReferenceAlignment align_with_reference_dtw(std::span<const float> reference, std::span<const float> query,
                                            bool forbid_reference_deletion)
{
  const int reference_length = static_cast<int>(reference.size());
  const int query_length = static_cast<int>(query.size());
  ReferenceAlignment alignment(reference_length, query_length);
  for (int query_index = 0; query_index < query_length; query_index++)
  {
    for (int reference_index = 0; reference_index < reference_length; reference_index++)
    {
      const float above = alignment.cost_above(query_index, reference_index);
      const float diagonal = alignment.cost_on_the_diagonal(query_index, reference_index);
      float cheapest_way_in = std::fmin(above, diagonal);
      if (!forbid_reference_deletion)
      {
        cheapest_way_in = std::fmin(alignment.cost_to_the_left(query_index, reference_index), cheapest_way_in);
      }
      // Written with the same two fused multiply-adds as cost_of_matrix_cell in
      // the kernel (fma(fma(d, d, 0), 1, min)), i.e. the squared difference and
      // the sum are each rounded once, so that results can be compared bit
      // for bit. A plain `d * d + min` could be contracted by the compiler
      // into ONE fused operation with a different rounding.
      const float difference = reference[static_cast<std::size_t>(reference_index)] -
                               query[static_cast<std::size_t>(query_index)];
      const float squared_difference = std::fma(difference, difference, 0.0f);
      alignment.set_cost(query_index, reference_index, std::fma(squared_difference, 1.0f, cheapest_way_in));
    }
  }
  return alignment;
}
