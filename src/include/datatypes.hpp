#ifndef DATATYPES
#define DATATYPES
#include "common.hpp"
//-------------global datatypes---------------------------//
using value_t = float;   // data type for values
using index_t = int64_t; // data type for indices
using label_t = int8_t;  // data type for label
using idxt = int;
using raw_t = float;

struct ref_coefficients
{
  value_ht coeff1; // coeff2;
};
using reference_coefficients = ref_coefficients;

#endif
