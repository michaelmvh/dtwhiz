#ifndef DATATYPES
#define DATATYPES
#include <cstdint>

//-------------global datatypes---------------------------//
// A signal sample (reference or query) or a DTW cost: all are 32-bit floats,
// on the host and on the device.
using value_t = float;
using index_t = int64_t; // data type for indices
using idxt = int;

#endif
