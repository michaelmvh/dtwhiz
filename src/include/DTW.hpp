/*
// Not a contribution
// Changes made by NVIDIA CORPORATION & AFFILIATES enabling <XYZ> or otherwise
documented as
// NVIDIA-proprietary are not a contribution and subject to the following terms
and conditions:
 * SPDX-FileCopyrightText: Copyright (c) <year> NVIDIA CORPORATION & AFFILIATES.
All rights reserved.
 * SPDX-License-Identifier: LicenseRef-NvidiaProprietary
 *
 * NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
 * property and proprietary rights in and to this material, related
 * documentation and any modifications thereto. Any use, reproduction,
 * disclosure or distribution of this material and related documentation
 * without an express license agreement from NVIDIA CORPORATION or
 * its affiliates is strictly prohibited.
 # SPDX-FileCopyrightText: Copyright (c) <year> NVIDIA CORPORATION & AFFILIATES.
All rights reserved. # SPDX-License-Identifier: LicenseRef-NvidiaProprietary
 #
 # NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
 # property and proprietary rights in and to this material, related
 # documentation and any modifications thereto. Any use, reproduction,
 # disclosure or distribution of this material and related documentation
 # without an express license agreement from NVIDIA CORPORATION or
 # its affiliates is strictly prohibited.
 */
#ifndef DTW_HPP
#define DTW_HPP
#include <hip/hip_runtime.h>
#include "datatypes.hpp"
namespace FullDTW
{

// The kernel lives in DTW.cpp and is included here on purpose, inside the namespace.
#include "DTW.cpp" // NOLINT(bugprone-suspicious-include)

  template <typename val_t, typename idx_t>

  __host__ void distances(val_t *ref, val_t *query, val_t *dists,
                          idx_t num_entries, hipStream_t stream,
                          val_t *device_last_row
  // MQ Debugging
#ifdef HIP_DEBUG
                          ,
                          float4 *d_debug_data
#endif
  )
  {
    // <<<grid_dim, block_dim, shared_mem, stream>>>
    // so, num_entries number of blocks per grid, and WARP_SIZE threads per block
    DTW<idx_t, val_t><<<static_cast<uint32_t>(num_entries), WARP_SIZE, 0, stream>>>(
        ref, query, dists, num_entries, device_last_row
#ifdef HIP_DEBUG
        ,
        d_debug_data
#endif
    );
  }

} // namespace FullDTW

#endif
