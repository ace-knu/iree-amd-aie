// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_AMD_AIE_DRIVER_AMDXDNA_DEVICE_INTERNAL_H_
#define IREE_AMD_AIE_DRIVER_AMDXDNA_DEVICE_INTERNAL_H_

#include <cstdint>
#include <memory>
#include <vector>

#include "iree-amd-aie/driver/amdxdna/device.h"
#include "iree-amd-aie/driver/amdxdna/native.h"
#include "iree/base/api.h"

// Returns a shared native context for the (non-empty) control-packet bootstrap
// `pdi` and CU/export name, creating and caching it on first use. Linux KMQ
// contexts currently register one CU name, so the cache key includes both PDI
// bytes and the name used to create the context.
iree_status_t iree_hal_amdxdna_device_get_or_create_context(
    iree_hal_amdxdna_device* device, iree_const_byte_span_t pdi,
    iree_string_view_t kernel_name,
    std::shared_ptr<iree_hal_amdxdna_native_context_t>* out_context);

// Returns a hardware context (and its CU index) for a non-control-packet
// dispatch from the device's bounded LRU of reusable contexts, creating it on a
// miss and evicting the least recently used one when full. `pdi_hash` is the
// precomputed hash of `pdi`; the key is the PDI bytes alone, and `kernel_name`
// only names the CU when a context is created. Only valid when
// `device->context_reuse` > 0.
iree_status_t iree_hal_amdxdna_device_acquire_reusable_context(
    iree_hal_amdxdna_device* device, iree_const_byte_span_t pdi,
    uint64_t pdi_hash, iree_string_view_t kernel_name,
    std::shared_ptr<iree_hal_amdxdna_native_context_t>* out_context,
    iree_hal_amdxdna_native_cu_index_t* out_cu_index);

// 64-bit FNV-1a hash of PDI bytes (the reusable-context cache key).
uint64_t iree_hal_amdxdna_hash_pdi(const std::vector<uint8_t>& pdi);

#endif  // IREE_AMD_AIE_DRIVER_AMDXDNA_DEVICE_INTERNAL_H_
