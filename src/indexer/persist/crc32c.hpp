// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

namespace radixshmem::persist {

// Start with zero or pass the previous CRC32C to continue.
uint32_t crc32c(uint32_t crc, const void* data, size_t len);

} // namespace radixshmem::persist
