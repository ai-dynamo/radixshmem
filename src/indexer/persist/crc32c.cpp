// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "crc32c.hpp"

#include <array>
#include <cstring>

namespace radixshmem::persist {
namespace {

using Tables = std::array<std::array<uint32_t, 256>, 8>;

// Slicing-by-8: t[k][b] is the CRC of byte b followed by k zero bytes.
constexpr Tables make_tables() {
    Tables t{};
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int j = 0; j < 8; j++) c = (c >> 1) ^ (0x82F63B78u & (0u - (c & 1u)));
        t[0][i] = c;
    }
    for (int k = 1; k < 8; k++)
        for (uint32_t i = 0; i < 256; i++)
            t[k][i] = (t[k - 1][i] >> 8) ^ t[0][t[k - 1][i] & 0xFFu];
    return t;
}

constexpr Tables kT = make_tables();

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "the 8-byte step assumes little endian");

} // namespace

uint32_t crc32c(uint32_t crc, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t c = ~crc;
    for (; len >= 8; p += 8, len -= 8) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        v ^= c;
        c = kT[7][v & 0xFF] ^ kT[6][(v >> 8) & 0xFF] ^ kT[5][(v >> 16) & 0xFF] ^
            kT[4][(v >> 24) & 0xFF] ^ kT[3][(v >> 32) & 0xFF] ^ kT[2][(v >> 40) & 0xFF] ^
            kT[1][(v >> 48) & 0xFF] ^ kT[0][v >> 56];
    }
    for (; len > 0; p++, len--) c = (c >> 8) ^ kT[0][(c ^ *p) & 0xFF];
    return ~c;
}

} // namespace radixshmem::persist
