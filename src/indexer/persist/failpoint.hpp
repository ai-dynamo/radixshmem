// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Fault injection builds read RADIXSHMEM_FAILPOINTS once at load time.
// Separate site=action:value[@skip][*times] entries with semicolons.

#pragma once

#if RADIXSHMEM_ENABLE_FAILPOINTS
#include <atomic>
#include <cstdint>
#include <string>
#endif

namespace radixshmem::persist::fp {

// Injected errors skip all syscalls except close().
inline constexpr const char* OPEN = "ckpt.open";
inline constexpr const char* FSTAT = "ckpt.fstat";
inline constexpr const char* READ = "ckpt.read";
inline constexpr const char* WRITE = "ckpt.write";
inline constexpr const char* FSYNC = "ckpt.fsync";         // checkpoint file
inline constexpr const char* CLOSE = "ckpt.close";         // temporary file
inline constexpr const char* RENAME = "ckpt.rename";
inline constexpr const char* UNLINK = "ckpt.unlink";
inline constexpr const char* DIR_FSYNC = "ckpt.dir_fsync";
// Slot metadata uses separate failpoints.
inline constexpr const char* META_OPEN = "meta.open";
inline constexpr const char* META_FSTAT = "meta.fstat";
inline constexpr const char* META_READ = "meta.read";       // header, then each pool
inline constexpr const char* META_CLEAR = "meta.clear";
// These sites ignore injected errors.
inline constexpr const char* EXPORT = "ckpt.export";              // under the read lock
inline constexpr const char* BEFORE_RENAME = "ckpt.before_rename";  // after closing .tmp
inline constexpr const char* AFTER_RENAME = "ckpt.after_rename";    // before directory fsync
inline constexpr const char* AFTER_FAILURE = "ckpt.after_failure";  // after counting the failure
inline constexpr const char* ATTACH_UNLOCKED = "fence.attach_unlocked";  // before opening shm

#if RADIXSHMEM_ENABLE_FAILPOINTS

enum class Action : uint8_t { ERROR, EXIT, SLEEP };

struct Spec {
    Action   action = Action::ERROR;
    int      value = 0;     // errno, exit status or milliseconds
    uint32_t skip = 0;      // initial hits to skip
    uint32_t times = 0;     // 0 means unlimited
};

// Reject unknown sites and invalid values.
void set(const std::string& site, const Spec& spec);
void clear(const std::string& site);
void clear_all();
uint64_t fired(const std::string& site);   // since the last set()
// Validate all entries before arming any.
void set_from_string(const std::string& text);

namespace detail {
extern std::atomic<int> g_armed;   // armed site count
int fire(const char* site);
}

// Return the injected errno or zero. EXIT calls _exit().
inline int hit(const char* site) {
    if (detail::g_armed.load(std::memory_order_relaxed) == 0) return 0;
    return detail::fire(site);
}

#else

constexpr int hit(const char*) noexcept { return 0; }

#endif

} // namespace radixshmem::persist::fp
