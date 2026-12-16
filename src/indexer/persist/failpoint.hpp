// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Failure injection for the checkpoint path, for tests. C++ tests call set(); other processes set
// RADIXSHMEM_FAILPOINTS, which is read once at load: "site=action:value[@skip][*times];...",
// action error (value = errno), exit (exit status) or sleep (milliseconds).
// Example: "ckpt.write=error:28*1;ckpt.before_rename=exit:77@1".

#pragma once

#include <atomic>
#include <cstdint>
#include <string>

namespace radixshmem::persist::fp {

// Syscall sites: an error makes the call fail with that errno without doing it (close still closes).
inline constexpr const char* OPEN = "ckpt.open";
inline constexpr const char* FSTAT = "ckpt.fstat";
inline constexpr const char* READ = "ckpt.read";
inline constexpr const char* WRITE = "ckpt.write";
inline constexpr const char* FSYNC = "ckpt.fsync";         // the file, not the directory
inline constexpr const char* CLOSE = "ckpt.close";         // the .tmp written by write_checkpoint
inline constexpr const char* RENAME = "ckpt.rename";
inline constexpr const char* UNLINK = "ckpt.unlink";
inline constexpr const char* DIR_FSYNC = "ckpt.dir_fsync";
// The slot meta file, read at bring-up (slot_meta.hpp); ckpt.* sites do not fire there.
inline constexpr const char* META_OPEN = "meta.open";
inline constexpr const char* META_FSTAT = "meta.fstat";
inline constexpr const char* META_READ = "meta.read";       // the header, then each pool's array
inline constexpr const char* META_CLEAR = "meta.clear";
// Points: error is ignored.
inline constexpr const char* EXPORT = "ckpt.export";              // read lock held, before the walk
inline constexpr const char* BEFORE_RENAME = "ckpt.before_rename";  // .tmp written and closed
inline constexpr const char* AFTER_RENAME = "ckpt.after_rename";    // before the directory fsync
inline constexpr const char* AFTER_FAILURE = "ckpt.after_failure";  // PersistWorker counted a failure
inline constexpr const char* ATTACH_UNLOCKED = "fence.attach_unlocked";  // no lock file, before the open

enum class Action : uint8_t { ERROR, EXIT, SLEEP };

struct Spec {
    Action   action = Action::ERROR;
    int      value = 0;     // errno, exit status or milliseconds
    uint32_t skip = 0;      // hits that pass before the first firing
    uint32_t times = 0;     // firings before the site disarms itself; 0 = no limit
};

// Throws std::invalid_argument for an unknown site or a bad value.
void set(const std::string& site, const Spec& spec);
void clear(const std::string& site);
void clear_all();
uint64_t fired(const std::string& site);   // since the last set() of this site
// The RADIXSHMEM_FAILPOINTS syntax; throws std::invalid_argument on a bad entry, setting none.
void set_from_string(const std::string& text);

namespace detail {
extern std::atomic<int> g_armed;   // sites set and not yet disarmed
int fire(const char* site);
}

// 0, or the errno an error action injects. Logs each firing to stderr; exit calls _exit().
inline int hit(const char* site) {
    if (detail::g_armed.load(std::memory_order_relaxed) == 0) return 0;
    return detail::fire(site);
}

} // namespace radixshmem::persist::fp
