// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <memory>
#include <string>

namespace radixshmem::persist {

// Keep this alive until all writes have drained. After fork, only the last close
// of the shared open file description should release the lock.
class WriterLock {
public:
    explicit WriterLock(const std::string& region);                 // shared, creates the file
    // Exclusive, for server bootstrap; creates the file. Setting *cancel ends the wait.
    WriterLock(const std::string& region, double wait_s, const std::atomic<bool>* cancel = nullptr);
    // Shared, for attach: nullptr when no persistent server or WriterLock created the file.
    static std::unique_ptr<WriterLock> if_present(const std::string& region);
    // An error other than ENOENT counts as present.
    static bool file_exists(const std::string& region);
    ~WriterLock();
    WriterLock(const WriterLock&) = delete;
    WriterLock& operator=(const WriterLock&) = delete;

private:
    explicit WriterLock(int fd) : fd_(fd) {}
    const int fd_;
};

} // namespace radixshmem::persist
