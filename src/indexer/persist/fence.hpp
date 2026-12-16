// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <memory>
#include <string>

namespace radixshmem::persist {

// Hold until writes drain. After fork, the last close releases the lock.
class WriterLock {
public:
    explicit WriterLock(const std::string& region);                 // shared, creates if absent
    // Exclusive bootstrap lock. Setting *cancel interrupts the wait.
    WriterLock(const std::string& region, double wait_s, const std::atomic<bool>* cancel = nullptr);
    // Shared attach lock, or nullptr if absent.
    static std::unique_ptr<WriterLock> if_present(const std::string& region);
    // Only ENOENT means absent.
    static bool file_exists(const std::string& region);
    ~WriterLock();
    WriterLock(const WriterLock&) = delete;
    WriterLock& operator=(const WriterLock&) = delete;

private:
    explicit WriterLock(int fd) : fd_(fd) {}
    const int fd_;
};

} // namespace radixshmem::persist
