// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>

namespace radixshmem::persist {

// Keep this alive until all writes have drained. After fork, only the last close
// of the shared open file description should release the lock.
class WriterLock {
public:
    explicit WriterLock(const std::string& region);                 // shared, before opening the tree
    WriterLock(const std::string& region, double wait_s);           // exclusive, server bootstrap
    ~WriterLock();
    WriterLock(const WriterLock&) = delete;
    WriterLock& operator=(const WriterLock&) = delete;

private:
    const int fd_;
};

} // namespace radixshmem::persist
