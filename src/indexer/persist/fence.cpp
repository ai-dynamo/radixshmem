// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "fence.hpp"
#include "sys_io.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <sys/file.h>
#include <system_error>
#include <thread>
#include <utility>

namespace radixshmem::persist {
namespace {

int acquire(const std::string& region, bool exclusive, double wait_s) {
    const auto first = region.find_first_not_of('/');
    if (first == std::string::npos || region.find('\0') != std::string::npos)
        throw std::invalid_argument("writer fence needs a valid region name");
    if (!std::isfinite(wait_s) || wait_s < 0)
        throw std::invalid_argument("persist_fence_wait_s must be finite and nonnegative");
    std::string stem = region.substr(first);
    std::replace(stem.begin(), stem.end(), '/', '_');
    const std::string path = "/dev/shm/" + stem + ".lock";
    // Unlike the region this inode must survive every restart.
    sys::FdCloser file{-1};
    const int flags = O_CREAT | O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK;
    if (int e = sys::open_file(path, flags, 0666, file.fd, nullptr))
        throw std::system_error(e, std::generic_category(), "open writer fence " + path);
    struct stat st{};
    if (int e = sys::fstat_fd(file.fd, st, nullptr))
        throw std::system_error(e, std::generic_category(), "stat writer fence " + path);
    if (!S_ISREG(st.st_mode))
        throw std::runtime_error("expected a regular writer fence file at " + path);

    using namespace std::chrono;
    if (exclusive)
        std::fprintf(stderr, "[RadixServer] writer fence %s (wait %.3g s). All writers must "
                             "share this /dev/shm mount.\n", path.c_str(), wait_s);
    const auto start = steady_clock::now();
    while (::flock(file.fd, exclusive ? LOCK_EX | LOCK_NB : LOCK_SH) < 0) {
        const int e = errno;
        if (e == EINTR && !exclusive) continue;
        if (!exclusive || (e != EWOULDBLOCK && e != EINTR))
            throw std::system_error(e, std::generic_category(), "flock writer fence " + path);
        const double left = wait_s - duration<double>(steady_clock::now() - start).count();
        if (left <= 0)
            throw std::runtime_error("writer fence timed out: old clients still hold " + path +
                                     ". Drain writes and close old clients, then retry Configure");
        std::this_thread::sleep_for(duration<double>(std::min(0.01, left)));
    }
    return std::exchange(file.fd, -1);
}

} // namespace

WriterLock::WriterLock(const std::string& region) : fd_(acquire(region, false, 0)) {}
WriterLock::WriterLock(const std::string& region, double wait_s) : fd_(acquire(region, true, wait_s)) {}
WriterLock::~WriterLock() { ::close(fd_); }

} // namespace radixshmem::persist
