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

enum class Mode { IF_PRESENT, SHARED, EXCLUSIVE };

// With fs.protected_regular, O_CREAT on another user's file in sticky /dev/shm fails
// with EACCES, so only a missing file is opened with O_CREAT.
int open_lock(const std::string& path, bool create, int& fd) {
    const int flags = O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK;
    for (;;) {
        int e = sys::open_file(path, flags, 0, fd, nullptr);
        if (e != ENOENT || !create) return e;
        e = sys::open_file(path, flags | O_CREAT | O_EXCL, 0666, fd, nullptr);
        if (e != EEXIST) return e;
    }
}

std::string lock_path(const std::string& region) {
    const auto first = region.find_first_not_of('/');
    if (first == std::string::npos || region.find('\0') != std::string::npos)
        throw std::invalid_argument("writer fence needs a valid region name");
    std::string stem = region.substr(first);
    std::replace(stem.begin(), stem.end(), '/', '_');
    return "/dev/shm/" + stem + ".lock";
}

// Returns -1 only for IF_PRESENT when the file does not exist.
int acquire(const std::string& region, Mode mode, double wait_s, const std::atomic<bool>* cancel) {
    const std::string path = lock_path(region);
    if (!std::isfinite(wait_s) || wait_s < 0)
        throw std::invalid_argument("persist_fence_wait_s must be finite and nonnegative");
    // Unlike the region this inode must survive every restart.
    sys::FdCloser file{-1};
    if (int e = open_lock(path, mode != Mode::IF_PRESENT, file.fd)) {
        if (e == ENOENT && mode == Mode::IF_PRESENT) return -1;
        throw std::system_error(e, std::generic_category(), "open writer fence " + path);
    }
    struct stat st{};
    if (int e = sys::fstat_fd(file.fd, st, nullptr))
        throw std::system_error(e, std::generic_category(), "stat writer fence " + path);
    if (!S_ISREG(st.st_mode))
        throw std::runtime_error("expected a regular writer fence file at " + path);

    using namespace std::chrono;
    const bool exclusive = mode == Mode::EXCLUSIVE;
    if (exclusive)
        std::fprintf(stderr, "[RadixServer] writer fence %s (wait %.3g s). All writers must "
                             "share this /dev/shm mount.\n", path.c_str(), wait_s);
    const auto start = steady_clock::now();
    while (::flock(file.fd, exclusive ? LOCK_EX | LOCK_NB : LOCK_SH) < 0) {
        const int e = errno;
        if (e == EINTR && !exclusive) continue;
        if (!exclusive || (e != EWOULDBLOCK && e != EINTR))
            throw std::system_error(e, std::generic_category(), "flock writer fence " + path);
        if (cancel && cancel->load(std::memory_order_relaxed))
            throw std::runtime_error("writer fence wait on " + path + " cancelled: the server is closing");
        const double left = wait_s - duration<double>(steady_clock::now() - start).count();
        if (left <= 0)
            throw std::runtime_error("writer fence timed out: old clients still hold " + path +
                                     ". Drain writes and close old clients, then retry Configure");
        std::this_thread::sleep_for(duration<double>(std::min(0.01, left)));
    }
    return std::exchange(file.fd, -1);
}

} // namespace

WriterLock::WriterLock(const std::string& region) : fd_(acquire(region, Mode::SHARED, 0, nullptr)) {}
WriterLock::WriterLock(const std::string& region, double wait_s, const std::atomic<bool>* cancel)
    : fd_(acquire(region, Mode::EXCLUSIVE, wait_s, cancel)) {}

std::unique_ptr<WriterLock> WriterLock::if_present(const std::string& region) {
    sys::FdCloser file{acquire(region, Mode::IF_PRESENT, 0, nullptr)};
    if (file.fd < 0) return nullptr;
    std::unique_ptr<WriterLock> lock(new WriterLock(file.fd));
    file.fd = -1;
    return lock;
}

bool WriterLock::file_exists(const std::string& region) {
    struct stat st{};
    return ::lstat(lock_path(region).c_str(), &st) == 0 || errno != ENOENT;
}

WriterLock::~WriterLock() { ::close(fd_); }

} // namespace radixshmem::persist
