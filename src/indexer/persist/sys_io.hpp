// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Syscall helpers for the persistence files. Each returns 0 or an errno; pread_all can also return
// SHORT_READ. open, pread, pwrite, ftruncate, fsync and fdatasync retry EINTR. Each first fires the
// failpoint `site` (nullptr = none), whose error fails the call without doing it.

#pragma once

#include "failpoint.hpp"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace radixshmem::persist::sys {

inline constexpr size_t IO_CHUNK = size_t(1) << 30;
inline constexpr int SHORT_READ = -1;   // pread_all: the file ended before len bytes

inline int open_file(const std::string& path, int flags, mode_t mode, int& fd, const char* site) {
    fd = -1;
    if (const int e = fp::hit(site)) return e;
    do { fd = ::open(path.c_str(), flags, mode); } while (fd < 0 && errno == EINTR);
    return fd < 0 ? errno : 0;
}

inline int fstat_fd(int fd, struct stat& st, const char* site) {
    if (const int e = fp::hit(site)) return e;
    return ::fstat(fd, &st) != 0 ? errno : 0;
}

inline int pwrite_all(int fd, const uint8_t* p, size_t len, uint64_t off, const char* site) {
    if (const int e = fp::hit(site)) return e;
    while (len > 0) {
        const ssize_t w = ::pwrite(fd, p, std::min(len, IO_CHUNK), (off_t)off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return errno;
        }
        if (w == 0) return EIO;
        p += w;
        off += (uint64_t)w;
        len -= (size_t)w;
    }
    return 0;
}

inline int pread_all(int fd, uint8_t* p, size_t len, uint64_t off, const char* site) {
    if (const int e = fp::hit(site)) return e;
    while (len > 0) {
        const ssize_t r = ::pread(fd, p, std::min(len, IO_CHUNK), (off_t)off);
        if (r < 0) {
            if (errno == EINTR) continue;
            return errno;
        }
        if (r == 0) return SHORT_READ;
        p += r;
        off += (uint64_t)r;
        len -= (size_t)r;
    }
    return 0;
}

inline int ftruncate_fd(int fd, uint64_t len, const char* site) {
    if (const int e = fp::hit(site)) return e;
    while (::ftruncate(fd, (off_t)len) != 0)
        if (errno != EINTR) return errno;
    return 0;
}

inline int fsync_fd(int fd, const char* site) {
    if (const int e = fp::hit(site)) return e;
    while (::fsync(fd) != 0)
        if (errno != EINTR) return errno;
    return 0;
}

inline int fdatasync_fd(int fd, const char* site) {
    if (const int e = fp::hit(site)) return e;
    while (::fdatasync(fd) != 0)
        if (errno != EINTR) return errno;
    return 0;
}

// Closes fd even when the failpoint injects an error; Linux has closed it even on EINTR.
inline int close_fd(int fd, const char* site) {
    const int injected = fp::hit(site);
    if (::close(fd) != 0 && errno != EINTR) return errno;
    return injected;
}

inline int rename_file(const std::string& from, const std::string& to, const char* site) {
    if (const int e = fp::hit(site)) return e;
    return ::rename(from.c_str(), to.c_str()) != 0 ? errno : 0;
}

inline int unlink_file(const std::string& path, const char* site) {
    if (const int e = fp::hit(site)) return e;
    return ::unlink(path.c_str()) != 0 ? errno : 0;
}

// The failpoint fires once, at the open.
inline int fsync_dir(const std::string& dir, const char* site) {
    int fd = -1;
    if (const int e = open_file(dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC, 0, fd, site)) return e;
    const int e = fsync_fd(fd, nullptr);
    close_fd(fd, nullptr);
    return e;
}

// The directory part of path, "." when there is none.
inline std::string dir_of(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    if (slash == std::string::npos) return ".";
    return slash == 0 ? "/" : path.substr(0, slash);
}

struct FdCloser {
    int fd;
    ~FdCloser() {
        if (fd >= 0) close_fd(fd, nullptr);
    }
};

} // namespace radixshmem::persist::sys
