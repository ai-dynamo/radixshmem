// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Return zero or errno. pread_all also reports SHORT_READ at early EOF.

#pragma once

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace radixshmem::persist::sys {

inline constexpr size_t IO_CHUNK = size_t(1) << 30;
inline constexpr int SHORT_READ = -1;

inline int open_file(const std::string& path, int flags, mode_t mode, int& fd) {
    do { fd = ::open(path.c_str(), flags, mode); } while (fd < 0 && errno == EINTR);
    return fd < 0 ? errno : 0;
}

inline int fstat_fd(int fd, struct stat& st) {
    return ::fstat(fd, &st) != 0 ? errno : 0;
}

inline int pwrite_all(int fd, const uint8_t* p, size_t len, uint64_t off) {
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

inline int pread_all(int fd, uint8_t* p, size_t len, uint64_t off) {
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

inline int ftruncate_fd(int fd, uint64_t len) {
    while (::ftruncate(fd, (off_t)len) != 0)
        if (errno != EINTR) return errno;
    return 0;
}

inline int punch_hole(int fd, uint64_t off, uint64_t len) {
    while (::fallocate(fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, (off_t)off, (off_t)len) != 0)
        if (errno != EINTR) return errno;
    return 0;
}

inline int fsync_fd(int fd) {
    while (::fsync(fd) != 0)
        if (errno != EINTR) return errno;
    return 0;
}

inline int fdatasync_fd(int fd) {
    while (::fdatasync(fd) != 0)
        if (errno != EINTR) return errno;
    return 0;
}

// Linux releases the fd on EINTR.
inline int close_fd(int fd) {
    if (::close(fd) != 0 && errno != EINTR) return errno;
    return 0;
}

inline int rename_file(const std::string& from, const std::string& to) {
    return ::rename(from.c_str(), to.c_str()) != 0 ? errno : 0;
}

inline int unlink_file(const std::string& path) {
    return ::unlink(path.c_str()) != 0 ? errno : 0;
}

inline int fsync_dir(const std::string& dir) {
    int fd = -1;
    if (const int e = open_file(dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC, 0, fd)) return e;
    const int e = fsync_fd(fd);
    close_fd(fd);
    return e;
}

inline std::string dir_of(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    if (slash == std::string::npos) return ".";
    return slash == 0 ? "/" : path.substr(0, slash);
}

struct FdCloser {
    int fd;
    ~FdCloser() {
        if (fd >= 0) close_fd(fd);
    }
};

} // namespace radixshmem::persist::sys
