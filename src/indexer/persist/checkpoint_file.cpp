// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "checkpoint_file.hpp"
#include "failpoint.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace radixshmem::persist {
namespace {

constexpr size_t IO_CHUNK = size_t(1) << 30;

// Every syscall goes through one of these helpers, each with a failpoint (failpoint.hpp).
// Each returns 0 or the errno.
int sys_open(const std::string& path, int flags, mode_t mode, int& fd,
             const char* site = fp::OPEN) {
    fd = -1;
    if (const int e = fp::hit(site)) return e;
    do { fd = ::open(path.c_str(), flags, mode); } while (fd < 0 && errno == EINTR);
    return fd < 0 ? errno : 0;
}

int sys_fstat(int fd, struct stat& st) {
    if (const int e = fp::hit(fp::FSTAT)) return e;
    return ::fstat(fd, &st) != 0 ? errno : 0;
}

int sys_write_all(int fd, const uint8_t* p, size_t len) {
    if (const int e = fp::hit(fp::WRITE)) return e;
    while (len > 0) {
        const ssize_t w = ::write(fd, p, std::min(len, IO_CHUNK));
        if (w < 0) {
            if (errno == EINTR) continue;
            return errno;
        }
        if (w == 0) return EIO;
        p += w;
        len -= (size_t)w;
    }
    return 0;
}

int sys_read_all(int fd, uint8_t* p, size_t len) {   // from offset 0; EIO when the file is short
    if (const int e = fp::hit(fp::READ)) return e;
    off_t off = 0;
    while (len > 0) {
        const ssize_t r = ::pread(fd, p, std::min(len, IO_CHUNK), off);
        if (r < 0) {
            if (errno == EINTR) continue;
            return errno;
        }
        if (r == 0) return EIO;
        p += r;
        off += r;
        len -= (size_t)r;
    }
    return 0;
}

int sys_fsync(int fd, const char* site = fp::FSYNC) {
    if (const int e = fp::hit(site)) return e;
    while (::fsync(fd) != 0)
        if (errno != EINTR) return errno;
    return 0;
}

int sys_close(int fd, const char* site = nullptr) {   // Linux has closed the fd even on EINTR
    const int injected = fp::hit(site);
    if (::close(fd) != 0 && errno != EINTR) return errno;
    return injected;
}

int sys_rename(const std::string& from, const std::string& to) {
    if (const int e = fp::hit(fp::RENAME)) return e;
    return ::rename(from.c_str(), to.c_str()) != 0 ? errno : 0;
}

int sys_unlink(const std::string& path) {
    if (const int e = fp::hit(fp::UNLINK)) return e;
    return ::unlink(path.c_str()) != 0 ? errno : 0;
}

int fsync_dir(const std::string& dir) {
    int fd = -1;
    if (const int e = sys_open(dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC, 0, fd, fp::DIR_FSYNC))
        return e;
    const int e = sys_fsync(fd, nullptr);
    sys_close(fd);
    return e;
}

struct FdCloser {
    int fd;
    ~FdCloser() { sys_close(fd); }
};

LoadResult load_failure(LoadStatus s, int err, std::string reason) {
    LoadResult r;
    r.status = s;
    r.err = err;
    r.reason = std::move(reason);
    return r;
}

LoadResult io_error(int e, const std::string& what) {
    return load_failure(LoadStatus::IO_ERROR, e, what + ": " + strerror(e));
}

} // namespace

CkptPaths ckpt_paths(const std::string& dir, const std::string& stem) {
    CkptPaths p;
    p.dir = dir.empty() ? "." : dir;
    const std::string base = p.dir + (p.dir.back() == '/' ? "" : "/") + stem + ".ckpt";
    p.ckpt = base;
    p.tmp = base + ".tmp";
    p.bad = base + ".bad";
    return p;
}

const char* load_status_name(LoadStatus s) {
    switch (s) {
        case LoadStatus::ABSENT:   return "ABSENT";
        case LoadStatus::IO_ERROR: return "IO_ERROR";
        case LoadStatus::CORRUPT:  return "CORRUPT";
        case LoadStatus::OK:       return "OK";
    }
    return "?";
}

const char* io_operation_name(IoOperation s) {
    switch (s) {
        case IoOperation::NONE:      return "none";
        case IoOperation::OPEN:      return "open";
        case IoOperation::WRITE:     return "write";
        case IoOperation::FSYNC:     return "fsync";
        case IoOperation::CLOSE:     return "close";
        case IoOperation::RENAME:    return "rename";
        case IoOperation::UNLINK:    return "unlink";
        case IoOperation::DIR_FSYNC: return "dir_fsync";
    }
    return "?";
}

LoadResult load_checkpoint(const std::string& dir, const std::string& stem) {
    const CkptPaths path = ckpt_paths(dir, stem);
    // Never read; the next write replaces it, so a failure here is only logged.
    if (const int e = sys_unlink(path.tmp); e != 0 && e != ENOENT)
        fprintf(stderr, "[radixshmem] checkpoint: cannot remove %s: %s\n", path.tmp.c_str(),
                strerror(e));
    // An unlink or rename whose dir fsync failed can be undone by power loss; decide on disk state.
    if (const int e = fsync_dir(path.dir)) return io_error(e, "fsync " + path.dir);

    int fd = -1;
    // O_NONBLOCK: opening a FIFO must not wait for a writer; it is rejected below.
    if (const int e = sys_open(path.ckpt, O_RDONLY | O_CLOEXEC | O_NONBLOCK, 0, fd)) {
        if (e == ENOENT) return load_failure(LoadStatus::ABSENT, 0, "");
        return io_error(e, "open " + path.ckpt);
    }
    FdCloser closer{fd};
    struct stat st;
    if (const int e = sys_fstat(fd, st)) return io_error(e, "fstat " + path.ckpt);
    if (!S_ISREG(st.st_mode))
        return load_failure(LoadStatus::IO_ERROR, EINVAL, path.ckpt + " is not a regular file");
    const uint64_t size = (uint64_t)st.st_size;

    // Magic, version and size on the first bytes, so a file of the wrong size is not read whole.
    uint8_t first[CKPT_SIZE_FIELDS_END];
    const size_t first_len = (size_t)std::min<uint64_t>(size, sizeof(first));
    if (const int e = sys_read_all(fd, first, first_len)) return io_error(e, "read " + path.ckpt);
    std::string why = check_magic_and_size(first, first_len, size);
    if (!why.empty()) return load_failure(LoadStatus::CORRUPT, 0, why);

    ByteBuffer buf;
    uint8_t* p = buf.grow(size);
    if (p == nullptr)
        return io_error(ENOMEM, "allocate " + std::to_string(size) + " bytes for " + path.ckpt);
    if (const int e = sys_read_all(fd, p, size)) return io_error(e, "read " + path.ckpt);
    auto ckpt = std::make_shared<LoadedCheckpoint>();
    why = ckpt->parse(std::move(buf));
    if (!why.empty()) return load_failure(LoadStatus::CORRUPT, 0, why);
    LoadResult r;
    r.status = LoadStatus::OK;
    r.ckpt = std::move(ckpt);
    return r;
}

IoResult write_checkpoint(const std::string& dir, const std::string& stem, const uint8_t* data,
                          size_t len) {
    const CkptPaths path = ckpt_paths(dir, stem);
    // O_EXCL on a fresh name: a symlink or FIFO left at .tmp is neither followed nor opened.
    if (const int e = sys_unlink(path.tmp); e != 0 && e != ENOENT) return {IoOperation::UNLINK, e};
    int fd = -1;
    if (const int e = sys_open(path.tmp, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644, fd))
        return {IoOperation::OPEN, e};
    IoResult r;
    if (const int e = sys_write_all(fd, data, len)) r = {IoOperation::WRITE, e};
    if (r.ok()) {
        if (const int e = sys_fsync(fd)) r = {IoOperation::FSYNC, e};
    }
    if (const int e = sys_close(fd, fp::CLOSE); e != 0 && r.ok()) r = {IoOperation::CLOSE, e};
    if (r.ok()) {
        fp::hit(fp::BEFORE_RENAME);
        if (const int e = sys_rename(path.tmp, path.ckpt)) r = {IoOperation::RENAME, e};
    }
    if (!r.ok()) {
        sys_unlink(path.tmp);   // only two copies fit the space budget
        return r;
    }
    fp::hit(fp::AFTER_RENAME);
    if (const int e = fsync_dir(path.dir)) return {IoOperation::DIR_FSYNC, e};
    return r;
}

IoResult write_empty_checkpoint(const std::string& dir, const std::string& stem,
                                const CkptMeta& meta) {
    CheckpointImage img(meta.geometry.size());
    img.finish(meta);
    return write_checkpoint(dir, stem, img.data(), img.size());
}

IoResult remove_checkpoint(const std::string& dir, const std::string& stem) {
    const CkptPaths path = ckpt_paths(dir, stem);
    if (const int e = sys_unlink(path.ckpt); e != 0 && e != ENOENT) return {IoOperation::UNLINK, e};
    if (const int e = fsync_dir(path.dir)) return {IoOperation::DIR_FSYNC, e};
    return {};
}

IoResult quarantine_checkpoint(const std::string& dir, const std::string& stem) {
    const CkptPaths path = ckpt_paths(dir, stem);
    if (const int e = sys_rename(path.ckpt, path.bad)) return {IoOperation::RENAME, e};
    return {};
}

} // namespace radixshmem::persist
