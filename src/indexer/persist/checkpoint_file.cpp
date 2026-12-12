// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "checkpoint_file.hpp"
#include "failpoint.hpp"
#include "sys_io.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>

namespace radixshmem::persist {
namespace {

// Every syscall goes through sys_io.hpp with its ckpt.* failpoint (failpoint.hpp).
int read_all(int fd, uint8_t* p, size_t len) {   // from offset 0; EIO when the file is short
    const int e = sys::pread_all(fd, p, len, 0, fp::READ);
    return e == sys::SHORT_READ ? EIO : e;
}

int fsync_dir(const std::string& dir) { return sys::fsync_dir(dir, fp::DIR_FSYNC); }
int unlink_file(const std::string& path) { return sys::unlink_file(path, fp::UNLINK); }
int rename_file(const std::string& from, const std::string& to) {
    return sys::rename_file(from, to, fp::RENAME);
}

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
    if (const int e = unlink_file(path.tmp); e != 0 && e != ENOENT)
        fprintf(stderr, "[radixshmem] checkpoint: cannot remove %s: %s\n", path.tmp.c_str(),
                strerror(e));
    // An unlink or rename whose dir fsync failed can be undone by power loss; decide on disk state.
    if (const int e = fsync_dir(path.dir)) return io_error(e, "fsync " + path.dir);

    int fd = -1;
    // O_NONBLOCK: opening a FIFO must not wait for a writer; it is rejected below.
    if (const int e =
            sys::open_file(path.ckpt, O_RDONLY | O_CLOEXEC | O_NONBLOCK, 0, fd, fp::OPEN)) {
        if (e == ENOENT) return load_failure(LoadStatus::ABSENT, 0, "");
        return io_error(e, "open " + path.ckpt);
    }
    sys::FdCloser closer{fd};
    struct stat st;
    if (const int e = sys::fstat_fd(fd, st, fp::FSTAT)) return io_error(e, "fstat " + path.ckpt);
    if (!S_ISREG(st.st_mode))
        return load_failure(LoadStatus::IO_ERROR, EINVAL, path.ckpt + " is not a regular file");
    const uint64_t size = (uint64_t)st.st_size;

    // Magic, version and size on the first bytes, so a file of the wrong size is not read whole.
    uint8_t first[CKPT_SIZE_FIELDS_END];
    const size_t first_len = (size_t)std::min<uint64_t>(size, sizeof(first));
    if (const int e = read_all(fd, first, first_len)) return io_error(e, "read " + path.ckpt);
    std::string why = check_magic_and_size(first, first_len, size);
    if (!why.empty()) return load_failure(LoadStatus::CORRUPT, 0, why);

    ByteBuffer buf;
    uint8_t* p = buf.grow(size);
    if (p == nullptr)
        return io_error(ENOMEM, "allocate " + std::to_string(size) + " bytes for " + path.ckpt);
    if (const int e = read_all(fd, p, size)) return io_error(e, "read " + path.ckpt);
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
    if (const int e = unlink_file(path.tmp); e != 0 && e != ENOENT) return {IoOperation::UNLINK, e};
    int fd = -1;
    if (const int e = sys::open_file(path.tmp, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644, fd,
                                     fp::OPEN))
        return {IoOperation::OPEN, e};
    IoResult r;
    if (const int e = sys::pwrite_all(fd, data, len, 0, fp::WRITE)) r = {IoOperation::WRITE, e};
    if (r.ok()) {
        if (const int e = sys::fsync_fd(fd, fp::FSYNC)) r = {IoOperation::FSYNC, e};
    }
    if (const int e = sys::close_fd(fd, fp::CLOSE); e != 0 && r.ok()) r = {IoOperation::CLOSE, e};
    if (r.ok()) {
        fp::hit(fp::BEFORE_RENAME);
        if (const int e = rename_file(path.tmp, path.ckpt)) r = {IoOperation::RENAME, e};
    }
    if (!r.ok()) {
        unlink_file(path.tmp);   // only two copies fit the space budget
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
    if (const int e = unlink_file(path.ckpt); e != 0 && e != ENOENT)
        return {IoOperation::UNLINK, e};
    if (const int e = fsync_dir(path.dir)) return {IoOperation::DIR_FSYNC, e};
    return {};
}

IoResult quarantine_checkpoint(const std::string& dir, const std::string& stem) {
    const CkptPaths path = ckpt_paths(dir, stem);
    if (const int e = rename_file(path.ckpt, path.bad)) return {IoOperation::RENAME, e};
    return {};
}

} // namespace radixshmem::persist
