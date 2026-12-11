// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "checkpoint_format.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace radixshmem::persist {

struct CkptPaths {
    std::string dir, ckpt, tmp, bad;   // <dir>/<stem>.ckpt, .ckpt.tmp, .ckpt.bad
};
CkptPaths ckpt_paths(const std::string& dir, const std::string& stem);

enum class LoadStatus : uint8_t {
    ABSENT,     // no <stem>.ckpt
    IO_ERROR,   // dir or file not readable, errno in err: bring-up fails, the file is left alone
    CORRUPT,    // magic, version, size, crc or a header field is wrong
    OK,         // intact; the caller still compares geometry and checks the structure
};
const char* load_status_name(LoadStatus s);

struct LoadResult {
    LoadStatus  status = LoadStatus::ABSENT;
    int         err = 0;       // errno for IO_ERROR
    std::string reason;        // why IO_ERROR or CORRUPT
    std::shared_ptr<LoadedCheckpoint> ckpt;   // OK only
};

enum class IoOperation : uint8_t { NONE, OPEN, WRITE, FSYNC, CLOSE, RENAME, UNLINK, DIR_FSYNC };
const char* io_operation_name(IoOperation s);

struct IoResult {
    IoOperation failed = IoOperation::NONE;
    int         err = 0;       // errno of the failed operation
    bool ok() const { return failed == IoOperation::NONE; }
};

// Removes a leftover .tmp, fsyncs dir, then reads <stem>.ckpt and parses it. Never renames.
LoadResult load_checkpoint(const std::string& dir, const std::string& stem);
// Writes a new .tmp, fsyncs it, renames it to .ckpt, fsyncs dir; removes the .tmp on failure.
IoResult write_checkpoint(const std::string& dir, const std::string& stem, const uint8_t* data,
                          size_t len);
// A checkpoint with no records, written like write_checkpoint.
IoResult write_empty_checkpoint(const std::string& dir, const std::string& stem,
                                const CkptMeta& meta);
// Unlinks .ckpt (ENOENT counts as done), then fsyncs dir; reports which operation failed.
IoResult remove_checkpoint(const std::string& dir, const std::string& stem);
// Renames .ckpt to .ckpt.bad; rename(2) replaces an older .bad, so one is kept.
IoResult quarantine_checkpoint(const std::string& dir, const std::string& stem);

} // namespace radixshmem::persist
