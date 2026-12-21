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
    ABSENT,
    IO_ERROR,   // abort startup and preserve the file
    CORRUPT,    // invalid header, size or CRC32C
    OK,         // caller still checks geometry and records
};

struct LoadResult {
    LoadStatus  status = LoadStatus::ABSENT;
    int         err = 0;       // errno for IO_ERROR
    std::string reason;
    std::shared_ptr<CheckpointReader> ckpt;   // OK only
};

enum class IoOperation : uint8_t { NONE, OPEN, WRITE, FSYNC, CLOSE, RENAME, UNLINK, DIR_FSYNC };
const char* io_operation_name(IoOperation s);

struct IoResult {
    IoOperation failed = IoOperation::NONE;
    int         err = 0;       // errno
    bool ok() const { return failed == IoOperation::NONE; }
};

// Clean up .tmp and sync the directory before reading .ckpt.
LoadResult load_checkpoint(const std::string& dir, const std::string& stem);
// Sync .tmp, rename to .ckpt, then sync the directory.
IoResult write_checkpoint(const std::string& dir, const std::string& stem, const uint8_t* data,
                          size_t len);
// Rename .ckpt to .ckpt.bad, replacing any older copy, then sync the directory.
IoResult quarantine_checkpoint(const std::string& dir, const std::string& stem);

} // namespace radixshmem::persist
