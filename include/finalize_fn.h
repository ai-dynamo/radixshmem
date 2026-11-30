// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>
#include <utility>

namespace radixshmem {

class FinalizeFn {
public:
    FinalizeFn() = default;
    explicit FinalizeFn(std::function<bool()> fn) : fn_(std::move(fn)) {}

    FinalizeFn(FinalizeFn&&) noexcept = default;
    FinalizeFn& operator=(FinalizeFn&&) noexcept = default;

    // False if a remote pin it released was not current: its node reset or restarted since the
    // pin, or did not answer, so what was read under the pin may have been overwritten.
    bool operator()() {
        if (used_ || !fn_) return true;
        used_ = true;
        const bool current = fn_();
        fn_ = nullptr;
        return current;
    }

    bool empty() const { return !fn_ || used_; }
    explicit operator bool() const { return !empty(); }

private:
    std::function<bool()> fn_;
    bool used_ = false;
};

} // namespace radixshmem
