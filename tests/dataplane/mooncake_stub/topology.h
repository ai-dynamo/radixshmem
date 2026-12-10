// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>
#include <vector>

namespace mooncake {

struct Topology {
    std::vector<std::string> getHcaList() const { return {}; }
};

} // namespace mooncake
