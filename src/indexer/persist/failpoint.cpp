// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "failpoint.hpp"

#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace radixshmem::persist::fp {

namespace detail {
std::atomic<int> g_armed{0};
}

namespace {

constexpr const char* kSites[] = {OPEN,          FSTAT,        READ,          WRITE,
                                  FSYNC,         CLOSE,        RENAME,        UNLINK,
                                  DIR_FSYNC,     META_OPEN,    META_FSTAT,    META_READ,
                                  EXPORT,        BEFORE_RENAME, AFTER_RENAME, AFTER_FAILURE,
                                  ATTACH_UNLOCKED, META_CLEAR};

struct Entry {
    Spec     spec;
    uint64_t seen = 0, fired = 0;
    bool     armed = true;
};

std::mutex g_mu;
std::map<std::string, Entry, std::less<>> g_table;

bool known(std::string_view site) {
    for (const char* s : kSites)
        if (site == s) return true;
    return false;
}

void check(const std::string& site, const Spec& spec) {
    if (!known(site)) throw std::invalid_argument("failpoint: unknown site '" + site + "'");
    if (spec.action == Action::ERROR && spec.value <= 0)
        throw std::invalid_argument("failpoint " + site + ": error needs an errno above 0");
    if (spec.value < 0) throw std::invalid_argument("failpoint " + site + ": negative value");
    if (spec.action == Action::EXIT && spec.value > 255)   // _exit keeps the low 8 bits
        throw std::invalid_argument("failpoint " + site + ": exit status above 255");
}

void erase_locked(std::map<std::string, Entry, std::less<>>::iterator it) {
    if (it->second.armed) detail::g_armed.fetch_sub(1, std::memory_order_relaxed);
    g_table.erase(it);
}

void set_locked(const std::string& site, const Spec& spec) {
    if (auto it = g_table.find(site); it != g_table.end()) erase_locked(it);
    g_table.emplace(site, Entry{spec});
    detail::g_armed.fetch_add(1, std::memory_order_relaxed);
}

uint32_t parse_u32(std::string_view s, const std::string& entry) {
    uint32_t v = 0;
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (s.empty() || ec != std::errc() || end != s.data() + s.size())
        throw std::invalid_argument("failpoint entry '" + entry + "': bad number '" +
                                    std::string(s) + "'");
    return v;
}

std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
    return s;
}

// "site=action:value[@skip][*times]"
std::pair<std::string, Spec> parse_entry(std::string_view text) {
    const std::string entry(text);
    const size_t eq = text.find('='), colon = text.find(':');
    if (eq == std::string_view::npos || colon == std::string_view::npos || colon < eq)
        throw std::invalid_argument("failpoint entry '" + entry + "': expected site=action:value");
    const std::string site(trim(text.substr(0, eq)));
    const std::string_view action = text.substr(eq + 1, colon - eq - 1);
    Spec spec;
    if (action == "error") spec.action = Action::ERROR;
    else if (action == "exit") spec.action = Action::EXIT;
    else if (action == "sleep") spec.action = Action::SLEEP;
    else throw std::invalid_argument("failpoint entry '" + entry + "': unknown action");
    std::string_view rest = text.substr(colon + 1);
    const size_t mark = rest.find_first_of("@*");
    spec.value = (int)parse_u32(rest.substr(0, mark), entry);
    rest = mark == std::string_view::npos ? std::string_view() : rest.substr(mark);
    bool have_skip = false, have_times = false;
    while (!rest.empty()) {
        const char kind = rest.front();
        rest.remove_prefix(1);
        const size_t next = rest.find_first_of("@*");
        const uint32_t v = parse_u32(rest.substr(0, next), entry);
        bool& seen = kind == '@' ? have_skip : have_times;
        if (seen) throw std::invalid_argument("failpoint entry '" + entry + "': repeated suffix");
        seen = true;
        (kind == '@' ? spec.skip : spec.times) = v;
        rest = next == std::string_view::npos ? std::string_view() : rest.substr(next);
    }
    check(site, spec);
    return {site, spec};
}

struct EnvLoader {
    EnvLoader() {
        const char* v = ::getenv("RADIXSHMEM_FAILPOINTS");
        if (v == nullptr || *v == '\0') return;
        try {
            set_from_string(v);
        } catch (const std::exception& e) {
            fprintf(stderr, "[radixshmem] RADIXSHMEM_FAILPOINTS: %s\n", e.what());
            std::abort();
        }
        fprintf(stderr, "[radixshmem] failpoints armed: %s\n", v);
    }
};
const EnvLoader g_env_loader;   // after g_mu and g_table, so they are constructed first

} // namespace

void set(const std::string& site, const Spec& spec) {
    check(site, spec);
    std::lock_guard<std::mutex> g(g_mu);
    set_locked(site, spec);
}

void clear(const std::string& site) {
    std::lock_guard<std::mutex> g(g_mu);
    if (auto it = g_table.find(site); it != g_table.end()) erase_locked(it);
}

void clear_all() {
    std::lock_guard<std::mutex> g(g_mu);
    while (!g_table.empty()) erase_locked(g_table.begin());
}

uint64_t fired(const std::string& site) {
    std::lock_guard<std::mutex> g(g_mu);
    const auto it = g_table.find(site);
    return it == g_table.end() ? 0 : it->second.fired;
}

void set_from_string(const std::string& text) {
    std::vector<std::pair<std::string, Spec>> parsed;
    std::string_view rest = text;
    while (!rest.empty()) {
        const size_t semi = rest.find(';');
        const std::string_view entry = trim(rest.substr(0, semi));
        if (!entry.empty()) parsed.push_back(parse_entry(entry));
        rest = semi == std::string_view::npos ? std::string_view() : rest.substr(semi + 1);
    }
    std::lock_guard<std::mutex> g(g_mu);
    for (const auto& [site, spec] : parsed) set_locked(site, spec);
}

namespace detail {

int fire(const char* site) {
    if (site == nullptr) return 0;
    Spec s;
    {
        std::lock_guard<std::mutex> g(g_mu);
        const auto it = g_table.find(std::string_view(site));
        if (it == g_table.end() || !it->second.armed) return 0;
        Entry& e = it->second;
        if (e.seen++ < e.spec.skip) return 0;
        e.fired++;
        if (e.spec.times != 0 && e.fired >= e.spec.times) {
            e.armed = false;
            g_armed.fetch_sub(1, std::memory_order_relaxed);
        }
        s = e.spec;
    }
    switch (s.action) {
        case Action::ERROR:
            fprintf(stderr, "[radixshmem] failpoint %s: error %d (%s)\n", site, s.value,
                    strerror(s.value));
            return s.value;
        case Action::EXIT:
            fprintf(stderr, "[radixshmem] failpoint %s: exit %d\n", site, s.value);
            _exit(s.value);
        case Action::SLEEP:
            fprintf(stderr, "[radixshmem] failpoint %s: sleep %d ms\n", site, s.value);
            std::this_thread::sleep_for(std::chrono::milliseconds(s.value));
            return 0;
    }
    return 0;
}

} // namespace detail

} // namespace radixshmem::persist::fp
