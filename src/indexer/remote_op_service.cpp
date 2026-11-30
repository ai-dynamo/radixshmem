// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Local-tree remote ops and endpoint lifecycle; transport creation stays in the factory.
#include "radix_server.h"


#include "remote_op_service.hpp"
#include "local.h"                 // LocalTreeConnector (svc_tree_)
#include "radix_client.h"          // RadixClient (svc_client_)
#include "cluster_protocol.h"      // MAX_REMOTE_OP_BLOCKS
#include "bilateral_transport.h"   // IRemoteOpServerTransport

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace radixshmem {

namespace {

bool valid_count(int n) { return n >= 0 && n <= MAX_REMOTE_OP_BLOCKS; }

bool valid_component(ComponentType c) { return (int)c < NUM_COMPONENT_TYPES; }

// [start, start + length) inside [0, n).
bool valid_range(int start, int length, int n) {
    return start >= 0 && length >= 0 && start <= n - length;
}

constexpr int64_t DEDUP_WRITE_TIMEOUT_MS = 3000;
constexpr int64_t DEDUP_WRITE_MARGIN_MS = 1500;
constexpr int64_t DEDUP_REPLY_MARGIN_MS = 200;

bool expired(RemoteOpService::Deadline deadline) {
    return std::chrono::system_clock::now() + std::chrono::milliseconds(10) >= deadline;
}

}  // namespace

// ==================== RemoteOpService ====================

RemoteOpService::RemoteOpService(LocalTreeConnector& tree, RadixClient& client,
                                 std::mutex& insert_mu)
    : tree_(tree), client_(client), insert_mu_(insert_mu) {
    const char* e = ::getenv("RADIXSHMEM_DISABLE_AUTO_DEDUP");
    dedup_off_ = e != nullptr && std::string(e) == "1";
}

DedupStats RemoteOpService::dedup_stats() const {
    DedupStats s;
    s.requests = dedup_counts_.requests.load(std::memory_order_relaxed);
    s.kept = dedup_counts_.kept.load(std::memory_order_relaxed);
    s.freed_blocks = dedup_counts_.freed_blocks.load(std::memory_order_relaxed);
    s.moved_blocks = dedup_counts_.moved_blocks.load(std::memory_order_relaxed);
    s.write_failed = dedup_counts_.write_failed.load(std::memory_order_relaxed);
    s.write_late = dedup_counts_.write_late.load(std::memory_order_relaxed);
    return s;
}

AllocateReply RemoteOpService::allocate(int n, Deadline deadline,
                                        ComponentType component) {
    // Allocate without hashes or dedup; insert consumes only the unmatched tail.
    AllocateReply out;
    if (!valid_count(n) || !valid_component(component)) {
        out.status = RemoteStatus::BAD_REQUEST;
        return out;
    }
    if (n == 0) return out;
    std::lock_guard<std::mutex> g(insert_mu_);
    if (expired(deadline)) { out.status = RemoteStatus::TIMEOUT; return out; }
    const uint64_t gen = tree_.tree().reset_generation();
    int got = tree_.tree().allocate_slots(n, out.slots, component, true, 0, gen);
    if (got < n) {
        tree_.recycle_slots(out.slots.data(), got, component);
        tree_.tree().release_grants(0, (uint32_t)std::max(got, 0), gen);
        out.slots.clear();
        out.error = InsertError::MEMPOOL_FULL;
        return out;
    }
    note_grants(component, out.slots, gen);
    return out;
}

void RemoteOpService::note_grants(ComponentType component, const std::vector<int32_t>& slots,
                                  uint64_t gen) {
    std::lock_guard<std::mutex> g(grants_mu_);
    if (gen != push_grants_gen_) {
        for (auto& s : push_grants_) s.clear();
        push_grants_gen_ = gen;
    }
    push_grants_[(int)component].insert(slots.begin(), slots.end());
}

void RemoteOpService::settle_grants(ComponentType component, const int32_t* slots, int n) {
    uint32_t ended = 0;
    for (int i = 0; i < n; i++) ended += (uint32_t)push_grants_[(int)component].erase(slots[i]);
    tree_.tree().release_grants(0, ended, push_grants_gen_);
}

AllocateComponentsReply RemoteOpService::allocate_components(
        const std::vector<ComponentCount>& components, Deadline deadline) {
    AllocateComponentsReply out;
    bool seen[NUM_COMPONENT_TYPES] = {};
    int64_t total = 0;
    for (const ComponentCount& c : components) {
        if (!valid_component(c.component) || seen[(int)c.component] || !valid_count(c.n)) {
            out.status = RemoteStatus::BAD_REQUEST;
            return out;
        }
        seen[(int)c.component] = true;
        total += c.n;
    }
    if (total > MAX_REMOTE_OP_BLOCKS) {
        out.status = RemoteStatus::BAD_REQUEST;
        return out;
    }
    if (components.empty()) return out;
    std::lock_guard<std::mutex> g(insert_mu_);
    if (expired(deadline)) { out.status = RemoteStatus::TIMEOUT; return out; }
    const uint64_t gen = tree_.tree().reset_generation();
    out.slots.resize(components.size());
    for (size_t i = 0; i < components.size(); i++) {
        const ComponentCount& c = components[i];
        if (c.n == 0 ||
            tree_.tree().allocate_slots(c.n, out.slots[i], c.component, true, 0, gen) == c.n)
            continue;
        uint32_t got = 0;
        for (size_t j = 0; j <= i; j++) {
            tree_.recycle_slots(out.slots[j].data(), (int)out.slots[j].size(),
                                components[j].component);
            got += (uint32_t)out.slots[j].size();
        }
        tree_.tree().release_grants(0, got, gen);
        out.slots.clear();
        out.error = InsertError::MEMPOOL_FULL;
        return out;
    }
    for (size_t i = 0; i < components.size(); i++)
        note_grants(components[i].component, out.slots[i], gen);
    return out;
}

QueryReply RemoteOpService::query(const uint64_t* hashes, int n, const RemoteQuery& q,
                                  Deadline deadline) {
    QueryReply out;
    if (!valid_count(n) || (n > 0 && !hashes)) {
        out.status = RemoteStatus::BAD_REQUEST;
        return out;
    }
    if (expired(deadline)) { out.status = RemoteStatus::TIMEOUT; return out; }
    TreeComponentQueryResult r = tree_.tree().query_components(
        hashes, n, q.mask, q.lock, q.update_meta, &q.window);
    if (r.status != RemoteStatus::OK) { out.status = r.status; return out; }
    const uint32_t hit = r.common_hit;
    out.hit_length = (int)hit;
    if (!r.full_slots.empty())
        out.slots.assign(r.full_slots.begin() + std::min(q.window.full_from, hit),
                         r.full_slots.begin() + hit);
    out.swa_start  = r.swa_start;
    out.swa_slots  = std::move(r.swa_slots);
    out.mamba_slot = r.mamba_checkpoint_slot;
    out.pin        = std::move(r.pin);
    return out;
}

InsertResult RemoteOpService::insert(const uint64_t* hashes, int n, int start,
                                     int length, const int32_t* slots,
                                     bool auto_recycle, ComponentType component) {
    InsertResult out;
    if (!valid_count(n) || !valid_range(start, length, n) || !valid_component(component) ||
        (n > 0 && !hashes) || (length > 0 && !slots)) {
        out.error = InsertError::REMOTE_FAILED;
        out.remote_status = RemoteStatus::BAD_REQUEST;
        return out;
    }
    if (length == 0) return out;
    std::lock_guard<std::mutex> g(insert_mu_);
    // auto_recycle: the target recycles the surplus; else the initiator does.
    out = client_.insert(hashes, n, slots, length, start, auto_recycle, component);
    std::lock_guard<std::mutex> gg(grants_mu_);
    settle_grants(component, slots, length);
    return out;
}

InsertPathResult RemoteOpService::insert_path(const uint64_t* hashes, int n, int start,
                                              int length, const int32_t* full_slots,
                                              const std::vector<ComponentRun>& runs,
                                              bool auto_recycle) {
    InsertPathResult out;
    out.runs.resize(runs.size());
    bool sane = valid_count(n) && valid_range(start, length, n) && (n == 0 || hashes) &&
                (length == 0 || full_slots) && runs.size() <= (size_t)MAX_REMOTE_OP_BLOCKS;
    for (const ComponentRun& r : runs)
        sane = sane && (r.component == ComponentType::SWA || r.component == ComponentType::MAMBA) &&
               r.end > 0 && r.end <= n && !r.slots.empty() && (int)r.slots.size() <= r.end &&
               (r.component == ComponentType::SWA || r.slots.size() == 1);
    if (!sane) {
        out.remote_status = RemoteStatus::BAD_REQUEST;
        return out;
    }
    std::lock_guard<std::mutex> g(insert_mu_);
    if (length > 0)
        out.full = client_.insert(hashes, n, full_slots, length, start, auto_recycle,
                                  ComponentType::FULL);
    for (size_t i = 0; i < runs.size(); i++)
        out.runs[i] = client_.insert(hashes, runs[i].end, runs[i].slots.data(),
                                     (int)runs[i].slots.size(), 0, auto_recycle,
                                     runs[i].component);
    std::lock_guard<std::mutex> gg(grants_mu_);
    settle_grants(ComponentType::FULL, full_slots, length);
    for (const ComponentRun& r : runs)
        settle_grants(r.component, r.slots.data(), (int)r.slots.size());
    return out;
}

RemoteStatus RemoteOpService::recycle(const int32_t* slots, int num_slots,
                                      ComponentType component) {
    if (!valid_count(num_slots) || (num_slots > 0 && !slots) || !valid_component(component))
        return RemoteStatus::BAD_REQUEST;
    if (num_slots == 0) return RemoteStatus::OK;
    // Settled before a concurrent allocate can note a slot this returns to the pool.
    std::lock_guard<std::mutex> g(grants_mu_);
    tree_.recycle_slots(slots, num_slots, component);
    settle_grants(component, slots, num_slots);
    return RemoteStatus::OK;
}

RemoteStatus RemoteOpService::unlock(const uint64_t* hashes, int n, PinRecord&& pin) {
    if (!valid_count(n) || (n > 0 && !hashes) || !valid_count((int)pin.tail.size()) ||
        pin.full.start > pin.full.end || pin.swa.start > pin.swa.end)
        return RemoteStatus::BAD_REQUEST;
    if (pin.empty()) return RemoteStatus::OK;
    if (pin.generation != 0 && pin.generation != tree_.tree().reset_generation() + 1)
        return RemoteStatus::STALE_TARGET;   // released nothing; its slots may hold new data
    return tree_.tree().dec_ref(hashes, n, std::move(pin)) ? RemoteStatus::OK
                                                           : RemoteStatus::BAD_REQUEST;
}

DedupReply RemoteOpService::dedup_prefix(const uint64_t* hashes, int n,
                                         const DedupRequest& req, Deadline deadline) {
    DedupReply out;
    size_t landing = 0;
    for (const std::vector<int32_t>& l : req.landing) landing += l.size();
    if (!valid_count(n) || (n > 0 && !hashes) || landing > (size_t)MAX_REMOTE_OP_BLOCKS) {
        out.status = RemoteStatus::BAD_REQUEST;
        return out;
    }
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) out.unused[k] = req.landing[k];
    if (dedup_off_ || n == 0) return out;
    dedup_counts_.requests.fetch_add(1, std::memory_order_relaxed);
    auto count = [&](int freed) {
        if (freed > 0)
            dedup_counts_.freed_blocks.fetch_add((uint64_t)freed, std::memory_order_relaxed);
        else dedup_counts_.kept.fetch_add(1, std::memory_order_relaxed);
    };
    if (landing == 0 || writer_ == nullptr || !writer_->active() || req.rank < 0) {
        std::lock_guard<std::mutex> g(insert_mu_);
        out.freed = tree_.tree().dedup_prefix(hashes, n);
        count(out.freed);
        return out;
    }
    uint32_t budget[NUM_COMPONENT_TYPES];
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) budget[k] = (uint32_t)req.landing[k].size();
    DedupPlan plan;
    {
        std::lock_guard<std::mutex> g(insert_mu_);
        if (!tree_.tree().plan_dedup(hashes, n, req.tail_cap, req.branch_cap, budget, plan)) {
            count(0);
            return out;
        }
    }
    std::vector<int32_t> local[NUM_COMPONENT_TYPES], remote[NUM_COMPONENT_TYPES];
    auto land = [&](int k, int32_t& slot) {
        local[k].push_back(slot);
        slot = req.landing[k][remote[k].size()];
        remote[k].push_back(slot);
    };
    for (MovedPath& p : plan.moved) {
        for (int32_t& s : p.full) land((int)ComponentType::FULL, s);
        for (MovedCell& c : p.cells) land((int)c.component, c.slot);
    }
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++)
        out.unused[k].assign(req.landing[k].begin() + remote[k].size(), req.landing[k].end());
    DedupWriter::Result r = DedupWriter::OK;
    if (!plan.moved.empty()) {
        // The writer may wait past its timeout; the caller's deadline must still hold.
        int64_t ms = DEDUP_WRITE_TIMEOUT_MS;
        if (deadline != Deadline::max())
            ms = std::min<int64_t>(ms, std::chrono::duration_cast<std::chrono::milliseconds>(
                                           deadline - std::chrono::system_clock::now()).count() -
                                           DEDUP_WRITE_MARGIN_MS);
        r = ms > 0 ? writer_->write(req.rank, local, remote, (int)ms) : DedupWriter::FAILED;
        if (r != DedupWriter::OK)
            (r == DedupWriter::LATE ? dedup_counts_.write_late : dedup_counts_.write_failed)
                .fetch_add(1, std::memory_order_relaxed);
    }
    std::lock_guard<std::mutex> g(insert_mu_);
    // A caller that gives up adopts nothing: past its deadline the copy stays here.
    const bool in_time = deadline == Deadline::max() ||
                         std::chrono::system_clock::now() +
                                 std::chrono::milliseconds(DEDUP_REPLY_MARGIN_MS) < deadline;
    const int freed = tree_.tree().finish_dedup(plan, r == DedupWriter::OK && in_time);
    out.freed = std::max(freed, 0);
    count(out.freed);
    if (r == DedupWriter::OK && freed >= 0) {
        for (const MovedPath& p : plan.moved)
            dedup_counts_.moved_blocks.fetch_add(p.full.size(), std::memory_order_relaxed);
        out.moved = std::move(plan.moved);
    } else if (r != DedupWriter::LATE)
        for (int k = 0; k < NUM_COMPONENT_TYPES; k++)
            out.unused[k].insert(out.unused[k].end(), remote[k].begin(), remote[k].end());
    return out;
}

// ==================== RadixServer remote-op endpoint ====================

DedupStats RadixServer::dedup_stats() const {
    return rc_service_ ? rc_service_->dedup_stats() : DedupStats{};
}

void RadixServer::rc_spawn() {
    if (!rc_server_) return;
    if (!svc_client_ || !svc_tree_) {
        throw std::runtime_error(
            "rc_spawn: remote-op server is up but svc_* not built "
            "(need world_size>1 + successful svc RadixClient bootstrap)");
    }
    rc_service_ = std::make_unique<RemoteOpService>(*svc_tree_, *svc_client_,
                                                    svc_client_mu_);
    rc_service_->set_dedup_writer(dedup_writes_.get());
    rc_server_->start(*rc_service_);
}

void RadixServer::rc_stop() {
    if (rc_server_) rc_server_->stop();
    rc_server_.reset();
    rc_service_.reset();
}

}  // namespace radixshmem

