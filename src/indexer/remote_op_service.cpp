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

std::chrono::milliseconds env_ms(const char* name, long fallback) {
    const char* e = ::getenv(name);
    if (e != nullptr && *e != '\0') {
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        if (end != e && v >= 0) return std::chrono::milliseconds(v);
    }
    return std::chrono::milliseconds(fallback);
}

InsertResult refused(InsertError e) {
    InsertResult r;
    r.error = e;
    return r;
}

}  // namespace

uint32_t alloc_lease_ms() {
    return (uint32_t)env_ms("RADIXSHMEM_ALLOC_LEASE_MS", RADIXSHMEM_ALLOC_LEASE_MS).count();
}

// ==================== ReservationTable ====================

ReservationTable::ReservationTable(std::chrono::milliseconds lease, std::chrono::milliseconds grace)
    : lease_(lease), grace_(grace), rng_(std::random_device{}()) {}

uint32_t ReservationTable::reserved(ComponentType c) const {
    std::lock_guard<std::mutex> g(mu_);
    return (uint32_t)owner_[(int)c].size();
}

size_t ReservationTable::size() const {
    std::lock_guard<std::mutex> g(mu_);
    return res_.size();
}

void ReservationTable::drop_slot(Reservation& r, ComponentType c, int32_t slot) {
    if (r.slots[(int)c].erase(slot)) r.left--;
    owner_[(int)c].erase(slot);
}

void ReservationTable::forget(ComponentType c, const int32_t* slots, int n) {
    std::lock_guard<std::mutex> g(mu_);
    for (int i = 0; i < n; i++) {
        auto o = owner_[(int)c].find(slots[i]);
        if (o == owner_[(int)c].end()) continue;
        auto it = res_.find(o->second);
        if (it == res_.end()) { owner_[(int)c].erase(o); continue; }
        drop_slot(it->second, c, slots[i]);
        if (it->second.left == 0) res_.erase(it);
    }
}

uint64_t ReservationTable::add(uint64_t generation,
                               const std::vector<int32_t> (&slots)[NUM_COMPONENT_TYPES],
                               Clock::time_point now) {
    for (int c = 0; c < NUM_COMPONENT_TYPES; c++)
        forget((ComponentType)c, slots[c].data(), (int)slots[c].size());
    std::lock_guard<std::mutex> g(mu_);
    uint64_t id;
    do id = rng_(); while (id == 0 || res_.count(id));
    Reservation& r = res_[id];
    r.generation = generation;
    r.expires = now + lease_;
    for (int c = 0; c < NUM_COMPONENT_TYPES; c++)
        for (int32_t s : slots[c])
            if (r.slots[c].insert(s).second) {
                owner_[c][s] = id;
                r.left++;
            }
    if (r.left == 0) res_.erase(id);
    return id;
}

ReservationTable::Take ReservationTable::take(uint64_t lease, ComponentType c, const int32_t* slots,
                                              int n, uint64_t& generation) {
    std::lock_guard<std::mutex> g(mu_);
    auto it = res_.find(lease);
    if (it == res_.end()) return Take::GONE;
    Reservation& r = it->second;
    std::unordered_set<int32_t> seen;
    for (int i = 0; i < n; i++)
        if (!r.slots[(int)c].count(slots[i]) || !seen.insert(slots[i]).second) return Take::FOREIGN;
    for (int i = 0; i < n; i++) drop_slot(r, c, slots[i]);
    generation = r.generation;
    return Take::OK;
}

void ReservationTable::settle(uint64_t lease) {
    std::lock_guard<std::mutex> g(mu_);
    auto it = res_.find(lease);
    if (it != res_.end() && it->second.left == 0) res_.erase(it);
}

bool ReservationTable::take_held(uint64_t lease, ComponentType c, const int32_t* slots, int n,
                                 std::vector<int32_t>& out, uint64_t& generation) {
    std::lock_guard<std::mutex> g(mu_);
    auto it = res_.find(lease);
    if (it == res_.end()) return false;
    Reservation& r = it->second;
    for (int i = 0; i < n; i++)
        if (r.slots[(int)c].count(slots[i])) {
            drop_slot(r, c, slots[i]);
            out.push_back(slots[i]);
        }
    generation = r.generation;
    if (r.left == 0) res_.erase(it);
    return true;
}

bool ReservationTable::put_back(uint64_t lease, ComponentType c, const std::vector<int32_t>& slots) {
    std::lock_guard<std::mutex> g(mu_);
    auto it = res_.find(lease);
    if (it == res_.end()) return false;
    for (int32_t s : slots)
        if (it->second.slots[(int)c].insert(s).second) {
            owner_[(int)c][s] = lease;
            it->second.left++;
        }
    return true;
}

bool ReservationTable::any_held(ComponentType c, const int32_t* slots, int n) const {
    std::lock_guard<std::mutex> g(mu_);
    for (int i = 0; i < n; i++)
        if (owner_[(int)c].count(slots[i])) return true;
    return false;
}

int ReservationTable::renew(const uint64_t* leases, int n, Clock::time_point now) {
    std::lock_guard<std::mutex> g(mu_);
    int renewed = 0;
    for (int i = 0; i < n; i++) {
        auto it = res_.find(leases[i]);
        if (it == res_.end()) continue;
        it->second.expires = now + lease_;
        renewed++;
    }
    return renewed;
}

std::vector<ReservationTable::Reclaimed> ReservationTable::expire(Clock::time_point now) {
    std::vector<Reclaimed> out;
    std::lock_guard<std::mutex> g(mu_);
    for (auto it = res_.begin(); it != res_.end();) {
        if (it->second.expires + grace_ > now) { ++it; continue; }
        Reclaimed r;
        r.generation = it->second.generation;
        for (int c = 0; c < NUM_COMPONENT_TYPES; c++) {
            for (int32_t s : it->second.slots[c]) owner_[c].erase(s);
            r.slots[c].assign(it->second.slots[c].begin(), it->second.slots[c].end());
        }
        out.push_back(std::move(r));
        it = res_.erase(it);
    }
    return out;
}

// ==================== RemoteOpService ====================

RemoteOpService::RemoteOpService(LocalTreeConnector& tree, RadixClient& client,
                                 std::mutex& insert_mu)
    : tree_(tree), client_(client), insert_mu_(insert_mu),
      leases_(env_ms("RADIXSHMEM_ALLOC_LEASE_MS", RADIXSHMEM_ALLOC_LEASE_MS),
              env_ms("RADIXSHMEM_ALLOC_LEASE_GRACE_MS", RADIXSHMEM_ALLOC_LEASE_GRACE_MS)) {
    const char* e = ::getenv("RADIXSHMEM_DISABLE_AUTO_DEDUP");
    dedup_off_ = e != nullptr && std::string(e) == "1";
    if (leases_.enabled()) reaper_ = std::thread([this] { reap_loop(); });
}

RemoteOpService::~RemoteOpService() {
    {
        std::lock_guard<std::mutex> g(reap_mu_);
        stopping_ = true;
    }
    reap_cv_.notify_all();
    if (reaper_.joinable()) reaper_.join();
}

void RemoteOpService::reap_loop() {
    const auto tick = std::chrono::milliseconds(
        std::clamp<int64_t>(leases_.lease_ms() / 10, 100, 1000));
    std::unique_lock<std::mutex> lk(reap_mu_);
    while (!reap_cv_.wait_for(lk, tick, [&] { return stopping_; })) {
        lk.unlock();
        try {
            size_t n = 0;
            const auto expired_now = leases_.expire();
            for (const auto& r : expired_now)
                for (int c = 0; c < NUM_COMPONENT_TYPES; c++) {
                    if (r.slots[c].empty()) continue;
                    tree_.tree().recycle_slots_if(r.generation, r.slots[c].data(),
                                                  (int)r.slots[c].size(), (ComponentType)c, false);
                    n += r.slots[c].size();
                }
            expired_ += expired_now.size();
            expired_slots_ += n;
            if (!expired_now.empty())
                fprintf(stderr, "[RemoteOpService] reclaimed %zu expired reservations (%zu slots)\n",
                        expired_now.size(), n);
        } catch (const std::exception& ex) {
            fprintf(stderr, "[RemoteOpService] reclaiming reservations failed: %s\n", ex.what());
        }
        lk.lock();
    }
}

uint32_t RemoteOpService::pool_total(ComponentType c) {
    switch (c) {
    case ComponentType::FULL:  return tree_.tree().mempool_total();
    case ComponentType::SWA:   return tree_.tree().swa_mempool_total();
    case ComponentType::MAMBA: return tree_.tree().mamba_mempool_total();
    }
    return 0;
}

bool RemoteOpService::over_cap(ComponentType c, int n) {
    const uint64_t held = leases_.reserved(c);
    const bool over = held > 0 && held + (uint64_t)n > pool_total(c) / 2;
    if (over) over_cap_++;
    return over;
}

LeaseStats RemoteOpService::lease_stats() const {
    LeaseStats st;
    st.held = leases_.size();
    for (int c = 0; c < NUM_COMPONENT_TYPES; c++) st.held_slots += leases_.reserved((ComponentType)c);
    st.granted = granted_.load();
    st.expired = expired_.load();
    st.expired_slots = expired_slots_.load();
    st.refused = refused_.load();
    st.over_cap = over_cap_.load();
    return st;
}

InsertResult RemoteOpService::insert_taken(const uint64_t* hashes, int n, int start,
                                           const int32_t* slots, int length, bool auto_recycle,
                                           ComponentType c, uint64_t lease_id, uint64_t generation) {
    InsertResult r = client_.insert(hashes, n, slots, length, start, false, c, &generation);
    if (r.error == InsertError::RESET) {
        r.unused_slots.clear();   // they belong to the tree before the reset
        return r;
    }
    if (!r.unused_slots.empty() && (auto_recycle || !leases_.put_back(lease_id, c, r.unused_slots)))
        tree_.tree().recycle_slots_if(generation, r.unused_slots.data(), (int)r.unused_slots.size(),
                                      c, false);
    return r;
}

int RemoteOpService::renew(const uint64_t* lease_ids, int n) {
    if (!valid_count(n) || (n > 0 && !lease_ids)) return 0;
    return leases_.renew(lease_ids, n);
}

AllocateReply RemoteOpService::allocate(int n, Deadline deadline,
                                        ComponentType component, bool lease) {
    // Allocate without hashes or dedup; insert consumes only the unmatched tail.
    AllocateReply out;
    if (!valid_count(n) || !valid_component(component)) {
        out.status = RemoteStatus::BAD_REQUEST;
        return out;
    }
    if (n == 0) return out;
    std::lock_guard<std::mutex> g(insert_mu_);
    if (expired(deadline)) { out.status = RemoteStatus::TIMEOUT; return out; }
    const bool reserve = lease && leases_.enabled();
    if (reserve && over_cap(component, n)) {
        out.error = InsertError::MEMPOOL_FULL;
        return out;
    }
    uint64_t generation = 0;
    int got = tree_.allocate_slots(n, out.slots, component, &generation);
    if (got < n) {
        tree_.recycle_slots(out.slots.data(), got, component);
        out.slots.clear();
        out.error = InsertError::MEMPOOL_FULL;
        return out;
    }
    if (!reserve) {
        if (leases_.enabled()) leases_.forget(component, out.slots.data(), got);
        return out;
    }
    std::vector<int32_t> parts[NUM_COMPONENT_TYPES];
    parts[(int)component] = out.slots;
    out.lease_id = leases_.add(generation, parts);
    granted_++;
    out.lease_ms = leases_.lease_ms();
    return out;
}

AllocateComponentsReply RemoteOpService::allocate_components(
        const std::vector<ComponentCount>& components, Deadline deadline, bool lease) {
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
    const bool reserve = lease && leases_.enabled();
    for (const ComponentCount& c : components)
        if (reserve && over_cap(c.component, c.n)) {
            out.error = InsertError::MEMPOOL_FULL;
            return out;
        }
    out.slots.resize(components.size());
    std::vector<uint64_t> generations(components.size(), 0);
    for (size_t i = 0; i < components.size(); i++) {
        const ComponentCount& c = components[i];
        if (c.n == 0 ||
            tree_.allocate_slots(c.n, out.slots[i], c.component, &generations[i]) == c.n) continue;
        for (size_t j = 0; j <= i; j++)
            tree_.recycle_slots(out.slots[j].data(), (int)out.slots[j].size(),
                                components[j].component);
        out.slots.clear();
        out.error = InsertError::MEMPOOL_FULL;
        return out;
    }
    uint64_t generation = 0;
    bool same = true, first = true;
    for (size_t i = 0; i < components.size(); i++) {
        if (components[i].n == 0) continue;
        same = same && (first || generations[i] == generation);
        generation = generations[i];
        first = false;
    }
    if (!same) {   // a reset between two pools: some slots are the old tree's
        for (size_t i = 0; i < components.size(); i++)
            tree_.tree().recycle_slots_if(generations[i], out.slots[i].data(),
                                          (int)out.slots[i].size(), components[i].component, false);
        out.slots.clear();
        out.error = InsertError::RESET;
        return out;
    }
    if (!reserve) {
        if (leases_.enabled())
            for (size_t i = 0; i < components.size(); i++)
                leases_.forget(components[i].component, out.slots[i].data(), (int)out.slots[i].size());
        return out;
    }
    std::vector<int32_t> parts[NUM_COMPONENT_TYPES];
    for (size_t i = 0; i < components.size(); i++)
        parts[(int)components[i].component] = out.slots[i];
    out.lease_id = leases_.add(generation, parts);
    granted_++;
    out.lease_ms = leases_.lease_ms();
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
    // The caller may have timed out while we waited for the tree lock.
    if (!r.pin.empty() && expired(deadline)) {
        unlock(hashes, n, std::move(r.pin));
        out.status = RemoteStatus::TIMEOUT;
        return out;
    }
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
                                     bool auto_recycle, ComponentType component,
                                     uint64_t lease_id) {
    InsertResult out;
    if (!valid_count(n) || !valid_range(start, length, n) || !valid_component(component) ||
        (n > 0 && !hashes) || (length > 0 && !slots)) {
        out.error = InsertError::REMOTE_FAILED;
        out.remote_status = RemoteStatus::BAD_REQUEST;
        return out;
    }
    if (length == 0) return out;
    std::lock_guard<std::mutex> g(insert_mu_);
    if (lease_id) {
        uint64_t generation = 0;
        if (leases_.take(lease_id, component, slots, length, generation) != ReservationTable::Take::OK) {
            refused_++;
            return refused(InsertError::LEASE_EXPIRED);
        }
        InsertResult r = insert_taken(hashes, n, start, slots, length, auto_recycle, component,
                                      lease_id, generation);
        leases_.settle(lease_id);
        return r;
    }
    if (leases_.enabled() && leases_.any_held(component, slots, length)) {
        fprintf(stderr, "[RemoteOpService] insert without lease_id of reserved slots refused\n");
        out.error = InsertError::REMOTE_FAILED;
        out.remote_status = RemoteStatus::BAD_REQUEST;
        return out;
    }
    // auto_recycle: the target recycles the surplus; else the initiator does.
    return client_.insert(hashes, n, slots, length, start, auto_recycle, component);
}

InsertPathResult RemoteOpService::insert_path(const uint64_t* hashes, int n, int start,
                                              int length, const int32_t* full_slots,
                                              const std::vector<ComponentRun>& runs,
                                              bool auto_recycle, uint64_t lease_id) {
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
    if (lease_id) {
        // Every part out of the reservation first, or none of them.
        uint64_t generation = 0;
        std::vector<std::pair<ComponentType, std::vector<int32_t>>> taken;
        bool ok = true;
        auto take = [&](ComponentType c, const int32_t* s, int len) {
            if (!ok || len == 0) return;
            ok = leases_.take(lease_id, c, s, len, generation) == ReservationTable::Take::OK;
            if (ok) taken.emplace_back(c, std::vector<int32_t>(s, s + len));
        };
        take(ComponentType::FULL, full_slots, length);
        for (const ComponentRun& r : runs) take(r.component, r.slots.data(), (int)r.slots.size());
        if (!ok) {
            for (const auto& [c, s] : taken)
                if (!leases_.put_back(lease_id, c, s))
                    tree_.tree().recycle_slots_if(generation, s.data(), (int)s.size(), c, false);
            leases_.settle(lease_id);
            refused_++;
            out.full = refused(InsertError::LEASE_EXPIRED);
            out.runs.assign(runs.size(), out.full);
            return out;
        }
        if (length > 0)
            out.full = insert_taken(hashes, n, start, full_slots, length, auto_recycle,
                                    ComponentType::FULL, lease_id, generation);
        for (size_t i = 0; i < runs.size(); i++)
            out.runs[i] = insert_taken(hashes, runs[i].end, 0, runs[i].slots.data(),
                                       (int)runs[i].slots.size(), auto_recycle, runs[i].component,
                                       lease_id, generation);
        leases_.settle(lease_id);
        return out;
    }
    bool reserved = leases_.enabled() && leases_.any_held(ComponentType::FULL, full_slots, length);
    for (const ComponentRun& r : runs)
        reserved = reserved || (leases_.enabled() &&
                                leases_.any_held(r.component, r.slots.data(), (int)r.slots.size()));
    if (reserved) {
        fprintf(stderr, "[RemoteOpService] insert path without lease_id of reserved slots refused\n");
        out.remote_status = RemoteStatus::BAD_REQUEST;
        return out;
    }
    if (length > 0)
        out.full = client_.insert(hashes, n, full_slots, length, start, auto_recycle,
                                  ComponentType::FULL);
    for (size_t i = 0; i < runs.size(); i++)
        out.runs[i] = client_.insert(hashes, runs[i].end, runs[i].slots.data(),
                                     (int)runs[i].slots.size(), 0, auto_recycle,
                                     runs[i].component);
    return out;
}

RemoteStatus RemoteOpService::recycle(const int32_t* slots, int num_slots,
                                      ComponentType component, uint64_t lease_id) {
    if (!valid_count(num_slots) || (num_slots > 0 && !slots) || !valid_component(component))
        return RemoteStatus::BAD_REQUEST;
    if (num_slots == 0) return RemoteStatus::OK;
    if (lease_id) {
        std::vector<int32_t> held;
        uint64_t generation = 0;
        if (leases_.take_held(lease_id, component, slots, num_slots, held, generation) && !held.empty())
            tree_.tree().recycle_slots_if(generation, held.data(), (int)held.size(), component, false);
        return RemoteStatus::OK;
    }
    if (leases_.enabled() && leases_.any_held(component, slots, num_slots)) {
        fprintf(stderr, "[RemoteOpService] recycle without lease_id of reserved slots refused\n");
        return RemoteStatus::BAD_REQUEST;
    }
    tree_.recycle_slots(slots, num_slots, component);
    return RemoteStatus::OK;
}

RemoteStatus RemoteOpService::unlock(const uint64_t* hashes, int n, PinRecord&& pin) {
    if (!valid_count(n) || (n > 0 && !hashes) || !valid_count((int)pin.tail.size()) ||
        pin.full.start > pin.full.end || pin.swa.start > pin.swa.end)
        return RemoteStatus::BAD_REQUEST;
    if (pin.empty()) return RemoteStatus::OK;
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
    if (landing == 0 || writer_ == nullptr || !writer_->active() || req.rank < 0) {
        std::lock_guard<std::mutex> g(insert_mu_);
        out.freed = tree_.tree().dedup_prefix(hashes, n);
        return out;
    }
    uint32_t budget[NUM_COMPONENT_TYPES];
    for (int k = 0; k < NUM_COMPONENT_TYPES; k++) budget[k] = (uint32_t)req.landing[k].size();
    DedupPlan plan;
    {
        std::lock_guard<std::mutex> g(insert_mu_);
        if (!tree_.tree().plan_dedup(hashes, n, req.tail_cap, req.branch_cap, budget, plan))
            return out;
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
    }
    std::lock_guard<std::mutex> g(insert_mu_);
    // A caller that gives up adopts nothing: past its deadline the copy stays here.
    const bool in_time = deadline == Deadline::max() ||
                         std::chrono::system_clock::now() +
                                 std::chrono::milliseconds(DEDUP_REPLY_MARGIN_MS) < deadline;
    const int freed = tree_.tree().finish_dedup(plan, r == DedupWriter::OK && in_time);
    out.freed = std::max(freed, 0);
    if (r == DedupWriter::OK && freed >= 0)
        out.moved = std::move(plan.moved);
    else if (r != DedupWriter::LATE)
        for (int k = 0; k < NUM_COMPONENT_TYPES; k++)
            out.unused[k].insert(out.unused[k].end(), remote[k].begin(), remote[k].end());
    return out;
}

// ==================== RadixServer remote-op endpoint ====================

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

LeaseStats RadixServer::lease_stats() const {
    return rc_service_ ? rc_service_->lease_stats() : LeaseStats{};
}

void RadixServer::rc_stop() {
    if (rc_server_) rc_server_->stop();
    rc_server_.reset();
    rc_service_.reset();
}

}  // namespace radixshmem

