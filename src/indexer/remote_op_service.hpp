// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "dedup_writer.h"
#include "radix_client.h"   // RadixClient

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <random>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// How long a remote allocation with a lease stays reserved unless an insert, recycle or renew
// uses it, and how long after that it is reclaimed. The environment variables of the same name
// override them (tests); a lease of 0 turns reservations off.
#ifndef RADIXSHMEM_ALLOC_LEASE_MS
#define RADIXSHMEM_ALLOC_LEASE_MS 300000
#endif
#ifndef RADIXSHMEM_ALLOC_LEASE_GRACE_MS
#define RADIXSHMEM_ALLOC_LEASE_GRACE_MS 30000
#endif

namespace radixshmem {

class LocalTreeConnector;

// Remote allocations a caller has not used yet. Each slot is in at most one reservation; an
// insert or recycle naming the lease takes slots out of it, and expire() hands back the
// reservations past their lease plus the grace period. Thread-safe.
class ReservationTable {
public:
    using Clock = std::chrono::steady_clock;
    enum class Take { OK, GONE, FOREIGN };
    struct Reclaimed {
        uint64_t generation = 0;
        std::vector<int32_t> slots[NUM_COMPONENT_TYPES];
    };

    ReservationTable(std::chrono::milliseconds lease, std::chrono::milliseconds grace);

    bool enabled() const { return lease_.count() > 0; }
    uint32_t lease_ms() const { return (uint32_t)lease_.count(); }
    uint32_t reserved(ComponentType c) const;
    size_t size() const;

    // Registers slots allocated at reset `generation`; returns the lease id (never 0).
    uint64_t add(uint64_t generation, const std::vector<int32_t> (&slots)[NUM_COMPONENT_TYPES],
                 Clock::time_point now = Clock::now());
    // All of `slots` out of `lease` or none: GONE when the lease is not held, FOREIGN when a
    // slot is not in it (or repeats). An emptied lease stays until settle() so put_back works.
    Take take(uint64_t lease, ComponentType c, const int32_t* slots, int n, uint64_t& generation);
    void settle(uint64_t lease);
    // The ones of `slots` still in `lease` go to `out`; false when the lease is not held.
    bool take_held(uint64_t lease, ComponentType c, const int32_t* slots, int n,
                   std::vector<int32_t>& out, uint64_t& generation);
    // Puts taken slots back; false (nothing done) when the lease is gone meanwhile.
    bool put_back(uint64_t lease, ComponentType c, const std::vector<int32_t>& slots);
    bool any_held(ComponentType c, const int32_t* slots, int n) const;
    // Slots the pool just handed out again: no reservation (of an earlier reset) keeps them.
    void forget(ComponentType c, const int32_t* slots, int n);
    // Extends the leases still held to now + lease; returns how many.
    int renew(const uint64_t* leases, int n, Clock::time_point now = Clock::now());
    std::vector<Reclaimed> expire(Clock::time_point now = Clock::now());

private:
    struct Reservation {
        uint64_t generation = 0;
        Clock::time_point expires;
        std::unordered_set<int32_t> slots[NUM_COMPONENT_TYPES];
        size_t left = 0;
    };
    void drop_slot(Reservation& r, ComponentType c, int32_t slot);

    const std::chrono::milliseconds lease_, grace_;
    mutable std::mutex mu_;
    std::unordered_map<uint64_t, Reservation> res_;
    std::unordered_map<int32_t, uint64_t> owner_[NUM_COMPONENT_TYPES];
    std::mt19937_64 rng_;
};

// Local-tree ops return BAD_REQUEST for invalid input; gRPC maps exceptions to INTERNAL.
class RemoteOpService {
public:
    using Deadline = std::chrono::system_clock::time_point;

    // `insert_mu` serializes allocate and insert (the svc client's RHT publish).
    RemoteOpService(LocalTreeConnector& tree, RadixClient& client,
                    std::mutex& insert_mu);
    ~RemoteOpService();
    RemoteOpService(const RemoteOpService&) = delete;
    RemoteOpService& operator=(const RemoteOpService&) = delete;

    // All-or-nothing: on a short pool, error = MEMPOOL_FULL and no slots. With `lease` the
    // slots are reserved (reply lease_id) while reservations are on; MEMPOOL_FULL too when other
    // reservations already hold slots of a pool and this one would take them past half of it.
    AllocateReply allocate(int n, Deadline deadline = Deadline::max(),
                           ComponentType component = ComponentType::FULL, bool lease = false);
    AllocateComponentsReply allocate_components(const std::vector<ComponentCount>& components,
                                                Deadline deadline = Deadline::max(),
                                                bool lease = false);
    QueryReply    query(const uint64_t* hashes, int n, const RemoteQuery& q,
                        Deadline deadline = Deadline::max());
    // slots[i] holds hashes[start + i]; invalid requests yield REMOTE_FAILED with remote_status = BAD_REQUEST.
    // With `lease_id` the slots must all still be in that reservation (else LEASE_EXPIRED, nothing
    // done); without it, slots of a reservation are refused with BAD_REQUEST.
    InsertResult  insert(const uint64_t* hashes, int n, int start, int length,
                         const int32_t* slots, bool auto_recycle,
                         ComponentType component = ComponentType::FULL, uint64_t lease_id = 0);
    InsertPathResult insert_path(const uint64_t* hashes, int n, int start, int length,
                                 const int32_t* full_slots, const std::vector<ComponentRun>& runs,
                                 bool auto_recycle, uint64_t lease_id = 0);
    // With `lease_id` only the slots still in that reservation go back.
    RemoteStatus  recycle(const int32_t* slots, int num_slots,
                          ComponentType component = ComponentType::FULL, uint64_t lease_id = 0);
    int           renew(const uint64_t* lease_ids, int n);
    ReservationTable& reservations() { return leases_; }
    LeaseStats lease_stats() const;
    // Drop a query(lock=true) pin.
    RemoteStatus  unlock(const uint64_t* hashes, int n, PinRecord&& pin);
    // With landing slots in `req`, also writes what blocks the drop into them through
    // the dedup writer; without an active writer it only drops.
    DedupReply    dedup_prefix(const uint64_t* hashes, int n, const DedupRequest& req = {},
                               Deadline deadline = Deadline::max());
    void set_dedup_writer(DedupWriter* w) { writer_ = w; }

private:
    uint32_t pool_total(ComponentType c);
    bool over_cap(ComponentType c, int n);
    // Inserts slots taken out of a reservation of `generation`: the tree refuses them after a
    // reset; leftovers go back to the reservation, or to the pool with auto_recycle.
    InsertResult insert_taken(const uint64_t* hashes, int n, int start, const int32_t* slots,
                              int length, bool auto_recycle, ComponentType c, uint64_t lease_id,
                              uint64_t generation);
    void reap_loop();

    LocalTreeConnector& tree_;
    RadixClient&        client_;
    std::mutex&         insert_mu_;
    bool                dedup_off_;
    DedupWriter*        writer_ = nullptr;
    ReservationTable    leases_;
    std::atomic<uint64_t> granted_{0}, expired_{0}, expired_slots_{0}, refused_{0}, over_cap_{0};
    std::mutex          reap_mu_;
    std::condition_variable reap_cv_;
    bool                stopping_ = false;
    std::thread         reaper_;
};

}  // namespace radixshmem
