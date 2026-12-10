// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "bilateral_transport.h"   // IRemoteOp{Client,Server}Transport
#include "cluster_protocol.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace radixshmem {

constexpr int kGrpcRemoteOpMaxMessageBytes = MAX_REMOTE_OP_MESSAGE_BYTES;
constexpr int kGrpcRemoteOpKeepaliveMs = 10000;
constexpr const char* kGrpcRemoteOpInstanceKey = "radixshmem-instance";

// Default per-op deadline (RADIXSHMEM_REMOTE_OP_TIMEOUT_MS, else 5000 ms).
int grpc_remote_op_timeout_ms();

// Concurrent per-target channel, no retries: TIMEOUT/UNAVAILABLE does not imply the op was skipped.
class GrpcRemoteOpClientTransport : public IRemoteOpClientTransport {
public:
    // `target` is "host:port"; the channel connects lazily.
    GrpcRemoteOpClientTransport(const std::string& target, int timeout_ms,
                                uint64_t instance_id);
    ~GrpcRemoteOpClientTransport() override;

    GrpcRemoteOpClientTransport(const GrpcRemoteOpClientTransport&) = delete;
    GrpcRemoteOpClientTransport& operator=(const GrpcRemoteOpClientTransport&) = delete;

    AllocateReply allocate(int n, ComponentType component = ComponentType::FULL,
                           bool lease = false) override;
    QueryReply query(const uint64_t* hashes, int n, const RemoteQuery& q) override;
    InsertResult insert(const uint64_t* hashes, int n, int start, int length,
                        const int32_t* slots, bool auto_recycle,
                        ComponentType component = ComponentType::FULL,
                        uint64_t lease_id = 0) override;
    AllocateComponentsReply allocate_components(
        const std::vector<ComponentCount>& components, bool lease = false) override;
    InsertPathResult insert_path(const uint64_t* hashes, int n, int start, int length,
                                 const int32_t* full_slots, const std::vector<ComponentRun>& runs,
                                 bool auto_recycle, uint64_t lease_id = 0) override;
    RemoteStatus recycle(const int32_t* slots, int num_slots,
                         ComponentType component = ComponentType::FULL,
                         uint64_t lease_id = 0) override;
    RemoteStatus renew(const uint64_t* lease_ids, int n, int* renewed = nullptr) override;
    RemoteStatus unlock(const uint64_t* hashes, int n, const PinRecord& pin) override;
    DedupReply dedup_prefix(const uint64_t* hashes, int n,
                            const DedupRequest& req = {}) override;
    RemoteStatus xrc_connect(const XrcConnInfo& mine, XrcConnInfo& theirs) override;
    bool connected() override;
    void connect() override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Binds on construction and serves XrcConnect through `xrc` (UNIMPLEMENTED without
// one); the other ops are UNAVAILABLE until start(svc); stop() drains handlers.
class GrpcRemoteOpServer : public IRemoteOpServerTransport {
public:
    // listen_port 0 = OS-assigned; bind failure throws.
    GrpcRemoteOpServer(uint16_t listen_port, uint64_t instance_id, XrcAcceptor xrc = {});
    ~GrpcRemoteOpServer() override;

    GrpcRemoteOpServer(const GrpcRemoteOpServer&) = delete;
    GrpcRemoteOpServer& operator=(const GrpcRemoteOpServer&) = delete;

    uint16_t port() const;   // the bound port

    void start(RemoteOpService& svc) override;
    void stop() override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace radixshmem

