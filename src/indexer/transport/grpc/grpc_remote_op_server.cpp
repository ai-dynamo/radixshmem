// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Gated, bounded RemoteOpService RPCs: business results in replies, request failures in gRPC status codes.
#include "grpc_remote_op.hpp"


#include "remote_op_service.hpp"
#include "remote_ops.grpc.pb.h"
#include "remote_ops_codec.hpp"

#include <grpcpp/grpcpp.h>
#include <grpcpp/resource_quota.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace radixshmem {

namespace pb = ::radixshmem::remoteops::v1;

namespace {

constexpr int kNumCqs     = 4;
constexpr int kMinPollers = 4;   // per CQ
constexpr int kMaxPollers = 8;   // per CQ

int remote_op_max_threads() {
    const char* e = ::getenv("RADIXSHMEM_REMOTE_OP_MAX_THREADS");
    const int v = e ? std::atoi(e) : 0;
    return std::max(v > 0 ? v : 256, kNumCqs * kMaxPollers + 1);
}

// A service-level reject: BAD_REQUEST is the caller's fault, the rest ours.
grpc::Status to_grpc_status(RemoteStatus st) {
    if (st == RemoteStatus::BAD_REQUEST)
        return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT,
                            "remote-op: invalid arguments");
    if (st == RemoteStatus::TIMEOUT)
        return grpc::Status(grpc::StatusCode::DEADLINE_EXCEEDED,
                            "remote-op: deadline passed before the op ran");
    return grpc::Status(grpc::StatusCode::INTERNAL,
                        "remote-op: status " + std::to_string((int)st));
}

}  // namespace

struct GrpcRemoteOpServer::Impl final : pb::RemoteOps::Service {
    std::unique_ptr<grpc::Server> server;
    int port = 0;
    std::string instance;

    XrcAcceptor       xrc;
    RemoteOpService*  svc = nullptr;
    std::atomic<bool> ready{false};
    std::once_flag    stopped;

    bool for_us(grpc::ServerContext* ctx) const {
        const auto& md = ctx->client_metadata();
        auto it = md.find(kGrpcRemoteOpInstanceKey);
        return it != md.end() && it->second == grpc::string_ref(instance);
    }

    template <typename Op>
    grpc::Status run(grpc::ServerContext* ctx, Op&& op) {
        if (!ready.load())
            return grpc::Status(grpc::StatusCode::UNAVAILABLE,
                                "remote-op: server not serving");
        if (!for_us(ctx))
            return grpc::Status(grpc::StatusCode::FAILED_PRECONDITION,
                                "remote-op: request for another server instance");
        try {
            return op();
        } catch (const std::exception& e) {
            return grpc::Status(grpc::StatusCode::INTERNAL, e.what());
        }
    }

    // Not gated on start(): peers connect while this server's own bootstrap goes on.
    grpc::Status XrcConnect(grpc::ServerContext* ctx, const pb::XrcConnectRequest* req,
                            pb::XrcConnectResponse* rep) override {
        if (!xrc)
            return grpc::Status(grpc::StatusCode::UNIMPLEMENTED,
                                "remote-op: no RDMA side on this server");
        if (!for_us(ctx))
            return grpc::Status(grpc::StatusCode::FAILED_PRECONDITION,
                                "remote-op: request for another server instance");
        XrcConnInfo caller;
        if (!xrc_from_pb(req->caller(), caller))
            return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "remote-op: bad GID");
        try {
            xrc_to_pb(xrc(caller), rep->mutable_target());
            return grpc::Status::OK;
        } catch (const std::exception& e) {
            return grpc::Status(grpc::StatusCode::INTERNAL, e.what());
        }
    }

    grpc::Status Allocate(grpc::ServerContext* ctx, const pb::AllocateRequest* req,
                          pb::AllocateResponse* rep) override {
        return run(ctx, [&] {
            AllocateReply r = svc->allocate(req->num_blocks(), ctx->deadline(),
                                            static_cast<ComponentType>(req->component()),
                                            req->lease());
            if (r.status != RemoteStatus::OK) return to_grpc_status(r.status);
            rep->set_error(static_cast<pb::InsertError>(r.error));
            rep->mutable_slots()->Add(r.slots.begin(), r.slots.end());
            rep->set_lease_id(r.lease_id);
            rep->set_lease_ms(r.lease_ms);
            return grpc::Status::OK;
        });
    }

    grpc::Status AllocateComponents(grpc::ServerContext* ctx,
                                    const pb::AllocateComponentsRequest* req,
                                    pb::AllocateComponentsResponse* rep) override {
        return run(ctx, [&] {
            std::vector<ComponentCount> components(req->components_size());
            for (int i = 0; i < req->components_size(); i++) {
                components[i].component = static_cast<ComponentType>(req->components(i).component());
                components[i].n = req->components(i).num_blocks();
            }
            AllocateComponentsReply r = svc->allocate_components(components, ctx->deadline(),
                                                                 req->lease());
            if (r.status != RemoteStatus::OK) return to_grpc_status(r.status);
            rep->set_error(static_cast<pb::InsertError>(r.error));
            for (const std::vector<int32_t>& s : r.slots)
                rep->add_components()->mutable_slots()->Add(s.begin(), s.end());
            rep->set_lease_id(r.lease_id);
            rep->set_lease_ms(r.lease_ms);
            return grpc::Status::OK;
        });
    }

    grpc::Status Query(grpc::ServerContext* ctx, const pb::QueryRequest* req,
                       pb::QueryResponse* rep) override {
        return run(ctx, [&] {
            RemoteQuery q;
            q.mask = req->mask();
            q.lock = req->lock();
            q.update_meta = req->update_meta();
            q.window = {req->incumbent(), req->full_from()};
            QueryReply r = svc->query(req->hashes().data(), req->hashes_size(), q,
                                      ctx->deadline());
            if (r.status != RemoteStatus::OK) return to_grpc_status(r.status);
            if (!r.pin.empty() &&
                (ctx->IsCancelled() || std::chrono::system_clock::now() >= ctx->deadline())) {
                // The caller gave up and never learns of the pin: drop it here. Its cancel may
                // not be seen yet; past the deadline it drops the reply anyway.
                (void)svc->unlock(req->hashes().data(), req->hashes_size(),
                                  std::move(r.pin));
                return grpc::Status(grpc::StatusCode::CANCELLED,
                                    "remote-op: caller gone, pin released");
            }
            rep->set_hit_length(r.hit_length);
            rep->mutable_slots()->Add(r.slots.begin(), r.slots.end());
            rep->set_swa_start(r.swa_start);
            rep->mutable_swa_slots()->Add(r.swa_slots.begin(), r.swa_slots.end());
            if (r.mamba_slot != INVALID_COMPONENT_SLOT)
                rep->mutable_mamba()->set_slot(r.mamba_slot);
            if (!r.pin.empty()) pin_to_pb(r.pin, rep->mutable_pin());
            return grpc::Status::OK;
        });
    }

    grpc::Status Insert(grpc::ServerContext* ctx, const pb::InsertRequest* req,
                        pb::InsertResponse* rep) override {
        return run(ctx, [&] {
            InsertResult r = svc->insert(
                req->hashes().data(), req->hashes_size(), req->start(),
                req->slots_size(), req->slots().data(), req->auto_recycle(),
                static_cast<ComponentType>(req->component()), req->lease_id());
            if (r.remote_status != RemoteStatus::OK)
                return to_grpc_status(r.remote_status);
            rep->set_error(static_cast<pb::InsertError>(r.error));
            rep->mutable_unused_slots()->Add(r.unused_slots.begin(),
                                             r.unused_slots.end());
            return grpc::Status::OK;
        });
    }

    grpc::Status InsertPath(grpc::ServerContext* ctx, const pb::InsertPathRequest* req,
                            pb::InsertPathResponse* rep) override {
        return run(ctx, [&] {
            std::vector<ComponentRun> runs(req->runs_size());
            for (int i = 0; i < req->runs_size(); i++) {
                const pb::ComponentRun& m = req->runs(i);
                runs[i].component = static_cast<ComponentType>(m.component());
                runs[i].end = m.end();
                runs[i].slots.assign(m.slots().begin(), m.slots().end());
            }
            InsertPathResult r = svc->insert_path(
                req->hashes().data(), req->hashes_size(), req->start(),
                req->full_slots_size(), req->full_slots().data(), runs, req->auto_recycle(),
                req->lease_id());
            if (r.remote_status != RemoteStatus::OK)
                return to_grpc_status(r.remote_status);
            auto put = [](const InsertResult& in, pb::InsertResponse* o) {
                o->set_error(static_cast<pb::InsertError>(in.error));
                o->mutable_unused_slots()->Add(in.unused_slots.begin(), in.unused_slots.end());
            };
            put(r.full, rep->mutable_full());
            for (const InsertResult& x : r.runs) put(x, rep->add_runs());
            return grpc::Status::OK;
        });
    }

    grpc::Status Recycle(grpc::ServerContext* ctx, const pb::RecycleRequest* req,
                         pb::RecycleResponse*) override {
        return run(ctx, [&] {
            RemoteStatus st = svc->recycle(req->slots().data(),
                                           req->slots_size(),
                                           static_cast<ComponentType>(req->component()),
                                           req->lease_id());
            return st == RemoteStatus::OK ? grpc::Status::OK
                                          : to_grpc_status(st);
        });
    }

    grpc::Status Renew(grpc::ServerContext* ctx, const pb::RenewRequest* req,
                       pb::RenewResponse* rep) override {
        return run(ctx, [&] {
            if (req->lease_ids_size() > MAX_REMOTE_OP_BLOCKS)
                return to_grpc_status(RemoteStatus::BAD_REQUEST);
            rep->set_renewed((uint32_t)svc->renew(req->lease_ids().data(), req->lease_ids_size()));
            return grpc::Status::OK;
        });
    }

    grpc::Status Unlock(grpc::ServerContext* ctx, const pb::UnlockRequest* req,
                        pb::UnlockResponse*) override {
        return run(ctx, [&] {
            RemoteStatus st = svc->unlock(req->hashes().data(), req->hashes_size(),
                                          pin_from_pb(req->pin()));
            return st == RemoteStatus::OK ? grpc::Status::OK
                                          : to_grpc_status(st);
        });
    }

    grpc::Status DedupPrefix(grpc::ServerContext* ctx, const pb::DedupPrefixRequest* req,
                             pb::DedupPrefixResponse* rep) override {
        return run(ctx, [&] {
            DedupRequest in;
            in.rank = req->rank();
            in.tail_cap = req->tail_cap();
            in.branch_cap = req->branch_cap();
            for (int k = 0; k < NUM_COMPONENT_TYPES && k < req->landing_size(); k++)
                in.landing[k].assign(req->landing(k).slots().begin(),
                                     req->landing(k).slots().end());
            DedupReply r = svc->dedup_prefix(req->hashes().data(), req->hashes_size(), in,
                                             ctx->deadline());
            if (r.status != RemoteStatus::OK) return to_grpc_status(r.status);
            rep->set_freed(r.freed);
            for (const MovedPath& p : r.moved) {
                pb::MovedPath* m = rep->add_moved();
                m->set_base(p.base);
                m->mutable_hashes()->Add(p.hashes.begin(), p.hashes.end());
                m->set_full_from(p.full_from);
                m->mutable_full()->Add(p.full.begin(), p.full.end());
                m->mutable_full_age_ns()->Add(p.full_age_ns.begin(), p.full_age_ns.end());
                for (const MovedCell& c : p.cells) {
                    pb::MovedCell* x = m->add_cells();
                    x->set_component(static_cast<pb::Component>(c.component));
                    x->set_pos(c.pos);
                    x->set_slot(c.slot);
                    x->set_age_ns(c.age_ns);
                }
            }
            for (const std::vector<int32_t>& u : r.unused)
                rep->add_unused()->mutable_slots()->Add(u.begin(), u.end());
            return grpc::Status::OK;
        });
    }
};

GrpcRemoteOpServer::GrpcRemoteOpServer(uint16_t listen_port, uint64_t instance_id,
                                       XrcAcceptor xrc)
    : impl_(std::make_unique<Impl>()) {
    impl_->instance = std::to_string(instance_id);
    impl_->xrc = std::move(xrc);

    grpc::ServerBuilder builder;
    builder.AddListeningPort("0.0.0.0:" + std::to_string(listen_port),
                             grpc::InsecureServerCredentials(), &impl_->port);
    builder.RegisterService(impl_.get());
    builder.SetMaxReceiveMessageSize(kGrpcRemoteOpMaxMessageBytes);
    builder.SetMaxSendMessageSize(kGrpcRemoteOpMaxMessageBytes);
    builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_PERMIT_WITHOUT_CALLS, 1);
    builder.AddChannelArgument(GRPC_ARG_HTTP2_MIN_RECV_PING_INTERVAL_WITHOUT_DATA_MS,
                               kGrpcRemoteOpKeepaliveMs / 2);
    // A second server on a taken port must fail, not share it.
    builder.AddChannelArgument(GRPC_ARG_ALLOW_REUSEPORT, 0);
    // Four CQs with 4-8 pollers each cut per-call thread handoffs (measured: 3.5x query throughput, 40% less CPU per op).
    builder.SetSyncServerOption(grpc::ServerBuilder::NUM_CQS, kNumCqs);
    builder.SetSyncServerOption(grpc::ServerBuilder::MIN_POLLERS, kMinPollers);
    builder.SetSyncServerOption(grpc::ServerBuilder::MAX_POLLERS, kMaxPollers);
    grpc::ResourceQuota quota("radixshmem-remote-op");
    quota.SetMaxThreads(remote_op_max_threads());
    builder.SetResourceQuota(quota);
    impl_->server = builder.BuildAndStart();
    if (!impl_->server || impl_->port == 0)
        throw std::runtime_error("remote-op: gRPC server failed to bind port " +
                                 std::to_string(listen_port));
}

GrpcRemoteOpServer::~GrpcRemoteOpServer() { stop(); }

uint16_t GrpcRemoteOpServer::port() const { return (uint16_t)impl_->port; }

void GrpcRemoteOpServer::start(RemoteOpService& svc) {
    impl_->svc = &svc;
    impl_->ready.store(true);
}

void GrpcRemoteOpServer::stop() {
    std::call_once(impl_->stopped, [this] {
        // Close admission and drain service-holding handlers; deadline expiry cancels pending calls on the wire.
        impl_->ready.store(false);
        impl_->server->Shutdown(std::chrono::system_clock::now() +
                                std::chrono::seconds(1));
        impl_->server->Wait();
    });
}

}  // namespace radixshmem

