// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "hash.h"
#include "health_check.h"
#include "radix_client.h"
#include "radix_server.h"
#include "types.h"

#include "cluster_protocol.h"
#include "verbs_loader.hpp"

#include "etcd_client.hpp"   // src/registry: the Go-wrapper etcd client, bound as _core.EtcdKv

#include <array>
#include <optional>

namespace py = pybind11;
using namespace radixshmem;

static py::array_t<int32_t> vec_to_npy_i32(const std::vector<int32_t>& v) {
    py::array_t<int32_t> arr(static_cast<py::ssize_t>(v.size()));
    std::memcpy(arr.mutable_data(), v.data(), v.size() * sizeof(int32_t));
    return arr;
}

static py::array_t<uint64_t> vec_to_npy_u64(const std::vector<uint64_t>& v) {
    py::array_t<uint64_t> arr(static_cast<py::ssize_t>(v.size()));
    if (!v.empty())
        std::memcpy(arr.mutable_data(), v.data(), v.size() * sizeof(uint64_t));
    return arr;
}


static py::tuple writeback_task_tuple(const WritebackTask& t) {
    const HeldEviction& h = t.h;
    py::array_t<uint64_t> hashes(static_cast<py::ssize_t>(h.hashes.size()));
    std::memcpy(hashes.mutable_data(), h.hashes.data(), h.hashes.size() * sizeof(uint64_t));
    py::array_t<uint32_t> ends(static_cast<py::ssize_t>(h.mamba_ends.size()));
    std::memcpy(ends.mutable_data(), h.mamba_ends.data(), h.mamba_ends.size() * sizeof(uint32_t));
    return py::make_tuple(t.id, hashes, vec_to_npy_i32(h.full_slots), vec_to_npy_i32(h.swa_slots),
                          ends, vec_to_npy_i32(h.mamba_slots), h.evicted_from, h.generation);
}

template <typename T>
static py::array_t<T> vec_to_npy(const std::vector<T>& v) {
    py::array_t<T> arr(static_cast<py::ssize_t>(v.size()));
    std::memcpy(arr.mutable_data(), v.data(), v.size() * sizeof(T));
    return arr;
}

static py::dict tree_dump_dict(const TreeDump& d) {
    py::dict out;
    out["parent"] = vec_to_npy(d.parent);
    out["level"] = vec_to_npy(d.level);
    out["depth"] = vec_to_npy(d.depth);
    out["num_blocks"] = vec_to_npy(d.num_blocks);
    out["swa_blocks"] = vec_to_npy(d.swa_blocks);
    out["ref_count"] = vec_to_npy(d.ref_count);
    out["last_access"] = vec_to_npy(d.last_access);
    out["mamba"] = vec_to_npy(d.mamba);
    out["hashes"] = vec_to_npy(d.hashes);
    out["now"] = d.now;
    out["nodes_in_pool"] = d.nodes_in_pool;
    out["total_blocks"] = d.total_blocks;
    out["torn"] = d.torn;
    out["truncated"] = d.truncated;
    out["block_size"] = d.block_size;
    out["register_chunk_size"] = d.register_chunk_size;
    out["reset_generation"] = d.reset_generation;
    out["is_distributed"] = d.is_distributed;
    out["rank"] = d.rank;
    out["node_name"] = d.node_name;
    out["cluster_id"] = d.cluster_id;
    return out;
}

static WritebackQueue& writeback_of(RadixServer& s) {
    WritebackQueue* q = s.writeback();
    if (!q) throw std::runtime_error("write-back is not enabled on this server");
    return *q;
}

static py::dict peer_fault_dict(const PeerFaultCounters* c) {
    auto v = [&](const std::atomic<uint64_t> PeerFaultCounters::*f) {
        return c ? (c->*f).load(std::memory_order_relaxed) : 0;
    };
    py::dict d;
    d["peer_down_events"]    = v(&PeerFaultCounters::down_events);
    d["rht_writes_dropped"]  = v(&PeerFaultCounters::rht_writes);
    d["rht_removes_dropped"] = v(&PeerFaultCounters::rht_removes);
    d["rht_lookups_skipped"] = v(&PeerFaultCounters::rht_lookups);
    d["walks_skipped"]       = v(&PeerFaultCounters::walks);
    return d;
}

template <typename T>
static std::pair<const T*, int> npy_1d(const py::array_t<T>& a,
                                       const char* what) {
    auto buf = a.request();
    if (buf.ndim != 1)
        throw std::runtime_error(std::string(what) + " must be 1-D array");
    return { static_cast<const T*>(buf.ptr), static_cast<int>(buf.shape[0]) };
}

static py::array_t<uint64_t> py_compute_hashes(py::array_t<int64_t> token_ids,
                                                int tokens_per_block) {
    auto [ptr, len] = npy_1d(token_ids, "token_ids");
    std::vector<uint64_t> vec;
    {
        py::gil_scoped_release release;
        vec = RadixClient::compute_hashes(ptr, len, tokens_per_block);
    }
    py::array_t<uint64_t> arr(static_cast<py::ssize_t>(vec.size()));
    std::memcpy(arr.mutable_data(), vec.data(), vec.size() * sizeof(uint64_t));
    return arr;
}

void bind_data(py::module_& m);
void bind_persist(py::module_& m);

PYBIND11_MODULE(_core, m) {
    m.doc() = "radixshmem: shared-memory radix tree for KV cache prefix matching";

    // ==================== Enums ====================

    py::enum_<InsertError>(m, "InsertError")
        .value("OK", InsertError::OK)
        .value("NODE_POOL_FULL", InsertError::NODE_POOL_FULL)
        .value("DATA_POOL_FULL", InsertError::DATA_POOL_FULL)
        .value("HT_POOL_FULL", InsertError::HT_POOL_FULL)
        .value("MEMPOOL_FULL", InsertError::MEMPOOL_FULL)
        .value("REMOTE_FAILED", InsertError::REMOTE_FAILED)
        .value("BAD_REQUEST", InsertError::BAD_REQUEST)
        .value("FULL_PATH_MISSING", InsertError::FULL_PATH_MISSING)
        .value("RESET", InsertError::RESET)
        .value("LEASE_EXPIRED", InsertError::LEASE_EXPIRED);

    py::enum_<EvictPolicy>(m, "EvictPolicy")
        .value("LRU", EvictPolicy::LRU);


    py::enum_<RemoteStatus>(m, "RemoteStatus")
        .value("OK", RemoteStatus::OK)
        .value("BAD_REQUEST", RemoteStatus::BAD_REQUEST)
        .value("UNKNOWN_OP", RemoteStatus::UNKNOWN_OP)
        .value("TIMEOUT", RemoteStatus::TIMEOUT)
        .value("BAD_REPLY", RemoteStatus::BAD_REPLY)
        .value("BAD_TARGET", RemoteStatus::BAD_TARGET)
        .value("INTERNAL", RemoteStatus::INTERNAL)
        .value("UNAVAILABLE", RemoteStatus::UNAVAILABLE)
        .value("RESOURCE_EXHAUSTED", RemoteStatus::RESOURCE_EXHAUSTED)
        .value("STALE_TARGET", RemoteStatus::STALE_TARGET);


    m.attr("MAX_REMOTE_OP_BLOCKS") = MAX_REMOTE_OP_BLOCKS;
    // Largest register chunk in blocks (register_chunk_tokens / block_size) RadixShmemTree::create accepts.
    m.attr("MAX_REGISTER_CHUNK_SIZE") = BuddyHeader::MAX_DATA_BLOCKS;
    py::enum_<ComponentType>(m, "ComponentType")
        .value("FULL", ComponentType::FULL)
        .value("SWA", ComponentType::SWA)
        .value("MAMBA", ComponentType::MAMBA);

    // Create-time component ABI, read back from the shm header.
    py::class_<ComponentConfig>(m, "ComponentConfig")
        .def_readonly("abi_version", &ComponentConfig::abi_version)
        .def_readonly("component_mask", &ComponentConfig::component_mask)
        .def_readonly("logical_block_tokens", &ComponentConfig::logical_block_tokens)
        .def_readonly("swa_window_blocks", &ComponentConfig::swa_window_blocks)
        .def_readonly("mamba_state_bytes", &ComponentConfig::mamba_state_bytes)
        .def("__repr__", [](const ComponentConfig& c) {
            return "ComponentConfig(component_mask=" + std::to_string(c.component_mask) +
                   ", logical_block_tokens=" + std::to_string(c.logical_block_tokens) +
                   ", swa_window_blocks=" + std::to_string(c.swa_window_blocks) +
                   ", mamba_state_bytes=" + std::to_string(c.mamba_state_bytes) + ")";
        });

    m.attr("COMPONENT_MASK_FULL") = COMPONENT_MASK_FULL;
    m.attr("COMPONENT_MASK_SWA") = COMPONENT_MASK_SWA;
    m.attr("COMPONENT_MASK_MAMBA") = COMPONENT_MASK_MAMBA;
    m.attr("INVALID_COMPONENT_SLOT") = INVALID_COMPONENT_SLOT;
    m.attr("SHM_VERSION") = SHM_VERSION;
    m.attr("CLUSTER_PROTOCOL_VERSION") = CLUSTER_PROTOCOL_VERSION;
    m.def("rdma_error", &verbs::ibverbs_error,
          "Why rdma-core cannot be loaded for the RDMA planes, or an empty string when it can.");

    // ==================== Config ====================

    py::class_<ShmConfig>(m, "ShmConfig")
        .def(py::init<>())
        .def(py::init([](uint32_t max_nodes, uint32_t max_blocks,
                         int block_size, int register_chunk_tokens,
                         float background_evict_ratio,
                         EvictPolicy evict_policy, float data_pool_ratio,
                         const std::string& hugepage_path,
                         uint32_t component_mask, uint32_t swa_window_blocks,
                         uint64_t mamba_state_bytes, uint32_t swa_max_blocks,
                         uint32_t mamba_max_slots,
                         uint32_t kvevent_ring_capacity) {
            ShmConfig c;
            c.max_nodes = max_nodes;
            c.max_blocks = max_blocks;
            c.block_size = block_size;
            c.register_chunk_tokens = register_chunk_tokens;
            c.background_evict_ratio = background_evict_ratio;
            c.evict_policy = evict_policy;
            c.data_pool_ratio = data_pool_ratio;
            c.hugepage_path = hugepage_path;
            c.component_mask = component_mask;
            c.swa_window_blocks = swa_window_blocks;
            c.mamba_state_bytes = mamba_state_bytes;
            c.swa_max_blocks = swa_max_blocks;
            c.mamba_max_slots = mamba_max_slots;
            c.kvevent_ring_capacity = kvevent_ring_capacity;
            return c;
        }),
        py::arg("max_nodes") = 0,
        py::arg("max_blocks") = 0,
        py::arg("block_size") = 1,
        py::arg("register_chunk_tokens") = DEFAULT_REGISTER_CHUNK_TOKENS,
        py::arg("background_evict_ratio") = 0.05f,
        py::arg("evict_policy") = EvictPolicy::LRU,
        py::arg("data_pool_ratio") = 4.0f,
        py::arg("hugepage_path") = "/dev/hugepages",
        py::arg("component_mask") = COMPONENT_MASK_FULL,
        py::arg("swa_window_blocks") = 0,
        py::arg("mamba_state_bytes") = 0,
        py::arg("swa_max_blocks") = 0,
        py::arg("mamba_max_slots") = 0,
        py::arg("kvevent_ring_capacity") = 0)
        .def_readwrite("max_nodes", &ShmConfig::max_nodes)
        .def_readwrite("max_blocks", &ShmConfig::max_blocks)
        .def_readwrite("block_size", &ShmConfig::block_size)
        .def_readwrite("register_chunk_tokens", &ShmConfig::register_chunk_tokens)
        .def_readwrite("background_evict_ratio", &ShmConfig::background_evict_ratio)
        .def_readwrite("evict_policy", &ShmConfig::evict_policy)
        .def_readwrite("data_pool_ratio", &ShmConfig::data_pool_ratio)
        .def_readwrite("hugepage_path", &ShmConfig::hugepage_path)
        .def_readwrite("component_mask", &ShmConfig::component_mask)
        .def_readwrite("swa_window_blocks", &ShmConfig::swa_window_blocks)
        .def_readwrite("mamba_state_bytes", &ShmConfig::mamba_state_bytes)
        .def_readwrite("swa_max_blocks", &ShmConfig::swa_max_blocks)
        .def_readwrite("mamba_max_slots", &ShmConfig::mamba_max_slots)
        .def_readwrite("kvevent_ring_capacity", &ShmConfig::kvevent_ring_capacity)
        .def("effective_max_nodes", &ShmConfig::effective_max_nodes)
        .def("effective_register_chunk_size", &ShmConfig::effective_register_chunk_size,
             "register_chunk_tokens in blocks, what the tree is created with.")
        .def("effective_data_pool_bytes", &ShmConfig::effective_data_pool_bytes)
        .def("__repr__", [](const ShmConfig& c) {
            const char* policy = c.evict_policy == EvictPolicy::LRU ? "LRU" : "unknown";
            return "ShmConfig(max_nodes=" + std::to_string(c.max_nodes) +
                   ", max_blocks=" + std::to_string(c.max_blocks) +
                   ", block_size=" + std::to_string(c.block_size) +
                   ", register_chunk_tokens=" + std::to_string(c.register_chunk_tokens) +
                   ", background_evict_ratio=" + std::to_string(c.background_evict_ratio) +
                   ", evict_policy=" + std::string(policy) +
                   ", data_pool_ratio=" + std::to_string(c.data_pool_ratio) +
                   ", hugepage_path=" + c.hugepage_path +
                   ", component_mask=" + std::to_string(c.component_mask) +
                   ", swa_window_blocks=" + std::to_string(c.swa_window_blocks) +
                   ", mamba_state_bytes=" + std::to_string(c.mamba_state_bytes) +
                   ", swa_max_blocks=" + std::to_string(c.swa_max_blocks) +
                   ", mamba_max_slots=" + std::to_string(c.mamba_max_slots) +
                   ", kvevent_ring_capacity=" +
                       std::to_string(c.kvevent_ring_capacity) + ")";
        });

    py::class_<RadixServerConfig>(m, "RadixServerConfig")
        .def(py::init<>())
        .def_readwrite("name", &RadixServerConfig::name)
        .def_readwrite("shm",  &RadixServerConfig::shm)
        .def_readwrite("persist_fence_wait_s", &RadixServerConfig::persist_fence_wait_s)
        .def_readwrite("rank", &RadixServerConfig::rank)
        .def_readwrite("world_size", &RadixServerConfig::world_size)
        .def_readwrite("registry", &RadixServerConfig::registry)
        .def_readwrite("cluster_id", &RadixServerConfig::cluster_id)
        .def_readwrite("node_name", &RadixServerConfig::node_name)
        // Distributed-mode bootstrap IP peers connect to (required when world_size>1;
        // "0.0.0.0" for a single-node test). rpc_interface resolves the IP from a NIC
        // and wins over rpc_address.
        .def_readwrite("rpc_address", &RadixServerConfig::rpc_address)
        .def_readwrite("rpc_interface", &RadixServerConfig::rpc_interface)
        // gRPC endpoint peers reach (remote ops, peer queries, XRC setup); 0 = OS-assigned,
        // the real port is published.
        .def_property("rpc_port",
                      [](const RadixServerConfig& c) { return (int)c.rpc_port; },
                      [](RadixServerConfig& c, int v) { c.rpc_port = (uint16_t)v; })
        .def_readwrite("bootstrap_timeout_sec",
                       &RadixServerConfig::bootstrap_timeout_sec)
        .def_readwrite("lease_ttl_sec", &RadixServerConfig::lease_ttl_sec)
        .def_readwrite("register_chunk_tokens",
                       &RadixServerConfig::register_chunk_tokens)
        // Membership gate: bootstrap waits for max(RADIXSHMEM_RHT_SHARDS of an RDMA
        // RHT, expected_min_nodes) peers, stable for settle_ms. > 1 enables distributed mode.
        .def_readwrite("expected_min_nodes",
                       &RadixServerConfig::expected_min_nodes)
        .def_readwrite("settle_ms", &RadixServerConfig::settle_ms)
        .def_readwrite("writeback_enabled", &RadixServerConfig::writeback_enabled)
        .def_readwrite("writeback_max_held_ratio", &RadixServerConfig::writeback_max_held_ratio);

    // Resolve network settings in place; return a summary or raise on invalid or ambiguous choices.
    m.def("resolve_cluster_net", &resolve_cluster_net, py::arg("cfg"),
          py::call_guard<py::gil_scoped_release>());

    // ==================== Result types ====================

    // One-shot cleanup callable: r.finalize() runs once, later calls are no-ops.
    py::class_<FinalizeFn>(m, "FinalizeFn")
        .def("__call__", [](FinalizeFn& f) {
            py::gil_scoped_release rel;
            f();
        })
        .def("__bool__", [](const FinalizeFn& f) { return (bool)f; })
        .def("empty", &FinalizeFn::empty);

    py::class_<ComponentQueryResult>(m, "ComponentQueryResult")
        .def_readonly("status",       &ComponentQueryResult::status)
        .def_readonly("common_hit",   &ComponentQueryResult::common_hit)
        // Source-tagged Full runs sorted by offset, tiling
        // [0, common_hit): list of (source_rank, offset, slot_ids).
        .def_property_readonly("full_fragments", [](const ComponentQueryResult& r) {
            py::list runs;
            for (const auto& run : r.full_fragments)
                runs.append(py::make_tuple(run.source_rank,
                                           run.offset,
                                           vec_to_npy_i32(run.slot_ids)));
            return runs;
        })
        .def_property_readonly("swa_source_rank",
                               [](const ComponentQueryResult& r) {
            return r.swa.source_rank;
        })
        .def_property_readonly("swa_start", [](const ComponentQueryResult& r) {
            return r.swa.offset;
        })
        .def_property_readonly("swa_slots", [](const ComponentQueryResult& r) {
            return vec_to_npy_i32(r.swa.slot_ids);
        })
        // None when no checkpoint; else (source_rank, slot_id) at common_hit.
        .def_property_readonly("mamba", [](const ComponentQueryResult& r)
                                            -> py::object {
            if (!r.mamba) return py::none();
            return py::make_tuple(r.mamba->source_rank, r.mamba->slot_id);
        })
        .def_readonly("remote_instance",   &ComponentQueryResult::remote_instance)
        .def_readonly("rdma_read_count",   &ComponentQueryResult::rdma_read_count)
        .def_readonly("rdma_atomic_count", &ComponentQueryResult::rdma_atomic_count)
        .def_property_readonly("finalize",
            [](ComponentQueryResult& r) -> FinalizeFn& { return r.finalize; },
            py::return_value_policy::reference_internal);

    py::class_<QueryResult>(m, "QueryResult")
        // Request-level transport status (remote_query fills the real one).
        .def_readonly("status",            &QueryResult::status)
        // Totals (local + remote when distributed)
        .def_readonly("total_hit_length",  &QueryResult::total_hit_length)
        // Local-tree details
        .def_readonly("local_hit_length",  &QueryResult::local_hit_length)
        // Local matched-prefix slots
        .def_property_readonly("prefix_slots", [](const QueryResult& r) {
            return vec_to_npy_i32(r.prefix_slots);
        })
        // Remote-tree details (single-node: remote_node_id == -1)
        .def_readonly("remote_node_id",       &QueryResult::remote_node_id)
        .def_readonly("remote_hit_length",    &QueryResult::remote_hit_length)
        .def_property_readonly("remote_slots", [](const QueryResult& r) {
            return vec_to_npy_i32(r.remote_slots);
        })
        // RDMA stats
        .def_readonly("rdma_read_count",      &QueryResult::rdma_read_count)
        .def_readonly("rdma_atomic_count",    &QueryResult::rdma_atomic_count)
        // One-shot cleanup handle; exposed by reference so __bool__ flips after call.
        .def_property_readonly("finalize",
            [](QueryResult& r) -> FinalizeFn& { return r.finalize; },
            py::return_value_policy::reference_internal);

    py::class_<InsertResult>(m, "InsertResult")
        .def_readonly("error", &InsertResult::error)
        .def_readonly("remote_status", &InsertResult::remote_status)
        .def_property_readonly("unused_slots", [](const InsertResult& r) {
            return vec_to_npy_i32(r.unused_slots);
        });

    py::class_<InsertPathResult>(m, "InsertPathResult")
        .def_readonly("remote_status", &InsertPathResult::remote_status)
        .def_readonly("full", &InsertPathResult::full)
        .def_readonly("runs", &InsertPathResult::runs);

    // ==================== Health audit ====================

    py::enum_<HealthFlag>(m, "HealthFlag", py::arithmetic(),
                          "check_health() failure bits; 0 == healthy.")
        .value("OK",                HEALTH_OK)
        .value("RWLOCK_READ_HELD",  HEALTH_RWLOCK_READ_HELD)
        .value("RWLOCK_WRITE_HELD", HEALTH_RWLOCK_WRITE_HELD)
        .value("LRU_LOCK_HELD",     HEALTH_LRU_LOCK_HELD)
        .value("RDMA_LOCK_HELD",    HEALTH_RDMA_LOCK_HELD)
        .value("FULL_SLOT_LEAK",    HEALTH_FULL_SLOT_LEAK)
        .value("SWA_SLOT_LEAK",     HEALTH_SWA_SLOT_LEAK)
        .value("MAMBA_SLOT_LEAK",   HEALTH_MAMBA_SLOT_LEAK)
        .value("REF_LEAK",          HEALTH_REF_LEAK)
        .value("NODE_LEAK",         HEALTH_NODE_LEAK)
        .value("NOT_ATTACHED",      HEALTH_NOT_ATTACHED);

    py::class_<HealthReport::Pool>(m, "HealthPoolReport")
        .def_readonly("enabled",   &HealthReport::Pool::enabled)
        .def_readonly("total",     &HealthReport::Pool::total)
        .def_readonly("used",      &HealthReport::Pool::used)
        .def_readonly("in_tree",   &HealthReport::Pool::in_tree)
        .def_readonly("leaked",    &HealthReport::Pool::leaked)
        .def_readonly("dangling",  &HealthReport::Pool::dangling)
        .def_readonly("duplicate", &HealthReport::Pool::duplicate)
        .def_readonly("held",      &HealthReport::Pool::held)
        .def("ok", &HealthReport::Pool::ok)
        .def("__repr__", [](const HealthReport::Pool& p) {
            return "HealthPoolReport(enabled=" + std::to_string(p.enabled) +
                   ", total=" + std::to_string(p.total) +
                   ", used=" + std::to_string(p.used) +
                   ", in_tree=" + std::to_string(p.in_tree) +
                   ", leaked=" + std::to_string(p.leaked) +
                   ", dangling=" + std::to_string(p.dangling) +
                   ", duplicate=" + std::to_string(p.duplicate) + ")";
        });

    py::class_<HealthReport::Persist>(m, "HealthPersistReport")
        .def_readonly("written",                &HealthReport::Persist::written)
        .def_readonly("failed",                 &HealthReport::Persist::failed)
        .def_readonly("failed_in_row",          &HealthReport::Persist::failed_in_row)
        .def_readonly("last_errno",             &HealthReport::Persist::last_errno)
        .def_readonly("restore_dropped_blocks", &HealthReport::Persist::restore_dropped_blocks);

    py::class_<HealthReport>(m, "HealthReport")
        .def_readonly("flags",                  &HealthReport::flags)
        .def_readonly("locks_inspected",        &HealthReport::locks_inspected)
        .def_readonly("rwlock_readers",         &HealthReport::rwlock_readers)
        .def_readonly("rwlock_writers_waiting", &HealthReport::rwlock_writers_waiting)
        .def_readonly("rwlock_writer_held",     &HealthReport::rwlock_writer_held)
        .def_readonly("lru_locked",             &HealthReport::lru_locked)
        .def_readonly("rdma_rwlock",            &HealthReport::rdma_rwlock)
        .def_readonly("full",                   &HealthReport::full)
        .def_readonly("swa",                    &HealthReport::swa)
        .def_readonly("mamba",                  &HealthReport::mamba)
        .def_readonly("nodes_with_refs",        &HealthReport::nodes_with_refs)
        .def_readonly("ref_total",              &HealthReport::ref_total)
        .def_readonly("nodes_reachable",        &HealthReport::nodes_reachable)
        .def_readonly("nodes_in_pool",          &HealthReport::nodes_in_pool)
        .def_readonly("persist",                &HealthReport::persist)
        .def("ok", &HealthReport::ok)
        .def("describe", &HealthReport::describe)
        .def("__bool__", &HealthReport::ok)
        .def("__repr__", [](const HealthReport& r) {
            return "HealthReport(flags=" + std::to_string(r.flags) + ")\n" + r.describe();
        });

    // ==================== RadixServer ====================

    py::class_<RadixServer>(m, "RadixServer")
        .def(py::init<const RadixServerConfig&>(), py::arg("config"))
        .def(py::init([](const std::string& name, const ShmConfig& shm) {
            RadixServerConfig cfg;
            cfg.name = name;
            cfg.shm  = shm;
            auto srv = std::make_unique<RadixServer>(cfg);
            py::gil_scoped_release release;
            srv->bootstrap();   // single-node form auto-boots
            return srv;
        }), py::arg("name"), py::arg("config") = ShmConfig{},
            "Convenience overload — single-node deployment. Auto-bootstraps.")
        .def("bootstrap", &RadixServer::bootstrap,
             py::call_guard<py::gil_scoped_release>())
        .def("is_distributed", &RadixServer::is_distributed)
        .def("rank", &RadixServer::rank)
        .def("world_size", &RadixServer::world_size)
        .def("shm_name", &RadixServer::shm_name)
        .def("node_name", &RadixServer::node_name)
        .def("lease_id", &RadixServer::lease_id)
        .def("total_radix_nodes", &RadixServer::total_radix_nodes)
        .def("total_blocks", &RadixServer::total_blocks)
        .def("data_pool_utilization", &RadixServer::data_pool_utilization)
        .def("mempool_total", &RadixServer::mempool_total)
        .def("mempool_free", &RadixServer::mempool_free)
        .def("mempool_used", &RadixServer::mempool_used)
        .def("swa_mempool_total", &RadixServer::swa_mempool_total)
        .def("swa_mempool_free", &RadixServer::swa_mempool_free)
        .def("mamba_mempool_total", &RadixServer::mamba_mempool_total)
        .def("mamba_mempool_free", &RadixServer::mamba_mempool_free)
        .def_property_readonly("component_config", &RadixServer::component_config)
        .def("insert_success_count", &RadixServer::insert_success_count)
        .def("peer_fault_counts",
             [](const RadixServer& s) { return peer_fault_dict(s.peer_faults()); },
             "Node-wide index-plane ops lost to unreachable peers.")
        .def("insert_error_node_pool_count", &RadixServer::insert_error_node_pool_count)
        .def("insert_error_data_pool_count", &RadixServer::insert_error_data_pool_count)
        .def("insert_error_ht_pool_count", &RadixServer::insert_error_ht_pool_count)
        .def("check_health", [](const RadixServer& s) { return s.check_health(); },
             "Lock-free leak audit; returns HealthFlag bits (0 == healthy).")
        .def("health_report", [](const RadixServer& s) {
            HealthReport r; s.check_health(&r); return r;
        }, "Lock-free leak audit; returns the full HealthReport.")
        .def("dump_tree", [](RadixServer& s, uint32_t max_nodes, uint64_t max_blocks) {
            TreeDump d;
            { py::gil_scoped_release rel; d = dump_tree(s.tree(), max_nodes, max_blocks); }
            return tree_dump_dict(d);
        }, py::arg("max_nodes") = 0, py::arg("max_blocks") = 0,
           "Lock-free copy of this server's tree; see RadixClient.dump_tree.")
        .def("pop_writeback", [](RadixServer& s, size_t max_tasks, int timeout_ms) {
            WritebackQueue& q = writeback_of(s);
            std::vector<WritebackTask> ts;
            {
                py::gil_scoped_release nogil;
                ts = q.pop(max_tasks, timeout_ms);
            }
            py::list out;
            for (const WritebackTask& t : ts) out.append(writeback_task_tuple(t));
            return out;
        }, py::arg("max_tasks") = 64, py::arg("timeout_ms") = 200)
        .def("complete_writeback", [](RadixServer& s, const std::vector<uint64_t>& ids) {
            WritebackQueue& q = writeback_of(s);
            py::gil_scoped_release nogil;
            return q.complete(ids);
        }, py::arg("task_ids"))
        .def("set_writeback_active", [](RadixServer& s, bool on) { writeback_of(s).set_active(on); },
             py::arg("on"), "Whether background eviction holds what it takes for write-back.")
        .def("pop_dedup_writes", [](RadixServer& s, size_t max_writes, int timeout_ms) {
            std::vector<DedupWrite> ws;
            {
                py::gil_scoped_release nogil;
                ws = s.dedup_writes()->pop(max_writes, timeout_ms);
            }
            py::list out;
            for (const DedupWrite& w : ws) {
                py::list local, remote;
                for (int k = 0; k < NUM_COMPONENT_TYPES; k++) {
                    local.append(py::cast(w.local[k]));
                    remote.append(py::cast(w.remote[k]));
                }
                out.append(py::make_tuple(w.id, w.rank, w.timeout_ms, local, remote));
            }
            return out;
        }, py::arg("max_writes") = 16, py::arg("timeout_ms") = 200,
           "Copies DedupPrefix handlers wait for: (id, rank, timeout_ms, local[k], remote[k]).")
        .def("complete_dedup_write", [](RadixServer& s, uint64_t id, int result) {
            s.dedup_writes()->complete(id, result);
        }, py::arg("id"), py::arg("result"), "0 copied, 1 failed, 2 failed and may still land.")
        .def("set_dedup_writer_active", [](RadixServer& s, bool on) {
            s.dedup_writes()->set_active(on);
        }, py::arg("on"), py::call_guard<py::gil_scoped_release>(),
           "Off: DedupPrefix handlers stop waiting and only drop.")
        .def("drop_writeback", [](RadixServer& s) {
            WritebackQueue& q = writeback_of(s);
            py::gil_scoped_release nogil;
            q.drop_all();
        })
        .def("reset_generation", [](RadixServer& s) { return s.tree().reset_generation(); })
        .def("lease_stats", [](RadixServer& s) {
            LeaseStats st = s.lease_stats();
            py::dict d;
            d["held"] = st.held;
            d["held_slots"] = st.held_slots;
            d["granted"] = st.granted;
            d["expired"] = st.expired;
            d["expired_slots"] = st.expired_slots;
            d["refused"] = st.refused;
            d["over_cap"] = st.over_cap;
            return d;
        }, "Reservations of remote allocations with a lease on this node.")
        .def("writeback_stats", [](RadixServer& s) -> py::object {
            WritebackQueue* q = s.writeback();
            if (!q) return py::none();
            WritebackStats st = q->stats();
            const RadixShmemTree& t = s.tree();
            py::dict d;
            d["queued"] = st.queued;
            d["popped"] = st.popped;
            d["produced"] = st.produced;
            d["completed"] = st.completed;
            d["dropped"] = st.dropped;
            d["active"] = q->active();
            d["inflight_slots"] = py::make_tuple(st.inflight_slots[0], st.inflight_slots[1],
                                                 st.inflight_slots[2]);
            d["held_slots"] = py::make_tuple(t.held_slots(ComponentType::FULL),
                                             t.held_slots(ComponentType::SWA),
                                             t.held_slots(ComponentType::MAMBA));
            return d;
        });

    // ==================== EtcdKv ====================
    // Plain key/value access to the cluster's etcd, sharing the process-global
    // connection with RadixServer / DataPlaneRegistry. Values are text (JSON,
    // base64). Used by radixshmem.server for radix/<cluster_id>/geometry and nodes/<node>.

    py::class_<etcd::Client>(m, "EtcdKv")
        .def(py::init([](const std::string& registry) {
            auto c = std::make_unique<etcd::Client>();
            py::gil_scoped_release nogil;
            c->init(etcd::strip_scheme(registry));
            return c;
        }), py::arg("registry"), "registry: 'etcd://host:port' or 'host:port'; throws when unreachable.")
        .def("put", [](etcd::Client& c, const std::string& k, const std::string& v, int64_t lease) {
            c.put(k, v, lease);
        }, py::arg("key"), py::arg("value"), py::arg("lease") = 0,
           py::call_guard<py::gil_scoped_release>())
        .def("create", [](etcd::Client& c, const std::string& k, const std::string& v, int64_t lease) {
            return c.create(k, v, lease);
        }, py::arg("key"), py::arg("value"), py::arg("lease") = 0,
           py::call_guard<py::gil_scoped_release>(), "Put-if-absent; True when this call created the key.")
        .def("get", [](etcd::Client& c, const std::string& k) -> py::object {
            std::string out;
            bool found;
            {
                py::gil_scoped_release nogil;
                found = c.get(k, out);
            }
            if (!found) return py::none();
            return py::str(out);
        }, py::arg("key"), "Value or None.")
        .def("get_prefix", [](etcd::Client& c, const std::string& prefix) {
            std::vector<std::pair<std::string, std::string>> out;
            {
                py::gil_scoped_release nogil;
                for (auto& kv : c.get_prefix(prefix)) out.emplace_back(kv.key, kv.value);
            }
            return out;
        }, py::arg("prefix"), "[(key, value), ...] sorted by key.")
        .def("count", [](etcd::Client& c, const std::string& prefix) { return c.count(prefix); },
             py::arg("prefix"), py::call_guard<py::gil_scoped_release>())
        .def("delete", [](etcd::Client& c, const std::string& k) { c.del(k); },
             py::arg("key"), py::call_guard<py::gil_scoped_release>(), "Exactly this key.")
        .def("grant_lease", [](etcd::Client& c, int64_t ttl_s) { return c.grant_lease(ttl_s); },
             py::arg("ttl_s"), py::call_guard<py::gil_scoped_release>())
        .def("keep_alive", [](etcd::Client& c, int64_t lease) { c.keep_alive(lease); },
             py::arg("lease"), py::call_guard<py::gil_scoped_release>())
        .def("keep_alive_owned",
             [](etcd::Client& c, int64_t lease, const std::string& guard_key,
                const std::string& guard_value) { c.keep_alive_owned(lease, guard_key, guard_value); },
             py::arg("lease"), py::arg("guard_key") = "", py::arg("guard_value") = "",
             py::call_guard<py::gil_scoped_release>(),
             "Renew a lease this process granted; once it expires it is granted again with "
             "its keys, while guard_key holds guard_value and nobody took them.")
        .def("keep_alive_stop", [](etcd::Client& c, int64_t lease) { c.keep_alive_stop(lease); },
             py::arg("lease"), py::call_guard<py::gil_scoped_release>(),
             "Stop renewing without revoking; the keys live on while another holder renews.")
        .def("revoke", [](etcd::Client& c, int64_t lease) { c.revoke(lease); },
             py::arg("lease"), py::call_guard<py::gil_scoped_release>());

    // ==================== RadixClient ====================

    py::class_<RadixClient>(m, "RadixClient")
        .def(py::init<const std::string&, bool, bool, const std::string&>(),
             py::arg("name"), py::arg("local_read_only") = false,
             py::arg("writer_lock") = true, py::arg("hugepage_path") = "/dev/hugepages",
             py::call_guard<py::gil_scoped_release>(),
             "Attach to an existing shm region by name. local_read_only=True attaches "
             "the tree only (no etcd / RDMA / RHT plane even on a cluster region): "
             "query() is always local, is_distributed() is False, and insert / "
             "allocate_slots / recycle_slots / reset raise RuntimeError. "
             "writer_lock=True takes a shared lock on the index's lock file when a persistent "
             "server or WriterLock created it. Only a read-only monitor that never uses slots may pass writer_lock=False.")
        .def(py::init<RadixServer&>(),
             py::arg("server"), py::call_guard<py::gil_scoped_release>(),
             "Embed inside a same-process RadixServer (enables RDMA routing).")

        .def("insert", [](RadixClient& c,
                          py::array_t<uint64_t> hashes,
                          py::array_t<int32_t> slots,
                          int start, bool auto_recycle,
                          ComponentType component) {
            auto [hptr, hlen] = npy_1d(hashes, "hashes");
            auto [sptr, slen] = npy_1d(slots, "slots");
            InsertResult result;
            {
                py::gil_scoped_release rel;
                result = c.insert(hptr, hlen, sptr, slen, start, auto_recycle,
                                  component);
            }
            return result;
        }, py::arg("hashes"), py::arg("slots"), py::arg("start") = 0,
           py::arg("auto_recycle") = true, py::kw_only(),
           py::arg("component") = ComponentType::FULL,
           "Publish slots for the prefix `hashes` (root-anchored, len n).\n"
           "FULL: slots[i] <-> hashes[start+i], len(slots) == n - start.\n"
           "SWA: the slots cover the trailing positions [n - len(slots), n), "
           "1 <= len(slots) <= n, start must be 0; the FULL path [0, n) must "
           "already exist (FULL_PATH_MISSING otherwise). The window W only "
           "gates queries, so a publisher may cover a single position or a "
           "whole node.\n"
           "MAMBA: one slot at END n, start must be 0.\n"
           "Slots the tree did not take (duplicates, refusals) come back in "
           "unused_slots and are recycled when auto_recycle is set.")

        // keep_alive: the result's finalize releases through this client.
        .def("query", [](RadixClient& c, py::array_t<uint64_t> hashes,
                         py::object mask, bool local_only,
                         bool lock, bool update_meta) {
            if (py::isinstance<ComponentType>(mask))
                throw py::type_error(
                    "mask must be a bitwise-OR of COMPONENT_MASK_* constants, "
                    "not a ComponentType");
            uint32_t m32 = mask.cast<uint32_t>();
            auto [ptr, len] = npy_1d(hashes, "hashes");
            ComponentQueryResult result;
            {
                py::gil_scoped_release rel;
                result = c.query(ptr, len, m32, local_only, lock,
                                 update_meta);
            }
            return result;
        }, py::arg("hashes"), py::arg("mask") = COMPONENT_MASK_FULL,
           py::arg("local_only") = false,
           py::arg("lock") = false, py::arg("update_meta") = true,
           py::keep_alive<0, 1>())

        // Empty array on a component-pool shortfall (all-or-none); bad args raise.
        .def("allocate_slots", [](RadixClient& c, int n,
                                  ComponentType component) {
            std::vector<int32_t> out;
            int got;
            {
                py::gil_scoped_release rel;
                got = c.allocate_slots(n, out, component);
            }
            if (got < 0)
                throw py::value_error("allocate_slots: bad num_slots or component");
            return vec_to_npy_i32(out);
        }, py::arg("num_slots"), py::arg("component") = ComponentType::FULL)

        .def("recycle_slots", [](RadixClient& c, py::array_t<int32_t> slots,
                                 ComponentType component) {
            auto [ptr, len] = npy_1d(slots, "slots");
            py::gil_scoped_release rel;
            c.recycle_slots(ptr, len, component);
        }, py::arg("slots"), py::arg("component") = ComponentType::FULL)
        .def("recycle_slots_if", [](RadixClient& c, uint64_t generation, py::array_t<int32_t> slots,
                                    ComponentType component) {
            auto [ptr, len] = npy_1d(slots, "slots");
            py::gil_scoped_release rel;
            c.recycle_slots_if(generation, ptr, len, component);
        }, py::arg("generation"), py::arg("slots"), py::arg("component") = ComponentType::FULL,
           "recycle_slots, only while the tree's reset generation is still `generation`.")
        .def("peer_instance", &RadixClient::peer_instance, py::arg("rank"),
             "The instance id `rank` registered with; 0 while it is down or unknown.")

        .def("reset", &RadixClient::reset,
             py::call_guard<py::gil_scoped_release>(),
             "Clear all cached data in place; invalidates prior slot IDs.")

        .def("flush", &RadixClient::flush,
             py::call_guard<py::gil_scoped_release>(),
             "Drain pending async RHT writes; no-op on single-node.")
        .def("peer_fault_counts",
             [](const RadixClient& c) { return peer_fault_dict(c.peer_faults()); },
             "Node-wide index-plane ops lost to unreachable peers.")
        .def("is_distributed", &RadixClient::is_distributed)
        .def("rank", &RadixClient::rank)
        .def("world_size", &RadixClient::world_size)
        .def("total_radix_nodes", &RadixClient::total_radix_nodes)
        .def("total_blocks", &RadixClient::total_blocks)
        .def("block_size", &RadixClient::block_size)
        .def("data_pool_utilization", &RadixClient::data_pool_utilization)
        .def("mempool_total", &RadixClient::mempool_total)
        .def("mempool_free", &RadixClient::mempool_free)
        .def("mempool_used", &RadixClient::mempool_used)
        .def("swa_mempool_total", &RadixClient::swa_mempool_total)
        .def("mamba_mempool_total", &RadixClient::mamba_mempool_total)
        .def_property_readonly("component_config", &RadixClient::component_config)
        .def("print_tree", &RadixClient::print_tree)
        .def("name", &RadixClient::name)
        .def("kvevent_enabled", &RadixClient::kvevent_enabled)
        .def("kvevent_drain", [](RadixClient& c, size_t max_hashes) {
            RadixClient::KvEventBatch b;
            {
                py::gil_scoped_release nogil;
                b = c.kvevent_drain(max_hashes);
            }
            py::list records;
            for (const auto& rec : b.records)
                records.append(py::make_tuple(rec.kind, vec_to_npy_u64(rec.hashes)));
            return py::make_tuple(records, b.overflow);
        }, py::arg("max_hashes") = 65536,
           "Placement records since the last call: ([(kind, hashes)], overflow); "
           "kind 0 removed, 1 stored, 2 cleared.")
        .def("check_health", [](const RadixClient& c) { return c.check_health(); },
             "Lock-free leak audit of the local tree; returns HealthFlag bits (0 == healthy).")
        .def("health_report", [](const RadixClient& c) {
            HealthReport r; c.check_health(&r); return r;
        }, "Lock-free leak audit; returns the full HealthReport.")
        .def("dump_tree", [](const RadixClient& c, uint32_t max_nodes, uint64_t max_blocks) {
            TreeDump d;
            { py::gil_scoped_release rel; d = c.dump_tree(max_nodes, max_blocks); }
            return tree_dump_dict(d);
        }, py::arg("max_nodes") = 0, py::arg("max_blocks") = 0,
           "Lock-free copy of the local tree for monitoring: a dict of numpy arrays, one entry\n"
           "per node in BFS order (parent, level, depth, num_blocks, swa_blocks, ref_count,\n"
           "last_access in steady_clock ns, mamba), the concatenated block hashes, and header\n"
           "fields. A racing writer can make it slightly inconsistent (counted in `torn`).\n"
           "0 = no limit; `truncated` reports a limit reached.")
        // Remote ops are rank-first; the client caches one session per rank.
        .def("remote_allocate", [](RadixClient& c, int rank, int n,
                                   ComponentType component, bool lease) {
            AllocateReply rep;
            { py::gil_scoped_release rel; rep = c.remote_allocate(rank, n, component, lease); }
            return rep;
        }, py::arg("rank"), py::arg("n"), py::arg("component") = ComponentType::FULL,
           py::arg("lease") = false,
           "Phase 1: allocate `n` slots from `rank`'s `component` pool (no hashes, no dedup). With "
           "`lease`, `rank` reserves them (reply lease_id) until an insert or recycle naming the lease "
           "uses them, or the lease expires.")

        .def("remote_allocate_components", [](RadixClient& c, int rank, py::list components,
                                              bool lease) {
            std::vector<ComponentCount> counts;
            counts.reserve(components.size());
            for (const py::handle& item : components) {
                auto t = item.cast<py::tuple>();
                if (t.size() != 2)
                    throw std::runtime_error("components entries are (component, n)");
                counts.push_back(ComponentCount{t[0].cast<ComponentType>(), t[1].cast<int>()});
            }
            AllocateComponentsReply rep;
            { py::gil_scoped_release rel; rep = c.remote_allocate_components(rank, counts, lease); }
            return rep;
        }, py::arg("rank"), py::arg("components"), py::arg("lease") = false,
           "Phase 1 for several pools: allocate n slots from each (component, n) pool of `rank`, "
           "all of them or none.")

        .def("remote_insert", [](RadixClient& c, int rank,
                                   py::array_t<uint64_t> hashes,
                                   int start, int length,
                                   py::array_t<int32_t> slots,
                                   bool auto_recycle, ComponentType component, uint64_t lease_id) {
            auto [ptr, len] = npy_1d(hashes, "hashes");
            auto [sptr, slen] = npy_1d(slots, "slots");
            if (slen < length)
                throw std::runtime_error("slots must carry `length` entries");
            InsertResult res;
            { py::gil_scoped_release rel;
              res = c.remote_insert(rank, ptr, len, start, length, sptr,
                                    auto_recycle, component, lease_id); }
            return res;
        }, py::arg("rank"), py::arg("hashes"), py::arg("start"),
           py::arg("length"), py::arg("slots"),
           py::arg("auto_recycle") = true, py::arg("component") = ComponentType::FULL,
           py::arg("lease_id") = 0,
           "Phase 2: publish `slots` on `rank`; auto_recycle frees the unmatched surplus.")

        .def("remote_insert_path", [](RadixClient& c, int rank, py::array_t<uint64_t> hashes,
                                      int start, py::array_t<int32_t> full_slots, py::list runs,
                                      bool auto_recycle, uint64_t lease_id) {
            auto [ptr, len] = npy_1d(hashes, "hashes");
            auto [fptr, flen] = npy_1d(full_slots, "full_slots");
            std::vector<ComponentRun> parts;
            parts.reserve(runs.size());
            for (const py::handle& run : runs) {
                auto t = run.cast<py::tuple>();
                if (t.size() != 3)
                    throw std::runtime_error("runs entries are (component, end, slots)");
                auto slots = t[2].cast<py::array_t<int32_t, py::array::c_style | py::array::forcecast>>();
                if (slots.ndim() != 1)
                    throw std::runtime_error("run slots must be 1-D array");
                parts.push_back(ComponentRun{t[0].cast<ComponentType>(), t[1].cast<int>(),
                                             std::vector<int32_t>(slots.data(), slots.data() + slots.size())});
            }
            InsertPathResult res;
            { py::gil_scoped_release rel;
              res = c.remote_insert_path(rank, ptr, len, start, flen, fptr, parts, auto_recycle,
                                         lease_id); }
            return res;
        }, py::arg("rank"), py::arg("hashes"), py::arg("start"), py::arg("full_slots"),
           py::arg("runs"), py::arg("auto_recycle") = true, py::arg("lease_id") = 0,
           "Publish on `rank`, in one request, FULL slots for hashes[start:] and each (component, "
           "end, slots) run: SWA slots for hashes[end - len(slots):end], or the MAMBA checkpoint at end.")

        .def("remote_recycle", [](RadixClient& c, int rank,
                                  py::array_t<int32_t> slots, ComponentType component,
                                  uint64_t lease_id) {
            auto [sptr, slen] = npy_1d(slots, "slots");
            RemoteStatus st;
            { py::gil_scoped_release rel; st = c.remote_recycle(rank, sptr, slen, component, lease_id); }
            return st;
        }, py::arg("rank"), py::arg("slots"), py::arg("component") = ComponentType::FULL,
           py::arg("lease_id") = 0,
           "Return unpublished slots to `rank`'s pool (abort / surplus); with `lease_id` only those "
           "still in that reservation. Returns RemoteStatus.")

        .def("remote_renew", [](RadixClient& c, int rank, std::vector<uint64_t> lease_ids) {
            RemoteStatus st;
            int renewed = 0;
            { py::gil_scoped_release rel;
              st = c.remote_renew(rank, lease_ids.data(), (int)lease_ids.size(), &renewed); }
            return py::make_tuple(st, renewed);
        }, py::arg("rank"), py::arg("lease_ids"),
           "Extend the reservations `rank` still holds; returns (RemoteStatus, how many).")

        .def("remote_query", [](RadixClient& c, int rank,
                                py::array_t<uint64_t> hashes, bool lock,
                                bool update_meta) {
            auto [ptr, len] = npy_1d(hashes, "hashes");
            QueryResult result;
            {
                py::gil_scoped_release rel;
                result = c.remote_query(rank, ptr, len, lock, update_meta);
            }
            return result;
        }, py::arg("rank"), py::arg("hashes"), py::arg("lock") = false,
           py::arg("update_meta") = true,
           "Query `rank`'s own tree (1 RTT); lock=True releases via finalize().")

        .def("remote_dedup_prefix", [](RadixClient& c, int rank, py::array_t<uint64_t> hashes) {
            auto [ptr, len] = npy_1d(hashes, "hashes");
            DedupReply rep;
            { py::gil_scoped_release rel; rep = c.remote_dedup_prefix(rank, ptr, len); }
            return rep;
        }, py::arg("rank"), py::arg("hashes"))
        .def("dedup_move", [](RadixClient& c, int rank, py::array_t<uint64_t> hashes, int tail_cap,
                              int branch_cap, std::array<int, NUM_COMPONENT_TYPES> landing) {
            auto [ptr, len] = npy_1d(hashes, "hashes");
            int freed;
            {
                py::gil_scoped_release rel;
                freed = c.dedup_move(rank, ptr, len, tail_cap, branch_cap, landing.data());
            }
            return freed;
        }, py::arg("rank"), py::arg("hashes"), py::arg("tail_cap"), py::arg("branch_cap"),
           py::arg("landing"),
           "Dedup on `rank` that also moves what blocks the drop into `landing` (per pool) slots.")

        .def_static("compute_hashes", &py_compute_hashes,
                     py::arg("token_ids"), py::arg("tokens_per_block"));

    // ==================== Remote-op control plane ====================
    // (RemoteStatus is registered unconditionally in the Enums section above.)

    py::class_<AllocateReply>(m, "AllocateReply")
        .def_readonly("status", &AllocateReply::status)
        .def_readonly("error", &AllocateReply::error)
        .def_readonly("lease_id", &AllocateReply::lease_id)
        .def_readonly("lease_ms", &AllocateReply::lease_ms)
        .def_property_readonly("slots", [](const AllocateReply& r) {
            return vec_to_npy_i32(r.slots);
        });

    py::class_<AllocateComponentsReply>(m, "AllocateComponentsReply")
        .def_readonly("status", &AllocateComponentsReply::status)
        .def_readonly("error", &AllocateComponentsReply::error)
        .def_readonly("lease_id", &AllocateComponentsReply::lease_id)
        .def_readonly("lease_ms", &AllocateComponentsReply::lease_ms)
        .def_property_readonly("slots", [](const AllocateComponentsReply& r) {
            py::list out;
            for (const std::vector<int32_t>& s : r.slots) out.append(vec_to_npy_i32(s));
            return out;
        });

    py::class_<DedupReply>(m, "DedupReply")
        .def_readonly("status", &DedupReply::status)
        .def_readonly("freed", &DedupReply::freed);

    // ==================== Free functions ====================

    m.def("alloc_lease_ms", &alloc_lease_ms,
          "Reservation lease of remote allocations that ask for one, in ms (0 = off).");
    m.def("compute_hashes", &py_compute_hashes,
          py::arg("token_ids"), py::arg("tokens_per_block"),
          "Compute cumulative prefix hashes from token IDs.");

    bind_data(m);
    bind_persist(m);
}
