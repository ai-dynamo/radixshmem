// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Checkpoint bindings (load, structure check, quarantine), part of radixshmem._core.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "checkpoint_file.hpp"
#include "fence.hpp"
#include "radix_server.h"
#include "radix_tree.h"
#include "slot_meta.hpp"

#include <linux/magic.h>
#include <sys/vfs.h>

#include <memory>
#include <mutex>
#include <string>
#include <string_view>

namespace py = pybind11;
using namespace radixshmem;
using namespace radixshmem::persist;

namespace {

using SlotIds = py::array_t<int64_t, py::array::c_style>;
using SlotHashes = py::array_t<uint64_t, py::array::c_style>;

// check_structure() runs without the GIL and rewrites the structure fields, so the mutex orders it
// against their getters. parse() fixed the header, geometry and size, which need no lock.
struct PyCheckpoint {
    std::shared_ptr<LoadedCheckpoint> ckpt;
    mutable std::mutex mu;
};

struct PyLoadResult {
    LoadStatus  status = LoadStatus::ABSENT;
    int         err = 0;
    std::string reason;
    std::shared_ptr<PyCheckpoint> checkpoint;   // OK only
};

// Waits for the mutex without the GIL, so a running check_structure() does not stop other threads.
template <class F>
auto locked(const PyCheckpoint& c, F f) {
    py::gil_scoped_release nogil;
    std::lock_guard<std::mutex> g(c.mu);
    return f(*c.ckpt);
}

// index_id is raw bytes from the file and only goes to logs, so invalid UTF-8 is replaced.
py::str utf8_lossy(const std::string& s) {
    PyObject* o = PyUnicode_DecodeUTF8(s.data(), (Py_ssize_t)s.size(), "replace");
    if (o == nullptr) throw py::error_already_set();
    return py::reinterpret_steal<py::str>(o);
}

} // namespace

void bind_persist(py::module_& m) {
    py::class_<WriterLock>(m, "WriterLock",
                           "Shared lock for an I/O process without an index mapping; creates the lock file "
                           "if it is missing. Verify the allocation's index_id after acquiring, drain writes "
                           "before release.")
        .def(py::init<const std::string&>(), py::arg("index_name"), py::call_guard<py::gil_scoped_release>());

    py::enum_<LoadStatus>(m, "CheckpointLoadStatus")
        .value("ABSENT", LoadStatus::ABSENT)
        .value("IO_ERROR", LoadStatus::IO_ERROR)
        .value("CORRUPT", LoadStatus::CORRUPT)
        .value("OK", LoadStatus::OK);

    py::enum_<IoOperation>(m, "CheckpointIoOperation")
        .value("NONE", IoOperation::NONE)
        .value("OPEN", IoOperation::OPEN)
        .value("WRITE", IoOperation::WRITE)
        .value("FSYNC", IoOperation::FSYNC)
        .value("CLOSE", IoOperation::CLOSE)
        .value("RENAME", IoOperation::RENAME)
        .value("UNLINK", IoOperation::UNLINK)
        .value("DIR_FSYNC", IoOperation::DIR_FSYNC);

    py::class_<CkptHeader>(m, "CheckpointHeader")
        .def_readonly("format_version", &CkptHeader::format_version)
        .def_readonly("header_len", &CkptHeader::header_len)
        .def_readonly("records_len", &CkptHeader::records_len)
        .def_readonly("created_ms", &CkptHeader::created_ms)
        .def_readonly("checkpoint_seq", &CkptHeader::checkpoint_seq)
        .def_property_readonly("index_id", [](const CkptHeader& h) { return utf8_lossy(h.index_id); })
        .def_readonly("node_count", &CkptHeader::node_count)
        .def_readonly("block_count", &CkptHeader::block_count);

    py::class_<PyCheckpoint, std::shared_ptr<PyCheckpoint>>(m, "LoadedCheckpoint")
        .def_property_readonly("header", [](const PyCheckpoint& c) { return c.ckpt->header(); })
        .def_property_readonly("geometry", [](const PyCheckpoint& c) {
            const std::string_view g = c.ckpt->geometry();
            return py::bytes(g.data(), g.size());
        }, "The geometry bytes stored in the header; C++ does not parse them.")
        .def_property_readonly("file_size", [](const PyCheckpoint& c) { return c.ckpt->file_size(); })
        .def_property_readonly("structure_checked", [](const PyCheckpoint& c) {
            return locked(c, [](const LoadedCheckpoint& k) { return k.structure_checked(); });
        })
        .def_property_readonly("num_records", [](const PyCheckpoint& c) {
            return locked(c, [](const LoadedCheckpoint& k) { return k.num_records(); });
        }, "0 until check_structure() passes.")
        .def("check_structure",
             [](PyCheckpoint& c, uint32_t full_slots, uint32_t swa_slots, uint32_t mamba_slots) {
                 py::gil_scoped_release nogil;
                 std::lock_guard<std::mutex> g(c.mu);
                 // bootstrap may be reading the offsets without the GIL.
                 if (c.ckpt.use_count() != 1)
                     throw std::logic_error("checkpoint in use for restore");
                 return c.ckpt->check_structure(full_slots, swa_slots, mamba_slots);
             },
             py::arg("full_slots"), py::arg("swa_slots") = 0, py::arg("mamba_slots") = 0,
             "Checks the records against this run's pool sizes (0 = no pool). Returns '' when "
             "they pass, else the reason.");

    py::class_<PyLoadResult>(m, "CheckpointLoadResult")
        .def_readonly("status", &PyLoadResult::status)
        .def_readonly("errno", &PyLoadResult::err)
        .def_readonly("reason", &PyLoadResult::reason)
        .def_readonly("checkpoint", &PyLoadResult::checkpoint, "A LoadedCheckpoint when OK, else None.");

    m.def("load_checkpoint",
          [](const std::string& dir, const std::string& stem) {
              LoadResult r;
              {
                  py::gil_scoped_release nogil;
                  r = load_checkpoint(dir, stem);
              }
              PyLoadResult out;
              out.status = r.status;
              out.err = r.err;
              out.reason = std::move(r.reason);
              if (r.ckpt) {
                  out.checkpoint = std::make_shared<PyCheckpoint>();
                  out.checkpoint->ckpt = std::move(r.ckpt);
              }
              return out;
          },
          py::arg("dir"), py::arg("stem"),
          "Removes a leftover <stem>.ckpt.tmp, fsyncs dir, then reads and parses <stem>.ckpt. "
          "Never renames.");

    py::class_<IoResult>(m, "CheckpointIoResult")
        .def_readonly("failed", &IoResult::failed)
        .def_readonly("errno", &IoResult::err)
        .def_property_readonly("ok", &IoResult::ok);

    m.def("quarantine_checkpoint", &quarantine_checkpoint, py::arg("dir"), py::arg("stem"),
          py::call_guard<py::gil_scoped_release>(),
          "Renames <stem>.ckpt to <stem>.ckpt.bad, replacing an older .bad.");

    m.def("_is_hugetlbfs", [](const std::string& dir) {
        struct statfs fs{};
        if (::statfs(dir.c_str(), &fs) != 0) {
            PyErr_SetFromErrnoWithFilename(PyExc_OSError, dir.c_str());
            throw py::error_already_set();
        }
        return fs.f_type == HUGETLBFS_MAGIC;
    });
    m.def("_configure_persistence", [](RadixServerConfig& cfg, const std::string& dir,
                                      const std::string& stem, uint64_t interval_ms,
                                      const std::string& geometry, const std::string& index_uuid,
                                      uint64_t first_seq) {
        cfg.persist = {dir, stem, interval_ms, geometry, index_uuid, first_seq, true};
        validate(cfg.persist);
    });
    m.def("_set_restore", [](RadixServer& s, PyCheckpoint& c, const std::string& id,
                             const std::string& path) {
        std::lock_guard<std::mutex> guard(c.mu);
        s.set_restore(c.ckpt, id, path);
    }, py::call_guard<py::gil_scoped_release>());
    m.def("_finish_persistence", &RadixServer::finish_persistence,
          py::call_guard<py::gil_scoped_release>());
    m.def("_cancel_bootstrap", &RadixServer::cancel_bootstrap);
    m.def("_persist_stats", [](const RadixServer& s) {
        // Avoid a full health audit on every Stats RPC.
        const auto& p = static_cast<const ShmHeader*>(s.tree().shm_base())->persist;
        py::dict out;
        out["written"] = p.written.load(std::memory_order_relaxed);
        out["failed"] = p.failed.load(std::memory_order_relaxed);
        out["failed_in_row"] = p.failed_in_row.load(std::memory_order_relaxed);
        out["last_errno"] = p.last_errno.load(std::memory_order_relaxed);
        out["restore_dropped_blocks"] = p.restore_dropped_blocks.load(std::memory_order_relaxed);
        return out;
    });

    m.def("create_slot_meta", &create_slot_meta, py::arg("path"), py::arg("storage_id"),
          py::arg("num_slots"), py::call_guard<py::gil_scoped_release>());
    py::class_<SlotMetaWriter>(m, "SlotMetaWriter")
        .def(py::init<const std::string&>(), py::arg("path"), py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("storage_id", [](const SlotMetaWriter& w) { return w.header().storage_id; })
        .def_property_readonly("num_slots", [](const SlotMetaWriter& w) { return w.header().num_slots; })
        .def("invalidate", &SlotMetaWriter::invalidate, py::call_guard<py::gil_scoped_release>())
        .def("invalidate_batch", [](SlotMetaWriter& w, ComponentType c, const SlotIds& slots) {
            if (slots.ndim() != 1) throw std::invalid_argument("slots must be 1-D");
            const auto* ids = slots.data();
            const auto count = slots.size();
            py::gil_scoped_release release;
            w.invalidate_batch(c, ids, count);
        })
        .def("publish_batch", [](SlotMetaWriter& w, ComponentType c, const SlotIds& slots, const SlotHashes& hashes) {
            if (slots.ndim() != 1 || hashes.ndim() != 1 || slots.size() != hashes.size())
                throw std::invalid_argument("slots and hashes must be 1-D and the same length");
            const auto* ids = slots.data();
            const auto* values = hashes.data();
            const auto count = slots.size();
            py::gil_scoped_release release;
            w.publish_batch(c, ids, values, count);
        })
        .def("invalidate_all", &SlotMetaWriter::invalidate_all, py::call_guard<py::gil_scoped_release>(),
             "Clear every pool in place after draining writers and before resetting the index.")
        .def("publish", &SlotMetaWriter::publish, py::call_guard<py::gil_scoped_release>())
        .def("read", &SlotMetaWriter::read, py::call_guard<py::gil_scoped_release>())
        .def("sync", &SlotMetaWriter::sync, py::call_guard<py::gil_scoped_release>());
}
