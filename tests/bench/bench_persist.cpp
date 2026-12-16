// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "crc32c.hpp"
#include "persist_worker.hpp"
#include "restore.hpp"
#include "slot_meta.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <sched.h>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#ifdef __x86_64__
#include <nmmintrin.h>
#endif

using namespace radixshmem;
using namespace radixshmem::persist;
namespace fs = std::filesystem;

namespace {
using Clock = std::chrono::steady_clock;
using Ns = std::chrono::nanoseconds;
constexpr auto FULL = ComponentType::FULL;
constexpr auto SWA = ComponentType::SWA;
constexpr auto MAMBA = ComponentType::MAMBA;

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

int64_t now() {
    return std::chrono::duration_cast<Ns>(Clock::now().time_since_epoch()).count();
}

double ms(int64_t start) { return (now() - start) / 1e6; }

double percentile(std::vector<double> samples, double fraction) {
    require(!samples.empty(), "empty sample");
    std::sort(samples.begin(), samples.end());
    return samples[static_cast<size_t>(std::ceil(fraction * samples.size())) - 1];
}

struct Scratch {
    std::string dir;
    explicit Scratch(const std::string& parent) : dir(parent + "/bench_persist_XXXXXX") {
        require(mkdtemp(dir.data()) != nullptr, "cannot create benchmark directory");
    }
    ~Scratch() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

RadixShmemTree fresh(const ShmConfig& cfg, bool ready) {
    const std::string name = "/bench_persist_" + std::to_string(getpid()) + "_" + std::to_string(now());
    auto t = RadixShmemTree::create(name, cfg, ready);
    require(shm_unlink(name.c_str()) == 0, "unlink private benchmark region");
    return t;
}

void insert(RadixShmemTree& t, const uint64_t* path, int n, const int32_t* slots, int start) {
    auto r = t.insert(path, n, slots, n - start, start);
    require(r.error == InsertError::OK && r.unused_slots.empty(), "incomplete insert");
}

uint64_t key(int pos) { return (pos + 1ULL) * 0x9e3779b97f4a7c15ULL; }

struct Shape {
    const char* label;
    int chunk, depth, prefix;
};

int seed(RadixShmemTree& tree, const std::string& file, int n, Shape shape) {
    std::vector<int32_t> slots;
    require(tree.allocate_slots(n, slots, FULL) == n, "seed allocation");
    std::vector<uint64_t> hashes(n), meta(tree.mempool_total());
    for (int i = 0; i < n; ++i) meta.at(slots[i]) = hashes[i] = key(i);
    PoolSlots counts{tree.mempool_total(), 0, 0};
    require(create_slot_meta(file, "bench", counts).ok(), "create slot meta");
    std::fstream out(file, std::ios::binary | std::ios::in | std::ios::out);
    auto offset = SlotMetaWriter(file).header().array_offset[0];
    out.seekp(offset);
    out.write(reinterpret_cast<const char*>(meta.data()), meta.size() * sizeof(uint64_t));
    out.close();
    require(out.good(), "seed slot meta");

    const int group_blocks = shape.prefix + 4 * (shape.depth - shape.prefix);
    int leaves = 0;
    for (int i = 0; i < n;) {
        int len = std::min(shape.depth, n - i);
        insert(tree, &hashes[i], len, &slots[i], 0);
        ++leaves;
        if (shape.prefix && n - i >= group_blocks) {
            // Four paths share 192 blocks and each contributes a distinct 16-block suffix.
            std::vector<uint64_t> path(hashes.begin() + i, hashes.begin() + i + len);
            i += len;
            for (int j = 1; j < 4; ++j) {
                std::copy_n(&hashes[i], len - shape.prefix, path.begin() + shape.prefix);
                insert(tree, path.data(), len, &slots[i], shape.prefix);
                i += len - shape.prefix;
                ++leaves;
            }
        } else {
            i += len;
        }
    }
    require(tree.total_blocks() == static_cast<uint64_t>(n), "wrong seed size");
    return leaves;
}

WorkerConfig config(const std::string& dir, const char* stem) {
    WorkerConfig c;
    c.dir = dir;
    c.stem = stem;
    c.geometry = R"({"block_size":16,"storage_id":"bench"})";
    c.index_id = "bench.0";
    return c;
}

#ifdef __x86_64__
__attribute__((target("sse4.2"), noinline))
uint32_t hardware_crc(const uint8_t* p, size_t n) {
    uint32_t v = ~0u;
    for (; n >= 8; p += 8, n -= 8) {
        uint64_t word;
        std::memcpy(&word, p, sizeof(word));
        v = _mm_crc32_u64(v, word);
    }
    while (n--) v = _mm_crc32_u8(v, *p++);
    return ~v;
}
#endif

void crc_trial(const std::string& path, uint32_t expected, int n, int trial) {
    std::vector<uint8_t> bytes(fs::file_size(path) - CKPT_TRAILER);
    std::ifstream in(path, std::ios::binary);
    require(bool(in.read(reinterpret_cast<char*>(bytes.data()), bytes.size())), "read CRC input");
    auto start = now();
    auto check = crc32c(0, bytes.data(), bytes.size());
    double sw = ms(start), hw = 0;
    require(check == expected, "CRC differs from checkpoint trailer");
#ifdef __x86_64__
    if (__builtin_cpu_supports("sse4.2")) {
        start = now();
        auto value = hardware_crc(bytes.data(), bytes.size());
        hw = ms(start);
        require(check == value, "hardware CRC mismatch");
    }
#endif
    std::cout << "crc n=" << n << " trial=" << trial << " bytes=" << bytes.size()
              << " sw_ms=" << sw << " hw_ms=" << hw << " crc=" << check << '\n';
}

constexpr int batch = 8, limit = 20000;
constexpr int64_t period = 100000;

struct Samples {
    std::vector<double> call, latency;
    void print(const char* prefix) const {
        std::cout << ' ' << prefix << "_call_p99_us=" << percentile(call, .99)
                  << ' ' << prefix << "_call_max_us=" << percentile(call, 1)
                  << ' ' << prefix << "_latency_p99_us=" << percentile(latency, .99);
    }
};

Samples stream(RadixShmemTree& t, int n, int count, int64_t first, const std::atomic<int64_t>& end,
               const std::vector<int32_t>& slots) {
    Samples s;
    s.call.reserve(count);
    s.latency.reserve(count);
    for (int i = 0; i < count; ++i) {
        const auto due = first + i * period;
        uint64_t path[batch];
        for (int k = 0; k < batch; ++k) path[k] = key(n + i * batch + k);
        while (now() < due) std::this_thread::yield();
        if (due >= end.load()) break;
        const auto start = now();
        auto result = t.insert(path, batch, slots.data() + i * batch, batch);
        const auto finish = now();
        require(result.error == InsertError::OK && result.unused_slots.empty(), "lost timed insert");
        s.call.push_back((finish - start) / 1e3);
        s.latency.push_back((finish - due) / 1e3);
    }
    return s;
}

void compare(const std::string& dir, int n, const Shape& shape, int trial, RadixShmemTree& on,
             RadixShmemTree& off) {
    std::vector<int32_t> a, b;
    const int extra = limit * batch;
    require(on.allocate_slots(extra, a) == extra && off.allocate_slots(extra, b) == extra, "slots");
    PersistWorker worker(on, config(dir, "concurrent"));
    cpu_set_t allowed{};
    require(sched_getaffinity(0, sizeof(allowed), &allowed) == 0, "read CPU affinity");
    auto exporter = allowed;
    // With taskset -c X,Y, keep the producer runnable while the checkpoint thread holds the lock.
    if (CPU_COUNT(&allowed) == 2) {
        const int cpu = sched_getcpu();
        require(cpu >= 0 && CPU_ISSET(cpu, &allowed), "find insert CPU");
        cpu_set_t producer{};
        CPU_SET(cpu, &producer);
        CPU_CLR(cpu, &exporter);
        require(sched_setaffinity(0, sizeof(producer), &producer) == 0, "pin insert thread");
    }
    std::atomic<int64_t> first{0}, end{INT64_MAX};
    Attempt attempt;
    std::thread writer([&] {
        if (CPU_COUNT(&allowed) == 2 && sched_setaffinity(0, sizeof(exporter), &exporter) != 0) {
            first = -1;
            return;
        }
        first = now();
        attempt = worker.run_once();
        end = now();
    });
    while (!first.load()) std::this_thread::yield();
    Samples enabled;
    try {
        require(first > 0, "pin checkpoint thread");
        enabled = stream(on, n, limit, first, end, a);
    } catch (...) {
        writer.join();
        throw;
    }
    writer.join();
    require(attempt.outcome == Attempt::Outcome::WRITTEN && enabled.call.size() < limit,
            "checkpoint failed or exceeded the arrival window");
    const std::atomic<int64_t> never{INT64_MAX};
    Samples disabled = stream(off, n, enabled.call.size(), now(), never, b);
    if (CPU_COUNT(&allowed) == 2)
        require(sched_setaffinity(0, sizeof(allowed), &allowed) == 0, "restore CPU affinity");
    require(on.total_blocks() == off.total_blocks() && on.total_blocks() == n + batch * enabled.call.size(),
            "lost inserts during export");
    std::cout << "insert n=" << n << " shape=" << shape.label << " trial=" << trial
              << " count=" << enabled.call.size() << " exported=" << attempt.blocks
              << " lock_ms=" << attempt.exp.locked_ns / 1e6 << " checkpoint_ms=" << (end - first) / 1e6;
    enabled.print("on");
    disabled.print("off");
    std::cout << '\n';
}

void measure(const std::string& dir, int n, Shape shape, int rounds) {
    ShmConfig cfg;
    cfg.hugepage_path = "";
    cfg.block_size = 16;
    cfg.register_chunk_tokens = shape.chunk * cfg.block_size;
    cfg.max_blocks = n + limit * batch;
    cfg.max_nodes = cfg.effective_max_nodes();
    cfg.background_evict_ratio = 0;
    auto original = fresh(cfg, true);
    std::string file = dir + "/slots.meta";
    int leaves = seed(original, file, n, shape);
    for (int trial = 1; trial <= rounds; ++trial) {
        PersistWorker worker(original, config(dir, "base"));
        auto start = now();
        auto attempt = worker.run_once();
        double save = ms(start);
        require(attempt.outcome == Attempt::Outcome::WRITTEN && attempt.blocks == uint64_t(n),
                "baseline checkpoint");
        start = now();
        auto load = load_checkpoint(dir, "base");
        require(load.status == LoadStatus::OK, load.reason);
        auto& ck = *load.ckpt;
        double load_ms = ms(start);
        start = now();
        auto error = ck.check_structure(cfg.max_blocks, 0, 0);
        require(error.empty(), error);
        double structure = ms(start);
        start = now();
        auto meta = load_slot_meta(file, "bench", {cfg.max_blocks, 0, 0});
        require(meta.status == MetaStatus::OK, meta.reason);
        double read = ms(start);
        start = now();
        auto check = check_against_meta(ck, meta.arrays);
        double verify = ms(start);
        start = now();
        auto on = fresh(cfg, false);
        double create = ms(start);
        start = now();
        auto report = restore_tree(on, ck, check);
        double rebuild = ms(start);
        require(report.dropped() == 0 && on.total_blocks() == uint64_t(n), report.describe());
        std::cout << "tree n=" << n << " shape=" << shape.label << " trial=" << trial
                  << " records=" << ck.num_records() << " leaves=" << leaves
                  << " bytes=" << ck.file_size() << " lock_ms=" << attempt.exp.locked_ns / 1e6
                  << " checkpoint_ms=" << save << " load_ms=" << load_ms
                  << " structure_ms=" << structure << " meta_read_ms=" << read
                  << " meta_check_ms=" << verify << " create_ms=" << create
                  << " rebuild_ms=" << rebuild << " dropped=" << report.dropped() << '\n';
        if (shape.chunk == 256) {
            crc_trial(dir + "/base.ckpt", ck.file_crc32c(), n, trial);
            auto off = fresh(cfg, false);
            require(restore_tree(off, ck, check).dropped() == 0, "baseline restore");
            on.make_attachable();
            off.make_attachable();
            compare(dir, n, shape, trial, on, off);
        }
    }
}

// Relink only the private, unpublished benchmark tree.
void reorder(RadixShmemTree& tree, bool swa) {
    auto* h = static_cast<ShmHeader*>(tree.shm_base());
    auto& list = swa ? h->swa_list : h->mamba_list;
    auto offset = swa ? h->swa_lru_offset : h->mamba_lru_offset;
    auto* entries = reinterpret_cast<SlotLruEntry*>(static_cast<char*>(tree.shm_base()) + offset);
    std::vector<uint32_t> order;
    for (auto id = list.head; id != INVALID_SLOT_LINK; id = entries[id].next) order.push_back(id);
    require(order.size() == (swa ? tree.swa_mempool_total() : tree.mamba_mempool_total()), "LRU size");
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return entries[a].ts < entries[b].ts; });
    for (size_t i = 0; i < order.size(); ++i) {
        entries[order[i]].prev = i ? order[i - 1] : INVALID_SLOT_LINK;
        entries[order[i]].next = i + 1 < order.size() ? order[i + 1] : INVALID_SLOT_LINK;
    }
    list.head = order.front();
    list.tail = order.back();
}

void lru(int n, int hot_pct, int trial) {
    ShmConfig c;
    c.hugepage_path = "";
    c.background_evict_ratio = 0;
    c.max_nodes = n + 32;
    c.max_blocks = c.swa_max_blocks = c.mamba_max_slots = n;
    c.register_chunk_tokens = c.swa_window_blocks = 1;
    c.component_mask = COMPONENT_MASK_FULL | COMPONENT_MASK_SWA | COMPONENT_MASK_MAMBA;
    c.mamba_state_bytes = 256;
    c.data_pool_ratio = 16;
    SlotMetaArrays arrays;
    CheckpointImage img(2);
    std::vector<int> order(n), age(n);
    std::mt19937 rng(17);
    if (hot_pct < 0) {
        std::iota(age.begin(), age.end(), 1);
        std::shuffle(age.begin(), age.end(), rng);
    } else {
        for (int i = 0; i < n; ++i)
            age[i] = i % 2 == 0 && int(rng() % 100) < hot_pct ? n - i : 2 * n - i;
    }
    const auto profile = hot_pct < 0 ? "shuffled" : "hot" + std::to_string(hot_pct);
    for (int32_t i = 0; i < n; ++i) {
        const bool child = i % 2;
        auto* p = img.add_record(child ? i - 1 : CKPT_ROOT_PARENT, 1, uint64_t(age[i]) * 1000000, i);
        auto hash = key(i);
        std::memcpy(p, &hash, 8);
        std::memcpy(p + 8, &i, 4);
        std::memcpy(p + 12, &i, 4);
        for (auto& a : arrays.pool) a.push_back(hash);
    }
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return age[a] < age[b]; });
    img.finish(CkptMeta{"{}", "bench", 0, 1});
    LoadedCheckpoint ck;
    require(ck.parse(ByteBuffer::copy_of(img.data(), img.size())).empty(), "parse LRU fixture");
    require(ck.check_structure(n, n, n).empty(), "LRU fixture structure");
    auto check = check_against_meta(ck, arrays);
    for (bool sort : {false, true}) {
        auto tree = fresh(c, false);
        auto start = now();
        auto report = restore_tree(tree, ck, check);
        double build = ms(start);
        require(report.dropped() == 0, report.describe());
        start = now();
        if (sort) {
            reorder(tree, true);
            reorder(tree, false);
        }
        double sort_ms = sort ? ms(start) : 0;
        tree.make_attachable();
        std::cout << "lru n=" << n << " profile=" << profile << " sorted=" << sort
                  << " trial=" << trial << " build_ms=" << build << " sort_ms=" << sort_ms;
        for (auto kind : {SWA, MAMBA}) {
            std::vector<int32_t> slots;
            require(tree.allocate_slots(n / 4, slots, kind) == n / 4, "component eviction");
            int hot = 0, cold = 0;
            for (int rank = 0; rank < n; ++rank) {
                const int i = order[rank], len = i % 2 + 1;
                const uint64_t path[] = {key(i - i % 2), key(i - i % 2 + 1)};
                const auto mask = kind == SWA ? COMPONENT_MASK_SWA : COMPONENT_MASK_MAMBA;
                auto q = tree.query_components(path, len, COMPONENT_MASK_FULL | mask, false, false);
                if (q.common_hit == uint32_t(len)) {
                    require(kind == SWA ? q.swa_slots.at(0) == i : q.mamba_checkpoint_slot == i, "wrong slot");
                    ++(rank < 3 * n / 4 ? hot : cold);
                }
            }
            require(hot + cold == 3 * n / 4, "wrong number of survivors");
            std::cout << (kind == SWA ? " swa_pct=" : " mamba_pct=")
                      << 100.0 * (0.9 * hot / (3 * n / 4) + 0.1 * cold / (n / 4));
        }
        std::cout << '\n';
    }
}
}  // namespace

int main(int argc, char** argv) try {
    require(argc == 4, "usage: bench_persist SCRATCH_DIR BLOCKS|lru ROUNDS");
    Scratch scratch(argv[1]);
    int rounds = std::stoi(argv[3]);
    require(rounds > 0, "rounds must be positive");
    std::cout << std::unitbuf << std::fixed << std::setprecision(5);
    if (std::string(argv[2]) == "lru") {
        for (int trial = 1; trial <= rounds; ++trial)
            for (int n : {16384, 65536})
                for (int hot : {0, 25, 100, -1}) lru(n, hot, trial);
    } else {
        const int n = std::stoi(argv[2]);
        require(n >= 4096 && n <= 10000000, "choose 4096 to 10000000 blocks");
        for (Shape s : {Shape{"base", 256, 64, 0}, {"short", 16, 64, 0},
                        {"deep", 16, 208, 0}, {"shared", 16, 208, 192}})
            measure(scratch.dir, n, s, rounds);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "bench_persist: " << e.what() << '\n';
    return 1;
}
