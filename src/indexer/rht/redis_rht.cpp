// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "rht_redis.h"

#include <stdexcept>


#include "peer_breaker.hpp"

#include <hiredis/hiredis.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace radixshmem {

namespace {

using Clock = std::chrono::steady_clock;
using Op = PeerBreaker::Op;

const char* kRemoveScript =
    "local v = redis.call('HGET', KEYS[1], ARGV[1]) "
    "if v and string.sub(v, 1, 4) == ARGV[2] then "
    "return redis.call('HDEL', KEYS[1], ARGV[1]) end return 0";

struct Endpoint {
    std::string host;
    int port = 0;
    std::string str() const { return host + ":" + std::to_string(port); }
    bool operator==(const Endpoint& o) const { return host == o.host && port == o.port; }
};

std::vector<Endpoint> parse_seeds(const std::string& s) {
    std::vector<Endpoint> out;
    size_t pos = 0;
    while (pos < s.size()) {
        size_t end = s.find(',', pos);
        if (end == std::string::npos) end = s.size();
        std::string e = s.substr(pos, end - pos);
        e.erase(0, e.find_first_not_of(" \t"));
        e.erase(e.find_last_not_of(" \t") + 1);
        size_t colon = e.rfind(':');
        if (colon != std::string::npos && colon > 0 && std::atoi(e.c_str() + colon + 1) > 0)
            out.push_back({e.substr(0, colon), std::atoi(e.c_str() + colon + 1)});
        pos = end + 1;
    }
    return out;
}

// Redis Cluster key slot: CRC16/XMODEM; our keys carry no hash tag.
int key_slot(const char* p, size_t n) {
    static const std::array<uint16_t, 256> tab = [] {
        std::array<uint16_t, 256> t{};
        for (int i = 0; i < 256; i++) {
            uint16_t c = (uint16_t)(i << 8);
            for (int j = 0; j < 8; j++)
                c = (c & 0x8000) ? (uint16_t)((c << 1) ^ 0x1021) : (uint16_t)(c << 1);
            t[i] = c;
        }
        return t;
    }();
    uint16_t crc = 0;
    for (size_t i = 0; i < n; i++)
        crc = (uint16_t)((crc << 8) ^ tab[((crc >> 8) ^ (uint8_t)p[i]) & 0xff]);
    return crc & 16383;
}

timeval tv_ms(int ms) { return timeval{ms / 1000, (ms % 1000) * 1000}; }

double secs_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

void put_u32(char* p, uint32_t v) {
    for (int i = 0; i < 4; i++) p[i] = (char)(v >> (8 * i));
}

void put_hex16(char* p, uint64_t k) {
    static const char hex[] = "0123456789abcdef";
    for (int i = 15; i >= 0; i--, k >>= 4) p[i] = hex[k & 15];
}

uint32_t get_u32(const char* p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) v |= (uint32_t)(uint8_t)p[i] << (8 * i);
    return v;
}

// SCAN pattern of exactly the keys under prefix: its glob characters escaped,
// then the 16 hex digits of a first_hash.
std::string match_of(const std::string& prefix) {
    std::string m;
    for (char ch : prefix) {
        if (ch == '*' || ch == '?' || ch == '[' || ch == ']' || ch == '\\') m += '\\';
        m += ch;
    }
    return m + std::string(16, '?');
}

std::string reply_error(redisReply* r, const char* fallback) {
    return r && r->type == REDIS_REPLY_ERROR ? std::string(r->str, r->len) : fallback;
}

// While alive, a write to a closed connection fails with EPIPE on this thread
// instead of raising SIGPIPE, which would end the process.
class SigpipeBlock {
public:
    SigpipeBlock() {
        sigset_t pipe = pipe_set();
        pthread_sigmask(SIG_BLOCK, &pipe, &old_);
        had_ = pending();
    }
    ~SigpipeBlock() {
        if (!had_ && pending()) {
            sigset_t pipe = pipe_set();
            const timespec now{0, 0};
            while (sigtimedwait(&pipe, nullptr, &now) < 0 && errno == EINTR) {}
        }
        pthread_sigmask(SIG_SETMASK, &old_, nullptr);
    }
    SigpipeBlock(const SigpipeBlock&) = delete;
    SigpipeBlock& operator=(const SigpipeBlock&) = delete;

private:
    static sigset_t pipe_set() {
        sigset_t s;
        sigemptyset(&s);
        sigaddset(&s, SIGPIPE);
        return s;
    }
    static bool pending() {
        sigset_t s;
        sigpending(&s);
        return sigismember(&s, SIGPIPE) == 1;
    }
    sigset_t old_;
    bool had_ = false;
};

// Connected and authenticated, or null with the reason in err. A readonly
// connection reads replicas too.
redisContext* open_conn(const Endpoint& ep, int timeout_ms, bool readonly, std::string& err) {
    SigpipeBlock pipe;
    redisContext* c = redisConnectWithTimeout(ep.host.c_str(), ep.port, tv_ms(timeout_ms));
    if (!c || c->err) {
        err = c ? c->errstr : "out of memory";
        if (c) redisFree(c);
        return nullptr;
    }
    redisSetTimeout(c, tv_ms(timeout_ms));
    int one = 1;
    setsockopt(c->fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    auto ok = [&](void* reply, const char* what) {
        redisReply* r = (redisReply*)reply;
        bool good = r && r->type == REDIS_REPLY_STATUS;
        if (!good) err = reply_error(r, c->err ? c->errstr : what);
        if (r) freeReplyObject(r);
        return good;
    };
    const char* pw = std::getenv("RADIXSHMEM_REDIS_PASSWORD");
    if ((pw && *pw && !ok(redisCommand(c, "AUTH %s", pw), "AUTH failed")) ||
        (readonly && !ok(redisCommand(c, "READONLY"), "READONLY failed"))) {
        redisFree(c);
        return nullptr;
    }
    return c;
}

constexpr int kMaxServers = 4096;    // endpoint ids are never reused
constexpr size_t kMaxOwed = 16384;   // async replies a connection may leave unread
constexpr int kMinWaitMs = 50;       // writes and connects wait at least this long

struct Server {
    Endpoint ep;
    std::atomic<bool> down{false};
    std::atomic<uint32_t> gen{0};    // bumped each time the server goes down
    std::atomic<bool> slow{false};   // a lookup failed on it: read its replicas
    std::atomic<bool> synced{false}; // a replica seen in sync since it was listed or restarted
    std::string run_id;              // last seen as a master or a replica in sync; maintenance thread only
    std::string repl_run_id;         // as of the last sync check; maintenance thread only
    int slow_backoff_ms = 0;         // maintenance thread only; 0: PING it now
    Clock::time_point slow_next{};
};

// Slot owners and each master's replicas, from one CLUSTER SLOTS.
struct Topology {
    std::vector<int16_t> owner = std::vector<int16_t>(16384, -1);
    std::vector<std::vector<int16_t>> replicas;   // by master id
};

// Servers, slot owners and health, shared by every connection of one RedisRht.
// A maintenance thread refreshes the topology, probes the servers that are down
// or slow and, given `restarted`, watches for masters that restarted; requests
// only read.
class ClusterView {
public:
    using Restarted = std::function<void(const std::vector<int>& slots)>;

    ClusterView(const RedisRhtConfig& cfg, PeerBreaker& breaker, std::string who,
                Restarted restarted = {})
        : seeds_(parse_seeds(cfg.seeds)), timeout_ms_(std::max(cfg.timeout_ms, 200)),
          read_ms_(cfg.timeout_ms), breaker_(breaker), who_(std::move(who)),
          restarted_(std::move(restarted)), servers_(new Server[kMaxServers]),
          topo_(std::make_shared<Topology>()) {
        stale_ = !refresh();
        thread_ = std::thread([this] { run(); });
    }

    ~ClusterView() {
        {
            std::lock_guard<std::mutex> g(mu_);
            stop_ = true;
        }
        cv_.notify_one();
        thread_.join();
        for (redisContext* c : watch_)
            if (c) redisFree(c);
    }

    ClusterView(const ClusterView&) = delete;
    ClusterView& operator=(const ClusterView&) = delete;

    std::shared_ptr<const Topology> topology() const {
        std::lock_guard<std::mutex> g(mu_);
        return topo_;
    }

    const Endpoint& endpoint(int id) const { return servers_[id].ep; }
    // Why the last slot-map load failed, or "" after a success.
    std::string load_error() const {
        std::lock_guard<std::mutex> g(mu_);
        return load_error_;
    }
    uint64_t version() const { return version_.load(std::memory_order_acquire); }
    // Bumped when the slot owners change or a down server answers again.
    uint64_t epoch() const {
        return version_.load(std::memory_order_acquire) + ups_.load(std::memory_order_acquire);
    }
    bool down(int id) const { return servers_[id].down.load(std::memory_order_acquire); }
    bool slow(int id) const { return servers_[id].slow.load(std::memory_order_acquire); }
    bool synced(int id) const { return servers_[id].synced.load(std::memory_order_acquire); }
    uint32_t generation(int id) const { return servers_[id].gen.load(std::memory_order_acquire); }

    // A request failed on server id: the first failure marks it down; only
    // failed probes lengthen the backoff.
    void failed(int id, const char* what, const std::string& err, double secs) {
        if (!servers_[id].down.exchange(true, std::memory_order_acq_rel)) {
            servers_[id].gen.fetch_add(1, std::memory_order_acq_rel);
            breaker_.failed(id, what, err.c_str(), secs);
        }
        mark_stale();   // a failover moves the slots
    }

    // A lookup failed on server id: lookups go to its replicas in sync until a
    // PING, sent at once with a reload of the replica lists, finds it down or
    // answering within their deadline.
    void slow_reads(int id) {
        if (servers_[id].slow.exchange(true, std::memory_order_acq_rel)) return;
        stale_ = true;
        cv_.notify_one();
    }

    void mark_stale() {
        if (!stale_.exchange(true)) cv_.notify_one();
    }

    // No master that owns slots is down.
    bool settled() const { return down_serving(false).empty(); }

private:
    void run() {
        auto next_refresh = Clock::now(), next_watch = Clock::now(), next_sync = Clock::now();
        auto next_reload = Clock::now() + std::chrono::seconds(30);
        int backoff_ms = 200;
        std::unique_lock<std::mutex> lk(mu_);
        while (!stop_) {
            cv_.wait_for(lk, std::chrono::milliseconds(100));
            if (stop_) break;
            lk.unlock();
            std::vector<int> down = down_serving(false);
            // While a master that owns slots is down, look for its failover every
            // second; reload every 30 s anyway to keep the replica lists current,
            // every 5 s while a server that went down is not listed, to see it back
            // in its new role (a master that failed over returns as a replica).
            auto now = Clock::now();
            if ((stale_.load() || !down.empty() || now >= next_reload) && now >= next_refresh) {
                stale_ = false;
                bool ok = refresh();
                if (!ok) stale_ = true;
                if (ok) down = down_serving(false);
                backoff_ms = !ok ? std::min(backoff_ms * 2, 5000) : down.empty() ? 200 : 1000;
                next_refresh = Clock::now() + std::chrono::milliseconds(backoff_ms);
                next_reload = Clock::now() + std::chrono::seconds(unlisted_down() ? 5 : 30);
            }
            for (int id : down_serving(true))
                if (breaker_.gate(id) == PeerBreaker::Gate::PROBE) probe(id);
            check_slow();
            if (relisted_ || Clock::now() >= next_sync) {
                relisted_ = false;
                check_replicas();
                next_sync = Clock::now() + std::chrono::seconds(1);
            }
            if (restarted_ && Clock::now() >= next_watch) {
                watch();
                next_watch = Clock::now() + std::chrono::seconds(1);
            }
            lk.lock();
        }
    }

    // Loads the topology from the first server that answers: those that are
    // up and not slow, then the seeds.
    bool refresh() {
        SigpipeBlock pipe;
        std::vector<Endpoint> cand;
        int n = count_.load(std::memory_order_acquire);
        for (int id = 0; id < n; id++)
            if (!down(id) && !slow(id)) cand.push_back(servers_[id].ep);
        for (const Endpoint& s : seeds_)
            if (std::find(cand.begin(), cand.end(), s) == cand.end()) cand.push_back(s);
        std::string why = "no seed";
        for (const Endpoint& ep : cand) {
            std::string err;
            redisContext* c = open_conn(ep, timeout_ms_, false, err);
            if (!c) {
                why = ep.str() + ": " + err;
                continue;
            }
            redisReply* r = (redisReply*)redisCommand(c, "CLUSTER SLOTS");
            bool ok = r && r->type == REDIS_REPLY_ARRAY && r->elements > 0;
            if (!ok) why = ep.str() + ": " + reply_error(r, c->err ? c->errstr : "no slots served");
            if (ok) {
                auto t = std::make_shared<Topology>();
                for (size_t i = 0; i < r->elements; i++) {
                    redisReply* e = r->element[i];
                    if (e->type != REDIS_REPLY_ARRAY || e->elements < 3) continue;
                    int id = server_of(e->element[2]);
                    if (id < 0) continue;
                    long long lo = std::max(0LL, e->element[0]->integer);
                    long long hi = std::min(16383LL, e->element[1]->integer);
                    for (long long s = lo; s <= hi; s++) t->owner[s] = (int16_t)id;
                    if ((int)t->replicas.size() <= id) t->replicas.resize(id + 1);
                    std::vector<int16_t>& reps = t->replicas[id];
                    for (size_t j = 3; j < e->elements; j++) {
                        int rid = server_of(e->element[j]);
                        if (rid >= 0 && std::find(reps.begin(), reps.end(), rid) == reps.end())
                            reps.push_back((int16_t)rid);
                    }
                }
                // A replica listed anew may still be waiting for its sync.
                const std::shared_ptr<const Topology> old = topology();
                for (size_t m = 0; m < t->replicas.size(); m++)
                    for (int16_t rid : t->replicas[m])
                        if (m >= old->replicas.size() ||
                            std::find(old->replicas[m].begin(), old->replicas[m].end(), rid) ==
                                old->replicas[m].end()) {
                            servers_[rid].synced.store(false, std::memory_order_release);
                            relisted_ = true;
                        }
                std::lock_guard<std::mutex> g(mu_);
                if (t->owner != topo_->owner) version_.fetch_add(1, std::memory_order_acq_rel);
                topo_ = std::move(t);
            }
            if (r) freeReplyObject(r);
            redisFree(c);
            if (ok) {
                loaded("");
                return true;
            }
        }
        loaded(why);
        return false;
    }

    // The id of the server in a CLUSTER SLOTS entry [ip, port, ...], or -1.
    int server_of(const redisReply* a) {
        if (a->type != REDIS_REPLY_ARRAY || a->elements < 2 ||
            a->element[0]->type != REDIS_REPLY_STRING || !a->element[0]->len)
            return -1;
        return id_of({std::string(a->element[0]->str, a->element[0]->len),
                      (int)a->element[1]->integer});
    }

    // Reports each new reason the slot map cannot be loaded.
    void loaded(const std::string& why) {
        std::lock_guard<std::mutex> g(mu_);
        if (!why.empty() && why != load_error_)
            fprintf(stderr, "%s: cannot load the slot map: %s\n", who_.c_str(), why.c_str());
        load_error_ = why;
    }

    // Servers that are down and own slots, with `replicas` also those listed as
    // replicas of a master that does.
    std::vector<int> down_serving(bool replicas) const {
        int n = count_.load(std::memory_order_acquire);
        std::vector<int> ids;
        for (int id = 0; id < n; id++)
            if (down(id)) ids.push_back(id);
        if (ids.empty()) return ids;
        const std::shared_ptr<const Topology> t = topology();
        std::vector<char> listed(kMaxServers, 0);
        for (int16_t m : t->owner)
            if (m >= 0) listed[m] = 1;
        for (size_t m = 0; replicas && m < t->replicas.size(); m++)
            if (listed[m] == 1)
                for (int16_t r : t->replicas[m]) listed[r] = 2;
        ids.erase(std::remove_if(ids.begin(), ids.end(), [&](int id) { return !listed[id]; }),
                  ids.end());
        return ids;
    }

    // Whether a server that is down owns no slots and is no listed replica.
    bool unlisted_down() const {
        int n = count_.load(std::memory_order_acquire), down_n = 0;
        for (int id = 0; id < n; id++) down_n += down(id);
        return down_n > (int)down_serving(true).size();
    }

    // Seconds a PING over a new connection took, or -1 with the reason in err.
    double ping(int id, std::string& err) {
        SigpipeBlock pipe;
        auto t0 = Clock::now();
        redisContext* c = open_conn(servers_[id].ep, timeout_ms_, false, err);
        if (!c) return -1;
        redisReply* r = (redisReply*)redisCommand(c, "PING");
        bool ok = r && r->type == REDIS_REPLY_STATUS;
        if (!ok) err = reply_error(r, c->err ? c->errstr : "PING failed");
        if (r) freeReplyObject(r);
        redisFree(c);
        return ok ? secs_since(t0) : -1;
    }

    void probe(int id) {
        auto t0 = Clock::now();
        std::string err;
        if (ping(id, err) < 0) {
            breaker_.failed(id, "probe", err.c_str(), secs_since(t0));
            return;
        }
        breaker_.succeeded(id);
        servers_[id].down.store(false, std::memory_order_release);
        ups_.fetch_add(1, std::memory_order_acq_rel);
    }

    // PINGs the servers lookups failed on: one that does not answer is down, one
    // that answers within the lookup deadline is read again.
    void check_slow() {
        int n = count_.load(std::memory_order_acquire);
        for (int id = 0; id < n; id++) {
            Server& s = servers_[id];
            if (!slow(id) || down(id) || (s.slow_backoff_ms && Clock::now() < s.slow_next))
                continue;
            auto t0 = Clock::now();
            std::string err;
            double secs = ping(id, err);
            if (secs < 0) {
                failed(id, "probe", err, secs_since(t0));
            } else if (secs * 1000 < read_ms_) {
                if (s.slow_backoff_ms)
                    fprintf(stderr, "%s: %s answers within the %d ms lookup deadline again\n",
                            who_.c_str(), s.ep.str().c_str(), read_ms_);
                s.slow_backoff_ms = 0;
                s.slow.store(false, std::memory_order_release);
            } else {
                if (!s.slow_backoff_ms)
                    fprintf(stderr, "%s: %s took %.0f ms to answer a PING, over the %d ms lookup "
                            "deadline; reading its replicas\n", who_.c_str(), s.ep.str().c_str(),
                            secs * 1000, read_ms_);
                s.slow_backoff_ms = std::min(std::max(s.slow_backoff_ms * 2, 200), 2000);
                s.slow_next = Clock::now() + std::chrono::milliseconds(s.slow_backoff_ms);
            }
        }
    }

    // A master that answers with a run_id it had neither as a master nor as a
    // replica in sync restarted, without persistence empty; once it takes writes
    // again its slots go to restarted_.
    void watch() {
        const std::shared_ptr<const Topology> t = topology();
        std::vector<std::vector<int>> owned(count_.load(std::memory_order_acquire));
        for (int s = 0; s < 16384; s++)
            if (t->owner[s] >= 0 && t->owner[s] < (int)owned.size())
                owned[t->owner[s]].push_back(s);
        if (watch_.size() < owned.size()) watch_.resize(owned.size(), nullptr);
        for (int id = 0; id < (int)owned.size(); id++) {
            if (owned[id].empty() || down(id)) continue;
            std::string run_id;
            bool master = false, writable = false;
            if (!run_id_of(id, run_id, master, writable)) continue;
            std::string& last = servers_[id].run_id;
            if (run_id == last || (!last.empty() && master && !writable)) continue;
            if (!last.empty() && master) {
                fprintf(stderr, "%s: %s restarted; sending the routes in its %zu slots again\n",
                        who_.c_str(), servers_[id].ep.str().c_str(), owned[id].size());
                restarted_(owned[id]);
            }
            last = run_id;
        }
    }

    // Master id's run_id, whether it is a master and whether its cluster state
    // is ok, over a connection kept for this; false if it did not answer.
    bool run_id_of(int id, std::string& run_id, bool& master, bool& writable) {
        SigpipeBlock pipe;
        redisContext*& c = watch_[id];
        std::string err;
        if (!c && !(c = open_conn(servers_[id].ep, timeout_ms_, false, err))) return false;
        redisAppendCommand(c, "INFO server");
        redisAppendCommand(c, "ROLE");
        redisAppendCommand(c, "CLUSTER INFO");
        redisReply* r[3] = {};
        bool read = true;
        for (redisReply*& x : r) read = read && redisGetReply(c, (void**)&x) == REDIS_OK;
        if (read && r[0]->type == REDIS_REPLY_STRING)
            if (const char* p = std::strstr(r[0]->str, "run_id:"))
                run_id.assign(p + 7, std::strcspn(p + 7, "\r\n"));
        master = read && r[1]->type == REDIS_REPLY_ARRAY && r[1]->elements > 0 &&
                 r[1]->element[0]->type == REDIS_REPLY_STRING &&
                 !std::strcmp(r[1]->element[0]->str, "master");
        writable = read && r[2]->type == REDIS_REPLY_STRING &&
                   std::strstr(r[2]->str, "cluster_state:ok");
        for (redisReply* x : r)
            if (x) freeReplyObject(x);
        if (!read) {
            redisFree(c);
            c = nullptr;
        }
        return !run_id.empty();
    }

    // A replica is read once INFO shows its link to the master up. From when it
    // is listed anew, restarts or starts a full sync it serves the data it had
    // until that link is up again; a link merely down, as when the master died,
    // leaves it read.
    void check_replicas() {
        const std::shared_ptr<const Topology> t = topology();
        int n = count_.load(std::memory_order_acquire);
        if ((int)watch_.size() < n) watch_.resize(n, nullptr);
        for (const std::vector<int16_t>& reps : t->replicas)
            for (int16_t id : reps) {
                std::string run_id;
                bool link_up = false, syncing = false;
                if (down(id) || !replication_of(id, run_id, link_up, syncing)) continue;
                Server& s = servers_[id];
                bool synced = s.synced.load(std::memory_order_acquire) && run_id == s.repl_run_id;
                s.repl_run_id = run_id;
                if (syncing) synced = false;
                else if (link_up) synced = true;
                s.synced.store(synced, std::memory_order_release);
                if (synced) s.run_id = run_id;   // taking over later, it holds its master's data
            }
    }

    // Server id's run_id and replication link state, over its watch
    // connection; false if it did not answer.
    bool replication_of(int id, std::string& run_id, bool& link_up, bool& syncing) {
        SigpipeBlock pipe;
        redisContext*& c = watch_[id];
        std::string err;
        if (!c && !(c = open_conn(servers_[id].ep, timeout_ms_, false, err))) return false;
        redisAppendCommand(c, "INFO server");
        redisAppendCommand(c, "INFO replication");
        redisReply* r[2] = {};
        bool read = true;
        for (redisReply*& x : r) read = read && redisGetReply(c, (void**)&x) == REDIS_OK;
        if (read && r[0]->type == REDIS_REPLY_STRING && r[1]->type == REDIS_REPLY_STRING) {
            if (const char* p = std::strstr(r[0]->str, "run_id:"))
                run_id.assign(p + 7, std::strcspn(p + 7, "\r\n"));
            link_up = std::strstr(r[1]->str, "master_link_status:up");
            syncing = std::strstr(r[1]->str, "master_sync_in_progress:1");
        }
        for (redisReply* x : r)
            if (x) freeReplyObject(x);
        if (!read) {
            redisFree(c);
            c = nullptr;
        }
        return !run_id.empty();
    }

    // Only the maintenance thread (and the constructor before it) adds servers.
    int id_of(const Endpoint& ep) {
        int n = count_.load(std::memory_order_relaxed);
        for (int i = 0; i < n; i++)
            if (servers_[i].ep == ep) return i;
        if (n == kMaxServers) return -1;
        servers_[n].ep = ep;
        breaker_.name(n, ep.str());
        count_.store(n + 1, std::memory_order_release);
        return n;
    }

    const std::vector<Endpoint> seeds_;
    const int timeout_ms_;   // background connects and commands
    const int read_ms_;      // the lookup deadline
    PeerBreaker& breaker_;
    const std::string who_;
    const Restarted restarted_;
    std::unique_ptr<Server[]> servers_;
    std::atomic<int> count_{0};
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::shared_ptr<const Topology> topo_;
    std::string load_error_;
    std::atomic<uint64_t> version_{0};   // bumped when slot owners change
    std::atomic<uint64_t> ups_{0};       // probes that found a server up
    std::atomic<bool> stale_{false};
    bool relisted_ = false;   // a refresh listed a replica anew; maintenance thread only
    bool stop_ = false;
    std::vector<redisContext*> watch_;   // by server id; maintenance thread only
    std::thread thread_;
};

// A route write; held while its master cannot take it.
struct Held {
    bool insert;
    int32_t node_id;
    uint32_t tree_node_id, num_blocks;
};

// A pipelined command. A route write keeps what it wrote, to be held again if
// its reply never comes.
struct Cmd {
    Op op = Op::RHT_LOOKUP;   // set once sent without waiting
    bool route = false;
    uint64_t key = 0;
    Held w{};
};

// A server's connection, this batch's commands and the replies its async
// writes still owe.
struct Node {
    redisContext* c = nullptr;
    uint32_t gen = 0;
    uint64_t failed_in = 0;  // the lookup batch it last failed in
    bool in_batch = false;   // in touched_: this batch has commands on c
    std::vector<int> tags;
    std::vector<Cmd> cmds;   // parallel to tags
    size_t next = 0;
    std::deque<Cmd> owed;
    Clock::time_point waiting{};   // since owed got its oldest command or its last reply
};

// n commands of op that got no successful reply from server m (-1: none).
struct Lost {
    int m;
    Op op;
    uint64_t n;
};

// One caller's connections: one pipeline per server per batch, every server's
// replies read under one deadline. The writer waits as long as replies keep
// coming, so a busy master is not taken for a dead one. A lookup Conn (reads)
// also reads replicas, and a server it fails on is only marked slow.
// Not thread-safe.
class Conn {
public:
    using OnReply = std::function<void(int tag, redisReply* r)>;

    Conn(ClusterView& view, const RedisRhtConfig& cfg, bool reads)
        : view_(view), reads_(reads),
          timeout_ms_(reads ? cfg.timeout_ms : std::max(cfg.timeout_ms, kMinWaitMs)),
          connect_ms_(std::max(cfg.timeout_ms, kMinWaitMs)),
          key_(cfg.key_prefix + std::string(16, '0')), topo_(view.topology()) {}

    ~Conn() {
        for (Node& n : nodes_)
            if (n.c) redisFree(n.c);
    }

    Conn(const Conn&) = delete;
    Conn& operator=(const Conn&) = delete;

    // Takes the current topology for the next batch.
    void begin() {
        topo_ = view_.topology();
        batch_++;
    }

    const std::string& key() const { return key_; }

    // The server to read k from, whose Redis key is left in key(): its master,
    // or while that is down or slow the first replica in sync that is neither,
    // else the master if it is only slow, else a replica in sync but slow.
    // With the master down, last a replica that is behind (a miss there costs
    // no more than a lost lookup). -1 with the lookup lost if none is reachable.
    int route(uint64_t k, Op op) {
        int m = owner(k);
        if (m < 0) {
            view_.mark_stale();
            lose(m, op, 1);
            return -1;
        }
        static const std::vector<int16_t> none;
        const std::vector<int16_t>& reps = m < (int)topo_->replicas.size() ? topo_->replicas[m] : none;
        const bool slow = view_.slow(m);
        if (!slow && usable(m, op)) return m;
        for (int r : reps)
            if (view_.synced(r) && !view_.slow(r) && usable(r, op)) return r;
        if (slow && usable(m, op)) return m;
        for (int r : reps)
            if (view_.synced(r) && usable(r, op)) return r;
        for (int r : reps)
            if (view_.down(m) && !view_.slow(r) && usable(r, op)) return r;
        lose(m, op, 1);
        return -1;
    }

    // The master serving k in this batch's topology, or -1; counts nothing.
    int owner(uint64_t k) {
        put_hex16(&key_[key_.size() - 16], k);
        return topo_->owner[key_slot(key_.data(), key_.size())];
    }

    bool down(int m) const { return view_.down(m); }
    bool slow(int m) const { return view_.slow(m); }

    // Error replies read so far, and the last one.
    uint64_t errors() const { return errors_; }
    const std::string& last_error() const { return last_error_; }

    void lose(int m, Op op, uint64_t n) {
        for (Lost& l : lost_)
            if (l.m == m && l.op == op) {
                l.n += n;
                return;
            }
        lost_.push_back({m, op, n});
    }

    std::vector<Lost> take_lost() {
        std::vector<Lost> l;
        l.swap(lost_);
        return l;
    }

    // Route writes that got no reply.
    std::vector<std::pair<uint64_t, Held>> take_unanswered() {
        std::vector<std::pair<uint64_t, Held>> u;
        u.swap(unanswered_);
        return u;
    }

    // Server m is up and connected. A connection that already carries
    // commands of this batch is kept; lookups do not try a server again in the
    // batch it failed in.
    bool usable(int m, Op op) {
        if (view_.down(m)) return false;
        Node& n = node(m);
        if (n.c && n.in_batch) return true;
        if (reads_ && n.failed_in == batch_) return false;
        uint32_t gen = view_.generation(m);
        if (n.c && (n.gen != gen || hung_up(m)) && n.c) close(m, op);   // stale or closed by the server
        if (!n.c) {
            auto t0 = Clock::now();
            std::string err;
            n.c = open_conn(view_.endpoint(m), connect_ms_, reads_, err);
            if (!n.c) {
                if (reads_) {
                    n.failed_in = batch_;
                    view_.slow_reads(m);
                } else {
                    view_.failed(m, "connect", err, secs_since(t0));
                }
                return false;
            }
            n.gen = gen;
        }
        return true;
    }

    void append(int m, int argc, const char** argv, const size_t* lens, int tag,
                const Cmd& cmd = {}) {
        Node& n = nodes_[m];
        if (!n.in_batch) {
            n.in_batch = true;
            touched_.push_back(m);
        }
        redisAppendCommandArgv(n.c, argc, argv, lens);
        n.tags.push_back(tag);
        n.cmds.push_back(cmd);
    }

    // Writer, before a batch: drops the connections of servers that failed since
    // (their owed writes go back to the caller before a late reply could count
    // them done) and fails one whose owed writes got no reply for the timeout.
    void expire(Op op) {
        const auto now = Clock::now();
        for (size_t m = 0; m < nodes_.size(); m++) {
            Node& n = nodes_[m];
            if (!n.c) continue;
            if (n.gen != view_.generation((int)m)) {
                close((int)m, op);
                continue;
            }
            if (n.owed.empty()) continue;
            absorb((int)m, op);
            if (n.c && !n.owed.empty() && now - n.waiting > std::chrono::milliseconds(timeout_ms_)) {
                t0_ = n.waiting;
                fail((int)m, "timeout", op);
            }
        }
    }

    // Sends this batch; with wait its replies go to on_reply, else they are
    // owed and read as they arrive, waiting only once kMaxOwed pile up.
    void send(Op op, bool wait, const OnReply& on_reply) {
        t0_ = Clock::now();
        std::vector<int> live, backlog;
        {
            SigpipeBlock pipe;
            for (int m : touched_) {
                Node& n = nodes_[m];
                n.in_batch = false;
                if (!n.c) {
                    drop_batch(m, op);
                    continue;
                }
                int done = 0;
                while (!done && redisBufferWrite(n.c, &done) == REDIS_OK) {}
                if (!done) {
                    fail(m, "write", op);
                } else if (wait) {
                    live.push_back(m);
                } else {
                    if (n.owed.empty()) n.waiting = Clock::now();
                    for (Cmd& x : n.cmds) {
                        x.op = op;
                        n.owed.push_back(x);
                    }
                    n.tags.clear();
                    n.cmds.clear();
                    absorb(m, op);
                    if (n.c && n.owed.size() > kMaxOwed) backlog.push_back(m);
                }
            }
        }
        touched_.clear();
        t0_ = Clock::now();   // replies get the whole timeout, however long the writes took
        read(live, op, on_reply);
        if (!backlog.empty()) {
            t0_ = Clock::now();
            read(backlog, op, nullptr);
        }
    }

    void drain() {
        t0_ = Clock::now();
        std::vector<int> live;
        for (size_t m = 0; m < nodes_.size(); m++)
            if (nodes_[m].c && !nodes_[m].owed.empty()) live.push_back((int)m);
        read(live, Op::RHT_WRITE, nullptr);
    }

    std::vector<int> masters() const {
        std::vector<int> v(topo_->owner.begin(), topo_->owner.end());
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        v.erase(std::remove(v.begin(), v.end(), -1), v.end());
        return v;
    }

private:
    Node& node(int m) {
        while ((int)nodes_.size() <= m) nodes_.emplace_back();
        return nodes_[m];
    }

    // Drops m's connection with the commands that still owe their replies.
    void close(int m, Op op) {
        Node& n = nodes_[m];
        for (const Cmd& x : n.owed) unanswered(m, x.op, x, true);
        n.owed.clear();
        drop_batch(m, op);
        redisFree(n.c);
        n.c = nullptr;
    }

    void drop_batch(int m, Op op) {
        Node& n = nodes_[m];
        for (size_t i = n.next; i < n.cmds.size(); i++) unanswered(m, op, n.cmds[i], true);
        n.tags.clear();
        n.cmds.clear();
        n.next = 0;
    }

    // A command without a good reply: a route write goes back to the caller
    // when `again`, anything else is lost.
    void unanswered(int m, Op op, const Cmd& x, bool again) {
        if (x.route && again) unanswered_.push_back({x.key, x.w});
        else lose(m, op, 1);
    }

    void fail(int m, const char* what, Op op) {
        Node& n = nodes_[m];
        std::string err = n.c && n.c->err ? n.c->errstr : what;
        if (n.c) close(m, op);
        if (reads_) {
            n.failed_in = batch_;
            view_.slow_reads(m);
        } else {
            view_.failed(m, what, err, secs_since(t0_));
        }
    }

    // The server closed m's connection (a restart, its idle timeout, CLIENT
    // KILL); the replies that arrived before are read first.
    bool hung_up(int m) {
        Node& n = nodes_[m];
        pollfd p{n.c->fd, POLLIN | POLLRDHUP, 0};
        if (::poll(&p, 1, 0) <= 0 || !(p.revents & (POLLRDHUP | POLLHUP | POLLERR))) return false;
        while (!n.owed.empty() && redisBufferRead(n.c) == REDIS_OK &&
               consume(m, n.owed.front().op, nullptr) == 0) {}
        return true;
    }

    // Reads the replies that already arrived, without waiting.
    void absorb(int m, Op op) {
        pollfd p{nodes_[m].c->fd, POLLIN, 0};
        if (::poll(&p, 1, 0) <= 0) return;
        if (redisBufferRead(nodes_[m].c) != REDIS_OK) fail(m, "read", op);
        else consume(m, op, nullptr);
    }

    // 1: every reply read, 0: more to come, -1: the node failed.
    int consume(int m, Op op, const OnReply& on_reply) {
        Node& n = nodes_[m];
        if (!n.c) return -1;
        while (!n.owed.empty() || n.next < n.tags.size()) {
            void* raw = nullptr;
            if (redisGetReplyFromReader(n.c, &raw) != REDIS_OK) {
                fail(m, "protocol", op);
                return -1;
            }
            if (!raw) return 0;
            redisReply* r = (redisReply*)raw;
            bool err = r->type == REDIS_REPLY_ERROR;
            replies_++;
            errors_ += err;
            if (err) last_error_.assign(r->str, r->len);
            bool moved = err && (!std::strncmp(r->str, "MOVED", 5) ||
                                 !std::strncmp(r->str, "ASK", 3));
            if (moved) view_.mark_stale();
            if (!n.owed.empty()) {
                if (err) unanswered(m, n.owed.front().op, n.owed.front(), moved);
                n.owed.pop_front();
                n.waiting = Clock::now();
            } else {
                if (!err && on_reply) on_reply(n.tags[n.next], r);
                if (err) unanswered(m, op, n.cmds[n.next], moved);
                n.next++;
            }
            freeReplyObject(r);
        }
        n.tags.clear();
        n.cmds.clear();
        n.next = 0;
        return 1;
    }

    void read(std::vector<int> live, Op op, const OnReply& on_reply) {
        auto deadline = t0_ + std::chrono::milliseconds(timeout_ms_);
        uint64_t seen = replies_;
        std::vector<pollfd> fds;
        while (true) {
            live.erase(std::remove_if(live.begin(), live.end(),
                                      [&](int m) { return consume(m, op, on_reply) != 0; }),
                       live.end());
            if (live.empty()) return;
            auto now = Clock::now();
            if (!reads_ && replies_ != seen) {
                seen = replies_;
                deadline = now + std::chrono::milliseconds(timeout_ms_);
            }
            auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            if (left <= 0) {
                for (int m : live) fail(m, "timeout", op);
                return;
            }
            fds.clear();
            for (int m : live) fds.push_back({nodes_[m].c->fd, POLLIN, 0});
            int rc = ::poll(fds.data(), fds.size(), (int)left);
            if (rc < 0 && errno != EINTR) {
                for (int m : live) fail(m, "poll", op);
                return;
            }
            for (size_t i = 0; i < fds.size(); i++)
                if (fds[i].revents && redisBufferRead(nodes_[live[i]].c) != REDIS_OK)
                    fail(live[i], "read", op);
        }
    }

    ClusterView& view_;
    const bool reads_;
    const int timeout_ms_;   // reply deadline
    const int connect_ms_;
    std::vector<Lost> lost_;
    std::vector<std::pair<uint64_t, Held>> unanswered_;
    std::string last_error_;
    std::string key_;
    std::shared_ptr<const Topology> topo_;
    std::deque<Node> nodes_;   // by server id; references stay valid
    std::vector<int> touched_;
    uint64_t replies_ = 0, errors_ = 0, batch_ = 0;
    Clock::time_point t0_{};
};

// Writes share one connection set so flush() drains them all; lookups take an
// idle one, so concurrent callers do not wait on each other's round trips.
class RedisRht final : public RhtBackend {
public:
    RedisRht(const RedisRhtConfig& cfg, int my_rank, PeerFaultCounters* faults)
        : cfg_(cfg), my_rank_(my_rank),
          who_(my_rank >= 0 ? "[RadixClient rank " + std::to_string(my_rank) + "] Redis RHT"
                            : std::string("[RadixClient] Redis RHT")),
          breaker_(who_, faults, 200, 2000),
          view_(cfg, breaker_, who_,
                cfg.routes ? ClusterView::Restarted([this](const std::vector<int>& s) { lost(s); })
                           : ClusterView::Restarted()),
          writer_(view_, cfg, false) {
        if (cfg_.routes) republisher_ = std::thread([this] { republish_loop(); });
    }

    ~RedisRht() override {
        {
            std::lock_guard<std::mutex> g(lost_mu_);
            stop_ = true;
        }
        lost_cv_.notify_one();
        if (republisher_.joinable()) republisher_.join();
    }

    void insert_batch(const RhtInsertEntry* e, int count) override {
        write_batch(e, count, Op::RHT_WRITE, [](const RhtInsertEntry& x) {
            return Held{true, x.node_id, x.tree_node_id, x.num_blocks};
        });
    }

    void remove_batch(const RhtRemoveEntry* e, int count) override {
        write_batch(e, count, Op::RHT_REMOVE, [](const RhtRemoveEntry& x) {
            return Held{false, x.node_id, x.tree_node_id, 0};
        });
    }

    void lookup_batch(const uint64_t* keys, int count,
                      std::vector<RHTValue>* results) override {
        std::unique_ptr<Conn> c = acquire();
        c->begin();
        std::vector<int> at(count);
        std::vector<char> got(count, 0);
        auto on_reply = [&](int i, redisReply* r) {
            got[i] = 1;
            if (r->type != REDIS_REPLY_ARRAY) return;
            for (size_t j = 0; j + 1 < r->elements; j += 2) {
                redisReply* f = r->element[j];
                redisReply* v = r->element[j + 1];
                if (f->type != REDIS_REPLY_STRING || v->type != REDIS_REPLY_STRING || v->len != 8)
                    continue;
                results[i].push_back({std::atoi(f->str), get_u32(v->str), get_u32(v->str + 4)});
            }
        };
        for (int i = 0; i < count; i++) {
            results[i].clear();
            if ((at[i] = c->route(keys[i], Op::RHT_LOOKUP)) >= 0) append_hgetall(*c, at[i], i);
        }
        c->send(Op::RHT_LOOKUP, true, on_reply);
        // The lookups of a server that failed in this batch go to the next one once.
        bool again = false;
        for (int i = 0; i < count; i++) {
            if (got[i] || at[i] < 0 || !(c->down(at[i]) || c->slow(at[i]))) continue;
            int s = c->route(keys[i], Op::RHT_LOOKUP);
            if (s >= 0 && s != at[i]) {
                append_hgetall(*c, s, i);
                again = true;
            }
            at[i] = s;
        }
        if (again) c->send(Op::RHT_LOOKUP, true, on_reply);
        c->take_lost();   // counted per lookup instead, after the retry
        for (int i = 0; i < count; i++)
            if (!got[i]) c->lose(at[i] >= 0 ? at[i] : c->owner(keys[i]), Op::RHT_LOOKUP, 1);
        count_lost(*c);
        release(std::move(c));
    }

    void flush() override {
        std::lock_guard<std::mutex> g(write_mu_);
        writer_.begin();
        replay(writer_);
        writer_.drain();
        settle(writer_);
    }

    // Drops this rank's routes: the listed ones and those of writes still
    // held, or with count < 0 this rank's field in every key under the prefix.
    void reset(const RhtRemoveEntry* own, int count) override { reset_rank(own, count); }

    // reset(), true if every route went.
    bool reset_rank(const RhtRemoveEntry* own, int count) {
        std::lock_guard<std::mutex> g(write_mu_);
        writer_.begin();
        writer_.drain();
        settle(writer_);
        std::vector<RhtRemoveEntry> listed;
        if (count >= 0) {
            listed.assign(own, own + count);
            for (const auto& [key, h] : held_) listed.push_back({key, h.node_id, h.tree_node_id});
        }
        held_.clear();
        bool clean = count >= 0 ? remove_listed(listed.data(), (int)listed.size())
                                : scan_remove(std::to_string(my_rank_));
        writer_.take_lost();
        if (!clean) gave_up("reset");
        return clean;
    }

    // Deletes every key under the prefix, i.e. the routes of all ranks.
    bool clear() {
        std::lock_guard<std::mutex> g(write_mu_);
        writer_.begin();
        writer_.drain();
        settle(writer_);
        bool clean = scan_remove("");
        writer_.take_lost();
        if (!clean) gave_up("clear");
        return clean;
    }

    void dump(uint64_t key, std::vector<std::string>& lines) override {
        lines.clear();
        std::unique_ptr<Conn> c = acquire();
        c->begin();
        int m = c->route(key, Op::RHT_LOOKUP);
        if (m >= 0) {
            append_hgetall(*c, m, 0);
            c->send(Op::RHT_LOOKUP, true, [&](int, redisReply* r) {
                if (r->type != REDIS_REPLY_ARRAY) return;
                for (size_t j = 0; j + 1 < r->elements; j += 2) {
                    redisReply* v = r->element[j + 1];
                    char buf[96];
                    if (v->len == 8)
                        snprintf(buf, sizeof(buf), "r%s:t%u/%u", r->element[j]->str,
                                 get_u32(v->str), get_u32(v->str + 4));
                    else
                        snprintf(buf, sizeof(buf), "r%s:%zu bytes", r->element[j]->str,
                                 (size_t)v->len);
                    lines.emplace_back(buf);
                }
            });
        }
        c->take_lost();
        release(std::move(c));
    }

private:
    static constexpr size_t kMaxHeld = 200000;

    // The master to write key to, or -1 when it is down or unknown.
    int writable(Conn& w, uint64_t key, Op op) {
        int m = w.owner(key);
        if (m < 0) view_.mark_stale();
        return m >= 0 && !w.down(m) && w.usable(m, op) ? m : -1;
    }

    template <typename Entry, typename ToHeld>
    void write_batch(const Entry* e, int count, Op op, ToHeld to_held) {
        std::lock_guard<std::mutex> g(write_mu_);
        Conn& w = writer_;
        w.begin();
        w.expire(op);
        settle(w);
        replay(w);
        for (int i = 0; i < count; i++) {
            const Held h = to_held(e[i]);
            int m = writable(w, e[i].key, op);
            if (m < 0) {
                hold(w, e[i].key, h, op);
                continue;
            }
            if (!held_.empty()) held_.erase(e[i].key);
            append(w, m, e[i].key, h);
        }
        w.send(op, false, nullptr);
        settle(w);
    }

    static void append_hgetall(Conn& c, int m, int tag) {
        const char* argv[] = {"HGETALL", c.key().data()};
        const size_t lens[] = {7, c.key().size()};
        c.append(m, 2, argv, lens, tag);
    }

    // Appends the write to key, whose name owner() or writable() left in w.
    void append(Conn& w, int m, uint64_t key, const Held& h) {
        std::string field = std::to_string(h.node_id);
        const Cmd cmd{Op::RHT_WRITE, true, key, h};
        if (h.insert) {
            char val[8];
            put_u32(val, h.tree_node_id);
            put_u32(val + 4, h.num_blocks);
            const char* argv[] = {"HSET", w.key().data(), field.c_str(), val};
            const size_t lens[] = {4, w.key().size(), field.size(), sizeof(val)};
            w.append(m, 4, argv, lens, 0, cmd);
        } else {
            char tnid[4];
            put_u32(tnid, h.tree_node_id);
            const char* argv[] = {"EVAL", kRemoveScript, "1", w.key().data(), field.c_str(), tnid};
            const size_t lens[] = {4, std::strlen(kRemoveScript), 1, w.key().size(),
                                   field.size(), sizeof(tnid)};
            w.append(m, 6, argv, lens, 0, cmd);
        }
    }

    // Keeps the latest write per key; past kMaxHeld the write is lost.
    void hold(Conn& w, uint64_t key, const Held& h, Op op) {
        if (held_.size() >= kMaxHeld && !held_.count(key)) {
            w.lose(-1, op, 1);
            return;
        }
        held_[key] = h;
    }

    void count_lost(Conn& c) {
        for (const Lost& l : c.take_lost()) breaker_.skipped(l.m, l.op, l.n);
    }

    // Holds the writes that got no reply again, unless a newer write of the key
    // is held, and sends them with the next write.
    void settle(Conn& w) {
        for (const auto& [key, h] : w.take_unanswered()) {
            if (held_.count(key)) continue;
            hold(w, key, h, h.insert ? Op::RHT_WRITE : Op::RHT_REMOVE);
            replay_now_ = true;
        }
        count_lost(w);
    }

    // Sends the held writes whose master is up, once a master is back, the slot
    // map changed or a write got no reply. The tree decides whether each still
    // holds: an insert goes out only while its node is live, a remove only while
    // it is not, so the rank's processes agree in whatever order they send theirs.
    void replay(Conn& w) {
        if (held_.empty() || (!replay_now_ && view_.epoch() == replayed_)) return;
        replay_now_ = false;
        replayed_ = view_.epoch();
        bool any = false;
        for (auto it = held_.begin(); it != held_.end();) {
            const Held& h = it->second;
            int m = writable(w, it->first, h.insert ? Op::RHT_WRITE : Op::RHT_REMOVE);
            if (m < 0) {
                ++it;
                continue;
            }
            if (!cfg_.live || cfg_.live(it->first, h.tree_node_id) == h.insert) {
                append(w, m, it->first, h);
                any = true;
            }
            it = held_.erase(it);
        }
        if (any) w.send(Op::RHT_WRITE, false, nullptr);
    }

    static constexpr size_t kChunk = 16384;

    // Waits until no master that owns slots is down; false once the retries
    // run out, whatever keeps the ops from landing.
    bool wait_settled(Clock::time_point give_up) {
        while (Clock::now() < give_up) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            if (view_.settled()) return true;
        }
        return false;
    }

    void gave_up(const char* what) {
        std::string why;
        if (writer_.masters().empty()) {
            const std::string load = view_.load_error();
            why = "no slot map" + (load.empty() ? std::string() : ": " + load);
        } else if (!writer_.last_error().empty()) {
            why = "last error reply: " + writer_.last_error();
        } else {
            why = "masters down or slots moving";
        }
        fprintf(stderr, "%s: %s gave up after %d s and left routes in Redis (%s)\n", who_.c_str(),
                what, cfg_.retry_secs, why.c_str());
    }

    // Drops this rank's field from the listed keys, whatever node it names (the
    // rank's routes are all stale once its tree is reset), and retries those a
    // down master, a slot move or an error reply kept from landing.
    bool remove_listed(const RhtRemoveEntry* own, int count) {
        Conn& w = writer_;
        const auto give_up = Clock::now() + std::chrono::seconds(cfg_.retry_secs);
        std::vector<RhtRemoveEntry> todo(own, own + count);
        while (true) {
            w.begin();
            std::vector<RhtRemoveEntry> left;
            for (size_t b = 0; b < todo.size(); b += kChunk) {
                const size_t n = std::min(kChunk, todo.size() - b);
                std::vector<char> landed(n, 0);
                for (size_t i = 0; i < n; i++) {
                    const RhtRemoveEntry& e = todo[b + i];
                    int m = w.owner(e.key);
                    if (m < 0) view_.mark_stale();
                    if (m < 0 || w.down(m) || !w.usable(m, Op::RHT_REMOVE)) continue;
                    std::string field = std::to_string(e.node_id);
                    const char* argv[] = {"HDEL", w.key().data(), field.c_str()};
                    const size_t lens[] = {4, w.key().size(), field.size()};
                    w.append(m, 3, argv, lens, (int)i);
                }
                w.send(Op::RHT_REMOVE, true, [&](int i, redisReply*) { landed[i] = 1; });
                for (size_t i = 0; i < n; i++)
                    if (!landed[i]) left.push_back(todo[b + i]);
            }
            todo.swap(left);
            if (todo.empty() || !wait_settled(give_up)) break;
        }
        if (!todo.empty()) breaker_.skipped(-1, Op::RHT_REMOVE, todo.size());
        return todo.empty();
    }

    // Drops `field` from every key under the prefix, or the keys when it is
    // empty. A pass that a down master, an error reply or a slot move may have
    // left incomplete is repeated once the masters are up again.
    bool scan_remove(const std::string& field) {
        const auto give_up = Clock::now() + std::chrono::seconds(cfg_.retry_secs);
        while (true) {
            const uint64_t version = view_.version(), errors = writer_.errors();
            writer_.begin();
            bool complete = scan_pass(field);
            writer_.drain();
            if (complete && writer_.errors() == errors && view_.version() == version) return true;
            if (!wait_settled(give_up)) return false;
        }
    }

    // One pass: each round sends a SCAN to every master still scanning, then the
    // removals for the keys that came back, so the masters work at the same time.
    bool scan_pass(const std::string& field) {
        Conn& w = writer_;
        const std::string match = match_of(cfg_.key_prefix);
        const std::vector<int> masters = w.masters();
        if (masters.empty()) {
            view_.mark_stale();
            return false;
        }
        const size_t n = masters.size();
        std::vector<std::string> cursor(n, "0");
        std::vector<char> done(n, 0);
        bool complete = true;
        while (true) {
            int scanning = 0;
            for (size_t i = 0; i < n; i++) {
                if (done[i]) continue;
                if (w.down(masters[i]) || !w.usable(masters[i], Op::RHT_REMOVE)) {
                    done[i] = 1;
                    complete = false;
                    continue;
                }
                const char* argv[] = {"SCAN", cursor[i].c_str(), "MATCH", match.c_str(),
                                      "COUNT", "1000"};
                const size_t lens[] = {4, cursor[i].size(), 5, match.size(), 5, 4};
                w.append(masters[i], 6, argv, lens, (int)i);
                scanning++;
            }
            if (!scanning) return complete;
            std::vector<std::vector<std::string>> found(n);
            std::vector<char> scanned(n, 0);
            w.send(Op::RHT_REMOVE, true, [&](int i, redisReply* r) {
                if (r->type != REDIS_REPLY_ARRAY || r->elements != 2) return;
                cursor[i].assign(r->element[0]->str, r->element[0]->len);
                for (size_t j = 0; j < r->element[1]->elements; j++)
                    found[i].emplace_back(r->element[1]->element[j]->str,
                                          r->element[1]->element[j]->len);
                scanned[i] = 1;
            });
            for (size_t i = 0; i < n; i++) {
                if (done[i]) continue;
                if (!scanned[i]) complete = false;
                if (!scanned[i] || cursor[i] == "0") done[i] = 1;
                for (const std::string& k : found[i]) {
                    const char* a[] = {field.empty() ? "UNLINK" : "HDEL", k.c_str(), field.c_str()};
                    const size_t l[] = {field.empty() ? 6u : 4u, k.size(), field.size()};
                    w.append(masters[i], field.empty() ? 2 : 3, a, l, 0);
                }
            }
            w.send(Op::RHT_REMOVE, false, nullptr);
        }
    }

    void lost(const std::vector<int>& slots) {
        std::lock_guard<std::mutex> g(lost_mu_);
        for (int s : slots) lost_[s] = 1;
        lost_any_ = true;
        lost_cv_.notify_one();
    }

    // Waits a second after a restart so that the restarts close to it go in one pass.
    void republish_loop() {
        std::unique_lock<std::mutex> lk(lost_mu_);
        while (true) {
            lost_cv_.wait(lk, [&] { return stop_ || lost_any_; });
            if (lost_cv_.wait_for(lk, std::chrono::seconds(1), [&] { return stop_.load(); }))
                return;
            std::vector<char> slots(16384, 0);
            slots.swap(lost_);
            lost_any_ = false;
            lk.unlock();
            republish(slots);
            lk.lock();
        }
    }

    void republish(const std::vector<char>& slots) {
        const auto t0 = Clock::now();
        std::string key = cfg_.key_prefix + std::string(16, '0');
        std::vector<RhtInsertEntry> todo;
        for (const RhtInsertEntry& e : cfg_.routes()) {
            put_hex16(&key[key.size() - 16], e.key);
            if (slots[key_slot(key.data(), key.size())]) todo.push_back(e);
        }
        size_t sent = 0;
        for (size_t b = 0; b < todo.size() && !stop_; b += kChunk) {
            std::vector<RhtInsertEntry> chunk;
            for (size_t i = b; i < std::min(b + kChunk, todo.size()); i++)
                if (!cfg_.live || cfg_.live(todo[i].key, todo[i].tree_node_id))
                    chunk.push_back(todo[i]);
            insert_batch(chunk.data(), (int)chunk.size());
            flush();
            sent += chunk.size();
        }
        fprintf(stderr, "%s: sent %zu routes again in %.1f s\n", who_.c_str(), sent,
                secs_since(t0));
    }

    std::unique_ptr<Conn> acquire() {
        {
            std::lock_guard<std::mutex> g(pool_mu_);
            if (!idle_.empty()) {
                std::unique_ptr<Conn> c = std::move(idle_.back());
                idle_.pop_back();
                return c;
            }
        }
        return std::make_unique<Conn>(view_, cfg_, true);
    }

    void release(std::unique_ptr<Conn> c) {
        std::lock_guard<std::mutex> g(pool_mu_);
        idle_.push_back(std::move(c));
    }

    const RedisRhtConfig cfg_;
    const int my_rank_;
    const std::string who_;
    PeerBreaker breaker_;
    std::mutex lost_mu_;   // before view_: its thread calls lost() until view_ is gone
    std::condition_variable lost_cv_;
    std::vector<char> lost_ = std::vector<char>(16384, 0);   // slots to send again
    bool lost_any_ = false;
    std::atomic<bool> stop_{false};
    ClusterView view_;
    std::mutex write_mu_;
    Conn writer_;
    std::unordered_map<uint64_t, Held> held_;   // under write_mu_
    uint64_t replayed_ = 0;
    bool replay_now_ = false;
    std::mutex pool_mu_;
    std::vector<std::unique_ptr<Conn>> idle_;
    std::thread republisher_;
};

// The settings the RHT relies on; CONFIG may be disabled, then none is checked.
void warn_config(redisContext* c, const Endpoint& ep) {
    auto get = [&](const char* name) {
        std::string v;
        redisReply* r = (redisReply*)redisCommand(c, "CONFIG GET %s", name);
        if (r && r->type == REDIS_REPLY_ARRAY && r->elements == 2 &&
            r->element[1]->type == REDIS_REPLY_STRING)
            v.assign(r->element[1]->str, r->element[1]->len);
        if (r) freeReplyObject(r);
        return v;
    };
    std::string policy = get("maxmemory-policy");
    if (!policy.empty() && policy.rfind("allkeys", 0) != 0)
        fprintf(stderr, "[Redis RHT] %s: maxmemory-policy %s; stale routes are evicted "
                "only under allkeys-*\n", ep.str().c_str(), policy.c_str());
    if (get("cluster-require-full-coverage") == "yes")
        fprintf(stderr, "[Redis RHT] %s: cluster-require-full-coverage yes; one failed "
                "master stops every lookup\n", ep.str().c_str());
    if (get("replica-serve-stale-data") == "no")
        fprintf(stderr, "[Redis RHT] %s: replica-serve-stale-data no; replicas refuse lookups "
                "while their master is down\n", ep.str().c_str());
}

} // namespace

std::unique_ptr<RhtBackend> make_redis_rht(const RedisRhtConfig& cfg, int my_rank,
                                           PeerFaultCounters* faults) {
    if (parse_seeds(cfg.seeds).empty())
        throw std::runtime_error("Redis RHT: no host:port in '" + cfg.seeds + "'");
    if (cfg.key_prefix.find_first_of("{}") != std::string::npos)
        throw std::runtime_error("Redis RHT: key prefix '" + cfg.key_prefix +
                                 "' must not contain { or }");
    if (cfg.timeout_ms <= 0) throw std::runtime_error("Redis RHT: timeout_ms must be > 0");
    return std::make_unique<RedisRht>(cfg, my_rank, faults);
}

bool redis_rht_clear(const RedisRhtConfig& cfg) {
    if (parse_seeds(cfg.seeds).empty() || cfg.timeout_ms <= 0) return false;
    return RedisRht(cfg, -1, nullptr).clear();
}

bool redis_rht_drop_rank(const RedisRhtConfig& cfg, int rank) {
    if (parse_seeds(cfg.seeds).empty() || cfg.timeout_ms <= 0) return false;
    return RedisRht(cfg, rank, nullptr).reset_rank(nullptr, -1);
}

std::string redis_rht_check(const RedisRhtConfig& cfg) {
    std::vector<Endpoint> seeds = parse_seeds(cfg.seeds);
    if (seeds.empty()) return "no host:port in '" + cfg.seeds + "'";
    SigpipeBlock pipe;
    std::string why;
    for (const Endpoint& ep : seeds) {
        std::string err;
        redisContext* c = open_conn(ep, std::max(cfg.timeout_ms, 1000), false, err);
        if (!c) {
            why += ep.str() + ": " + err + "; ";
            continue;
        }
        redisReply* r = (redisReply*)redisCommand(c, "CLUSTER INFO");
        bool ok = r && r->type == REDIS_REPLY_STRING && std::strstr(r->str, "cluster_state:ok");
        if (!ok) why += ep.str() + ": " + reply_error(r, "cluster_state is not ok") + "; ";
        if (r) freeReplyObject(r);
        if (ok) warn_config(c, ep);
        redisFree(c);
        if (ok) return "";
    }
    return why;
}

} // namespace radixshmem

