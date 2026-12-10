// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// test_lease_restore — a process cut off from etcd for longer than its lease TTL gets its
// lease back: an owned lease is granted again under the same id with the keys the process
// put on it (unless one was taken meanwhile or its guard changed); a shared lease that other
// holders kept alive is renewed again.
//
// The holder is this binary re-executed as a child (the Go wrapper deadlocks in a bare-forked
// child), talking to etcd through a TCP proxy that the parent can blackhole. SKIPs (exit 77)
// when no etcd binary is on the box.

#include "data_test_utils.h"
#include "etcd_test_harness.hpp"

#include "etcd_client.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <thread>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

using namespace radixshmem;

static constexpr int kTtl = 3;

// Forwards 127.0.0.1:port() to the etcd client port; while blackholed it holds the bytes, so
// the holder's connection stays open but gets no answers.
class Proxy {
public:
    explicit Proxy(uint16_t target) : target_(target) {
        lfd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        ::inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
        assert(::bind(lfd_, (sockaddr*)&a, sizeof(a)) == 0 && ::listen(lfd_, 16) == 0);
        socklen_t len = sizeof(a);
        ::getsockname(lfd_, (sockaddr*)&a, &len);
        port_ = ntohs(a.sin_port);
        std::thread([this] { accept_loop(); }).detach();
    }
    uint16_t port() const { return port_; }
    void blackhole(bool on) { hole_ = on; }

private:
    void accept_loop() {
        while (true) {
            int c = ::accept(lfd_, nullptr, nullptr);
            if (c < 0) continue;
            int s = ::socket(AF_INET, SOCK_STREAM, 0);
            sockaddr_in a{};
            a.sin_family = AF_INET;
            a.sin_port = htons(target_);
            ::inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
            if (::connect(s, (sockaddr*)&a, sizeof(a)) != 0) { ::close(c); ::close(s); continue; }
            std::thread([this, c, s] { pump(c, s); }).detach();
            std::thread([this, c, s] { pump(s, c); }).detach();
        }
    }
    void pump(int in, int out) {
        char buf[65536];
        while (true) {
            if (hole_) { std::this_thread::sleep_for(std::chrono::milliseconds(20)); continue; }
            pollfd p{in, POLLIN, 0};
            if (::poll(&p, 1, 50) <= 0) continue;
            if (hole_) continue;
            ssize_t n = ::read(in, buf, sizeof(buf));
            if (n <= 0) break;
            for (ssize_t off = 0; off < n;) {
                ssize_t w = ::write(out, buf + off, n - off);
                if (w <= 0) return;
                off += w;
            }
        }
        ::shutdown(in, SHUT_RDWR);
        ::shutdown(out, SHUT_RDWR);
    }

    uint16_t target_, port_ = 0;
    int lfd_ = -1;
    std::atomic<bool> hole_{false};
};

// The child: owned <ttl> lease with <prefix>/a and <prefix>/b on it and guard <prefix>/slot =
// "me", or (mode "shared") renewal of the parent's lease <id>. Prints the lease id, then waits.
static int child_main(int argc, char** argv) {
    const std::string ep = std::string("127.0.0.1:") + argv[2], mode = argv[3], prefix = argv[4];
    etcd::Client c;
    c.init(ep);
    int64_t lease;
    if (mode == "owned") {
        lease = c.grant_lease(kTtl);
        c.put(prefix + "/a", "A", lease);
        c.put(prefix + "/b", "B", lease);
        c.keep_alive_owned(lease, prefix + "/slot", "me");
    } else {
        lease = std::strtoll(argv[5], nullptr, 10);
        c.keep_alive(lease);
    }
    printf("%lld\n", (long long)lease);
    fflush(stdout);
    while (true) pause();
}

struct Child {
    pid_t pid = -1;
    int64_t lease = 0;
    ~Child() {
        if (pid > 0) { ::kill(pid, SIGKILL); ::waitpid(pid, nullptr, 0); }
    }
};

static void spawn(Child& ch, uint16_t proxy_port, const std::string& mode, const std::string& prefix,
                  int64_t lease = 0) {
    int fds[2];
    assert(::pipe(fds) == 0);
    const std::string port = std::to_string(proxy_port), id = std::to_string(lease);
    ch.pid = ::fork();
    if (ch.pid == 0) {
        ::prctl(PR_SET_PDEATHSIG, SIGKILL);   // a failed assert in the parent takes it along
        ::dup2(fds[1], 1);
        ::execl("/proc/self/exe", "test_lease_restore", "--child", port.c_str(), mode.c_str(),
                prefix.c_str(), id.c_str(), (char*)nullptr);
        _exit(127);
    }
    ::close(fds[1]);
    FILE* f = ::fdopen(fds[0], "r");
    long long v = 0;
    assert(fscanf(f, "%lld", &v) == 1);
    fclose(f);
    ch.lease = v;
}

static bool wait_for(int secs, const std::function<bool()>& ok) {
    auto end = std::chrono::steady_clock::now() + std::chrono::seconds(secs);
    while (std::chrono::steady_clock::now() < end) {
        if (ok()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return ok();
}

static bool has(etcd::Client& c, const std::string& k, std::string* v = nullptr, int64_t* lease = nullptr) {
    std::string val;
    int64_t l = 0;
    bool found = c.get_with_lease(k, val, l);
    if (v) *v = val;
    if (lease) *lease = l;
    return found;
}

// Cut the child off until its lease expired (its keys are gone), run `meanwhile`, reconnect.
static void cut_off(Proxy& px, etcd::Client& c, const std::string& key,
                    const std::function<void()>& meanwhile = [] {}) {
    px.blackhole(true);
    assert(wait_for(4 * kTtl, [&] { return !has(c, key); }));
    meanwhile();
    px.blackhole(false);
}

static void test_owned_restored(Proxy& px, etcd::Client& c, const std::string& p) {
    TEST_BEGIN("owned lease: expired while cut off, granted again with its keys and id");
    c.put(p + "/slot", "me", 0);
    Child ch;
    spawn(ch, px.port(), "owned", p);
    assert(has(c, p + "/a") && has(c, p + "/b"));
    cut_off(px, c, p + "/a");
    std::string v;
    int64_t lease = 0;
    assert(wait_for(4 * kTtl, [&] { return has(c, p + "/a", &v, &lease); }));
    assert(v == "A" && lease == ch.lease);
    assert(has(c, p + "/b", &v, &lease) && v == "B" && lease == ch.lease);
    // Renewed again: the keys outlive several TTLs.
    std::this_thread::sleep_for(std::chrono::seconds(2 * kTtl));
    assert(has(c, p + "/a") && has(c, p + "/b"));
    TEST_PASS();
}

static void test_owned_taken(Proxy& px, etcd::Client& c, const std::string& p) {
    TEST_BEGIN("owned lease: a key taken meanwhile → nothing is put back");
    c.put(p + "/slot", "me", 0);
    Child ch;
    spawn(ch, px.port(), "owned", p);
    cut_off(px, c, p + "/a", [&] { c.put(p + "/a", "other", 0); });
    std::this_thread::sleep_for(std::chrono::seconds(2 * kTtl));
    std::string v;
    assert(has(c, p + "/a", &v) && v == "other" && !has(c, p + "/b"));
    TEST_PASS();
}

static void test_owned_guard(Proxy& px, etcd::Client& c, const std::string& p) {
    TEST_BEGIN("owned lease: the guard key changed meanwhile → nothing is put back");
    c.put(p + "/slot", "me", 0);
    Child ch;
    spawn(ch, px.port(), "owned", p);
    cut_off(px, c, p + "/a", [&] { c.put(p + "/slot", "someone-else", 0); });
    std::this_thread::sleep_for(std::chrono::seconds(2 * kTtl));
    assert(!has(c, p + "/a") && !has(c, p + "/b"));
    TEST_PASS();
}

static void test_shared_renewed(Proxy& px, etcd::Client& c, const std::string& p) {
    TEST_BEGIN("shared lease: renewed again after the gap while another holder kept it");
    const int64_t lease = c.grant_lease(kTtl);
    c.keep_alive(lease);
    c.put(p + "/k", "K", lease);
    Child ch;
    spawn(ch, px.port(), "shared", p, lease);
    px.blackhole(true);
    std::this_thread::sleep_for(std::chrono::seconds(2 * kTtl));   // the child's renewal ends
    px.blackhole(false);
    std::this_thread::sleep_for(std::chrono::seconds(kTtl));       // it renews again
    c.keep_alive_stop(lease);   // from now on only the child renews it
    std::this_thread::sleep_for(std::chrono::seconds(3 * kTtl));
    assert(has(c, p + "/k"));
    TEST_PASS();
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--child") return child_main(argc, argv);
    setvbuf(stdout, nullptr, _IONBF, 0);
    radixshmem_test::EtcdHarness h;
    if (!h.usable()) {
        printf("SKIP: no etcd binary\n");
        return radixshmem_test::kSkipExitCode;
    }
    const std::string reg = h.registry();
    const uint16_t etcd_port = (uint16_t)std::atoi(reg.substr(reg.rfind(':') + 1).c_str());
    Proxy px(etcd_port);
    etcd::Client c;
    c.init("127.0.0.1:" + std::to_string(etcd_port));
    const std::string base = "radix/" + h.cluster_id();
    test_owned_restored(px, c, base + "/restored");
    test_owned_taken(px, c, base + "/taken");
    test_owned_guard(px, c, base + "/guard");
    test_shared_renewed(px, c, base + "/shared");
    printf("all lease restore tests passed\n");
    return 0;
}
