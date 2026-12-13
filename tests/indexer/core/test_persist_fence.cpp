// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "fence.hpp"
#include "radix_server.h"
#include "radix_tree.h"

#include <cassert>
#include <csignal>
#include <cstdio>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>

using namespace radixshmem;
using persist::WriterLock;

static void blocked(const std::string& name) {
    try {
        WriterLock lock(name, 0);
        assert(false);
    } catch (const std::runtime_error& e) {
        assert(std::string(e.what()).find("/dev/shm" + name + ".lock") != std::string::npos);
    }
}

static void killed(pid_t pid) {
    assert(pid > 0 && kill(pid, SIGKILL) == 0);
    int status;
    assert(waitpid(pid, &status, 0) == pid && WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL);
}

// Parent and child share one open file description. Dropping the parent's
// reference must not release the child's lock. Exec, on the other hand, must.
static void inheritance(const std::string& name) {
    int gate[2];
    assert(pipe(gate) == 0);
    pid_t child;
    {
        WriterLock lock(name);
        child = fork();
        assert(child >= 0);
        if (child == 0) {
            char ch;
            assert(read(gate[0], &ch, 1) == 1);
            execl("/proc/self/exe", "test_persist_fence", name.c_str(), nullptr);
            _exit(127);
        }
    }
    blocked(name);
    assert(write(gate[1], "x", 1) == 1);
    int status;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    close(gate[0]);
    close(gate[1]);
}

static void mappings(const RadixServerConfig& cfg) {
    const auto& name = cfg.name;
    auto owner = RadixShmemTree::create(name, cfg.shm, false);
    try {
        RadixShmemTree::attach(name, "");
        assert(false);
    } catch (const std::runtime_error&) {}
    WriterLock(name, 0);  // failed attach left no lock
    owner.make_attachable();
    auto a = RadixShmemTree::attach(name, "");
    auto b = std::move(a);
    a.detach();
    blocked(name);
    a = std::move(b);
    b.detach();
    blocked(name);
    a.detach();
    WriterLock(name, 0);
    owner.destroy();
}

// A client stuck on the dead server's non-robust tree lock cannot detach.
static void dead_writer(const RadixServerConfig& cfg) {
    int ready[2];
    assert(pipe(ready) == 0);
    pid_t server = fork();
    assert(server >= 0);
    if (server == 0) {
        RadixServer s(cfg);
        assert(s.bootstrap());
        s.tree().write_lock();
        assert(write(ready[1], "s", 1) == 1);
        pause();
        _exit(2);
    }
    char ch;
    assert(read(ready[0], &ch, 1) == 1 && ch == 's');
    pid_t client = fork();
    assert(client >= 0);
    if (client == 0) {
        auto tree = RadixShmemTree::attach(cfg.name, "");
        assert(write(ready[1], "c", 1) == 1);
        tree.read_lock();
        _exit(3);
    }
    assert(read(ready[0], &ch, 1) == 1 && ch == 'c');
    killed(server);
    close(ready[0]);
    close(ready[1]);
    RadixServer retry(cfg);
    for (int i = 0; i < 2; ++i) {
        try {
            retry.bootstrap();
            assert(false);
        } catch (const std::runtime_error& e) {
            assert(std::string(e.what()).find("/dev/shm" + cfg.name + ".lock") != std::string::npos);
        }
    }
    killed(client);
    assert(retry.bootstrap());
}

int main(int argc, char** argv) {
    if (argc == 2) {
        WriterLock after_exec(argv[1], 0);
        return 0;
    }
    alarm(20);
    char dir[] = "/tmp/radix_fence_XXXXXX";
    assert(mkdtemp(dir));
    RadixServerConfig cfg;
    cfg.name = "/test_persist_fence_" + std::to_string(getpid());
    cfg.shm.hugepage_path = "";
    cfg.shm.max_nodes = 128;
    cfg.shm.max_blocks = 64;
    cfg.shm.background_evict_ratio = 0;
    cfg.persist.dir = dir;
    cfg.persist.stem = "fence";
    cfg.persist.geometry = "{}";
    cfg.persist_fence_wait_s = 0.02;
    inheritance(cfg.name);
    mappings(cfg);
    dead_writer(cfg);
    unlink(("/dev/shm" + cfg.name + ".lock").c_str());
    unlink((std::string(dir) + "/fence.ckpt").c_str());
    assert(rmdir(dir) == 0);
    puts("PASS: fork/exec, mapping lifetime, SIGKILL with held tree lock and retry");
}
