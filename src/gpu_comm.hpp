#pragma once

// GPU messages between processes, bypassing Charm++'s CkDeviceBuffer host staging (a
// cudaMallocHost, a blocking stream sync and a cudaFreeHost per message).
// - Same host: CUDA IPC. Each process carves send blocks out of a few cudaMalloc slabs whose
//   IPC handles travel with the messages; the receiver maps a peer slab once and copies
//   device to device. Used only for pairs that passed the startup probe (gpu_comm.cpp).
// - Other hosts on Reconverse builds, 1 MB to 256 MB: GPU-direct RDMA between CkDeviceMalloc
//   blocks (receive_net, gpu_net_* below).
// - Other hosts otherwise, failed pairs, or CNUM_GPU_IPC=0: staged through pooled pinned host
//   buffers. The receiver fetches the sender's pinned block straight into a pinned block of
//   its own (receive_pinned, Charm++ zero-copy get), so no host memcpy runs on either side
//   where the transfer reads remote memory (staged_zc); elsewhere the block goes as a plain
//   message.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

#include "hapi.h"
#include <cuda_runtime.h>
#include <sys/resource.h>
#include <unistd.h>

/// Integer environment variable clamped to [lo, hi], or `def` when unset.
inline int64_t gpu_comm_env(const char* name, int64_t def, int64_t lo, int64_t hi) {
    const char* v = std::getenv(name);
    return v ? std::min(std::max<int64_t>(std::atoll(v), lo), hi) : def;
}

/// CNUM_STAGE_STATS=1: PE-thread host time of the staged path, printed at most four times a second
/// while staged messages flow. Kinds: send (from the stream callback to the return of the send
/// call), recv (the receiving entries, up to the queued host-to-device copy), pinalloc (new
/// pinned blocks). `zc` counts the bytes that went zero-copy; `sys` is the process's kernel
/// time, which holds the cross-memory-attach copy of same-host zero-copy receives.
struct StageStat {
    enum Kind { kSend = 0, kRecv = 1, kPinAlloc = 2 };
    int kind;
    int64_t bytes;
    double t0;
    static bool on() {
        static const bool b = std::getenv("CNUM_STAGE_STATS") != nullptr;
        return b;
    }
    static double now() {
        timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return ts.tv_sec + 1e-9 * ts.tv_nsec;
    }
    static int64_t& zc_bytes(int kind) {
        static thread_local int64_t v[2];
        return v[kind];
    }
    StageStat(Kind k, int64_t b, bool zc = false) : kind(k), bytes(b), t0(on() ? now() : 0) {
        if (on() && zc)
            zc_bytes(k) += b;
    }
    ~StageStat() {
        if (!on())
            return;
        static thread_local double secs[3], last;
        static thread_local int64_t total[3], count[3];
        double t = now();
        secs[kind] += t - t0;
        total[kind] += bytes;
        count[kind] += bytes > 0;
        if (kind == kPinAlloc || t - last < 0.25)
            return;
        last = t;
        rusage ru;
        getrusage(RUSAGE_SELF, &ru);
        printf("stagestat pid=%d t=%.3f send n=%lld bytes=%lld zc=%lld s=%.4f recv n=%lld bytes=%lld "
               "zc=%lld s=%.4f pinalloc n=%lld bytes=%lld s=%.4f sys=%.3f\n",
               (int)getpid(), t, (long long)count[0], (long long)total[0], (long long)zc_bytes(0),
               secs[0], (long long)count[1], (long long)total[1], (long long)zc_bytes(1), secs[1],
               (long long)count[2], (long long)total[2], secs[2],
               ru.ru_stime.tv_sec + 1e-6 * ru.ru_stime.tv_usec);
        fflush(stdout);
    }
};

struct GpuIpcArena {
    static constexpr int kMinClass = 12, kSlabClass = 28; // 4 KB blocks .. 256 MB slabs
    struct Slab {
        char* base;
        int64_t used;
        cudaIpcMemHandle_t handle;
    };
    std::vector<Slab> slabs;
    std::set<std::pair<int, int64_t>> free_lists[kSlabClass + 1]; // (slab, offset)
    std::unordered_map<void*, std::pair<int, int>> live;              // block -> (slab, class)
    std::unordered_map<void*, int> owner;                             // block -> sending PE
    std::unordered_map<int, int> in_flight;                           // PE -> live blocks
    struct Waiter {
        int pe;
        int64_t bytes;
        const void* part;                         // sending partition
        std::function<void(void*, int, int64_t)> go;
        std::function<void()> cancel;             // the partition is going away
    };
    std::deque<Waiter> waiters; // sends waiting for a block (gpu_ipc_wait)
    std::map<std::pair<int, int>, char*> peers; // (node, slab) -> mapped peer slab
    std::vector<char> peer_ok;                  // by process: receives our IPC blocks
    std::atomic<bool> probed{false};
    int64_t limit = 0;
    int enabled = -1;
    bool slab_failed = false, warned = false, closed = false;
    std::mutex mu;
};

inline GpuIpcArena& gpu_ipc_arena() {
    static GpuIpcArena arena;
    return arena;
}

/// On unless CNUM_GPU_IPC=0; CNUM_GPU_IPC_MB bounds the slabs (default 1024).
inline bool gpu_ipc_enabled() {
    auto& a = gpu_ipc_arena();
    std::lock_guard<std::mutex> lock(a.mu);
    if (a.enabled < 0) {
        a.enabled = gpu_comm_env("CNUM_GPU_IPC", 1, 0, 1) != 0;
        a.limit = gpu_comm_env("CNUM_GPU_IPC_MB", 1024, 0, 1 << 20) << 20;
    }
    return a.enabled;
}

/// `pe` (in another process) passed the startup probe: it can map our slabs.
inline bool gpu_ipc_peer(int pe) {
    auto& a = gpu_ipc_arena();
    return a.probed.load(std::memory_order_acquire) && a.peer_ok[CmiNodeOf(pe)] &&
           gpu_ipc_enabled() && !a.closed;
}

inline void gpu_ipc_warn(GpuIpcArena& a, const char* why) {
    if (!a.warned) {
        a.warned = true;
        CkPrintf("[%d] gpu ipc: %s; such messages are staged through host memory\n", CkMyPe(),
                 why);
    }
}

/// Free block `cls` at `offset`, merged with its free buddies: freed blocks otherwise stay split
/// and the arena fills up with pieces too small for later messages.
inline void gpu_ipc_release(GpuIpcArena& a, int slab, int64_t offset, int cls) {
    for (; cls < GpuIpcArena::kSlabClass; ++cls) {
        auto it = a.free_lists[cls].find({slab, offset ^ (int64_t(1) << cls)});
        if (it == a.free_lists[cls].end())
            break;
        a.free_lists[cls].erase(it);
        offset &= ~(int64_t(1) << cls);
    }
    a.free_lists[cls].insert({slab, offset});
}

/// gpu_ipc_alloc with a.mu held; `quiet`: no warning when the arena is full.
inline void* gpu_ipc_alloc_locked(GpuIpcArena& a, int64_t bytes, int& slab, int64_t& offset,
                                  bool quiet, bool held = false) {
    int cls = GpuIpcArena::kMinClass;
    while (cls <= GpuIpcArena::kSlabClass && (int64_t(1) << cls) < bytes)
        ++cls;
    if (a.closed || a.limit == 0)
        return nullptr;
    if (cls > GpuIpcArena::kSlabClass) {
        gpu_ipc_warn(a, "a message is larger than a 256 MB slab");
        return nullptr;
    }
    const int64_t sz = int64_t(1) << cls, slab_bytes = int64_t(1) << GpuIpcArena::kSlabClass;
    int k = cls;
    while (k <= GpuIpcArena::kSlabClass && a.free_lists[k].empty())
        ++k;
    if (k <= GpuIpcArena::kSlabClass) {
        // free block, split down to this class
        std::tie(slab, offset) = *a.free_lists[k].begin();
        a.free_lists[k].erase(a.free_lists[k].begin());
        for (int j = k - 1; j >= cls; --j)
            a.free_lists[j].insert({slab, offset + (int64_t(1) << j)});
    } else {
        // bump allocation; blocks are aligned to their size, the gap goes to smaller classes
        slab = -1;
        for (int s = 0; s < (int)a.slabs.size() && slab < 0; ++s) {
            int64_t off = (a.slabs[s].used + sz - 1) & ~(sz - 1);
            if (off + sz <= slab_bytes) {
                slab = s;
                offset = off;
            }
        }
        if (slab < 0) {
            if (a.slab_failed || int64_t(a.slabs.size() + 1) * slab_bytes > a.limit) {
                if (!quiet)
                    gpu_ipc_warn(a, "the IPC slabs are full (CNUM_GPU_IPC_MB)");
                return nullptr;
            }
            GpuIpcArena::Slab s;
            if (cudaMalloc(&s.base, slab_bytes) != cudaSuccess) {
                cudaGetLastError();
                a.slab_failed = true;
                gpu_ipc_warn(a, "cannot allocate another IPC slab");
                return nullptr;
            }
            if (cudaIpcGetMemHandle(&s.handle, s.base) != cudaSuccess) {
                cudaGetLastError();
                cudaFree(s.base);
                a.slab_failed = true;
                gpu_ipc_warn(a, "cannot export an IPC slab");
                return nullptr;
            }
            s.used = 0;
            a.slabs.push_back(s);
            slab = (int)a.slabs.size() - 1;
            offset = 0;
        }
        for (int64_t u = a.slabs[slab].used; u < offset;) {
            int j = GpuIpcArena::kMinClass;
            while (j < cls && u % (int64_t(2) << j) == 0 && u + (int64_t(2) << j) <= offset)
                ++j;
            gpu_ipc_release(a, slab, u, j);
            u += int64_t(1) << j;
        }
        a.slabs[slab].used = offset + sz;
    }
    void* p = a.slabs[slab].base + offset;
    a.live[p] = {slab, cls};
    if (!held) {
        a.owner[p] = CkMyPe();
        ++a.in_flight[CkMyPe()];
    }
    return p;
}

inline bool gpu_ipc_has_waiters_locked(GpuIpcArena& a, int pe) {
    return std::any_of(a.waiters.begin(), a.waiters.end(),
                       [pe](const GpuIpcArena::Waiter& w) { return w.pe == pe; });
}

/// Block of at least `bytes` in an exported slab, or nullptr (too large, arena full, or this
/// PE has sends waiting: they go first). `quiet`: no warning when the arena is full (the
/// caller may wait, gpu_ipc_wait). `held`: a receiver keeps the block until its kernels have
/// read it, so it is not counted in flight and waiting sends never wait for it.
inline void* gpu_ipc_alloc(int64_t bytes, int& slab, int64_t& offset, bool quiet = false,
                           bool held = false) {
    auto& a = gpu_ipc_arena();
    std::lock_guard<std::mutex> lock(a.mu);
    if (gpu_ipc_has_waiters_locked(a, CkMyPe()))
        return nullptr;
    return gpu_ipc_alloc_locked(a, bytes, slab, offset, quiet, held);
}

inline void gpu_ipc_release_locked(GpuIpcArena& a, void* ptr) {
    auto it = a.owner.find(ptr);
    if (it != a.owner.end()) {
        --a.in_flight[it->second];
        a.owner.erase(it);
    }
}

/// The arena is full: queue `go(block, slab, offset)` to run once this PE frees a block
/// (gpu_ipc_retry), or go(nullptr, ...) once it has none in flight and the send still does
/// not fit; `cancel` runs instead if partition `part` goes away first. False (send it
/// another way) unless this PE has blocks in flight and the message fits a slab.
/// Only the waiter's own PE retries it: it has blocks in flight, whose frees on that PE
/// retry it, so frees on sibling PEs (SMP) need not wake it.
inline bool gpu_ipc_wait(int64_t bytes, const void* part,
                         std::function<void(void*, int, int64_t)> go,
                         std::function<void()> cancel) {
    auto& a = gpu_ipc_arena();
    std::lock_guard<std::mutex> lock(a.mu);
    if (a.closed || a.limit == 0 || bytes > (int64_t(1) << GpuIpcArena::kSlabClass))
        return false;
    if (a.in_flight[CkMyPe()] == 0) {
        gpu_ipc_warn(a, "the IPC slabs are full (CNUM_GPU_IPC_MB)");
        return false;
    }
    a.waiters.push_back({CkMyPe(), bytes, part, std::move(go), std::move(cancel)});
    return true;
}

/// Drop the waiting sends of partition `part` (its destructor).
inline void gpu_ipc_cancel(const void* part) {
    auto& a = gpu_ipc_arena();
    std::vector<std::function<void()>> cancels;
    {
        std::lock_guard<std::mutex> lock(a.mu);
        for (auto it = a.waiters.begin(); it != a.waiters.end();)
            if (it->part == part) {
                cancels.push_back(std::move(it->cancel));
                it = a.waiters.erase(it);
            } else {
                ++it;
            }
    }
    for (auto& c : cancels)
        c();
}

/// Start this PE's waiting sends, in order, while blocks are available. A send that does not
/// fit once this PE has nothing in flight (the rest of the arena is held by sibling PEs, or
/// CNUM_GPU_IPC_MB is below the message) goes another way.
inline void gpu_ipc_retry() {
    auto& a = gpu_ipc_arena();
    while (true) {
        std::function<void(void*, int, int64_t)> go;
        void* p;
        int slab;
        int64_t offset;
        {
            std::lock_guard<std::mutex> lock(a.mu);
            auto it = std::find_if(a.waiters.begin(), a.waiters.end(),
                                   [](const GpuIpcArena::Waiter& w) { return w.pe == CkMyPe(); });
            if (it == a.waiters.end() || a.closed)
                return;
            p = gpu_ipc_alloc_locked(a, it->bytes, slab, offset, true);
            if (!p && a.in_flight[CkMyPe()] > 0)
                return;
            if (!p)
                gpu_ipc_warn(a, "the IPC slabs are full (CNUM_GPU_IPC_MB)");
            go = std::move(it->go);
            a.waiters.erase(it);
        }
        go(p, slab, offset);
    }
}

/// Return a block to the arena and start this PE's waiting sends; false if `ptr` is not an
/// arena block. Do not call it under a lock that a waiting send's start takes.
inline bool gpu_ipc_free(void* ptr) {
    auto& a = gpu_ipc_arena();
    {
        std::lock_guard<std::mutex> lock(a.mu);
        auto it = a.live.find(ptr);
        if (it == a.live.end())
            return false;
        gpu_ipc_release_locked(a, ptr);
        if (a.closed)
            return true;
        auto [s, cls] = it->second;
        gpu_ipc_release(a, s, static_cast<char*>(ptr) - a.slabs[s].base, cls);
        a.live.erase(it);
    }
    gpu_ipc_retry();
    return true;
}

/// Drop an arena block without reusing it (a receiver may still be reading it); this PE's
/// waiting sends may now have to go another way (gpu_ipc_retry).
inline bool gpu_ipc_forget(void* ptr) {
    auto& a = gpu_ipc_arena();
    bool found;
    {
        std::lock_guard<std::mutex> lock(a.mu);
        gpu_ipc_release_locked(a, ptr);
        found = a.closed ? a.live.count(ptr) > 0 : a.live.erase(ptr) > 0;
    }
    if (found)
        gpu_ipc_retry();
    return found;
}

inline cudaIpcMemHandle_t gpu_ipc_handle(int slab) {
    auto& a = gpu_ipc_arena();
    std::lock_guard<std::mutex> lock(a.mu);
    cudaIpcMemHandle_t h{};
    if (slab >= 0 && slab < (int)a.slabs.size())
        h = a.slabs[slab].handle;
    return h;
}

/// Device pointer to slab `slab` of process `node`, mapped on first use; nullptr after
/// gpu_comm_shutdown.
inline char* gpu_ipc_peer_slab(int node, int slab, const char* handle) {
    auto& a = gpu_ipc_arena();
    std::lock_guard<std::mutex> lock(a.mu);
    char*& p = a.peers[{node, slab}];
    if (!p && !a.closed) {
        cudaIpcMemHandle_t h;
        std::memcpy(&h, handle, sizeof(h));
        void* q = nullptr;
        cudaError_t err = cudaIpcOpenMemHandle(&q, h, cudaIpcMemLazyEnablePeerAccess);
        if (err != cudaSuccess)
            CkAbort("CUDA IPC: cannot map IPC slab %d (%d MB) of process %d on process %d (%s), "
                    "although the startup probe could map a small buffer; the device may be out "
                    "of memory or the mapping limit reached. Rerun with CNUM_GPU_IPC=0",
                    slab, 1 << (GpuIpcArena::kSlabClass - 20), node, CkMyNode(),
                    cudaGetErrorString(err));
        p = static_cast<char*>(q);
    }
    return p;
}

/// Pinned host buffers by power-of-two size class. A block is released from the stream
/// callback that follows its last async copy, or once the receiver of a zero-copy send has
/// read it, so reuse never races a copy. A block that was the end of an RDMA transfer keeps
/// its network registration (`regs`) until it is unpinned: registering and deregistering per
/// message costs milliseconds on cxi.
struct PinnedPool {
    // 4 KB .. 1 GiB, the largest single message (ct_msg_max_bytes): without a pinned block a
    // send falls to CkDeviceBuffer, which blocks the PE for about a second per GiB
    static constexpr int kMinClass = 12, kMaxClass = 30;
    std::vector<void*> free_lists[kMaxClass + 1];
    uint64_t last_use[kMaxClass + 1] = {}, clock = 0; // per class: order of the allocations
    std::unordered_map<void*, int> live;
    struct Reg {
        CkNcpyBuffer buf; // registration of the whole block
        uint64_t used;    // clock of its last use
    };
    std::unordered_map<void*, Reg> regs;
    // registrations being made, and those left open on forgotten blocks: both count
    int64_t cached = 0, limit = -1, max_regs = 0, registering = 0, forgotten = 0;
    bool on = true;
    std::mutex mu;
};

inline PinnedPool& pinned_pool() {
    static PinnedPool pool;
    return pool;
}

/// Unpins blocks that left the pool (not under pool.mu).
inline void pinned_release(const std::vector<std::pair<void*, CkNcpyBuffer*>>& blocks) {
    for (auto& [p, reg] : blocks) {
        if (reg) {
            reg->deregisterMem();
            delete reg;
        }
        cudaFreeHost(p);
    }
}

/// Staged sends on unless CNUM_GPU_STAGE=0. CNUM_GPU_STAGE_MB caps only the blocks cached
/// for reuse (default 4096), not those in flight: it has to cover one operation's burst of
/// messages, or every block past it costs a cudaMallocHost and a cudaFreeHost (~35 ms per
/// 64 MB). nullptr: use the CkDeviceBuffer path.
inline void* pinned_alloc(int64_t bytes) {
    auto& pool = pinned_pool();
    int cls = PinnedPool::kMinClass;
    while (cls <= PinnedPool::kMaxClass && (int64_t(1) << cls) < bytes)
        ++cls;
    void* p = nullptr;
    {
        std::lock_guard<std::mutex> lock(pool.mu);
        if (pool.limit < 0) {
            pool.on = gpu_comm_env("CNUM_GPU_STAGE", 1, 0, 1) != 0;
            pool.limit = gpu_comm_env("CNUM_GPU_STAGE_MB", 4096, 0, 1 << 20) << 20;
            pool.max_regs = gpu_comm_env("CNUM_GPU_ZC_REGS", 1024, 0, 1 << 20);
        }
        if (cls > PinnedPool::kMaxClass || !pool.on)
            return nullptr;
        pool.last_use[cls] = ++pool.clock;
        if (!pool.free_lists[cls].empty()) {
            p = pool.free_lists[cls].back();
            pool.free_lists[cls].pop_back();
            pool.cached -= int64_t(1) << cls;
            pool.live[p] = cls;
            return p;
        }
    }
    StageStat stat(StageStat::kPinAlloc, int64_t(1) << cls);
    if (cudaMallocHost(&p, size_t(1) << cls) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(pool.mu);
    pool.live[p] = cls;
    return p;
}

/// Return a block to the pool; false if `p` is not a pinned block. When the cache is full,
/// blocks of the size classes that went unused the longest make room: a workload that moves
/// on to other message sizes would otherwise pin and unpin a block per message.
inline bool pinned_free(void* p) {
    auto& pool = pinned_pool();
    std::vector<std::pair<void*, CkNcpyBuffer*>> out;
    auto unpin = [&](void* q) {
        auto reg = pool.regs.find(q);
        out.emplace_back(q, reg == pool.regs.end() ? nullptr : new CkNcpyBuffer(reg->second.buf));
        if (reg != pool.regs.end())
            pool.regs.erase(reg);
    };
    {
        std::lock_guard<std::mutex> lock(pool.mu);
        auto it = pool.live.find(p);
        if (it == pool.live.end())
            return false;
        const int cls = it->second;
        const int64_t size = int64_t(1) << cls;
        pool.live.erase(it);
        while (pool.cached + size > pool.limit) {
            int victim = -1;
            for (int c = PinnedPool::kMinClass; c <= PinnedPool::kMaxClass; ++c)
                if (c != cls && !pool.free_lists[c].empty() &&
                    (victim < 0 || pool.last_use[c] < pool.last_use[victim]))
                    victim = c;
            if (victim < 0)
                break;
            unpin(pool.free_lists[victim].back());
            pool.free_lists[victim].pop_back();
            pool.cached -= int64_t(1) << victim;
        }
        if (pool.cached + size <= pool.limit) {
            pool.free_lists[cls].push_back(p);
            pool.cached += size;
        } else {
            unpin(p);
        }
    }
    pinned_release(out);
    return true;
}

/// Drop a pinned block without reusing it (a receiver may still be reading it); false if `p`
/// is not a pinned block. Its registration, if any, stays open for the rest of the run and
/// keeps counting against CNUM_GPU_ZC_REGS.
inline bool pinned_forget(void* p) {
    auto& pool = pinned_pool();
    std::lock_guard<std::mutex> lock(pool.mu);
    pool.forgotten += pool.regs.erase(p);
    return pool.live.erase(p) > 0;
}

/// The network registration of pinned block `p`, made on first use and kept while the block
/// is pinned; nullptr if `p` is not a pooled block. The network card holds a limited number:
/// past CNUM_GPU_ZC_REGS (default 1024), the registration of the cached block used longest
/// ago is dropped; nullptr if every one is on a block in use.
inline const CkNcpyBuffer* pinned_reg(void* p) {
    auto& pool = pinned_pool();
    std::unique_lock<std::mutex> lock(pool.mu);
    auto reg = pool.regs.find(p);
    if (reg != pool.regs.end()) {
        reg->second.used = ++pool.clock;
        return &reg->second.buf;
    }
    auto it = pool.live.find(p);
    if (it == pool.live.end())
        return nullptr;
    const size_t bytes = size_t(1) << it->second;
    void* victim = nullptr;
    std::unique_ptr<CkNcpyBuffer> victim_reg;
    if ((int64_t)pool.regs.size() + pool.registering + pool.forgotten >= pool.max_regs) {
        auto old = pool.regs.end();
        for (auto r = pool.regs.begin(); r != pool.regs.end(); ++r)
            if (!pool.live.count(r->first) &&
                (old == pool.regs.end() || r->second.used < old->second.used))
                old = r;
        if (old == pool.regs.end())
            return nullptr;
        victim = old->first;
        victim_reg.reset(new CkNcpyBuffer(old->second.buf));
        pool.regs.erase(old);
        // in use until its registration is closed: not reallocated or unpinned meanwhile
        int cls = PinnedPool::kMinClass;
        while ((size_t(1) << cls) < victim_reg->cnt)
            ++cls;
        auto& list = pool.free_lists[cls];
        auto at = std::find(list.begin(), list.end(), victim);
        if (at == list.end())
            CkAbort("pinned_reg: registered block %p is neither in use nor cached", victim);
        list.erase(at);
        pool.cached -= int64_t(1) << cls;
        pool.live[victim] = cls;
    }
    ++pool.registering;
    lock.unlock();
    if (victim) {
        victim_reg->deregisterMem();
        pinned_free(victim);
    }
    CkNcpyBuffer buf(p, bytes, CK_BUFFER_REG, CK_BUFFER_NODEREG); // milliseconds on cxi
    lock.lock();
    --pool.registering;
    auto [kept, fresh] = pool.regs.emplace(p, PinnedPool::Reg{buf, ++pool.clock});
    if (!fresh) { // registered meanwhile by another thread
        lock.unlock();
        buf.deregisterMem();
    }
    return &kept->second.buf;
}

/// Staged messages of at least this many bytes go zero-copy where staged_zc() allows
/// (CNUM_GPU_ZC_MIN, default 256 KB): below it the extra protocol messages of a zero-copy
/// transfer cost about what the two copies do. CNUM_GPU_ZC=0 turns zero-copy staging off.
inline int64_t staged_zc_min() {
    static const int64_t v = gpu_comm_env("CNUM_GPU_ZC", 1, 0, 1) == 0
                                 ? INT64_MAX
                                 : gpu_comm_env("CNUM_GPU_ZC_MIN", 256 << 10, 1, INT64_MAX);
    return v;
}

/// How a zero-copy transfer of at least CNUM_GPU_ZC_MIN bytes between PEs `src` and `dst`
/// (in different processes) would run: kCma, the receiver reads the sender's block with one
/// kernel copy (processes of one host); kRdma, the network card does (layers with one-sided
/// operations, e.g. ofi); kNone, Charm++ would emulate it with two host copies and an extra
/// round trip (netlrts between hosts), so the block goes as a plain marshalled message.
enum class StagedZc { kNone, kCma, kRdma };
inline StagedZc staged_zc(int src, int dst, int64_t bytes) {
    if (bytes < staged_zc_min())
        return StagedZc::kNone;
    CkNcpyMode mode = findTransferMode(src, dst);
    if (mode == CkNcpyMode::CMA)
        return StagedZc::kCma;
    return mode == CkNcpyMode::RDMA && CMK_ONESIDED_IMPL ? StagedZc::kRdma : StagedZc::kNone;
}

/// Zero-copy handle on bytes [offset, offset + bytes) of host block `block`, to be the source
/// or the destination of a CkNcpyBuffer::get. kCma needs no registration. kRdma: a whole
/// pinned block uses the registration kept with it (remote reads start at the registered
/// address, so only for offset 0); pieces and other memory are registered for this one
/// transfer, which Charm++ then deregisters.
inline CkNcpyBuffer staged_zc_buffer(StagedZc how, void* block, int64_t offset, int64_t bytes) {
    char* p = static_cast<char*>(block) + offset;
    if (how == StagedZc::kCma)
        return CkNcpyBuffer(p, bytes, CK_BUFFER_UNREG);
    if (const CkNcpyBuffer* reg = offset == 0 ? pinned_reg(block) : nullptr) {
        CkNcpyBuffer b = *reg;
        b.cnt = bytes;
        b.pe = CkMyPe();
        return b;
    }
    return CkNcpyBuffer(p, bytes, CK_BUFFER_REG, CK_BUFFER_DEREG);
}

// GPU-direct messages between hosts (receive_net): the network card reads the sender's device
// buffer into the receiver's, with no host copy. Only on Reconverse builds, whose
// CkDeviceBuffer path is RDMA between device buffers; elsewhere that path stages through host
// memory and the pinned staged path above is faster. Both ends use CkDeviceMalloc blocks:
// the runtime registers each of its arenas with the network once, where any other buffer is
// registered per message (main) or not released at all (rate-aware-gpu-lb without the
// release fix). On rate-aware-gpu-lb the arenas are registered once only under +gpupool.
#if defined(CMK_RECONVERSE) && CMK_RECONVERSE
#define CNUM_GPU_NET_IMPL 1
long CmiRegisteredBuffers(void) __attribute__((weak)); // not in every Reconverse
#else
#define CNUM_GPU_NET_IMPL 0
#endif

struct GpuNet {
    int enabled = -1;
    int64_t min = 0, max = 0, limit[2] = {}; // limit, live, peak: [0] send, [1] receive blocks
    struct Block {
        int64_t charge;
        int side, pe;
    };
    std::unordered_map<void*, Block> live;
    int64_t live_bytes[2] = {}, peak_bytes[2] = {};
    // blocks of dead partitions, dropped without reuse (a transfer may still be using them):
    // they stay in the arenas, so they stay in the budgets
    int64_t leaked_bytes[2] = {};
    std::unordered_map<int, int> in_flight; // PE -> send blocks
    struct Waiter {
        int pe;
        int64_t bytes;
        const void* part; // sending partition
        std::function<void(void*)> go;
        std::function<void()> cancel;
    };
    std::deque<Waiter> waiters; // sends waiting for a send block (gpu_net_wait)
    // counters: sends from a pool block, receives into a pool block, receives into an
    // ordinary comm buffer (the receive budget was used up)
    int64_t n[3] = {}, bytes[3] = {};
    double last_print = 0;
    std::mutex mu;
};

inline GpuNet& gpu_net() {
    static GpuNet net;
    return net;
}

/// Cross-host messages of CNUM_GPU_NET_MIN (default 1 MB) to CNUM_GPU_NET_MAX (default and
/// at most 256 MB) bytes go GPU-direct unless CNUM_GPU_NET=0. Smaller ones are faster staged.
/// The pool's buddy arenas are twice the largest request, registered whole: on
/// rate-aware-gpu-lb a process may register at most 4 GB of them (2 GB per arena), and on
/// main a 2 GiB arena would overflow the int length of the registration. Pool blocks held
/// at once are capped per process: CNUM_GPU_NET_SEND_MB (512) for sends, which past it wait
/// for this PE's earlier sends to complete (staged only if it has none in flight), and
/// CNUM_GPU_NET_RECV_MB (1024) for receives in flight, which past it land in an ordinary
/// comm buffer registered for that message.
inline bool gpu_net_on() {
    auto& g = gpu_net();
    std::lock_guard<std::mutex> lock(g.mu);
    if (g.enabled < 0) {
        g.enabled = 0;
#if CNUM_GPU_NET_IMPL
        g.enabled = gpu_comm_env("CNUM_GPU_NET", 1, 0, 1) != 0 && !CmiUseCopyBasedRDMA;
#endif
        g.min = gpu_comm_env("CNUM_GPU_NET_MIN", 1 << 20, 1, int64_t(1) << 30);
        g.max = gpu_comm_env("CNUM_GPU_NET_MAX", 256 << 20, 1, 256 << 20);
        g.limit[0] = gpu_comm_env("CNUM_GPU_NET_SEND_MB", 512, 0, 1 << 20) << 20;
        g.limit[1] = gpu_comm_env("CNUM_GPU_NET_RECV_MB", 1024, 0, 1 << 20) << 20;
        if (g.enabled && CkMyPe() == 0)
            CkPrintf("gpu net: GPU-direct between hosts for messages of %lld to %lld bytes, "
                     "pool blocks up to %lld MB sending and %lld MB receiving per process\n",
                     (long long)g.min, (long long)g.max, (long long)(g.limit[0] >> 20),
                     (long long)(g.limit[1] >> 20));
    }
    return g.enabled;
}

/// A message of `bytes` from this PE to PE `dst` may go GPU-direct (receive_net).
inline bool gpu_net_route(int dst, int64_t bytes) {
    if (!gpu_net_on())
        return false;
    auto& g = gpu_net();
    return bytes >= g.min && bytes <= g.max &&
           CmiPhysicalNodeID(dst) != CmiPhysicalNodeID(CkMyPe());
}

/// CNUM_GPU_NET_STATS=1: one line per process at most once a second while GPU-direct
/// messages flow; with g.mu held.
inline void gpu_net_stats_locked(GpuNet& g) {
    static const bool on = std::getenv("CNUM_GPU_NET_STATS") != nullptr;
    if (!on)
        return;
    double t = StageStat::now();
    if (t - g.last_print < 1.0)
        return;
    g.last_print = t;
    long regs = -1;
#if CNUM_GPU_NET_IMPL
    if (&CmiRegisteredBuffers != nullptr)
        regs = CmiRegisteredBuffers();
#endif
    printf("gpunet pid=%d pe=%d t=%.3f send pool n=%lld bytes=%lld recv pool n=%lld bytes=%lld "
           "other n=%lld bytes=%lld live=%.1f/%.1fMB peak=%.1f/%.1fMB leaked=%.1fMB regs=%ld\n",
           (int)getpid(), CkMyPe(), t, (long long)g.n[0], (long long)g.bytes[0],
           (long long)g.n[1], (long long)g.bytes[1], (long long)g.n[2], (long long)g.bytes[2],
           g.live_bytes[0] / 1048576.0, g.live_bytes[1] / 1048576.0, g.peak_bytes[0] / 1048576.0,
           g.peak_bytes[1] / 1048576.0, (g.leaked_bytes[0] + g.leaked_bytes[1]) / 1048576.0, regs);
    fflush(stdout);
}

/// Counts a GPU-direct send from a pool block (kind 0), receive into a pool block (1) or
/// receive into an ordinary buffer (2).
inline void gpu_net_count(int kind, int64_t bytes) {
    auto& g = gpu_net();
    std::lock_guard<std::mutex> lock(g.mu);
    ++g.n[kind];
    g.bytes[kind] += bytes;
    gpu_net_stats_locked(g);
}

/// gpu_net_alloc with g.mu held.
inline void* gpu_net_alloc_locked(GpuNet& g, int64_t bytes, bool recv) {
#if CNUM_GPU_NET_IMPL
    int64_t charge = 4096;
    while (charge < bytes)
        charge <<= 1; // the pool's buddy blocks
    if (g.live_bytes[recv] + g.leaked_bytes[recv] + charge > g.limit[recv])
        return nullptr;
    void* p = CkDeviceMalloc(bytes);
    if (!p)
        return nullptr;
    g.live_bytes[recv] += charge;
    g.peak_bytes[recv] = std::max(g.peak_bytes[recv], g.live_bytes[recv]);
    g.live[p] = {charge, recv, CkMyPe()};
    if (!recv)
        ++g.in_flight[CkMyPe()];
    return p;
#else
    (void)g;
    (void)bytes;
    (void)recv;
    return nullptr;
#endif
}

/// A CkDeviceMalloc block of at least `bytes` for sending (recv = false) or receiving, or
/// nullptr when that side's budget is used up, or (sending) this PE has sends waiting.
inline void* gpu_net_alloc(int64_t bytes, bool recv) {
    if (!gpu_net_on())
        return nullptr;
    auto& g = gpu_net();
    std::lock_guard<std::mutex> lock(g.mu);
    if (!recv && std::any_of(g.waiters.begin(), g.waiters.end(),
                             [](const GpuNet::Waiter& w) { return w.pe == CkMyPe(); }))
        return nullptr;
    return gpu_net_alloc_locked(g, bytes, recv);
}

/// The send budget is used up: queue `go(block)` to run once this PE returns a send block
/// (gpu_net_retry), or go(nullptr) (stage it) once it has none in flight and the message
/// still does not fit; `cancel` runs instead if partition `part` goes away first. False
/// (stage it now) unless this PE has send blocks in flight.
inline bool gpu_net_wait(int64_t bytes, const void* part, std::function<void(void*)> go,
                         std::function<void()> cancel) {
    auto& g = gpu_net();
    std::lock_guard<std::mutex> lock(g.mu);
    if (g.in_flight[CkMyPe()] == 0)
        return false;
    g.waiters.push_back({CkMyPe(), bytes, part, std::move(go), std::move(cancel)});
    return true;
}

/// Start this PE's waiting sends, in order, while send blocks are to be had.
inline void gpu_net_retry() {
    auto& g = gpu_net();
    while (true) {
        std::function<void(void*)> go;
        void* p;
        {
            std::lock_guard<std::mutex> lock(g.mu);
            auto it = std::find_if(g.waiters.begin(), g.waiters.end(),
                                   [](const GpuNet::Waiter& w) { return w.pe == CkMyPe(); });
            if (it == g.waiters.end())
                return;
            p = gpu_net_alloc_locked(g, it->bytes, false);
            if (!p && g.in_flight[CkMyPe()] > 0)
                return;
            go = std::move(it->go);
            g.waiters.erase(it);
        }
        go(p);
    }
}

/// Drop the waiting sends of partition `part` (its destructor).
inline void gpu_net_cancel(const void* part) {
    auto& g = gpu_net();
    std::vector<std::function<void()>> cancels;
    {
        std::lock_guard<std::mutex> lock(g.mu);
        for (auto it = g.waiters.begin(); it != g.waiters.end();)
            if (it->part == part) {
                cancels.push_back(std::move(it->cancel));
                it = g.waiters.erase(it);
            } else {
                ++it;
            }
    }
    for (auto& c : cancels)
        c();
}

/// `p` is a gpu_net_alloc block.
inline bool gpu_net_owns(void* p) {
    auto& g = gpu_net();
    std::lock_guard<std::mutex> lock(g.mu);
    return g.live.count(p) > 0;
}

/// Stop tracking block `p`, counting it as leaked if `leak`; true if it was one.
inline bool gpu_net_untrack_locked(GpuNet& g, void* p, bool leak) {
    auto it = g.live.find(p);
    if (it == g.live.end())
        return false;
    g.live_bytes[it->second.side] -= it->second.charge;
    if (leak)
        g.leaked_bytes[it->second.side] += it->second.charge;
    if (it->second.side == 0)
        --g.in_flight[it->second.pe];
    g.live.erase(it);
    return true;
}

/// Return a gpu_net_alloc block to the pool; false if `p` is not one. Host bookkeeping only:
/// the caller has no device work left on it.
inline bool gpu_net_free(void* p) {
#if CNUM_GPU_NET_IMPL
    auto& g = gpu_net();
    {
        std::lock_guard<std::mutex> lock(g.mu);
        if (!gpu_net_untrack_locked(g, p, false))
            return false;
    }
    CkDeviceFree(p);
    return true;
#else
    (void)p;
    return false;
#endif
}

/// Drop a block of a dying partition without reusing it (a transfer may still be using it);
/// this PE's waiting sends may now have to go another way (gpu_net_retry). False if `p` is
/// not a gpu_net_alloc block.
inline bool gpu_net_forget(void* p) {
    auto& g = gpu_net();
    bool found;
    {
        std::lock_guard<std::mutex> lock(g.mu);
        found = gpu_net_untrack_locked(g, p, true);
    }
    if (found)
        gpu_net_retry();
    return found;
}

/// Process exit: no new IPC sends or mappings, and late frees become no-ops. Slabs, peer
/// mappings and pinned blocks stay until the process ends (a peer may still be copying).
inline void gpu_comm_shutdown() {
    auto& a = gpu_ipc_arena();
    std::lock_guard<std::mutex> lock(a.mu);
    a.closed = true;
}
