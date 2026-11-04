#pragma once

#include <cstdlib>
#include <memory>
#include <cstring>
#include <functional>
#include <limits>
#include <atomic>
#include <mutex>
#include <deque>
#include <map>

#include "array_region.hpp"
#include "opcodes.hpp"
#include <charmtyles/core/charmtyles.hpp>
#include <charmtyles/core/server.hpp>

#include "charmnumeric.decl.h"

#ifndef CT_MIN_TILE_1D
#ifdef USE_KOKKOS
#define CT_MIN_TILE_1D 1048576
#define CT_MIN_TILE_2D 1024
#define CT_MIN_TILE_3D 128
#else
#define CT_MIN_TILE_1D 262144
#define CT_MIN_TILE_2D 512
#define CT_MIN_TILE_3D 64
#endif
#endif


// ---- Partition traits: map N -> concrete Charm++ chare/proxy/index types ----

template <int N>
struct PartitionTraits;

template <>
struct PartitionTraits<1> {
    using ProxyType = CProxy_Partition1D;
    using CkIndexType = CkIndex_Partition1D;
};
template <>
struct PartitionTraits<2> {
    using ProxyType = CProxy_Partition2D;
    using CkIndexType = CkIndex_Partition2D;
};
template <>
struct PartitionTraits<3> {
    using ProxyType = CProxy_Partition3D;
    using CkIndexType = CkIndex_Partition3D;
};

/// Access an element of an N-D chare array proxy by ChareIndex<N>.
template <int N>
inline auto proxy_at(typename PartitionTraits<N>::ProxyType& proxy, const ChareIndex<N>& ci);

template <>
inline auto proxy_at<1>(CProxy_Partition1D& proxy, const ChareIndex<1>& ci) {
    return proxy[ci.idx[0]];
}
template <>
inline auto proxy_at<2>(CProxy_Partition2D& proxy, const ChareIndex<2>& ci) {
    return proxy(ci.idx[0], ci.idx[1]);
}
template <>
inline auto proxy_at<3>(CProxy_Partition3D& proxy, const ChareIndex<3>& ci) {
    return proxy(ci.idx[0], ci.idx[1], ci.idx[2]);
}

/// Extent-1 dim of a dimension-dropped 3-D matrix region (rows/cols are the other two, in
/// order) that gives `want_rows` x `want_cols` (-1: any); -1 if no dim has extent 1.
inline int drop_dim_3d(const ArrayRegion<3>& r, int want_rows = -1, int want_cols = -1) {
    int first = -1;
    for (int dd = 0; dd < 3; ++dd) {
        if (r.stop[dd] - r.start[dd] != 1)
            continue;
        int rd = dd == 0 ? 1 : 0, cd = dd <= 1 ? 2 : 1;
        if (first < 0)
            first = dd;
        if ((want_rows < 0 || r.stop[rd] - r.start[rd] == want_rows) &&
            (want_cols < 0 || r.stop[cd] - r.start[cd] == want_cols))
            return dd;
    }
    return first;
}

/// (rows, cols) of a MATMUL/MATMATMUL operand region; a vector is one column.
inline std::array<int, 2> matmul_region_extents(Region* rb) {
    if (auto* r = dynamic_cast<ArrayRegion<1>*>(rb))
        return {r->stop[0] - r->start[0], 1};
    if (auto* r = dynamic_cast<ArrayRegion<2>*>(rb))
        return {r->stop[0] - r->start[0], r->stop[1] - r->start[1]};
    if (auto* r = dynamic_cast<ArrayRegion<3>*>(rb)) {
        int dd = drop_dim_3d(*r);
        if (dd >= 0) {
            int rd = dd == 0 ? 1 : 0, cd = dd <= 1 ? 2 : 1;
            return {r->stop[rd] - r->start[rd], r->stop[cd] - r->start[cd]};
        }
    }
    return {-1, -1};
}

/// Dropped dim of 3-D operand `idx` of a MATMUL/MATMATMUL root. When several dims have
/// extent 1, the one matching the other operand (A's cols == B's rows / vector length).
inline int matmul_drop_dim(ASTNode* root, int idx) {
    auto* r = static_cast<ArrayRegion<3>*>(root->operand_regions[idx]);
    int want_rows = -1, want_cols = -1;
    if (root->operand_regions.size() >= 2) {
        auto other = matmul_region_extents(root->operand_regions[1 - idx]);
        if (idx == 0)
            want_cols = other[0];
        else
            want_rows = other[1];
    }
    return drop_dim_3d(*r, want_rows, want_cols);
}

/// MATMUL with a third operand 1: res = mat^T @ vec (vector along the matrix rows).
inline bool matmul_trans(ASTNode* root) {
    return root->operands.size() >= 3 && root->operands[2]->is_scalar &&
           root->operands[2]->scalar == 1.0;
}

/// Result indices [k_lo, k_hi) of the rows rs, rs + st, ... (< re) that lie in [lo, hi).
inline void stepped_rows(int rs, int re, int st, int lo, int hi, int& k_lo, int& k_hi) {
    auto up = [st](int64_t a) { return a <= 0 ? 0 : (int)((a + st - 1) / st); };
    k_lo = up((int64_t)std::max(lo, rs) - rs);
    k_hi = std::max(k_lo, up((int64_t)std::min(hi, re) - rs));
}

/// Order of the frees into the caches (least recently freed is evicted first).
inline std::atomic<uint64_t>& cache_clock() {
    static std::atomic<uint64_t> c{0};
    return c;
}

#ifdef USE_KOKKOS
#include <Kokkos_Core.hpp>
using DeviceSpace = Kokkos::DefaultExecutionSpace::memory_space;
using HostSpace = Kokkos::HostSpace;
#ifdef USE_NVIDIA
#include "hapi.h"
#include <cuda_runtime.h>
#include "gpu_comm.hpp"
#endif

/// Processes that share this process's GPU (startup probe, gpu_comm.cpp; 1 until then).
inline std::atomic<int>& gpu_sharers() {
    static std::atomic<int> n{1};
    return n;
}

inline int64_t device_total() {
    static const int64_t total = [] {
        size_t fr = 0, tot = 0;
#ifdef USE_NVIDIA
        cudaMemGetInfo(&fr, &tot);
#endif
        return tot ? static_cast<int64_t>(tot) : int64_t(8) << 30;
    }();
    return total;
}

/// A cache budget: `env` MB if set (read once), else 1/`div` of the device split among the
/// processes that share it (read at each use: the startup probe changes the sharers).
struct BudgetKnob {
    const char* env;
    int div;
    std::atomic<int64_t> env_mb{-2}; // -2: not read yet, -1: unset
};

inline int64_t device_budget(BudgetKnob& k) {
    int64_t mb = k.env_mb.load(std::memory_order_relaxed);
    if (mb == -2) {
        const char* v = std::getenv(k.env);
        mb = v ? std::atoll(v) : -1;
        k.env_mb.store(mb, std::memory_order_relaxed);
    }
    if (mb >= 0)
        return mb << 20;
    return device_total() / k.div / std::max(1, gpu_sharers().load(std::memory_order_relaxed));
}

inline BudgetKnob& comm_cache_knob() {
    static BudgetKnob k{"CNUM_COMM_CACHE_MB", 16};
    return k;
}
inline BudgetKnob& large_cache_knob() {
    static BudgetKnob k{"CNUM_DEVICE_CACHE_MB", 2};
    return k;
}
inline BudgetKnob& free_list_knob() {
    static BudgetKnob k{"CNUM_FREE_LIST_MB", 2};
    return k;
}

inline int64_t device_free() {
#ifdef USE_NVIDIA
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) == cudaSuccess)
        return static_cast<int64_t>(fr);
#endif
    return std::numeric_limits<int64_t>::max();
}

/// Caches keep a freed block only while this much of the device stays free
/// (CNUM_DEVICE_RESERVE_MB, default 1/4 of the device).
inline int64_t device_reserve() {
    static const int64_t r = [] {
        const char* v = std::getenv("CNUM_DEVICE_RESERVE_MB");
        return v ? std::atoll(v) << 20 : device_total() / 4;
    }();
    return r;
}

/// Bytes a cache may always hold: 1/8 of the device per sharing process.
inline int64_t device_cache_floor() {
    return device_total() / 8 / std::max(1, gpu_sharers().load(std::memory_order_relaxed));
}

/// Whether a cache holding `cached` bytes may keep another block: always up to
/// device_cache_floor(), beyond that while device_reserve() stays free.
inline bool device_cache_room(int64_t cached) {
    return cached <= device_cache_floor() || device_free() >= device_reserve();
}

/// Evicts cached blocks and retired arrays, oldest first, while the caches hold more than
/// device_cache_floor() and `bytes` plus device_reserve() do not fit (defined below).
inline void device_make_room(int64_t bytes);

/// Frees the cached message buffers and the retired arrays of this process (defined below).
inline void release_device_caches();

[[noreturn]] inline void device_oom(int64_t bytes) {
    size_t fr = 0, tot = 0;
#ifdef USE_NVIDIA
    cudaMemGetInfo(&fr, &tot);
#endif
    CkAbort("out of device memory: cannot allocate %.1f MB (%.0f of %.0f MB free after "
            "releasing the caches)",
            bytes / 1048576.0, fr / 1048576.0, tot / 1048576.0);
}

/// Device allocation; on failure the caches are released and it is retried once.
inline void* device_malloc(int64_t bytes) {
    try {
        return Kokkos::kokkos_malloc<DeviceSpace>(bytes);
    } catch (const std::exception&) {
    }
    release_device_caches();
    try {
        return Kokkos::kokkos_malloc<DeviceSpace>(bytes);
    } catch (const std::exception&) {
    }
    device_oom(bytes);
}

/// Device message buffers, cached by power-of-two size class: cudaMalloc/cudaFree per
/// message cost tens of us, and cudaFree also synchronizes the device. Only for buffers
/// freed after their last GPU use (send_complete, compute-done callbacks). Larger blocks
/// are cached by size in 2 MB steps: cudaMalloc of hundreds of MB gets slower the more
/// such blocks a process has freed. Small and large blocks have separate budgets
/// (CNUM_COMM_CACHE_MB, default 1/16 of the device; CNUM_DEVICE_CACHE_MB, default 1/2),
/// split among the processes on the GPU. A large block is kept only while device_reserve()
/// stays free, and the least recently freed ones are evicted first. The IPC slabs
/// (gpu_comm.hpp) are separate: in-flight messages, capped by CNUM_GPU_IPC_MB.
struct CommPool {
    static constexpr int kMinClass = 8, kMaxClass = 26; // 256 B .. 64 MB
    static constexpr int64_t kLargeStep = int64_t(2) << 20;
    struct FreeBlock {
        void* ptr;
        uint64_t stamp; // order of the frees
    };
    std::unordered_map<void*, int> live; // pooled block -> size class
    std::vector<void*> free_lists[kMaxClass + 1];
    int64_t cached = 0;
    std::unordered_map<void*, int64_t> live_large; // block -> bytes
    std::multimap<int64_t, FreeBlock> free_large;
    std::map<uint64_t, std::multimap<int64_t, FreeBlock>::iterator> by_age; // stamp -> block
    int64_t large_cached = 0;
    std::mutex mu; // shared by the PEs of a process (SMP)
};

inline CommPool& comm_pool() {
    static CommPool pool;
    return pool;
}

/// Frees every cached block; the caller holds pool.mu.
inline void comm_release_all(CommPool& pool) {
    for (auto& [bytes, b] : pool.free_large)
        Kokkos::kokkos_free<DeviceSpace>(b.ptr);
    pool.free_large.clear();
    pool.by_age.clear();
    pool.large_cached = 0;
    for (auto& list : pool.free_lists) {
        for (void* p : list)
            Kokkos::kokkos_free<DeviceSpace>(p);
        list.clear();
    }
    pool.cached = 0;
}

/// The least recently freed large block, or end(); the caller holds pool.mu.
inline std::multimap<int64_t, CommPool::FreeBlock>::iterator comm_oldest_large(CommPool& pool) {
    return pool.by_age.empty() ? pool.free_large.end() : pool.by_age.begin()->second;
}

inline void comm_evict_large(CommPool& pool, std::multimap<int64_t, CommPool::FreeBlock>::iterator it) {
    Kokkos::kokkos_free<DeviceSpace>(it->second.ptr);
    pool.large_cached -= it->first;
    pool.by_age.erase(it->second.stamp);
    pool.free_large.erase(it);
}

/// Evicts the least recently freed large blocks until at most `keep` bytes stay cached.
inline void comm_trim_large(CommPool& pool, int64_t keep) {
    while (pool.large_cached > keep && !pool.by_age.empty())
        comm_evict_large(pool, pool.by_age.begin()->second);
}

inline void comm_free_large(CommPool& pool, void* ptr, int64_t bytes) {
    int64_t limit = device_budget(large_cache_knob());
    if (bytes > limit || !device_cache_room(pool.large_cached + bytes)) {
        Kokkos::kokkos_free<DeviceSpace>(ptr);
        return;
    }
    comm_trim_large(pool, limit - bytes);
    uint64_t stamp = ++cache_clock();
    pool.by_age.emplace(stamp, pool.free_large.emplace(bytes, CommPool::FreeBlock{ptr, stamp}));
    pool.large_cached += bytes;
}

inline void* comm_alloc(int64_t bytes) {
    int cls = CommPool::kMinClass;
    while (cls <= CommPool::kMaxClass && (int64_t(1) << cls) < bytes)
        ++cls;
    bool large = cls > CommPool::kMaxClass;
    if (large)
        bytes = (bytes + CommPool::kLargeStep - 1) / CommPool::kLargeStep * CommPool::kLargeStep;
    else
        bytes = int64_t(1) << cls;
    auto& pool = comm_pool();
    {
        std::lock_guard<std::mutex> lock(pool.mu);
        if (large) {
            auto it = pool.free_large.lower_bound(bytes);
            if (it != pool.free_large.end() && it->first <= bytes + bytes / 4) {
                void* ptr = it->second.ptr;
                pool.live_large[ptr] = it->first;
                pool.large_cached -= it->first;
                pool.by_age.erase(it->second.stamp);
                pool.free_large.erase(it);
                return ptr;
            }
        } else if (!pool.free_lists[cls].empty()) {
            void* ptr = pool.free_lists[cls].back();
            pool.free_lists[cls].pop_back();
            pool.cached -= bytes;
            pool.live[ptr] = cls;
            return ptr;
        }
    }
    if (large)
        device_make_room(bytes);
    void* ptr = device_malloc(bytes); // not under pool.mu: a failure releases the pool
    std::lock_guard<std::mutex> lock(pool.mu);
    if (large)
        pool.live_large[ptr] = bytes;
    else
        pool.live[ptr] = cls;
    return ptr;
}

inline void comm_free(void* ptr) {
    auto& pool = comm_pool();
    std::unique_lock<std::mutex> lock(pool.mu);
    auto it = pool.live.find(ptr);
    if (it == pool.live.end()) {
        auto lt = pool.live_large.find(ptr);
        if (lt != pool.live_large.end()) {
            int64_t bytes = lt->second;
            pool.live_large.erase(lt);
            comm_free_large(pool, ptr, bytes);
            return;
        }
#ifdef USE_NVIDIA
        lock.unlock(); // gpu_ipc_free may start waiting sends, which allocate here
        if (gpu_ipc_free(ptr) || gpu_net_free(ptr))
            return;
#endif
        Kokkos::kokkos_free<DeviceSpace>(ptr);
        return;
    }
    int cls = it->second;
    pool.live.erase(it);
    if (pool.cached + (int64_t(1) << cls) > device_budget(comm_cache_knob())) {
        Kokkos::kokkos_free<DeviceSpace>(ptr);
        return;
    }
    pool.free_lists[cls].push_back(ptr);
    pool.cached += int64_t(1) << cls;
}
#endif

#include "dtypes.hpp"

/// Bytes of retired arrays in this process's free lists.
inline std::atomic<int64_t>& retired_device_bytes() {
    static std::atomic<int64_t> bytes{0};
    return bytes;
}

/// Guards the retired-array free lists of every partition in this process (SMP: the PEs
/// share one device budget, so eviction must reach all of them). Taken before the comm pool's.
inline std::mutex& free_lists_mutex() {
    static std::mutex mu;
    return mu;
}

/// Type-erased base class for N-D arrays.
template <int N>
class CTArrayBase {
  public:
    int name;
    ArrayRegion<N> region;
    ArrayDecomp<N> decomp;
    std::array<int, N> global_shape;
    int global_size; // total elements across all dimensions
    bool owner;
    DType dtype;
    uint64_t retired_at = 0; // cache_clock() when it entered a free list

    virtual ~CTArrayBase() = default;
    int64_t local_size() const { return region.size(); }
    virtual void copyToHost() = 0;
    virtual void copyToDevice() = 0;
    virtual void* data_ptr() = 0;        // host pointer
    virtual void* device_data_ptr() = 0; // device pointer (or host if no GPU)
    virtual int elem_size() const = 0;
    virtual int64_t host_bytes() const { return 0; } // host mirror (GPU builds)
    virtual void drop_host() {}
};

template <int N, typename T = float>
class Array : public CTArrayBase<N> {
  public:
#ifdef USE_KOKKOS
    Kokkos::View<T*, DeviceSpace> d_view;
    typename Kokkos::View<T*, DeviceSpace>::HostMirror h_view; // zeroed, allocated on first host use
#else
    T* data; // host pointer (always allocated, used for gather/get)
#endif

    /// Construct from a local region + global shape + decomposition; zero-filled unless
    /// `zero` is false (the caller overwrites every element).
    Array(ArrayRegion<N> region_, std::array<int, N> global_shape_, int name_,
          ArrayDecomp<N> decomp_, bool zero = true) {
        this->name = name_;
        this->region = region_;
        this->global_shape = global_shape_;
        this->decomp = decomp_;
        this->owner = true;
        this->dtype = dtype_of<T>();
        this->global_size = 1;
        for (int d = 0; d < N; ++d)
            this->global_size *= global_shape_[d];
        int n = this->region.size();
#ifdef USE_KOKKOS
        if (zero)
            d_view = Kokkos::View<T*, DeviceSpace>("array_device", n);
        else
            d_view = Kokkos::View<T*, DeviceSpace>(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, "array_device"), n);
#else
        data = new T[n];
        if (zero)
            for (int i = 0; i < n; i++)
                data[i] = T(0);
#endif
    }

    /// Non-owning constructor (wraps existing buffer).
    Array(T* data_, int name_, int size_) {
        this->name = name_;
        this->owner = false;
        this->dtype = dtype_of<T>();
        this->global_size = size_;
#ifdef USE_KOKKOS
        h_view = Kokkos::View<T*, HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(data_, size_);
        // No device allocation for non-owning arrays
#else
        data = data_;
        for (int i = 0; i < size_; i++)
            data[i] = T(0);
#endif
    }

    ~Array() override {
#ifndef USE_KOKKOS
        if (data != NULL && this->owner)
            delete[] data;
#endif
        // Kokkos Views are RAII — automatic cleanup
    }

#ifdef USE_KOKKOS
    void ensure_host() {
        if (h_view.data() == nullptr && d_view.extent(0) > 0)
            h_view = Kokkos::create_mirror_view(HostSpace{}, d_view);
    }
#endif

    void* data_ptr() override {
#ifdef USE_KOKKOS
        ensure_host();
        return h_view.data();
#else
        return data;
#endif
    }

    void* device_data_ptr() override {
#ifdef USE_KOKKOS
        return d_view.data();
#else
        return data; // CPU-only: host pointer is the "device" pointer
#endif
    }

    int elem_size() const override { return sizeof(T); }

#ifdef USE_KOKKOS
    int64_t host_bytes() const override {
        return this->owner ? static_cast<int64_t>(h_view.extent(0)) * sizeof(T) : 0;
    }
    void drop_host() override {
        if (this->owner)
            h_view = {};
    }
#endif

    void copyToHost() override {
#ifdef USE_KOKKOS
        ensure_host();
        Kokkos::deep_copy(h_view, d_view);
#endif
    }

    void copyToDevice() override {
#ifdef USE_KOKKOS
        ensure_host();
        Kokkos::deep_copy(d_view, h_view);
#endif
    }
};

// ---- Communication Structures (templated on dimensionality only) ----

template <int N>
struct RemoteBuffer {
    char* data; // host pointer (CPU) or device pointer (USE_KOKKOS)
    ArrayRegion<N> region;
    int64_t byte_size;
};

template <int N>
struct PendingComm {
    DAGNode* node;
    int expected_msgs;
    std::vector<ArrayRegion<N>> my_inputs;
    std::unordered_map<int, std::vector<RemoteBuffer<N>>> remote_buffers;
    bool incremental = false; // When true, compute as panels arrive

    void clear_remote_buffers() {
#ifdef USE_KOKKOS
        // pooled buffers are reused at once; kernels on the default instance may still read them
        if (!remote_buffers.empty())
            Kokkos::DefaultExecutionSpace().fence("ct_remote_buffers");
#endif
        for (auto& [idx, bufs] : remote_buffers)
            for (auto& rb : bufs) {
#ifdef USE_KOKKOS
                comm_free(rb.data);
#else
                delete[] rb.data;
#endif
            }
        remote_buffers.clear();
    }
};

// ---- Forward declarations ----

template <int N>
class PartitionImpl;

/// State of a REDUCTION/BINCOUNT node on one chare (executor_reduction.cpp).
/// Messages that arrive before the chare reaches the node wait in `stash`.
template <int N>
struct ReductionState {
    DAGNode* node = nullptr;
    bool started = false;
    bool receiving = false; // owns part of the result
    bool sending = false;   // BINCOUNT: waiting for weights moved onto x's layout
    std::vector<std::vector<char>> stash;
    ArrayRegion<N> mine;    // output elements owned by this chare (output array coords)
    std::vector<char> acc;  // one accumulator per element of `mine`
    int64_t covered = 0;    // input elements folded in, summed over `mine`
    int64_t expected = 0;   // mine.size() * reduced extent
    std::vector<double> weights; // BINCOUNT weights for x's block, by view index - w_base
    int64_t w_base = 0;
    int64_t w_got = 0;
    bool device = false; // finalized pieces arrive as device messages (RED_FINAL_INPUT)
};

/// receive_data input index of finalized REDUCTION pieces (not a node input).
constexpr int RED_FINAL_INPUT = -100;

/// receive_data input index of RESHAPE/BROADCAST elements sent as device messages; the region
/// data carry the sending chare.
constexpr int SHAPE_DEV_INPUT = -101;

/// receive_data input index of index-op device messages (moved mask blocks).
constexpr int IX_DEV_INPUT = -110;

/// REDUCE (dot) state on chare 0; partials are summed as they arrive.
struct DotState {
    std::vector<char> acc;   // ReduceContrib: metadata of the first partial, summed value
    int got = 0;
    int expected = 0;
    bool started = false;
};

/// receive_data input_index of LINALG device chunks: LA_DEV_INPUT + chunk kind.
constexpr int LA_DEV_INPUT = 1 << 24;

/// A LINALG device chunk: rows [r0, r1) x cols [c0, c1) of an operand or result.
struct LaDevChunk {
    int kind, r0, r1, c0, c1;
    char* buf;
};
struct LaDevRoot;
struct LaLu;

/// LINALG state on one result chare; early messages wait in `stash`.
template <int N>
struct LinalgState {
    DAGNode* node = nullptr;
    bool started = false;
    bool owner = false;
    bool root = false;     // chare 0: gathers the operands and factors them
    bool computed = false;
    std::vector<std::vector<char>> stash;
    std::vector<std::vector<char>> inputs; // gathered operand blocks (root)
    std::vector<LaDevChunk> dev_stash;     // device chunks that arrived before the node
    LaDevRoot* dev = nullptr;              // root's device operands (executor_linalg.cpp)
    bool lu_mode = false;                  // distributed LU node
    LaLu* lu = nullptr;                    // this chare is its PE's LU worker
    ArrayRegion<N> mine;
    int64_t in_covered = 0, in_expected = 0;
    int64_t out_covered = 0, out_expected = 0;
};

/// Index op state per chare; early messages wait in `stash`.
template <int N>
struct IndexState {
    DAGNode* node = nullptr;
    bool started = false;
    std::vector<std::vector<char>> stash;
    std::shared_ptr<void> ctx; // the node's decoded context (executor_indexing.cpp)
    int64_t req_left = 0; // holder: requests still expected (GATHER/SCATTER: units)
    int val_left = 0;  // target: value lists still expected
    bool wait_offsets = false; // EXPAND driver: row offsets not yet received
    std::shared_ptr<void> rs;  // row offset scan over the x chares (executor_indexing.cpp)
    // COMPRESS / MASK_SCATTER
    bool mx_pending = false; // this chare holds a block of x that is not done yet
    bool mx_scanned = false;
    int64_t m_covered = 0, m_expected = 0; // mask elements moved onto x's block
    std::vector<uint8_t> mblock;           // that mask block (row-major; CPU builds)
    char* dmblock = nullptr;               // that mask block in device memory (GPU builds)
    std::vector<int64_t> rowpos;           // compacted offset of each block row, then the total
    char* cbuf = nullptr;                  // compacted values (device memory in GPU builds)
    int64_t out_covered = 0, out_expected = 0;
    std::vector<std::vector<char>> reqs;   // v holder: requests, served once all arrived
    // GATHER / SCATTER
    bool gx_target = false, gx_issued = false;
    int64_t lmsg_left = 0;                     // target: L elements / bucket units to come
    int rep_left = 0;                          // target: direct copies to come
    int64_t rep_elems = 0;                     // target: elements of replies to come
    char* gx_lblk = nullptr;                   // target: L values of its b range (GATHER)
    char* gx_ent = nullptr;                    // target: entry pairs grouped by holder
    std::vector<std::vector<char>> gx_msgs;    // SCATTER target: received buckets
    std::vector<std::vector<char>> gx_late;    // SCATTER target: values written after serving
};

/// RESHAPE/BROADCAST state per result chare; early messages wait in `stash`.
template <int N>
struct ShapeState {
    DAGNode* node = nullptr;
    bool started = false;
    std::vector<std::vector<char>> stash;
    int64_t covered = 0;
    int64_t expected = 0;
    std::vector<char> block; // BROADCAST: the source block this chare expands
    char* d_block = nullptr; // its device copy (GPU builds)
    std::map<std::array<int, 3>, char*> payloads; // device messages by sending chare
};

// ---- ArrayDAGGroup ----

/// receive_data input_index base of the distributed sort's data messages (executor_sort.cpp).
constexpr int kDsDataTag = 1 << 20, kDsDataTags = 1 << 16;
struct DsState;

/// GET of this array name: a barrier, answered (with no data) once every chare
/// of every partition has finished all earlier epochs.
constexpr int kBarrierName = -1;

/// Places the partitions' chares (chare_home_pe) instead of Charm++'s index hash.
class PartitionMap : public CBase_PartitionMap {
  public:
    PartitionMap() {}
    PartitionMap(CkMigrateMessage* m) : CBase_PartitionMap(m) {}
    int procNum(int, const CkArrayIndex& idx) override {
        return chare_home_pe(idx.dimension, idx.data(), CkNumPes());
    }
};

/// Prefix of a GET reply that carries a server error instead of data (charmnumeric/interface.py).
constexpr char kClientErrorTag[] = "\0charmnumeric-error\0";
constexpr int kClientErrorTagLen = sizeof(kClientErrorTag) - 1;

class ArrayDAGGroup : public CBase_ArrayDAGGroup {
  public:
    // Per-ndims partition state: current chare grid and proxy.
    struct PartitionGrid {
        int grid[3] = {0, 0, 0};
        int start_epoch = -1; // first epoch this partition was expanded
    };
    std::unordered_map<int, PartitionGrid> partition_grid;
    CProxy_Partition1D partition_proxy_1;
    CProxy_Partition2D partition_proxy_2;
    CProxy_Partition3D partition_proxy_3;
    std::unordered_map<int64_t, void*> compile_cache;
    std::unordered_map<int64_t, void*> module_cache;
    std::unordered_map<int64_t, std::string> compile_errors;
    std::string client_error; // PE 0: sent with the next GET reply
    std::unordered_map<int, char*> gather_buffers;
    std::unordered_map<int, int64_t> gather_counts; // bytes gathered so far
    std::unordered_map<int, int64_t> gather_total;  // total bytes expected
    struct GatherFragment {
        std::vector<int64_t> meta;
        int64_t size;
        char* data; // owned copy (bytes)
    };
    std::unordered_map<int, std::vector<GatherFragment>> gather_early;
    // Barrier GETs (name kBarrierName): the chare grids they wait for, and on
    // PE 0 the number of chares still to arrive, per epoch
    std::unordered_map<int, std::unordered_map<int, PartitionGrid>> barrier_grids;
    std::unordered_map<int, int64_t> barrier_pending;

    // Global metadata for arrays referenced by the current DAG.
    // Maps array name -> metadata (ndims, global_shape, decomposition).
    struct ArrayMetadata {
        int ndims;
        std::array<int, 3> global_shape; // padded to 3 dims
        std::array<int, 3> offset;       // decomposition offset (padded to 3 dims)
        int tile;                        // tile size
        bool decomp_final = false;       // true once offset has been computed and must not change

        /// Construct an ArrayDecomp<N> from the stored metadata.
        template <int N>
        ArrayDecomp<N> decomp() const {
            std::array<int, N> shape{}, off{};
            for (int d = 0; d < N; ++d) {
                shape[d] = global_shape[d];
                off[d] = offset[d];
            }
            return ArrayDecomp<N>::offset_decomp(shape, off, tile);
        }
    };
    std::unordered_map<int, ArrayMetadata> array_meta;
    // Physical decomposition of arrays that have already been materialized.
    // This persists across epochs so later DAGs do not reinterpret old data
    // using freshly recomputed metadata unless the array is recreated.
    std::unordered_map<int, ArrayMetadata> live_array_meta;
    // Names and node ids of the arrays and nodes resolve_kernel_layouts adds (count down).
    int synth_name = 2147483646;
    int synth_node_id = 2147483646;
    // Each PE sends its layout_hash to the next PE, which checks it against its own.
    std::map<int, int64_t> layout_hashes;
    void check_layout_hash(int epoch, int64_t hash);

    // UPLOAD payloads (held by PE 0 only) cut into per-chare tiles by stage_uploads() and
    // sent to each chare's home PE, keyed by (array name, chare index). A chare takes (and
    // frees) its tile when it executes the UPLOAD node, fetching it if it lives elsewhere.
    struct UploadTile {
        std::vector<char> data;
        ArrayMetadata meta;
    };
    std::map<std::array<int, 4>, UploadTile> upload_tiles;
    std::map<std::array<int, 4>, std::pair<int, int>> upload_fetches; // key -> (node, ndims)
    void stage_uploads(DAG* dag, int epoch);
    void stage_upload_tile(int name, int nd, int i0, int i1, int i2, int nmeta, int* meta,
                           int64_t size, char* data);
    void serve_upload_fetch(const std::array<int, 4>& key, int nd);
    void fetch_upload_tile(int node_id, int name, int nd, int i0, int i1, int i2);
    void send_upload_tile(const std::array<int, 4>& key, int nd, int node_id,
                          std::vector<char>& data);

    ArrayDAGGroup();
    ArrayDAGGroup(CkMigrateMessage* m) {}
    ~ArrayDAGGroup();

    // Broadcast partition proxies from PE 0 to all PEs
    void set_proxies(CkArrayID p1, CkArrayID p2, CkArrayID p3);
    // Reduction target: all PEs have proxies, register CCS handlers
    void proxies_ready();
    // After the server is ready: BLAS handles and cached JIT kernels (see CODEMAP)
    void prewarm();
    // CNUM_MEM_STATS: this PE's report for a barrier
    void mem_report(int epoch);
#ifdef USE_KOKKOS
    // Which process pairs of a host can use CUDA IPC (gpu_comm.cpp)
    void ipc_probe_start();
    void ipc_probe_exports(int n, char* data);
    void ipc_probe_results(int n, char* data);
#endif

    // Unified DAG handling — dispatches to all relevant partition types
    void receive_dag(int epoch, int size, char* serialized_dag);
    void receive_get_request(int ndims, int epoch, int name, int64_t size, int dtype = 0);
    void receive_dag_now(int epoch, int size, char* serialized_dag);
    void receive_get_request_now(int ndims, int epoch, int name, int64_t size, int dtype);
    // Broadcasts from PE 0 may arrive out of order (e.g. a small GET overtaking a large
    // DAG); epochs are processed in client order, later ones wait here.
    int next_epoch = 0;
    std::map<int, std::function<void()>> early_epochs;
    void epoch_arrived(int epoch, std::function<void()> run);
    void gather(int epoch, int name, int nmeta, int64_t* meta, int64_t size, char* data);
    void barrier_arrive(int epoch);

    // Templated execute_node — dispatched by dtype at call site
    template <int N, typename T = float>
    void execute_node_nd(DAGNode* node, PartitionImpl<N>* partition, PendingComm<N>* comm = nullptr);

    // Determine the decomposition for each array in the DAG.
    // The runtime may later override entries with live_array_meta for arrays
    // that already exist physically from an earlier epoch.
    void compute_decompositions(DAG* dag);

    // Shared
    void* compile_node(DAGNode* node, std::string& error);
    void compile(DAG* dag);
    /// fetch: a get reply of new[]-allocated data, which this takes (Server::send_fetch_reply).
    void reply_to_client(int epoch, int64_t byte_size, char* data, bool fetch = false);
};

/// Result ndims and shape of a REDUCTION/BINCOUNT root (executor_reduction.cpp).
int reduction_result_meta(ASTNode* root,
                          const std::unordered_map<int, ArrayDAGGroup::ArrayMetadata>& meta,
                          std::array<int, 3>& shape_out);

/// Result ndims and shape of a LINALG root (executor_linalg.cpp).
int linalg_result_meta(ASTNode* root,
                       const std::unordered_map<int, ArrayDAGGroup::ArrayMetadata>& meta,
                       std::array<int, 3>& shape_out);
/// Result ndims/shape of a GATHER/EXPAND root (0 for SCATTER), and the ranks of
/// the partitions taking part in an index node (executor_indexing.cpp).
int index_result_meta(ASTNode* root,
                      const std::unordered_map<int, ArrayDAGGroup::ArrayMetadata>& meta,
                      std::array<int, 3>& shape_out);
std::vector<int> index_op_ndims(ASTNode* root);

// ---- Unified Executor (templated on N only) ----

template <int N>
class ArrayDAGExecutorND : public DAGExecutor {
  private:
    PartitionImpl<N>* partition;

  public:
    std::unordered_map<int, PendingComm<N>> pending;
    std::unordered_map<int, ReductionState<N>> red_state;
    std::unordered_map<int, DotState> dot_state;
    std::unordered_map<int, LinalgState<N>> la_state;
    std::unordered_map<int, IndexState<N>> ix_state;
    std::unordered_map<int, ShapeState<N>> shape_state;
    std::unordered_map<int, std::shared_ptr<DsState>> ds_state;
    std::unordered_map<int, std::pair<DAGNode*, int>> upload_wait; // node -> tiles still fetched

    ArrayDAGExecutorND(ArrayDAGGroup* group_, PartitionImpl<N>* partition_)
        : DAGExecutor(group_, N), partition(partition_) {}
    virtual ~ArrayDAGExecutorND() = default;

    void execute_dag_node(DAGNode* node) override;
    void delete_array(int name) override;
    void execute_matmul_node(DAGNode* node);
    void execute_matmatmul_node(DAGNode* node);
    void execute_reduce_node(DAGNode* node);
    void start_realigned_dot(DAGNode* node, int lhs_name, int rhs_name);
    void finish_realigned_dot(PendingComm<N>& comm);
    void post_dot_partial(DAGNode* node, char* contrib, int lhs_name);
    void on_dot_partial(int node_id, char* data, int64_t size);
    void finish_dot(int node_id);
    void execute_cross_set_region_node(DAGNode* node);
    void execute_diag_node(DAGNode* node);
    void execute_tile_node(DAGNode* node);
    void execute_reduction_node(DAGNode* node);
    void on_reduce_partial(int node_id, char* data, int64_t size);
    void on_reduce_final(int node_id);
    void execute_linalg_node(DAGNode* node);
    void on_linalg_msg(int node_id, char* data, int64_t size);
    void on_linalg_device(int node_id, int kind, const int* region, char* buf);
    void execute_creation_node(DAGNode* node);
    void on_upload_tile(int node_id, int name, char* data, int64_t size);
    void finish_creation_node(int node_id);
    void execute_transpose_node(DAGNode* node);
    void execute_shape_node(DAGNode* node);
    void on_shape_msg(int node_id, char* data, int64_t size);
    void on_shape_payload(int node_id, const int* from, char* buf);
    void execute_castscansort_node(DAGNode* node);
    void finish_castscansort_node(PendingComm<N>& comm);
    void execute_ds_node(DAGNode* node);
    void ds_progress_start(int node_id);
    void on_ds_msg(int node_id, char* data, int64_t size);
    void on_ds_data(int node_id, int phase, const int* region_data, char* buf, int64_t size);
    void ds_take_piece(int node_id, int phase, int src, int64_t start, int64_t count, char* buf);
    void ds_sort_progress(int node_id);
    void ds_select_msg(int node_id, char* data, int64_t size);
    void execute_ax_node(DAGNode* node, int in_name, int out_name, int axis, bool arg);
    void ax_take_piece(int node_id, int phase, int src, char* buf, int64_t bytes);
    void ax_progress(int node_id);
    void execute_signal_node(DAGNode* node);
    void finish_signal_node(PendingComm<N>& comm);
    void on_signal_receive(int node_id, int input_index);
    void execute_index_node(DAGNode* node);
    void on_index_msg(int node_id, char* data, int64_t size);
    void on_index_device(int node_id, const int* region, char* buf, int64_t size);
    void index_progress(int node_id);
    void execute_mask_node(DAGNode* node);
    void mask_progress(int node_id);
    void gx_start(DAGNode* node);
    void gx_progress(int node_id);
    void on_comm_done(int node_id);
    void on_matmatmul_receive(int node_id, int input_index);
    void on_matmul_partial(int node_id, RemoteBuffer<N>& partial_buf);
    void matmul_check_finalize(int node_id);
    int ast_visitor(ASTNode* node, DType dtype);
};

// ---- PartitionImpl: all partition logic, independent of Charm++ chare base ----

template <int N>
class PartitionImpl {
    friend class ArrayDAGExecutorND<N>;

  public:
    ArrayDAGExecutorND<N>* executor;
    typename PartitionTraits<N>::ProxyType thisProxy;
    CProxy_ArrayDAGGroup dag_proxy;
    std::unordered_map<int, CTArrayBase<N>*> arrays; // mixed-type array storage
    std::array<int, N> index;                        // N-D chare index (set by wrapper)

#ifndef NDEBUG
    int64_t comm_bytes_sent = 0; // cumulative communication volume (bytes) sent from this chare
#endif

    // Free list for array reuse: retired arrays keyed by dtype and local size; a reused
    // array takes the new region, shape and decomposition.
#ifdef USE_NVIDIA
    // Bounded by retired bytes per process and by free device memory: freeing the surplus
    // costs a cudaFree (a device sync) and a later cudaMalloc per array.
    static constexpr int FREE_LIST_MAX = 64; // max entries per key
#else
    static constexpr int FREE_LIST_MAX = 4; // max entries per key
#endif
    static std::atomic<int64_t>& retired_bytes() {
        return retired_device_bytes();
    }
    /// 1/2 of the device, split among the processes on it (CNUM_FREE_LIST_MB). The large
    /// comm block cache has its own 1/2, so together the caches stay below about 3/4 of the
    /// device (device_cache_room keeps device_reserve() free beyond the floor).
    static int64_t retired_limit() {
#ifdef USE_NVIDIA
        return device_budget(free_list_knob());
#else
        return std::numeric_limits<int64_t>::max();
#endif
    }

    struct FreeKey {
        DType dtype;
        int64_t size;
        bool operator==(const FreeKey& o) const { return dtype == o.dtype && size == o.size; }
    };
    struct FreeKeyHash {
        std::size_t operator()(const FreeKey& k) const {
            return std::hash<int64_t>()(k.size) * 31 + static_cast<int>(k.dtype);
        }
    };
    std::unordered_map<FreeKey, std::vector<CTArrayBase<N>*>, FreeKeyHash> free_arrays;

    static bool device_has_room(int64_t cached) {
#ifdef USE_NVIDIA
        return device_cache_room(cached);
#else
        (void)cached;
        return true;
#endif
    }

    static FreeKey make_free_key(DType dtype, const ArrayRegion<N>& region) {
        return FreeKey{dtype, region.size()};
    }

    /// Move an array from `arrays` into the free list (or delete it if the
    /// free list for its key is full).
    void retire_array(int name) {
        std::lock_guard<std::mutex> lock(free_lists_mutex());
        auto it = arrays.find(name);
        if (it == arrays.end()) {
            DBG_PRINT("[PE %d] Partition<%d> retire_array name=%d: no local buffer\n",
                      CkMyPe(), N, name);
            return;
        }
        CTArrayBase<N>* arr = it->second;
        arrays.erase(it);
        FreeKey key = make_free_key(arr->dtype, arr->region);
        auto& bucket = free_arrays[key];
        int64_t bytes = arr->local_size() * arr->elem_size();
        if (static_cast<int>(bucket.size()) < FREE_LIST_MAX &&
            retired_bytes() + bytes <= retired_limit() && device_has_room(retired_bytes() + bytes)) {
            arr->drop_host();
            arr->retired_at = ++cache_clock();
            bucket.push_back(arr);
            retired_bytes() += bytes;
            DBG_PRINT("[PE %d] Partition<%d> retire_array name=%d: moved to freelist "
                      "(dtype=%d local_size=%lld bucket=%d/%d)\n",
                      CkMyPe(), N, name, static_cast<int>(arr->dtype), (long long)arr->local_size(),
                      static_cast<int>(bucket.size()), FREE_LIST_MAX);
        } else {
            DBG_PRINT("[PE %d] Partition<%d> retire_array name=%d: deleting local buffer "
                      "(dtype=%d local_size=%lld freelist_full=%d)\n",
                      CkMyPe(), N, name, static_cast<int>(arr->dtype), (long long)arr->local_size(),
                      FREE_LIST_MAX);
            if (bucket.empty())
                free_arrays.erase(key);
            delete arr;
        }
    }

    /// Free the retired arrays (release_device_caches); free_lists_mutex held.
    void release_retired() {
        for (auto& [key, bucket] : free_arrays)
            for (auto* arr : bucket) {
                retired_bytes() -= arr->local_size() * arr->elem_size();
                delete arr;
            }
        free_arrays.clear();
    }

    /// cache_clock() of this chare's least recently retired array (max if none);
    /// free_lists_mutex held.
    uint64_t oldest_retired() const {
        uint64_t s = std::numeric_limits<uint64_t>::max();
        for (auto& [key, bucket] : free_arrays)
            if (!bucket.empty())
                s = std::min(s, bucket.front()->retired_at);
        return s;
    }

    void evict_oldest_retired() {
        uint64_t s = oldest_retired();
        for (auto it = free_arrays.begin(); it != free_arrays.end(); ++it) {
            auto& bucket = it->second;
            if (bucket.empty() || bucket.front()->retired_at != s)
                continue;
            CTArrayBase<N>* arr = bucket.front();
            bucket.erase(bucket.begin());
            retired_bytes() -= arr->local_size() * arr->elem_size();
            delete arr;
            if (bucket.empty())
                free_arrays.erase(it);
            return;
        }
    }

    /// Try to pop a reusable buffer from the free list.
    /// Returns nullptr if none available.
    CTArrayBase<N>* try_reuse(DType dtype, const ArrayRegion<N>& region) {
        std::lock_guard<std::mutex> lock(free_lists_mutex());
        auto it = free_arrays.find(make_free_key(dtype, region));
        if (it == free_arrays.end() || it->second.empty())
            return nullptr;
        CTArrayBase<N>* arr = it->second.back();
        it->second.pop_back();
        retired_bytes() -= arr->local_size() * arr->elem_size();
        if (it->second.empty())
            free_arrays.erase(it);
        return arr;
    }

    /// CNUM_POISON_UNINIT=1 (debug): fill buffers allocated without zero-fill with 0xFF
    /// bytes (NaN for floats), so elements the op fails to write show up in tests.
    template <typename T>
    void poison_uninit(Array<N, T>* arr) {
        static const bool on = [] {
            const char* e = getenv("CNUM_POISON_UNINIT");
            return e != nullptr && *e != '\0' && *e != '0';
        }();
        int64_t bytes = arr->local_size() * (int64_t)sizeof(T);
        if (!on || bytes == 0)
            return;
#if defined(USE_NVIDIA)
        cudaMemsetAsync(arr->d_view.data(), 0xFF, bytes, compute_stream_raw);
#elif defined(USE_KOKKOS)
        Kokkos::deep_copy(Kokkos::View<unsigned char*, DeviceSpace, Kokkos::MemoryTraits<
                              Kokkos::Unmanaged>>(
                              reinterpret_cast<unsigned char*>(arr->d_view.data()), bytes),
                          (unsigned char)0xFF);
#else
        memset(arr->data, 0xFF, bytes);
#endif
    }

    /// `zero` false: the caller overwrites every element, so the buffer is not zero-filled.
    template <typename T>
    Array<N, T>* allocate_or_reuse_typed(const ArrayRegion<N>& region,
                                         const std::array<int, N>& global_shape,
                                         int name,
                                         const ArrayDecomp<N>& decomp,
                                         bool zero = true) {
        CTArrayBase<N>* reused = try_reuse(dtype_of<T>(), region);
        if (reused == nullptr) {
            Array<N, T>* arr;
#ifdef USE_NVIDIA
            // zero-filled on the compute stream below, not by a blocking Kokkos init
            device_make_room(region.size() * (int64_t)sizeof(T));
            try {
                arr = new Array<N, T>(region, global_shape, name, decomp, false);
            } catch (const std::exception&) {
                release_device_caches();
                try {
                    arr = new Array<N, T>(region, global_shape, name, decomp, false);
                } catch (const std::exception&) {
                    device_oom(region.size() * (int64_t)sizeof(T));
                }
            }
            if (zero)
                zero_async(arr->d_view.data(), arr->local_size() * sizeof(T));
#else
            arr = new Array<N, T>(region, global_shape, name, decomp, zero);
#endif
            if (!zero)
                poison_uninit(arr);
            return arr;
        }

        auto* arr = static_cast<Array<N, T>*>(reused);
        arr->name = name;
        arr->region = region;
        arr->decomp = decomp;
        arr->global_shape = global_shape;
        arr->global_size = 1;
        for (int d = 0; d < N; ++d)
            arr->global_size *= global_shape[d];
        arr->owner = true;
        arr->dtype = dtype_of<T>();

#ifdef USE_NVIDIA
        compute_after_others(); // e.g. a pack of the retired array on the comm stream
        if (zero)
            zero_async(arr->d_view.data(), arr->local_size() * sizeof(T));
        arr->h_view = {};
#elif defined(USE_KOKKOS)
        if (zero)
            Kokkos::deep_copy(arr->d_view, T(0));
        arr->h_view = {};
#else
        if (zero) {
            T* data = static_cast<T*>(arr->data_ptr());
            for (int64_t i = 0; i < arr->local_size(); ++i)
                data[i] = T(0);
        }
#endif
        if (!zero)
            poison_uninit(arr);
        return arr;
    }

    CTArrayBase<N>* allocate_or_reuse(const ArrayRegion<N>& region,
                                      const std::array<int, N>& global_shape,
                                      int name,
                                      DType dtype,
                                      const ArrayDecomp<N>& decomp,
                                      bool zero = true) {
        CTArrayBase<N>* arr = nullptr;
        cn_dispatch(dtype, [&](auto tag) {
            arr = allocate_or_reuse_typed<decltype(tag)>(region, global_shape, name, decomp, zero);
        });
        return arr;
    }

    template <typename T>
    Array<N, T>* ensure_array_typed(const ArrayRegion<N>& region,
                                    const std::array<int, N>& global_shape,
                                    int name,
                                    const ArrayDecomp<N>& decomp) {
        auto it = arrays.find(name);
        if (it == arrays.end()) {
            auto* arr = allocate_or_reuse_typed<T>(region, global_shape, name, decomp);
            arrays[name] = arr;
            return arr;
        }
        return static_cast<Array<N, T>*>(it->second);
    }

    CTArrayBase<N>* ensure_array(const ArrayRegion<N>& region,
                                 const std::array<int, N>& global_shape,
                                 int name,
                                 DType dtype,
                                 const ArrayDecomp<N>& decomp,
                                 bool zero = true) {
        auto it = arrays.find(name);
        if (it == arrays.end()) {
            auto* arr = allocate_or_reuse(region, global_shape, name, dtype, decomp, zero);
            arrays[name] = arr;
            return arr;
        }
        return it->second;
    }
#ifdef USE_KOKKOS
    // send_id → device ptr, or the pinned host block of a zero-copy staged send
    std::unordered_map<int, void*> pending_sends;
    // Posted device recv buffers, keyed by message identity; nocopydevice passes a null data pointer.
    std::map<std::vector<int>, std::deque<char*>> posted_recv_bufs;
    std::map<std::vector<int>, std::deque<char*>> posted_net_bufs; // the same for receive_net
    unsigned next_send_id = 0;
#ifdef USE_NVIDIA
    cudaStream_t compute_stream_raw;
    cudaStream_t comm_stream_raw;
    Kokkos::Cuda compute_exec;
    Kokkos::Cuda comm_exec;
    cudaEvent_t join_event;
    void join_streams();
    void compute_after_others();
    void default_after_compute();
    void zero_async(void* ptr, int64_t bytes);
#endif
#endif

    /// Return the N-D chare index (stored directly, no delinearization needed).
    std::array<int, N> nd_index() const { return index; }

    /// Callback to delegate contribute() to the owning chare.
    std::function<void(int, void*, CkReduction::reducerType, CkCallback)> contribute_fn;
    void contribute(int size, void* data, CkReduction::reducerType type, CkCallback cb) {
        contribute_fn(size, data, type, cb);
    }

    void init(typename PartitionTraits<N>::ProxyType proxy, std::array<int, N> idx,
              CProxy_ArrayDAGGroup dag_proxy_);
    ~PartitionImpl();

    int create(ArrayRegion<N>* region, int name, DType dtype, const ArrayDecomp<N>& decomp);
    void run();
    /// owned: data is new[]-allocated and passes to this chare (host payloads only).
    void receive_data(int node_id, int input_index, int name, int ndims, int* region_data,
                      int64_t size, char* data, bool owned = false);
#ifdef USE_KOKKOS
    void receive_data(int& node_id, int& input_index, int& name, int& ndims, int*& region_data,
                      int64_t& size, char*& data, CkDeviceBufferPost* devicePost);
    void send_complete(int send_id);
    /// GPU-direct message from another host (gpu_net_route): the post entry gives the network
    /// card a pool block to write into; the payload is copied out on the comm stream, the
    /// block returned, and the copy delivered as receive_data.
    void receive_net(int& node_id, int& input_index, int& name, int& ndims, int*& region_data,
                     int64_t& size, char*& data, CkDeviceBufferPost* devicePost);
    void receive_net(int node_id, int input_index, int name, int ndims, int* region_data,
                     int64_t size, char* data);
    void receive_ipc(int node_id, int input_index, int name, int ndims, int* region_data,
                     int64_t size, int src_node, int slab, int64_t offset, const char* handle,
                     const CkCallback& done);
    void receive_staged(int node_id, int input_index, int name, int ndims, int* region_data,
                        int64_t size, char* data);
    /// Zero-copy staged receive: piece [offset, offset + data.cnt) of a `total`-byte payload
    /// waits in the sender's pinned block `data`. receive_pinned starts fetching it into a
    /// pinned block of this chare; pinned_arrived runs when a piece is there and queues the
    /// host-to-device copy after the last one.
    void receive_pinned(int node_id, int input_index, int name, int ndims, int* region_data,
                        int64_t total, int src, int64_t seq, int64_t offset, CkNcpyBuffer& data);
    void pinned_arrived(const CkNcpyBuffer& piece);
    struct PinnedRecv {
        std::pair<int, int64_t> key;
        int node_id, input_index, name, ndims;
        std::vector<int> region_data;
        char* host = nullptr;
        bool pinned = false; // else new[] (no pinned block to be had)
        int64_t total = 0;
        int64_t got = 0;
    };
    // (source PE, sequence number) -> payload being fetched
    std::map<std::pair<int, int64_t>, PinnedRecv*> pinned_recvs;
    std::unordered_map<int, int64_t> staged_pieces_left; // send_id -> unread pieces, if several
#endif
    void comm_done(int node_id);
    void reduce_result(int node_id, int64_t size, char* data);
    void receive_reduce_partial(int node_id, int64_t size, char* data);
    void receive_linalg(int node_id, int64_t size, char* data);
    void receive_index_msg(int node_id, int64_t size, char* data);
    void receive_shape(int node_id, int64_t size, char* data);
    void receive_upload_tile(int node_id, int name, int64_t size, char* data);
    void receive_frag(int node_id, int kind, int src, int64_t seq, int nmeta, int* meta,
                      int64_t total, int64_t offset, int64_t size, char* data);
    void receive_sort_msg(int node_id, int64_t size, char* data);
    void process_get(int epoch);
    struct FragBuf {
        std::unique_ptr<char[]> data;
        int64_t total = 0;
        int64_t got = 0;
    };
    std::map<std::pair<int, int64_t>, FragBuf> frags; // (source PE, sequence number)
};

/// This PE's chares of each rank (CNUM_MEM_STATS reports).
template <int N>
std::vector<PartitionImpl<N>*>& local_partitions() {
    thread_local std::vector<PartitionImpl<N>*> parts;
    return parts;
}

/// Every PE's chares of each rank in this process (the device budget is per process);
/// guarded by free_lists_mutex().
template <int N>
std::vector<PartitionImpl<N>*>& process_partitions() {
    static std::vector<PartitionImpl<N>*> parts;
    return parts;
}

/// Sends run() to this PE's chares so they look for the next epoch. Each PE wakes its own
/// chares: Charm++ keeps every array broadcast on every PE for a minute or more.
void wake_local_partitions();

/// CNUM_MEM_STATS=1: one line of memory use per PE at each barrier (partition_get.cpp).
void mem_stats_report(ArrayDAGGroup* g, int epoch);
bool mem_stats_on();

/// Frees the retired arrays of every chare of this process; free_lists_mutex held.
inline void release_retired_all() {
    for (auto* p : process_partitions<1>())
        p->release_retired();
    for (auto* p : process_partitions<2>())
        p->release_retired();
    for (auto* p : process_partitions<3>())
        p->release_retired();
}

#ifdef USE_KOKKOS
/// The startup probe lowered the budgets: trim what was cached under the earlier ones.
inline void trim_device_caches() {
    {
        auto& pool = comm_pool();
        std::lock_guard<std::mutex> lock(pool.mu);
        comm_trim_large(pool, device_budget(large_cache_knob()));
        if (pool.cached > device_budget(comm_cache_knob())) {
            for (auto& list : pool.free_lists) {
                for (void* p : list)
                    Kokkos::kokkos_free<DeviceSpace>(p);
                list.clear();
            }
            pool.cached = 0;
        }
    }
    if (retired_device_bytes().load() > device_budget(free_list_knob())) {
        Kokkos::fence("ct_trim_device_caches");
        std::lock_guard<std::mutex> free_lock(free_lists_mutex());
        release_retired_all();
    }
}

inline void release_device_caches() {
    Kokkos::fence("ct_release_device_caches");
    std::lock_guard<std::mutex> free_lock(free_lists_mutex());
    release_retired_all();
    auto& pool = comm_pool();
    std::lock_guard<std::mutex> lock(pool.mu);
    comm_release_all(pool);
#ifdef USE_NVIDIA
    int dev = 0;
    cudaMemPool_t mp;
    if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetDefaultMemPool(&mp, dev) == cudaSuccess)
        cudaMemPoolTrimTo(mp, 0);
#endif
}

/// Frees the least recently freed large block or retired array of this process.
inline bool evict_oldest_cached() {
    uint64_t best = std::numeric_limits<uint64_t>::max();
    std::function<void()> evict;
    auto scan = [&](auto& parts) {
        for (auto* p : parts) {
            uint64_t s = p->oldest_retired();
            if (s < best) {
                best = s;
                evict = [p] { p->evict_oldest_retired(); };
            }
        }
    };
    std::lock_guard<std::mutex> free_lock(free_lists_mutex());
    scan(process_partitions<1>());
    scan(process_partitions<2>());
    scan(process_partitions<3>());
    auto& pool = comm_pool();
    std::lock_guard<std::mutex> lock(pool.mu);
    auto it = comm_oldest_large(pool);
    if (it != pool.free_large.end() && it->second.stamp < best) {
        comm_evict_large(pool, it);
        return true;
    }
    if (!evict)
        return false;
    evict();
    return true;
}

/// Retired arrays and cached large blocks of this process.
inline int64_t device_cached() {
    auto& pool = comm_pool();
    std::lock_guard<std::mutex> lock(pool.mu);
    return retired_device_bytes() + pool.large_cached;
}

inline void device_make_room(int64_t bytes) {
#ifdef USE_NVIDIA
    int64_t need = bytes + device_reserve();
    while (device_cached() > device_cache_floor() && device_free() < need &&
           evict_oldest_cached()) {
    }
#else
    (void)bytes;
#endif
}
#endif

// ---- Thin wrapper chare classes ----

class Partition1D : public CBase_Partition1D {
  public:
    PartitionImpl<1> impl;

    Partition1D(CProxy_ArrayDAGGroup dag_proxy) {
        impl.contribute_fn = [this](int sz, void* d, CkReduction::reducerType t, CkCallback cb) {
            this->contribute(sz, d, t, cb);
        };
        impl.init(thisProxy, {thisIndex}, dag_proxy);
    }
    Partition1D(CkMigrateMessage* m) {}
    ~Partition1D() {}

    void run() { impl.run(); }
    void receive_data(int node_id, int input_index, int name, int ndims, int* region_data,
                      int64_t size, char* data) {
        impl.receive_data(node_id, input_index, name, ndims, region_data, size, data);
    }
#ifdef USE_KOKKOS
    void receive_data(int& node_id, int& input_index, int& name, int& ndims, int*& region_data,
                      int64_t& size, char*& data, CkDeviceBufferPost* devicePost) {
        impl.receive_data(node_id, input_index, name, ndims, region_data, size, data, devicePost);
    }
    void send_complete(CkDataMsg* msg) {
        impl.send_complete(CkGetRefNum(msg));
        CkFreeMsg(msg);
    }
    void receive_net(int& node_id, int& input_index, int& name, int& ndims, int*& region_data,
                     int64_t& size, char*& data, CkDeviceBufferPost* devicePost) {
        impl.receive_net(node_id, input_index, name, ndims, region_data, size, data, devicePost);
    }
    void receive_net(int node_id, int input_index, int name, int ndims, int* region_data,
                     int64_t size, char* data) {
        impl.receive_net(node_id, input_index, name, ndims, region_data, size, data);
    }
    void receive_ipc(int node_id, int input_index, int name, int ndims, int* region_data,
                     int64_t size, int src_node, int slab, int64_t offset, int hsize,
                     char* handle, CkCallback done) {
        impl.receive_ipc(node_id, input_index, name, ndims, region_data, size, src_node, slab,
                         offset, handle, done);
    }
    void receive_staged(int node_id, int input_index, int name, int ndims, int* region_data,
                        int64_t size, char* data) {
        impl.receive_staged(node_id, input_index, name, ndims, region_data, size, data);
    }
    void receive_pinned(int node_id, int input_index, int name, int ndims, int* region_data,
                        int64_t total, int src, int64_t seq, int64_t offset,
                        CkNcpyBuffer data) {
        impl.receive_pinned(node_id, input_index, name, ndims, region_data, total, src, seq,
                            offset, data);
    }
    void pinned_arrived(CkDataMsg* msg) {
        impl.pinned_arrived(*static_cast<const CkNcpyBuffer*>(msg->getData()));
        CkFreeMsg(msg);
    }
#endif
    void comm_done(int node_id) { impl.comm_done(node_id); }
    void reduce_result(int node_id, int64_t size, char* data) {
        impl.reduce_result(node_id, size, data);
    }
    void receive_reduce_partial(int node_id, int64_t size, char* data) {
        impl.receive_reduce_partial(node_id, size, data);
    }
    void receive_linalg(int node_id, int64_t size, char* data) {
        impl.receive_linalg(node_id, size, data);
    }
    void receive_index_msg(int node_id, int64_t size, char* data) {
        impl.receive_index_msg(node_id, size, data);
    }
    void receive_shape(int node_id, int64_t size, char* data) {
        impl.receive_shape(node_id, size, data);
    }
    void receive_upload_tile(int node_id, int name, int64_t size, char* data) {
        impl.receive_upload_tile(node_id, name, size, data);
    }
    void receive_frag(int node_id, int kind, int src, int64_t seq, int nmeta, int* meta,
                      int64_t total, int64_t offset, int64_t size, char* data) {
        impl.receive_frag(node_id, kind, src, seq, nmeta, meta, total, offset, size, data);
    }
    void receive_sort_msg(int node_id, int64_t size, char* data) {
        impl.receive_sort_msg(node_id, size, data);
    }
};

class Partition2D : public CBase_Partition2D {
  public:
    PartitionImpl<2> impl;

    Partition2D(CProxy_ArrayDAGGroup dag_proxy) {
        impl.contribute_fn = [this](int sz, void* d, CkReduction::reducerType t, CkCallback cb) {
            this->contribute(sz, d, t, cb);
        };
        impl.init(thisProxy, {thisIndex.x, thisIndex.y}, dag_proxy);
    }
    Partition2D(CkMigrateMessage* m) {}
    ~Partition2D() {}

    void run() { impl.run(); }
    void receive_data(int node_id, int input_index, int name, int ndims, int* region_data,
                      int64_t size, char* data) {
        impl.receive_data(node_id, input_index, name, ndims, region_data, size, data);
    }
#ifdef USE_KOKKOS
    void receive_data(int& node_id, int& input_index, int& name, int& ndims, int*& region_data,
                      int64_t& size, char*& data, CkDeviceBufferPost* devicePost) {
        impl.receive_data(node_id, input_index, name, ndims, region_data, size, data, devicePost);
    }
    void send_complete(CkDataMsg* msg) {
        impl.send_complete(CkGetRefNum(msg));
        CkFreeMsg(msg);
    }
    void receive_net(int& node_id, int& input_index, int& name, int& ndims, int*& region_data,
                     int64_t& size, char*& data, CkDeviceBufferPost* devicePost) {
        impl.receive_net(node_id, input_index, name, ndims, region_data, size, data, devicePost);
    }
    void receive_net(int node_id, int input_index, int name, int ndims, int* region_data,
                     int64_t size, char* data) {
        impl.receive_net(node_id, input_index, name, ndims, region_data, size, data);
    }
    void receive_ipc(int node_id, int input_index, int name, int ndims, int* region_data,
                     int64_t size, int src_node, int slab, int64_t offset, int hsize,
                     char* handle, CkCallback done) {
        impl.receive_ipc(node_id, input_index, name, ndims, region_data, size, src_node, slab,
                         offset, handle, done);
    }
    void receive_staged(int node_id, int input_index, int name, int ndims, int* region_data,
                        int64_t size, char* data) {
        impl.receive_staged(node_id, input_index, name, ndims, region_data, size, data);
    }
    void receive_pinned(int node_id, int input_index, int name, int ndims, int* region_data,
                        int64_t total, int src, int64_t seq, int64_t offset,
                        CkNcpyBuffer data) {
        impl.receive_pinned(node_id, input_index, name, ndims, region_data, total, src, seq,
                            offset, data);
    }
    void pinned_arrived(CkDataMsg* msg) {
        impl.pinned_arrived(*static_cast<const CkNcpyBuffer*>(msg->getData()));
        CkFreeMsg(msg);
    }
#endif
    void comm_done(int node_id) { impl.comm_done(node_id); }
    void reduce_result(int node_id, int64_t size, char* data) {
        impl.reduce_result(node_id, size, data);
    }
    void receive_reduce_partial(int node_id, int64_t size, char* data) {
        impl.receive_reduce_partial(node_id, size, data);
    }
    void receive_linalg(int node_id, int64_t size, char* data) {
        impl.receive_linalg(node_id, size, data);
    }
    void receive_index_msg(int node_id, int64_t size, char* data) {
        impl.receive_index_msg(node_id, size, data);
    }
    void receive_shape(int node_id, int64_t size, char* data) {
        impl.receive_shape(node_id, size, data);
    }
    void receive_sort_msg(int node_id, int64_t size, char* data) {
        impl.receive_sort_msg(node_id, size, data);
    }
    void receive_upload_tile(int node_id, int name, int64_t size, char* data) {
        impl.receive_upload_tile(node_id, name, size, data);
    }
    void receive_frag(int node_id, int kind, int src, int64_t seq, int nmeta, int* meta,
                      int64_t total, int64_t offset, int64_t size, char* data) {
        impl.receive_frag(node_id, kind, src, seq, nmeta, meta, total, offset, size, data);
    }
};

class Partition3D : public CBase_Partition3D {
  public:
    PartitionImpl<3> impl;

    Partition3D(CProxy_ArrayDAGGroup dag_proxy) {
        impl.contribute_fn = [this](int sz, void* d, CkReduction::reducerType t, CkCallback cb) {
            this->contribute(sz, d, t, cb);
        };
        impl.init(thisProxy, {thisIndex.x, thisIndex.y, thisIndex.z}, dag_proxy);
    }
    Partition3D(CkMigrateMessage* m) {}
    ~Partition3D() {}

    void run() { impl.run(); }
    void receive_data(int node_id, int input_index, int name, int ndims, int* region_data,
                      int64_t size, char* data) {
        impl.receive_data(node_id, input_index, name, ndims, region_data, size, data);
    }
#ifdef USE_KOKKOS
    void receive_data(int& node_id, int& input_index, int& name, int& ndims, int*& region_data,
                      int64_t& size, char*& data, CkDeviceBufferPost* devicePost) {
        impl.receive_data(node_id, input_index, name, ndims, region_data, size, data, devicePost);
    }
    void send_complete(CkDataMsg* msg) {
        impl.send_complete(CkGetRefNum(msg));
        CkFreeMsg(msg);
    }
    void receive_net(int& node_id, int& input_index, int& name, int& ndims, int*& region_data,
                     int64_t& size, char*& data, CkDeviceBufferPost* devicePost) {
        impl.receive_net(node_id, input_index, name, ndims, region_data, size, data, devicePost);
    }
    void receive_net(int node_id, int input_index, int name, int ndims, int* region_data,
                     int64_t size, char* data) {
        impl.receive_net(node_id, input_index, name, ndims, region_data, size, data);
    }
    void receive_ipc(int node_id, int input_index, int name, int ndims, int* region_data,
                     int64_t size, int src_node, int slab, int64_t offset, int hsize,
                     char* handle, CkCallback done) {
        impl.receive_ipc(node_id, input_index, name, ndims, region_data, size, src_node, slab,
                         offset, handle, done);
    }
    void receive_staged(int node_id, int input_index, int name, int ndims, int* region_data,
                        int64_t size, char* data) {
        impl.receive_staged(node_id, input_index, name, ndims, region_data, size, data);
    }
    void receive_pinned(int node_id, int input_index, int name, int ndims, int* region_data,
                        int64_t total, int src, int64_t seq, int64_t offset,
                        CkNcpyBuffer data) {
        impl.receive_pinned(node_id, input_index, name, ndims, region_data, total, src, seq,
                            offset, data);
    }
    void pinned_arrived(CkDataMsg* msg) {
        impl.pinned_arrived(*static_cast<const CkNcpyBuffer*>(msg->getData()));
        CkFreeMsg(msg);
    }
#endif
    void comm_done(int node_id) { impl.comm_done(node_id); }
    void reduce_result(int node_id, int64_t size, char* data) {
        impl.reduce_result(node_id, size, data);
    }
    void receive_reduce_partial(int node_id, int64_t size, char* data) {
        impl.receive_reduce_partial(node_id, size, data);
    }
    void receive_linalg(int node_id, int64_t size, char* data) {
        impl.receive_linalg(node_id, size, data);
    }
    void receive_index_msg(int node_id, int64_t size, char* data) {
        impl.receive_index_msg(node_id, size, data);
    }
    void receive_shape(int node_id, int64_t size, char* data) {
        impl.receive_shape(node_id, size, data);
    }
    void receive_sort_msg(int node_id, int64_t size, char* data) {
        impl.receive_sort_msg(node_id, size, data);
    }
    void receive_upload_tile(int node_id, int name, int64_t size, char* data) {
        impl.receive_upload_tile(node_id, name, size, data);
    }
    void receive_frag(int node_id, int kind, int src, int64_t seq, int nmeta, int* meta,
                      int64_t total, int64_t offset, int64_t size, char* data) {
        impl.receive_frag(node_id, kind, src, seq, nmeta, meta, total, offset, size, data);
    }
};
