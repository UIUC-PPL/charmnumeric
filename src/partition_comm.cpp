#include "backend_internal.hpp"
#include "dispatch.hpp"

#include <algorithm>
#include <cstring>
#include <cstdlib>

#ifdef USE_KOKKOS
static std::vector<int> recv_key(int node_id, int input_index, int name, int ndims,
                                 const int* region_data) {
    std::vector<int> key = {node_id, input_index, name, ndims};
    key.insert(key.end(), region_data, region_data + ndims * 3);
    return key;
}
#endif

#ifdef USE_KOKKOS
template <int N>
void PartitionImpl<N>::receive_data(int& node_id, int& input_index, int& name, int& ndims,
                                    int*& region_data, int64_t& size, char*& data,
                                    CkDeviceBufferPost* devicePost) {
    // Post entry method: allocate device buffer for incoming GPU data
    // receive_data later gets a null data pointer, so the buffer is keyed by message identity.
    data = static_cast<char*>(comm_alloc(size));
    posted_recv_bufs[recv_key(node_id, input_index, name, ndims, region_data)].push_back(data);
}

template <int N>
void PartitionImpl<N>::send_complete(int send_id) {
#ifdef USE_NVIDIA
    auto left = staged_pieces_left.find(send_id);
    if (left != staged_pieces_left.end()) {
        if (--left->second > 0)
            return;
        staged_pieces_left.erase(left);
    }
#endif
    auto it = pending_sends.find(send_id);
    if (it != pending_sends.end()) {
#ifdef USE_NVIDIA
        if (!pinned_free(it->second))
#endif
            comm_free(it->second);
        pending_sends.erase(it);
    }
#ifdef USE_NVIDIA
    gpu_ipc_retry();
    gpu_net_retry();
#endif
}

#ifdef USE_NVIDIA
template <int N>
struct CommRecvParam {
    PartitionImpl<N>* partition;
    int node_id, input_index, name, ndims;
    std::vector<int> region_data;
    int64_t size;
    char* buf;
    char* host; // pinned staging block, or nullptr
    CkCallback done;
    char* net = nullptr; // pool block of a GPU-direct receive, or nullptr
};

/// The payload is on this device: release the source, then deliver like receive_data.
template <int N>
static void comm_recv_cb(void* param, void* msg) {
    auto* p = static_cast<CommRecvParam<N>*>(param);
    if (p->host)
        pinned_free(p->host);
    if (p->net)
        gpu_net_free(p->net); // host bookkeeping: the copy out of it has run
    p->done.send();
    p->partition->receive_data(p->node_id, p->input_index, p->name, p->ndims,
                               p->region_data.data(), p->size, p->buf);
    delete p;
}

template <int N>
static CommRecvParam<N>* comm_recv_param(PartitionImpl<N>* partition, int node_id,
                                         int input_index, int name, int ndims,
                                         const int* region_data, int64_t size) {
    return new CommRecvParam<N>{partition, node_id, input_index, name, ndims,
                                std::vector<int>(region_data, region_data + ndims * 3), size,
                                static_cast<char*>(comm_alloc(size)), nullptr,
                                CkCallback(CkCallback::ignore)};
}
#endif

template <int N>
void PartitionImpl<N>::receive_ipc(int node_id, int input_index, int name, int ndims,
                                   int* region_data, int64_t size, int src_node, int slab,
                                   int64_t offset, const char* handle, const CkCallback& done) {
#ifdef USE_NVIDIA
    // slab < 0: a sender in this process passed its device pointer as the offset
    char* src = reinterpret_cast<char*>(offset);
    if (slab >= 0) {
        char* base = gpu_ipc_peer_slab(src_node, slab, handle);
        if (!base)
            return;
        src = base + offset;
    }
    auto* p = comm_recv_param(this, node_id, input_index, name, ndims, region_data, size);
    p->done = done;
    hapiCheck(cudaMemcpyAsync(p->buf, src, size, cudaMemcpyDeviceToDevice, comm_stream_raw));
    CkCallback cb(comm_recv_cb<N>, p);
    hapiAddCallback(comm_stream_raw, &cb);
#else
    CkAbort("receive_ipc: needs an NVIDIA build");
#endif
}

template <int N>
void PartitionImpl<N>::receive_net(int& node_id, int& input_index, int& name, int& ndims,
                                   int*& region_data, int64_t& size, char*& data,
                                   CkDeviceBufferPost* devicePost) {
#ifdef USE_NVIDIA
    // A pool block, whose arena the runtime registers with the network once; past
    // CNUM_GPU_NET_RECV_MB of them in flight, a comm buffer registered for this message.
    if ((data = static_cast<char*>(gpu_net_alloc(size, true)))) {
        gpu_net_count(1, size);
    } else {
        data = static_cast<char*>(comm_alloc(size));
        gpu_net_count(2, size);
    }
    posted_net_bufs[recv_key(node_id, input_index, name, ndims, region_data)].push_back(data);
#else
    CkAbort("receive_net: needs an NVIDIA build");
#endif
}

template <int N>
void PartitionImpl<N>::receive_net(int node_id, int input_index, int name, int ndims,
                                   int* region_data, int64_t size, char* data) {
#ifdef USE_NVIDIA
    // The network completion runs before this entry: the bytes are in the posted buffer.
    auto key = recv_key(node_id, input_index, name, ndims, region_data);
    auto it = posted_net_bufs.find(key);
    if (it == posted_net_bufs.end() || it->second.empty())
        CkAbort("receive_net: no posted device buffer for node=%d input=%d name=%d", node_id,
                input_index, name);
    auto& q = it->second;
    auto pos = data ? std::find(q.begin(), q.end(), data) : q.begin();
    if (pos == q.end())
        CkAbort("receive_net: payload landed in a buffer that was not posted");
    char* buf = *pos;
    q.erase(pos);
    if (q.empty())
        posted_net_bufs.erase(it);
    if (!gpu_net_owns(buf)) {
        // an ordinary comm buffer: deliver it as it is
        receive_data(node_id, input_index, name, ndims, region_data, size, buf);
        return;
    }
    // A pool block goes back as soon as its payload is copied out on the comm stream, so the
    // pool holds only transfers in flight, not payloads waiting for their consumers.
    auto* p = comm_recv_param(this, node_id, input_index, name, ndims, region_data, size);
    p->net = buf;
    hapiCheck(cudaMemcpyAsync(p->buf, buf, size, cudaMemcpyDeviceToDevice, comm_stream_raw));
    CkCallback cb(comm_recv_cb<N>, p);
    hapiAddCallback(comm_stream_raw, &cb);
#else
    CkAbort("receive_net: needs an NVIDIA build");
#endif
}

template <int N>
void PartitionImpl<N>::receive_staged(int node_id, int input_index, int name, int ndims,
                                      int* region_data, int64_t size, char* data) {
#ifdef USE_NVIDIA
    StageStat stat(StageStat::kRecv, size);
    auto* p = comm_recv_param(this, node_id, input_index, name, ndims, region_data, size);
    // pageable source: cudaMemcpyAsync returns once it has consumed the message
    const char* src = data;
    if ((p->host = static_cast<char*>(pinned_alloc(size)))) {
        memcpy(p->host, data, size);
        src = p->host;
    }
    hapiCheck(cudaMemcpyAsync(p->buf, src, size, cudaMemcpyHostToDevice, comm_stream_raw));
    CkCallback cb(comm_recv_cb<N>, p);
    hapiAddCallback(comm_stream_raw, &cb);
#else
    CkAbort("receive_staged: needs an NVIDIA build");
#endif
}

template <int N>
void PartitionImpl<N>::receive_pinned(int node_id, int input_index, int name, int ndims,
                                      int* region_data, int64_t total, int src, int64_t seq,
                                      int64_t offset, CkNcpyBuffer& data) {
#ifdef USE_NVIDIA
    StageStat stat(StageStat::kRecv, 0);
    const int64_t size = static_cast<int64_t>(data.cnt);
    PinnedRecv*& r = pinned_recvs[{src, seq}];
    if (!r) {
        r = new PinnedRecv;
        r->key = {src, seq};
        r->node_id = node_id;
        r->input_index = input_index;
        r->name = name;
        r->ndims = ndims;
        r->region_data.assign(region_data, region_data + ndims * 3);
        r->total = total;
        r->host = static_cast<char*>(pinned_alloc(total));
        r->pinned = r->host != nullptr;
        if (!r->pinned)
            r->host = new char[total];
    }
    if (r->total != total || offset < 0 || offset + size > total)
        CkAbort("receive_pinned: piece [%lld, +%lld) of PE %d's payload %lld does not fit its "
                "%lld bytes", (long long)offset, (long long)size, src, (long long)seq,
                (long long)r->total);
    // Charm++ picks the transfer by the two PEs, as the sender did: a kernel copy from a
    // process of this host (done when get returns), else an RDMA read. Either way both
    // callbacks arrive as messages: pinned_arrived here, send_complete on the sender.
    StagedZc how = findTransferMode(data.pe, CkMyPe()) == CkNcpyMode::CMA ? StagedZc::kCma
                                                                          : StagedZc::kRdma;
    CkNcpyBuffer dest = staged_zc_buffer(how, r->host, offset, size);
    ChareIndex<N> self_ci;
    for (int d = 0; d < N; ++d)
        self_ci.idx[d] = index[d];
    dest.cb = CkCallback(PartitionTraits<N>::CkIndexType::pinned_arrived(nullptr),
                         proxy_at<N>(thisProxy, self_ci));
    dest.setRef(r);
    dest.get(data);
#else
    CkAbort("receive_pinned: needs an NVIDIA build");
#endif
}

template <int N>
void PartitionImpl<N>::pinned_arrived(const CkNcpyBuffer& piece) {
#ifdef USE_NVIDIA
    const int64_t size = static_cast<int64_t>(piece.cnt);
    StageStat stat(StageStat::kRecv, size, true);
    auto* r = static_cast<PinnedRecv*>(const_cast<void*>(piece.ref));
    r->got += size;
    if (r->got < r->total)
        return;
    pinned_recvs.erase(r->key);
    auto* p = comm_recv_param(this, r->node_id, r->input_index, r->name, r->ndims,
                              r->region_data.data(), r->total);
    if (r->pinned)
        p->host = r->host;
    hapiCheck(cudaMemcpyAsync(p->buf, r->host, r->total, cudaMemcpyHostToDevice,
                              comm_stream_raw));
    if (!r->pinned)
        delete[] r->host; // pageable source: cudaMemcpyAsync returned once it had consumed it
    delete r;
    CkCallback cb(comm_recv_cb<N>, p);
    hapiAddCallback(comm_stream_raw, &cb);
#else
    CkAbort("pinned_arrived: needs an NVIDIA build");
#endif
}
#endif

template <int N>
void PartitionImpl<N>::receive_data(int node_id, int input_index, int name, int ndims,
                                    int* region_data, int64_t size, char* data, bool owned) {
#ifdef USE_KOKKOS
    // Payload is already in the buffer from the post entry.
    char* buf = data;
    if (buf == nullptr) {
        auto key = recv_key(node_id, input_index, name, ndims, region_data);
        auto it = posted_recv_bufs.find(key);
        if (it == posted_recv_bufs.end() || it->second.empty())
            CkAbort("receive_data: no posted device buffer for node=%d input=%d name=%d",
                    node_id, input_index, name);
        buf = it->second.front();
        it->second.pop_front();
        if (it->second.empty())
            posted_recv_bufs.erase(it);
    }
    (void)owned;
    // before any other tag test: other tag ranges must stay below LA_DEV_INPUT (1 << 24)
    static_assert(LA_DEV_INPUT == (1 << 24), "LINALG device chunk tags start at 1 << 24");
    if (input_index >= LA_DEV_INPUT) {
        executor->on_linalg_device(node_id, input_index - LA_DEV_INPUT, region_data, buf);
        return;
    }
    if (input_index == IX_DEV_INPUT) {
        executor->on_index_device(node_id, region_data, buf, size);
        return;
    }
#else
    char* buf = data;
    if (!owned) {
        buf = new char[size];
        memcpy(buf, data, size);
    }
#endif
    if (input_index == SHAPE_DEV_INPUT) {
        executor->on_shape_payload(node_id, region_data, buf);
        return;
    }
    if (input_index >= kDsDataTag && input_index < kDsDataTag + kDsDataTags) {
        executor->on_ds_data(node_id, input_index - kDsDataTag, region_data, buf, size);
        return;
    }
    PendingComm<N>& comm = executor->pending[node_id];

    // Unpack region from region_data: [start0, stop0, step0, start1, stop1, step1, ...]
    std::array<int, N> start, stop, step;
    for (int d = 0; d < N; ++d) {
        start[d] = region_data[d * 3 + 0];
        stop[d] = region_data[d * 3 + 1];
        step[d] = region_data[d * 3 + 2];
    }
    ArrayRegion<N> region(start, stop, step);
    if (comm.node != nullptr)
        check_transfer_piece<N>(static_cast<ArrayDAGGroup*>(dag_proxy.ckLocalBranch())->array_meta,
                                comm.node, region);

    comm.remote_buffers[input_index].push_back({buf, region, size});
    if (input_index == RED_FINAL_INPUT) {
        executor->on_reduce_final(node_id);
        return;
    }

    if (comm.incremental) {
        // Incremental mode: compute with this panel immediately
        if constexpr (N == 3)
            executor->on_signal_receive(node_id, input_index);
        else
            executor->on_matmatmul_receive(node_id, input_index);
    }

    if (comm.expected_msgs > 0) {
        comm.expected_msgs--;
        if (comm.expected_msgs == 0)
            executor->on_comm_done(node_id);
    } else {
        comm.expected_msgs--;
    }
}

template <int N>
void PartitionImpl<N>::comm_done(int node_id) {
    executor->on_comm_done(node_id);
}

template <int N>
void PartitionImpl<N>::reduce_result(int node_id, int64_t size, char* data) {
    if constexpr (N == 1)
        executor->on_dot_partial(node_id, data, size);
}

int64_t ct_msg_max_bytes() {
    static const int64_t limit = [] {
        int64_t v = int64_t(1) << 30;
        if (const char* e = getenv("CNUM_MSG_MAX_BYTES")) {
            char* end = nullptr;
            long long x = strtoll(e, &end, 10);
            if (end != e && *end == '\0' && x > 0)
                v = std::min<int64_t>(x, v);
        }
        return v;
    }();
    return limit;
}

int64_t ct_next_frag_seq() {
    static thread_local int64_t seq = 0; // SMP: one per PE thread, keyed with the PE
    return ++seq;
}

template <int N>
void PartitionImpl<N>::receive_frag(int node_id, int kind, int src, int64_t seq, int nmeta,
                                    int* meta, int64_t total, int64_t offset, int64_t size,
                                    char* data) {
    auto key = std::make_pair(src, seq);
    FragBuf& f = frags[key];
    if (!f.data) {
        f.data.reset(new char[total]);
        f.total = total;
    } else if (f.total != total) {
        CkAbort("receive_frag: fragments of PE %d's payload %lld disagree on its size", src,
                (long long)seq);
    }
    memcpy(f.data.get() + offset, data, size);
    f.got += size;
    if (f.got < total)
        return;
    std::unique_ptr<char[]> buf = std::move(f.data);
    frags.erase(key);
    char* b = buf.get();
    switch (kind) {
#ifdef USE_KOKKOS
    case MSG_STAGED: receive_staged(node_id, meta[0], meta[1], meta[2], meta + 3, total, b); break;
#else
    case MSG_DATA:
        receive_data(node_id, meta[0], meta[1], meta[2], meta + 3, total, buf.release(), true);
        break;
#endif
    case MSG_REDUCE_PARTIAL: receive_reduce_partial(node_id, total, b); break;
    case MSG_LINALG: receive_linalg(node_id, total, b); break;
    case MSG_INDEX: receive_index_msg(node_id, total, b); break;
    case MSG_SHAPE: receive_shape(node_id, total, b); break;
    case MSG_UPLOAD_TILE: receive_upload_tile(node_id, meta[0], total, b); break;
    default: CkAbort("receive_frag: unexpected message kind %d", kind);
    }
}

template void PartitionImpl<1>::receive_frag(int, int, int, int64_t, int, int*, int64_t, int64_t,
                                             int64_t, char*);
template void PartitionImpl<2>::receive_frag(int, int, int, int64_t, int, int*, int64_t, int64_t,
                                             int64_t, char*);
template void PartitionImpl<3>::receive_frag(int, int, int, int64_t, int, int*, int64_t, int64_t,
                                             int64_t, char*);

#ifdef USE_KOKKOS
template void PartitionImpl<1>::receive_data(int&, int&, int&, int&, int*&, int64_t&, char*&,
                                             CkDeviceBufferPost*);
template void PartitionImpl<2>::receive_data(int&, int&, int&, int&, int*&, int64_t&, char*&,
                                             CkDeviceBufferPost*);
template void PartitionImpl<3>::receive_data(int&, int&, int&, int&, int*&, int64_t&, char*&,
                                             CkDeviceBufferPost*);

template void PartitionImpl<1>::receive_ipc(int, int, int, int, int*, int64_t, int, int, int64_t,
                                            const char*, const CkCallback&);
template void PartitionImpl<2>::receive_ipc(int, int, int, int, int*, int64_t, int, int, int64_t,
                                            const char*, const CkCallback&);
template void PartitionImpl<3>::receive_ipc(int, int, int, int, int*, int64_t, int, int, int64_t,
                                            const char*, const CkCallback&);

template void PartitionImpl<1>::receive_staged(int, int, int, int, int*, int64_t, char*);
template void PartitionImpl<2>::receive_staged(int, int, int, int, int*, int64_t, char*);
template void PartitionImpl<3>::receive_staged(int, int, int, int, int*, int64_t, char*);

template void PartitionImpl<1>::receive_pinned(int, int, int, int, int*, int64_t, int, int64_t,
                                               int64_t, CkNcpyBuffer&);
template void PartitionImpl<2>::receive_pinned(int, int, int, int, int*, int64_t, int, int64_t,
                                               int64_t, CkNcpyBuffer&);
template void PartitionImpl<3>::receive_pinned(int, int, int, int, int*, int64_t, int, int64_t,
                                               int64_t, CkNcpyBuffer&);
template void PartitionImpl<1>::pinned_arrived(const CkNcpyBuffer&);
template void PartitionImpl<2>::pinned_arrived(const CkNcpyBuffer&);
template void PartitionImpl<3>::pinned_arrived(const CkNcpyBuffer&);

template void PartitionImpl<1>::receive_net(int&, int&, int&, int&, int*&, int64_t&, char*&,
                                            CkDeviceBufferPost*);
template void PartitionImpl<2>::receive_net(int&, int&, int&, int&, int*&, int64_t&, char*&,
                                            CkDeviceBufferPost*);
template void PartitionImpl<3>::receive_net(int&, int&, int&, int&, int*&, int64_t&, char*&,
                                            CkDeviceBufferPost*);
template void PartitionImpl<1>::receive_net(int, int, int, int, int*, int64_t, char*);
template void PartitionImpl<2>::receive_net(int, int, int, int, int*, int64_t, char*);
template void PartitionImpl<3>::receive_net(int, int, int, int, int*, int64_t, char*);

template void PartitionImpl<1>::send_complete(int);
template void PartitionImpl<2>::send_complete(int);
template void PartitionImpl<3>::send_complete(int);
#endif

template void PartitionImpl<1>::receive_data(int, int, int, int, int*, int64_t, char*,
                                             bool);
template void PartitionImpl<2>::receive_data(int, int, int, int, int*, int64_t, char*,
                                             bool);
template void PartitionImpl<3>::receive_data(int, int, int, int, int*, int64_t, char*,
                                             bool);

template void PartitionImpl<1>::comm_done(int);
template void PartitionImpl<2>::comm_done(int);
template void PartitionImpl<3>::comm_done(int);

template void PartitionImpl<1>::reduce_result(int, int64_t, char*);
template void PartitionImpl<2>::reduce_result(int, int64_t, char*);
template void PartitionImpl<3>::reduce_result(int, int64_t, char*);
