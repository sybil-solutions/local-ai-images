#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

struct SpP2PChannel {
    int rank;
    int peer_rank;
    int my_dev;
    int peer_dev;
    size_t slot_bytes;

    uint8_t* send_buf;      // 2 * slot_bytes (local HBM)
    uint8_t* recv_buf;      // 2 * slot_bytes (local HBM, IPC-exported)
    uint8_t* peer_recv_buf; // 2 * slot_bytes (peer HBM, IPC-imported)

    uint64_t* flags;        // [0..1]=my_recv_done, [2..3]=my_slot_free, [4]=err_count
    uint64_t* peer_flags;   // peer flags (IPC-imported)

    cudaStream_t dma_stream;
    cudaEvent_t send_ready_ev[2];
    cudaEvent_t dma_done_ev[2];

    bool peer_attached;
};

__global__ void sp_p2p_signal_kernel(uint64_t* __restrict__ remote_flag, uint64_t val) {
    __threadfence_system();
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(remote_flag), "l"(val) : "memory");
}

__global__ void sp_p2p_wait_kernel(
    const uint64_t* __restrict__ local_flag,
    uint64_t target,
    uint64_t* __restrict__ err_flag,
    int rank,
    int kind
) {
    uint64_t t0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    while (true) {
        uint64_t v;
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(local_flag) : "memory");
        if (v >= target) {
            __threadfence_system();
            return;
        }
        uint64_t now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (now - t0 > 30000000000ULL) {
            printf("[SP_P2P_TIMEOUT] rank=%d kind=%d target=%llu got=%llu\n",
                   rank, kind, (unsigned long long)target, (unsigned long long)v);
            atomicAdd(reinterpret_cast<unsigned long long*>(err_flag), 1ULL);
            return;
        }
        asm volatile("nanosleep.u32 64;");
    }
}

extern "C" {

void* sp_p2p_create(
    int rank,
    int my_dev,
    int peer_dev,
    size_t slot_bytes,
    uint8_t* out_recv_ipc_handle,
    uint8_t* out_flags_ipc_handle,
    uint64_t* out_send_base,
    uint64_t* out_recv_base
) {
    cudaError_t err = cudaSetDevice(my_dev);
    if (err != cudaSuccess) {
        fprintf(stderr, "[sp_p2p] cudaSetDevice(%d) failed: %s\n", my_dev, cudaGetErrorString(err));
        return nullptr;
    }

    int can_access = 0;
    cudaDeviceCanAccessPeer(&can_access, my_dev, peer_dev);
    if (!can_access) {
        fprintf(stderr, "[sp_p2p] P2P not supported between %d and %d\n", my_dev, peer_dev);
        return nullptr;
    }
    err = cudaDeviceEnablePeerAccess(peer_dev, 0);
    if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
        fprintf(stderr, "[sp_p2p] cudaDeviceEnablePeerAccess failed: %s\n", cudaGetErrorString(err));
        return nullptr;
    }
    cudaGetLastError();

    SpP2PChannel* ch = new SpP2PChannel();
    memset(ch, 0, sizeof(*ch));
    ch->rank = rank;
    ch->peer_rank = 1 - rank;
    ch->my_dev = my_dev;
    ch->peer_dev = peer_dev;
    ch->slot_bytes = slot_bytes;

    if (cudaMalloc(&ch->send_buf, 2 * slot_bytes) != cudaSuccess ||
        cudaMalloc(&ch->recv_buf, 2 * slot_bytes) != cudaSuccess ||
        cudaMalloc(&ch->flags, 8 * sizeof(uint64_t)) != cudaSuccess) {
        fprintf(stderr, "[sp_p2p] cudaMalloc failed (slot_bytes=%zu)\n", slot_bytes);
        if (ch->send_buf) cudaFree(ch->send_buf);
        if (ch->recv_buf) cudaFree(ch->recv_buf);
        if (ch->flags) cudaFree(ch->flags);
        delete ch;
        return nullptr;
    }
    cudaMemset(ch->flags, 0, 8 * sizeof(uint64_t));

    cudaIpcMemHandle_t recv_h, flags_h;
    if (cudaIpcGetMemHandle(&recv_h, ch->recv_buf) != cudaSuccess ||
        cudaIpcGetMemHandle(&flags_h, ch->flags) != cudaSuccess) {
        fprintf(stderr, "[sp_p2p] cudaIpcGetMemHandle failed\n");
        cudaFree(ch->send_buf);
        cudaFree(ch->recv_buf);
        cudaFree(ch->flags);
        delete ch;
        return nullptr;
    }
    memcpy(out_recv_ipc_handle, &recv_h, sizeof(cudaIpcMemHandle_t));
    memcpy(out_flags_ipc_handle, &flags_h, sizeof(cudaIpcMemHandle_t));

    int least_prio = 0, greatest_prio = 0;
    cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
    cudaStreamCreateWithPriority(&ch->dma_stream, cudaStreamNonBlocking, greatest_prio);
    for (int i = 0; i < 2; ++i) {
        cudaEventCreateWithFlags(&ch->send_ready_ev[i], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ch->dma_done_ev[i], cudaEventDisableTiming);
    }

    *out_send_base = reinterpret_cast<uint64_t>(ch->send_buf);
    *out_recv_base = reinterpret_cast<uint64_t>(ch->recv_buf);
    return ch;
}

int sp_p2p_attach_peer(
    void* handle,
    const uint8_t* peer_recv_ipc_handle,
    const uint8_t* peer_flags_ipc_handle
) {
    SpP2PChannel* ch = reinterpret_cast<SpP2PChannel*>(handle);
    cudaSetDevice(ch->my_dev);

    cudaIpcMemHandle_t recv_h, flags_h;
    memcpy(&recv_h, peer_recv_ipc_handle, sizeof(cudaIpcMemHandle_t));
    memcpy(&flags_h, peer_flags_ipc_handle, sizeof(cudaIpcMemHandle_t));

    cudaError_t e1 = cudaIpcOpenMemHandle(
        reinterpret_cast<void**>(&ch->peer_recv_buf), recv_h, cudaIpcMemLazyEnablePeerAccess);
    cudaError_t e2 = cudaIpcOpenMemHandle(
        reinterpret_cast<void**>(&ch->peer_flags), flags_h, cudaIpcMemLazyEnablePeerAccess);
    if (e1 != cudaSuccess || e2 != cudaSuccess) {
        fprintf(stderr, "[sp_p2p] cudaIpcOpenMemHandle failed: e1=%s e2=%s\n",
                cudaGetErrorString(e1), cudaGetErrorString(e2));
        return -1;
    }
    ch->peer_attached = true;
    return 0;
}

void sp_p2p_begin_op(void* handle, uint64_t seq, uint64_t compute_stream_u64) {
    SpP2PChannel* ch = reinterpret_cast<SpP2PChannel*>(handle);
    cudaStream_t cstream = reinterpret_cast<cudaStream_t>(compute_stream_u64);
    int slot = static_cast<int>(seq & 1ULL);
    // Signal peer that all earlier kernels on my compute_stream (including consumers
    // of recv_buf[slot] from seq - 2) have finished, so peer may safely DMA seq into it.
    sp_p2p_signal_kernel<<<1, 1, 0, cstream>>>(&ch->peer_flags[2 + slot], seq);
}

void sp_p2p_ring_doorbell(void* handle, uint64_t seq, size_t nbytes, uint64_t compute_stream_u64) {
    SpP2PChannel* ch = reinterpret_cast<SpP2PChannel*>(handle);
    cudaStream_t cstream = reinterpret_cast<cudaStream_t>(compute_stream_u64);
    int slot = static_cast<int>(seq & 1ULL);

    // 1. Wait on dma_stream until compute_stream finishes writing send_buf[slot].
    cudaEventRecord(ch->send_ready_ev[slot], cstream);
    cudaStreamWaitEvent(ch->dma_stream, ch->send_ready_ev[slot], 0);

    // 2. Wait on dma_stream until peer finishes consuming peer_recv_buf[slot] (seq - 2).
    sp_p2p_wait_kernel<<<1, 1, 0, ch->dma_stream>>>(
        &ch->flags[2 + slot], seq, &ch->flags[4], ch->rank, 1);

    // 3. 0-SM PCIe Gen5 Hardware DMA Copy Engine transfer: send_buf[slot] -> peer_recv_buf[slot].
    cudaMemcpyAsync(
        ch->peer_recv_buf + slot * ch->slot_bytes,
        ch->send_buf + slot * ch->slot_bytes,
        nbytes,
        cudaMemcpyDeviceToDevice,
        ch->dma_stream
    );

    // 4. Signal peer that recv_buf[slot] now holds valid data for seq.
    sp_p2p_signal_kernel<<<1, 1, 0, ch->dma_stream>>>(&ch->peer_flags[slot], seq);

    // 5. Record local DMA completion so wait_op guarantees send_buf[slot] is free to reuse.
    cudaEventRecord(ch->dma_done_ev[slot], ch->dma_stream);
}

void sp_p2p_wait_op(void* handle, uint64_t seq, uint64_t compute_stream_u64) {
    SpP2PChannel* ch = reinterpret_cast<SpP2PChannel*>(handle);
    cudaStream_t cstream = reinterpret_cast<cudaStream_t>(compute_stream_u64);
    int slot = static_cast<int>(seq & 1ULL);

    // Wait on compute_stream for peer DMA into my recv_buf[slot] to finish.
    sp_p2p_wait_kernel<<<1, 1, 0, cstream>>>(&ch->flags[slot], seq, &ch->flags[4], ch->rank, 2);
    // Also ensure my own outgoing DMA from send_buf[slot] has completed before reuse.
    cudaStreamWaitEvent(cstream, ch->dma_done_ev[slot], 0);
}

uint64_t sp_p2p_get_err_count(void* handle) {
    SpP2PChannel* ch = reinterpret_cast<SpP2PChannel*>(handle);
    uint64_t val = 0;
    cudaMemcpy(&val, &ch->flags[4], sizeof(uint64_t), cudaMemcpyDeviceToHost);
    return val;
}

void sp_p2p_destroy(void* handle) {
    if (!handle) return;
    SpP2PChannel* ch = reinterpret_cast<SpP2PChannel*>(handle);
    cudaSetDevice(ch->my_dev);
    cudaStreamSynchronize(ch->dma_stream);
    if (ch->peer_attached) {
        if (ch->peer_recv_buf) cudaIpcCloseMemHandle(ch->peer_recv_buf);
        if (ch->peer_flags) cudaIpcCloseMemHandle(ch->peer_flags);
    }
    for (int i = 0; i < 2; ++i) {
        cudaEventDestroy(ch->send_ready_ev[i]);
        cudaEventDestroy(ch->dma_done_ev[i]);
    }
    cudaStreamDestroy(ch->dma_stream);
    if (ch->send_buf) cudaFree(ch->send_buf);
    if (ch->recv_buf) cudaFree(ch->recv_buf);
    if (ch->flags) cudaFree(ch->flags);
    delete ch;
}

} // extern "C"
