// BF16 opt66 mapped completion adapted to the variable-length P/D encoder.
#include <hip/hip_runtime.h>
#include <chrono>
#include <new>

namespace {
struct EncodeCompletion {
    int* host = nullptr;
    int* device = nullptr;
    int device_id = -1;
    hipStream_t stream = nullptr;
    bool pending = false;
    bool poisoned = false;
};

__global__ void publish_lengths(int* box, const int* lengths) {
    box[1] = lengths[0];
    box[2] = lengths[1];
    // The joined frame assembly has finished before the host can observe done.
    __threadfence_system();
    atomicExch(box, 1);
}
}

extern "C" int qwen_completion_create(void** out) {
    if (!out) return -1;
    *out = nullptr;
    auto* box = new (std::nothrow) EncodeCompletion;
    if (!box) return -2;
    auto status = hipGetDevice(&box->device_id);
    if (status == hipSuccess)
        status = hipHostMalloc(reinterpret_cast<void**>(&box->host), 64,
                               hipHostMallocMapped | hipHostMallocCoherent);
    if (status == hipSuccess)
        status = hipHostGetDevicePointer(reinterpret_cast<void**>(&box->device), box->host, 0);
    if (status != hipSuccess) {
        if (box->host) hipHostFree(box->host);
        delete box;
        return int(status);
    }
    box->host[0] = 0;
    *out = box;
    return 0;
}

extern "C" int qwen_completion_wait(void* handle, const int* lengths, int* out,
                                    hipStream_t stream, unsigned timeout_ms) {
    auto* box = static_cast<EncodeCompletion*>(handle);
    if (!box || !lengths || !out || !timeout_ms || box->pending || box->poisoned) return -1;
    int active_device;
    auto status = hipGetDevice(&active_device);
    if (status != hipSuccess) return int(status);
    if (active_device != box->device_id) return -3;
    box->stream = stream;
    box->pending = true;
    __atomic_store_n(box->host, 0, __ATOMIC_RELEASE);
    publish_lengths<<<1,1,0,stream>>>(box->device, lengths);
    status = hipGetLastError();
    if (status != hipSuccess) {
        box->poisoned = true;
        return int(status);
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    unsigned spins = 0;
    while (__atomic_load_n(box->host, __ATOMIC_ACQUIRE) != 1) {
        if ((++spins & 4095u) == 0) {
            status = hipStreamQuery(stream);
            if (status != hipSuccess && status != hipErrorNotReady) {
                box->poisoned = true;
                return int(status);
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                box->poisoned = true;
                return -99;
            }
        }
#if defined(__x86_64__)
        __builtin_ia32_pause();
#endif
    }
    out[0] = box->host[1];
    out[1] = box->host[2];
    box->pending = false;
    return 0;
}

extern "C" int qwen_completion_destroy(void* handle) {
    auto* box = static_cast<EncodeCompletion*>(handle);
    if (!box) return 0;
    int active_device;
    auto status = hipGetDevice(&active_device);
    if (status != hipSuccess) return int(status);
    if (active_device != box->device_id) {
        status = hipSetDevice(box->device_id);
        if (status != hipSuccess) return int(status);
    }
    // An errored request may still have a writer in flight. Keep the mailbox
    // allocated if the runtime cannot prove that its writer has stopped.
    if (box->pending) status = hipStreamSynchronize(box->stream);
    if (status == hipSuccess) status = hipHostFree(box->host);
    const int device_id = box->device_id;
    if (status == hipSuccess) delete box;
    if (active_device != device_id) {
        const auto restore = hipSetDevice(active_device);
        if (status == hipSuccess) status = restore;
    }
    return int(status);
}
