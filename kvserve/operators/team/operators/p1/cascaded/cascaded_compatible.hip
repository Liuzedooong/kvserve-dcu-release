#include <hip/hip_runtime.h>
#include <hipcub/block/block_scan.hpp>

#include <algorithm>
#include <cstdint>
#include <memory>

namespace {
constexpr uint32_t Chunk = 16384, Part = 4096, MaxChunks = 1024, Threads = 256;
constexpr uint64_t Magic = 0x313030534143564bull; // KVCAS001, little endian
constexpr uint32_t Packed = 0x01010000, Raw = 0x01000000; // UCHAR, no RLE or delta
struct Result { uint32_t bytes; uint32_t error; };

struct Context {
    uint32_t* info = nullptr;
    uint32_t* offsets = nullptr;
    Result* device = nullptr;
    Result* host = nullptr;
    ~Context() {
        if (info) (void)hipFree(info);
        if (offsets) (void)hipFree(offsets);
        if (device) (void)hipFree(device);
        if (host) (void)hipHostFree(host);
    }
};

int checked(hipError_t status) {
    return status == hipSuccess ? 0 : 1000 + int(status);
}

__device__ void reduce_word(uint32_t word, uint32_t& lo, uint32_t& hi) {
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const auto v = (word >> (8 * b)) & 255;
        lo = min(lo, v);
        hi = max(hi, v);
    }
    return;
}

__global__ void analyze(const uint8_t* input, uint32_t* info) {
    __shared__ uint32_t lows[4], highs[4];
    const auto v = reinterpret_cast<const uint4*>(input + blockIdx.x * Part)[threadIdx.x];
    uint32_t lo = 255, hi = 0;
    reduce_word(v.x, lo, hi);
    reduce_word(v.y, lo, hi);
    reduce_word(v.z, lo, hi);
    reduce_word(v.w, lo, hi);
    const unsigned lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    #pragma unroll
    for (int step = 32; step; step >>= 1) {
        lo = min(lo, __shfl_xor(lo, step));
        hi = max(hi, __shfl_xor(hi, step));
    }
    if (lane == 0) {
        lows[wave] = lo;
        highs[wave] = hi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        lo = min(min(lows[0], lows[1]), min(lows[2], lows[3]));
        hi = max(max(highs[0], highs[1]), max(highs[2], highs[3]));
        const auto width = hi == lo ? 0u : 32u - __clz(hi - lo);
        info[blockIdx.x] = lo | (width << 8);
    }
    return;
}

__global__ void analyze_wave(const uint8_t* input, uint32_t* info) {
    const unsigned lane = threadIdx.x % 64, part = threadIdx.x / 64;
    const auto* src = reinterpret_cast<const uint4*>(input + blockIdx.x * Chunk + part * Part);
    uint32_t lo = 255, hi = 0;
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const auto v = src[lane + 64 * i];
        reduce_word(v.x, lo, hi);
        reduce_word(v.y, lo, hi);
        reduce_word(v.z, lo, hi);
        reduce_word(v.w, lo, hi);
    }
    #pragma unroll
    for (int step = 32; step; step >>= 1) {
        lo = min(lo, __shfl_xor(lo, step));
        hi = max(hi, __shfl_xor(hi, step));
    }
    if (lane == 0) {
        const auto width = hi == lo ? 0u : 32u - __clz(hi - lo);
        info[blockIdx.x * 4 + part] = lo | (width << 8);
    }
    return;
}

__device__ uint32_t part_bytes(uint32_t descriptor) {
    return 16 + (descriptor >> 8) * (Part / 8);
}

__device__ uint32_t inner_bytes(const uint32_t* info) {
    const auto packed = 8 + part_bytes(info[0]) + part_bytes(info[1]) +
                            part_bytes(info[2]) + part_bytes(info[3]);
    return min(packed, Chunk + 8);
}

template <bool Encode>
__global__ void outer_header(uint8_t* output, const uint8_t* input, uint32_t count,
                             uint32_t capacity, const uint32_t* info,
                             uint32_t* offsets, Result* result) {
    using Scan = hipcub::BlockScan<uint32_t, Threads>;
    __shared__ typename Scan::TempStorage storage;
    __shared__ uint32_t bad;
    const uint32_t meta = 32 + 8 * count;
    if (threadIdx.x == 0) {
        if constexpr (Encode) {
            auto* header = reinterpret_cast<uint64_t*>(output);
            header[0] = Magic;
            header[1] = 1ull | (uint64_t(Chunk) << 32);
            header[2] = count * Chunk;
            header[3] = count;
            bad = 0;
        } else {
            auto* header = reinterpret_cast<const uint64_t*>(input);
            bad = header[0] != Magic || header[1] != (1ull | (uint64_t(Chunk) << 32)) ||
                  header[2] != count * Chunk || header[3] != count;
        }
    }
    __syncthreads();
    uint32_t sizes[4]{}, aligned[4]{}, prefix[4]{}, total = 0;
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const uint32_t index = threadIdx.x * 4 + i;
        if (index < count) {
            if constexpr (Encode) {
                sizes[i] = inner_bytes(info + 4 * index);
                reinterpret_cast<uint64_t*>(output + 32)[index] = sizes[i];
            } else {
                const auto size = reinterpret_cast<const uint64_t*>(input + 32)[index];
                if (size < 8 || size > Chunk + 8)
                    atomicOr(&bad, 1u);
                else
                    sizes[i] = size;
            }
            aligned[i] = (sizes[i] + 7) & ~7u;
        }
    }
    Scan(storage).ExclusiveSum(aligned, prefix, total);
    __syncthreads();
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const uint32_t index = threadIdx.x * 4 + i;
        if (index < count)
            offsets[index] = meta + prefix[i];
    }
    if (threadIdx.x == 0) {
        const bool valid = !bad && (Encode ? meta + total <= capacity : meta + total == capacity);
        result->bytes = valid ? meta + total : 0;
        result->error = valid ? 0 : 1;
    }
    return;
}

__device__ uint32_t pack_four(uint32_t word) {
    word = (word | (word >> 4)) & 0x00ff00ffu;
    return (word | (word >> 8)) & 0xffffu;
}

__device__ uint32_t spread_four(uint32_t word) {
    word &= 0xffffu;
    word = (word | (word << 8)) & 0x00ff00ffu;
    return (word | (word << 4)) & 0x0f0f0f0fu;
}

__device__ uint32_t pack_three(uint32_t word) {
    return (word & 7) | ((word >> 5) & 0x38) | ((word >> 10) & 0x1c0) | ((word >> 15) & 0xe00);
}

__device__ uint32_t spread_three(uint32_t word) {
    return (word & 7) | ((word & 0x38) << 5) | ((word & 0x1c0) << 10) | ((word & 0xe00) << 15);
}

__device__ void pack_eight(uint2 words, uint8_t* dst, uint32_t width, uint32_t base) {
    if (width == 8) {
        *reinterpret_cast<uint2*>(dst) = {words.x ^ 0x80808080u, words.y ^ 0x80808080u};
        return;
    }
    const uint32_t repeated = base * 0x01010101u;
    words.x -= repeated;
    words.y -= repeated;
    if (width == 4) {
        *reinterpret_cast<uint32_t*>(dst) = pack_four(words.x) | (pack_four(words.y) << 16);
    } else if (width == 3) {
        const auto word = pack_three(words.x) | (pack_three(words.y) << 12);
        dst[0] = word;
        dst[1] = word >> 8;
        dst[2] = word >> 16;
    } else {
        uint64_t bits = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            bits |= uint64_t((words.x >> (8 * i)) & 255) << (i * width);
            bits |= uint64_t((words.y >> (8 * i)) & 255) << ((i + 4) * width);
        }
        for (unsigned i = 0; i < width; ++i)
            dst[i] = bits >> (8 * i);
    }
    return;
}

__device__ uint2 unpack_eight(const uint8_t* src, uint32_t width, uint32_t base, uint32_t* error) {
    const uint32_t repeated = base * 0x01010101u;
    if (width == 0)
        return {repeated, repeated};
    if (width == 8 && base == 128) {
        const auto words = *reinterpret_cast<const uint2*>(src);
        return {words.x ^ 0x80808080u, words.y ^ 0x80808080u};
    }
    if (width == 4 && base <= 240) {
        const auto word = *reinterpret_cast<const uint32_t*>(src);
        return {spread_four(word) + repeated, spread_four(word >> 16) + repeated};
    }
    if (width == 3 && base <= 248) {
        const auto word = uint32_t(src[0]) | (uint32_t(src[1]) << 8) | (uint32_t(src[2]) << 16);
        return {spread_three(word) + repeated, spread_three(word >> 12) + repeated};
    }
    uint64_t bits = 0;
    for (unsigned i = 0; i < width; ++i)
        bits |= uint64_t(src[i]) << (8 * i);
    const uint32_t mask = (1u << width) - 1;
    uint2 out{0, 0};
    uint32_t range = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const auto a = uint32_t((bits >> (i * width)) & mask) + base;
        const auto b = uint32_t((bits >> ((i + 4) * width)) & mask) + base;
        range |= a | b;
        out.x |= (a & 255) << (8 * i);
        out.y |= (b & 255) << (8 * i);
    }
    if (width < 8 && range > 255)
        atomicOr(error, 4u);
    return out;
}

template <bool ByChunk>
__global__ void encode_payload(const uint8_t* input, uint8_t* output, const uint32_t* info,
                               const uint32_t* offsets, const Result* result) {
    if (!result->bytes)
        return;
    constexpr unsigned lanes = ByChunk ? 64 : Threads;
    const unsigned lane = threadIdx.x % lanes;
    const unsigned chunk = ByChunk ? blockIdx.x : blockIdx.x / 4;
    const unsigned part = ByChunk ? threadIdx.x / lanes : blockIdx.x % 4;
    const uint32_t* descriptors = info + 4 * chunk;
    auto* outer = output + offsets[chunk];
    const auto* x = reinterpret_cast<const uint2*>(input + chunk * Chunk + part * Part);
    const bool raw = inner_bytes(descriptors) == Chunk + 8;
    if (part == 0 && lane == 0) {
        auto* header = reinterpret_cast<uint32_t*>(outer);
        header[0] = raw ? Raw : Packed;
        header[1] = Chunk;
    }
    if (raw) {
        auto* dst = reinterpret_cast<uint2*>(outer + 8 + part * Part);
        for (unsigned i = lane; i < Part / 8; i += lanes)
            dst[i] = x[i];
    } else {
        uint32_t offset = 8;
        for (unsigned i = 0; i < part; ++i)
            offset += part_bytes(descriptors[i]);
        const uint32_t desc = descriptors[part], width = desc >> 8;
        const uint32_t base = width == 8 ? 128 : desc & 255;
        auto* header = reinterpret_cast<uint32_t*>(outer + offset);
        if (lane == 0) {
            header[0] = part_bytes(desc);
            header[1] = part_bytes(desc) - 8;
            header[2] = base;
            header[3] = Part | (width << 16);
        }
        if (width) {
            auto* dst = outer + offset + 16;
            for (unsigned i = lane; i < Part / 8; i += lanes)
                pack_eight(x[i], dst + i * width, width, base);
        }
    }
    return;
}

__global__ void decode_wave(const uint8_t* frame, uint8_t* output,
                            const uint32_t* offsets, Result* result) {
    if (!result->bytes)
        return;
    const unsigned chunk = blockIdx.x, part = threadIdx.x / 64, lane = threadIdx.x % 64;
    const auto len = reinterpret_cast<const uint64_t*>(frame + 32)[chunk];
    const auto* outer = frame + offsets[chunk];
    const auto* header = reinterpret_cast<const uint32_t*>(outer);
    auto* dst = reinterpret_cast<uint2*>(output + chunk * Chunk + part * Part);
    if (header[0] == Raw && header[1] == Chunk && len == Chunk + 8) {
        const auto* src = reinterpret_cast<const uint2*>(outer + 8 + part * Part);
        for (unsigned i = lane; i < Part / 8; i += 64)
            dst[i] = src[i];
        return;
    }
    __shared__ uint32_t widths[4], bases[4], positions[4];
    __shared__ bool valid;
    if (threadIdx.x == 0) {
        valid = header[0] == Packed && header[1] == Chunk;
        uint32_t pos = 8;
        for (unsigned j = 0; j < 4 && valid; ++j) {
            if (pos + 16 > len) {
                valid = false;
                break;
            }
            const auto* inner = reinterpret_cast<const uint32_t*>(outer + pos);
            const uint32_t w = inner[3] >> 16;
            const uint32_t expected = 16 + (Part / 8) * w;
            valid = w <= 8 && (inner[3] & 65535u) == Part && inner[0] == expected &&
                    inner[1] == expected - 8 && pos + expected <= len;
            positions[j] = pos + 16;
            widths[j] = w;
            bases[j] = inner[2] & 255;
            pos += expected;
        }
        valid = valid && pos == len;
        if (!valid)
            atomicOr(&result->error, 2u);
    }
    __syncthreads();
    if (valid) {
        const auto* src = outer + positions[part];
        const auto width = widths[part], base = bases[part];
        for (unsigned i = lane; i < Part / 8; i += 64)
            dst[i] = unpack_eight(src + i * width, width, base, &result->error);
    }
    return;
}

__global__ void decode_payload(const uint8_t* frame, uint8_t* output,
                               const uint32_t* offsets, Result* result) {
    if (!result->bytes)
        return;
    const unsigned chunk = blockIdx.x / 4, part = blockIdx.x % 4;
    const auto len = reinterpret_cast<const uint64_t*>(frame + 32)[chunk];
    const auto* outer = frame + offsets[chunk];
    const auto* header = reinterpret_cast<const uint32_t*>(outer);
    auto* dst = reinterpret_cast<uint2*>(output + blockIdx.x * Part);
    if (header[0] == Raw && header[1] == Chunk && len == Chunk + 8) {
        const auto* src = reinterpret_cast<const uint2*>(outer + 8 + part * Part);
        for (unsigned i = threadIdx.x; i < Part / 8; i += Threads)
            dst[i] = src[i];
        return;
    }
    __shared__ uint32_t width, base, offset;
    if (threadIdx.x == 0) {
        offset = 0;
        if (header[0] == Packed && header[1] == Chunk) {
            uint32_t pos = 8;
            bool valid = true;
            for (unsigned j = 0; j < 4; ++j) {
                if (pos + 16 > len) {
                    valid = false;
                    break;
                }
                const auto* inner = reinterpret_cast<const uint32_t*>(outer + pos);
                const uint32_t w = inner[3] >> 16;
                const uint32_t expected = 16 + (Part / 8) * w;
                if (w > 8 || (inner[3] & 0xffffu) != Part || inner[0] != expected ||
                    inner[1] != expected - 8 || pos + expected > len) {
                    valid = false;
                    break;
                }
                if (j == part) {
                    offset = pos + 16;
                    width = w;
                    base = inner[2] & 255;
                }
                pos += expected;
            }
            if (!valid || pos != len)
                offset = 0;
        }
        if (!offset)
            atomicOr(&result->error, 2u);
    }
    __syncthreads();
    if (!offset)
        return;
    const auto* src = outer + offset;
    for (unsigned i = threadIdx.x; i < Part / 8; i += Threads)
        dst[i] = unpack_eight(src + i * width, width, base, &result->error);
    return;
}

bool eligible(uint32_t n) {
    return n && n <= MaxChunks * Chunk && n % Chunk == 0;
}

int wait_result(Context& context, hipStream_t stream) {
    auto status = hipGetLastError();
    if (status != hipSuccess) return checked(status);
    status = hipMemcpyAsync(context.host, context.device, sizeof(Result), hipMemcpyDeviceToHost, stream);
    if (status != hipSuccess) return checked(status);
    status = hipStreamSynchronize(stream);
    if (status != hipSuccess) return checked(status);
    return context.host->error;
}
}

extern "C" void* p1_compatible_create() {
    auto ctx = std::make_unique<Context>();
    if (hipMalloc(&ctx->info, MaxChunks * 4 * sizeof(uint32_t)) != hipSuccess ||
        hipMalloc(&ctx->offsets, MaxChunks * sizeof(uint32_t)) != hipSuccess ||
        hipMalloc(&ctx->device, sizeof(Result)) != hipSuccess ||
        hipHostMalloc(&ctx->host, sizeof(Result)) != hipSuccess)
        return nullptr;
    return ctx.release();
}

extern "C" void p1_compatible_destroy(void* context) {
    delete static_cast<Context*>(context);
    return;
}

template <bool ByChunk>
int compatible_encode(void* context, const uint8_t* input, uint32_t bytes,
                                     uint8_t* frame, uint32_t capacity, uint32_t* written,
                                     hipStream_t stream) {
    if (!context || !input || !frame || !written || !eligible(bytes) ||
        capacity < 32 + (bytes / Chunk) * 8 ||
        ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(frame)) & 15))
        return 1;
    const auto count = bytes / Chunk;
    auto& ctx = *static_cast<Context*>(context);
    if constexpr (ByChunk)
        analyze_wave<<<count, Threads, 0, stream>>>(input, ctx.info);
    else
        analyze<<<count * 4, Threads, 0, stream>>>(input, ctx.info);
    outer_header<true><<<1, Threads, 0, stream>>>(frame, nullptr, count, capacity, ctx.info,
                                                 ctx.offsets, ctx.device);
    encode_payload<ByChunk><<<ByChunk ? count : count * 4, Threads, 0, stream>>>(
        input, frame, ctx.info, ctx.offsets, ctx.device);
    const auto rc = wait_result(ctx, stream);
    if (!rc) *written = ctx.host->bytes;
    return rc;
}

template <bool ByChunk>
int compatible_decode(void* context, const uint8_t* frame, uint32_t frame_bytes,
                                     uint8_t* output, uint32_t bytes, hipStream_t stream) {
    if (!context || !frame || !output || !eligible(bytes) || frame_bytes < 32 + (bytes / Chunk) * 8 ||
        ((reinterpret_cast<uintptr_t>(frame) | reinterpret_cast<uintptr_t>(output)) & 7))
        return 1;
    const auto count = bytes / Chunk;
    auto& ctx = *static_cast<Context*>(context);
    outer_header<false><<<1, Threads, 0, stream>>>(nullptr, frame, count, frame_bytes, nullptr,
                                                  ctx.offsets, ctx.device);
    if constexpr (ByChunk)
        decode_wave<<<count, Threads, 0, stream>>>(frame, output, ctx.offsets, ctx.device);
    else
        decode_payload<<<count * 4, Threads, 0, stream>>>(frame, output, ctx.offsets, ctx.device);
    return wait_result(ctx, stream);
}

extern "C" int p1_compatible_encode(void* c, const uint8_t* x, uint32_t n, uint8_t* y,
                                     uint32_t capacity, uint32_t* written, hipStream_t s) {
    return compatible_encode<false>(c, x, n, y, capacity, written, s);
}

extern "C" int p1_compatible_decode(void* c, const uint8_t* x, uint32_t m, uint8_t* y,
                                     uint32_t n, hipStream_t s) {
    return compatible_decode<false>(c, x, m, y, n, s);
}

extern "C" int p1_compatible_encode_wave(void* c, const uint8_t* x, uint32_t n, uint8_t* y,
                                          uint32_t capacity, uint32_t* written, hipStream_t s) {
    return compatible_encode<true>(c, x, n, y, capacity, written, s);
}

extern "C" int p1_compatible_decode_wave(void* c, const uint8_t* x, uint32_t m, uint8_t* y,
                                          uint32_t n, hipStream_t s) {
    return compatible_decode<true>(c, x, m, y, n, s);
}
