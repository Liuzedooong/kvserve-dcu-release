#include <cassert>
#include <cstdint>
#include <hip/hip_runtime.h>

__device__ void check_header(const uint8_t* frame, uint64_t count) {
    if (blockIdx.x == 0 && threadIdx.x < 16) {
        const int i = threadIdx.x;
        const uint8_t expected = i < 4 ? (0x0150424bu >> (8 * i))
                                 : i == 4 ? 4u
                                 : i >= 8 ? (count >> (8 * (i - 8))) : 0u;
        assert(frame[i] == expected);
    }
    return;
}

__device__ uint32_t spread_nibbles(uint32_t word) {
    word &= 0xffffu;
    word = (word | (word << 8)) & 0x00ff00ffu;
    return (word | (word << 4)) & 0x0f0f0f0fu;
}

template <int Words>
__global__ void unpack4(const uint8_t* frame, uint8_t* output, uint64_t count) {
    check_header(frame, count);
    const uint64_t first = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) * Words * 8;
    if (first + Words * 8 <= count) {
        const auto* input = frame + 16 + first / 2;
        if constexpr (Words == 1) {
            const uint32_t packed = *reinterpret_cast<const uint32_t*>(input);
            *reinterpret_cast<uint2*>(output + first) =
                uint2{spread_nibbles(packed), spread_nibbles(packed >> 16)};
        } else {
            const uint4 packed = *reinterpret_cast<const uint4*>(input);
            auto* out = reinterpret_cast<uint4*>(output + first);
            out[0] = uint4{spread_nibbles(packed.x), spread_nibbles(packed.x >> 16),
                           spread_nibbles(packed.y), spread_nibbles(packed.y >> 16)};
            out[1] = uint4{spread_nibbles(packed.z), spread_nibbles(packed.z >> 16),
                           spread_nibbles(packed.w), spread_nibbles(packed.w >> 16)};
        }
    } else {
        for (uint64_t i = first; i < count; ++i)
            output[i] = (frame[16 + i / 2] >> (4 * (i % 2))) & 15;
    }
    return;
}

__global__ void unpack4_unaligned(const uint8_t* frame, uint8_t* output, uint64_t count) {
    check_header(frame, count);
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        output[i] = (frame[16 + i / 2] >> (4 * (i % 2))) & 15;
    return;
}

extern "C" int p1_unpack4(const uint8_t* frame, uint8_t* output, uint64_t count,
                          int words, int threads, hipStream_t stream) {
    if ((words != 1 && words != 4) || (threads != 128 && threads != 256))
        return hipErrorInvalidValue;
    const auto alignment = reinterpret_cast<uintptr_t>(frame) | reinterpret_cast<uintptr_t>(output);
    const uint64_t elements = uint64_t(threads) * words * 8;
    const uint64_t blocks = count ? 1 + (count - 1) / elements : 1;
    if (words == 4 && !(alignment & 15))
        unpack4<4><<<blocks, threads, 0, stream>>>(frame, output, count);
    else if (words == 1 && !(alignment & 7))
        unpack4<1><<<blocks, threads, 0, stream>>>(frame, output, count);
    else
        unpack4_unaligned<<<count ? 1 + (count - 1) / threads : 1, threads, 0, stream>>>(
            frame, output, count);
    return hipGetLastError();
}
