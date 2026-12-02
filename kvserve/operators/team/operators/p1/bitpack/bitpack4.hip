#include <cassert>
#include <cstdint>
#include <hip/hip_runtime.h>

__device__ uint32_t pack_four(uint32_t word) {
    word = (word | (word >> 4)) & 0x00ff00ffu;
    return (word | (word >> 8)) & 0xffffu;
}

template <int Vectors>
__global__ void pack4(const uint8_t* input, uint8_t* frame, uint64_t count) {
    const auto index = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto first = index * Vectors * 16;
    if (index < 16) {
        const uint8_t expected = index < 4 ? (0x0150424bu >> (index * 8))
                                 : index == 4 ? 4u
                                 : index >= 8 ? (count >> ((index - 8) * 8)) : 0u;
        frame[index] = expected;
    }
    if constexpr (Vectors > 0) {
        if (first + Vectors * 16 <= count) {
            auto* packed = reinterpret_cast<uint2*>(frame + 16 + first / 2);
            const auto* source = reinterpret_cast<const uint4*>(input + first);
            #pragma unroll
            for (int i = 0; i < Vectors; ++i) {
                const auto v = source[i];
                assert(((v.x | v.y | v.z | v.w) & 0xf0f0f0f0u) == 0);
                packed[i] = uint2{pack_four(v.x) | (pack_four(v.y) << 16),
                                  pack_four(v.z) | (pack_four(v.w) << 16)};
            }
            return;
        }
    }
    const auto start = Vectors ? first : index * 2;
    const auto end = Vectors ? start + Vectors * 16 : start + 2;
    for (auto i = start; i < count && i < end; i += 2) {
        const auto a = input[i];
        const auto b = i + 1 < count ? input[i + 1] : uint8_t(0);
        assert((a | b) < 16);
        frame[16 + i / 2] = a | (b << 4);
    }
    return;
}

extern "C" int p1_pack4(const uint8_t* input, uint8_t* output, uint64_t count,
                        int vectors, int threads, hipStream_t stream) {
    if ((vectors != 1 && vectors != 2 && vectors != 4) || (threads != 128 && threads != 256))
        return hipErrorInvalidValue;
    const auto alignment = reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output);
    if (alignment & 15) {
        const auto elements = uint64_t(threads) * 2;
        pack4<0><<<count ? 1 + (count - 1) / elements : 1, threads, 0, stream>>>(input, output, count);
    } else {
        const auto elements = uint64_t(threads) * vectors * 16;
        const auto blocks = count ? 1 + (count - 1) / elements : 1;
        if (vectors == 1)
            pack4<1><<<blocks, threads, 0, stream>>>(input, output, count);
        else if (vectors == 2)
            pack4<2><<<blocks, threads, 0, stream>>>(input, output, count);
        else
            pack4<4><<<blocks, threads, 0, stream>>>(input, output, count);
    }
    return hipGetLastError();
}
