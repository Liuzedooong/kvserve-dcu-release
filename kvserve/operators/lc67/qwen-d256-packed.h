#include <hip/hip_runtime.h>
#include <stdint.h>
// Pack two independent BF16 stripes at the same lane into one wave exchange.
// The two stripes still use the same rounded butterfly operations as the
// scalar exchange. Combining complete stripes keeps the D256 stage order.
#pragma once

namespace qwen_packed {

__device__ __forceinline__ uint32_t pack_bits(uint16_t lo, uint16_t hi) {
    return uint32_t(lo) | (uint32_t(hi) << 16);
}

template<int Step, typename ToBits, typename FromBits>
__device__ __forceinline__ uint32_t dpp_pair(uint32_t pair,int lane,
                                            ToBits to_bits,FromBits from_bits) {
    constexpr int pattern=(Step<<10)|31;
    const uint32_t other=__hip_ds_swizzle(pair,pattern);
    const float a=from_bits(uint16_t(pair));
    const float b=from_bits(uint16_t(pair>>16));
    const float x=from_bits(uint16_t(other));
    const float y=from_bits(uint16_t(other>>16));
    const bool subtract=(lane&Step)!=0;
    return pack_bits(to_bits(subtract ? x-a : a+x),to_bits(subtract ? y-b : b+y));
}

template<int Lanes, typename ToBits, typename FromBits>
__device__ __forceinline__ void butterfly_stripes(float& lo, float& hi, int lane,
        ToBits to_bits, FromBits from_bits) {
    static_assert(Lanes==32,"DPP permutation expects half waves");
    uint32_t pair=pack_bits(to_bits(lo),to_bits(hi));
    pair=dpp_pair<1>(pair,lane,to_bits,from_bits);
    pair=dpp_pair<2>(pair,lane,to_bits,from_bits);
    pair=dpp_pair<4>(pair,lane,to_bits,from_bits);
    pair=dpp_pair<8>(pair,lane,to_bits,from_bits);
    pair=dpp_pair<16>(pair,lane,to_bits,from_bits);
    lo = from_bits(uint16_t(pair));
    hi = from_bits(uint16_t(pair >> 16));
}

}  // namespace qwen_packed
