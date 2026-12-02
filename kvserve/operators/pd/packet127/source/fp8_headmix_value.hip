#include "fp8_headmix.h"
namespace {
constexpr int Width = 256;
constexpr int Tokens = 256;
constexpr int Page = 64;
constexpr int Lanes = 32;
constexpr int Stripes = Width / Lanes;

__device__ __forceinline__ uint16_t bf_bits(float value) {
    uint32_t bits = __float_as_uint(value);
    return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float bf_value(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float bf_round(float value) {
    return bf_value(bf_bits(value));
}

template<bool ChannelMajor>
__device__ __forceinline__ int64_t physical(int64_t page, int token, int channel) {
    return page * (Page * Width) +
           (ChannelMajor ? channel * Page + token : token * Width + channel);
}

__device__ __forceinline__ int column(int lane, int stripe) {
    return 2 * lane + (stripe / 2) * 64 + (stripe % 2);
}

__device__ __forceinline__ float store_scale(
        uint16_t* minimum, uint16_t* scales, int index, float lo, float hi, int levels) {
    const float scale = bf_round(fmaxf(bf_round(hi - lo), bf_round(1e-5f)) / float(levels - 1));
    minimum[index] = bf_bits(lo);
    scales[index] = bf_bits(scale);
    return scale;
}


__device__ __forceinline__ float inverse_scale(float scale) {
    return 1.0f/scale;
}
__device__ __forceinline__ uint8_t code(float value,float lo,float scale,float inv,int levels) {
    const float diff=bf_round(value-lo);
    const float ratio=bf_round(diff*inv);
    return static_cast<uint8_t>(min(levels-1,max(0,__float2int_rn(ratio))));
}

template<int Threads,int FixedGroups=0>
__device__ __forceinline__ void value_tile(
        const int64_t* pointers, const int64_t* pages, const uint16_t* signs,
        const int* precision, const uint16_t* fp8_bf16,
        uint8_t* codes, uint16_t* minimum, uint16_t* scales, int groups, int block) {
    constexpr int Rows=Threads/Lanes;
    static_assert(Tokens%Rows==0 && Page%Rows==0);
    const int local_row=threadIdx.x/Lanes;
    const int record=block*Rows+local_row;
    // Each block covers up to 16 complete tokens within the same page.
    const int count=FixedGroups>0 ? FixedGroups : groups;
    const int lg=block/(Tokens/Rows), layer=lg/count, group=lg%count;
    const int first_token=(block%(Tokens/Rows))*Rows;
    const int64_t page=pages[group*(Tokens/Page)+first_token/Page];
    const auto* base=reinterpret_cast<const uint8_t*>(pointers[layer])+page*(Page*Width);
    const int token=(first_token%Page)+local_row;
    const int lane=threadIdx.x%Lanes;
    float values[Stripes], lo=INFINITY, hi=-INFINITY;
    #pragma unroll
    for(int d=0;d<Stripes;d++)values[d]=headmix_value(base[column(lane,d)*Page+token]);
    #pragma unroll
    for (int d = 0; d < Stripes; ++d) {
        lo = fminf(lo, values[d]);
        hi = fmaxf(hi, values[d]);
    }
    #pragma unroll
    for (int step = 1; step < Lanes; step *= 2) {
        lo = fminf(lo, __shfl_xor(lo, step, Lanes));
        hi = fmaxf(hi, __shfl_xor(hi, step, Lanes));
    }
    const int levels = precision[layer];
    uint32_t stats = 0;
    float inverse=0.0f;
    if (lane == 0) {
        const float scale = bf_round(fmaxf(bf_round(hi-lo),bf_round(1e-5f))/float(levels-1));
        const uint16_t low = bf_bits(lo), step = bf_bits(scale);
        minimum[record] = low;
        scales[record] = step;
        stats = uint32_t(low) | (uint32_t(step) << 16);
        inverse=inverse_scale(scale);
    }
    stats = __shfl(stats, 0, Lanes);
    inverse=__shfl(inverse,0,Lanes);
    lo = bf_value(static_cast<uint16_t>(stats));
    const float scale = bf_value(static_cast<uint16_t>(stats >> 16));
    #pragma unroll
    for (int d = 0; d < Stripes; d+=2) {
        const uint16_t bits=uint16_t(code(values[d],lo,scale,inverse,levels)) |
                           (uint16_t(code(values[d+1],lo,scale,inverse,levels))<<8);
        __builtin_memcpy(codes+record*Width+column(lane,d),&bits,sizeof(bits));
    }
}

struct QuantPart {const int64_t* pointers;const int* precision;uint8_t* codes;uint16_t* minimum;uint16_t* scales;};
}
namespace {
template<int Threads,int FixedGroups=0>
__global__ __launch_bounds__(Threads) void wide_value(
        QuantPart v, const int64_t* pages, const uint16_t* signs, int groups) {
    value_tile<Threads,FixedGroups>(v.pointers,pages,signs,v.precision,nullptr,
                         v.codes,v.minimum,v.scales,groups,blockIdx.x);
}
}
extern "C" int qwen_value_wide(QuantPart v, const int64_t* pages,
            const uint16_t* signs, int groups, int threads, hipStream_t stream) {
    if (groups<=0) return -1;
    const int tokens=12*groups*256;
    if (threads==128) wide_value<128><<<tokens/4,128,0,stream>>>(v,pages,signs,groups);
    else if (threads==256) wide_value<256><<<tokens/8,256,0,stream>>>(v,pages,signs,groups);
    else if (threads==512 && groups==8) wide_value<512,8><<<tokens/16,512,0,stream>>>(v,pages,signs,groups);
    else if (threads==512) wide_value<512><<<tokens/16,512,0,stream>>>(v,pages,signs,groups);
    else return -2;
    return int(hipGetLastError());
}