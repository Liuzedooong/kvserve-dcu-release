#include "fp8_headmix.h"
#include <type_traits>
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

template<bool ChannelMajor>
__device__ __forceinline__ void forward(const uint8_t* cache,const int64_t* pages,
 const uint16_t*,const uint16_t*,int token,int lane,float (&values)[Stripes]){
 const int64_t page=pages[token/Page];
 #pragma unroll
 for(int d=0;d<Stripes;d++)values[d]=headmix_value(cache[physical<ChannelMajor>(page,token%Page,column(lane,d))]);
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

template<int Threads, bool Packed>
__device__ __forceinline__ void key_tile(
        const int64_t* pointers, const int64_t* pages, const uint16_t* signs,
        const int* precision, const uint16_t* fp8_bf16,
        uint8_t* codes, uint16_t* minimum, uint16_t* scales, int groups, int block) {
    constexpr int Rows = Threads / Lanes;
    constexpr int Repeats = Tokens / Rows;
    int layer = block / groups;
    int group = block % groups;
    const auto* cache = reinterpret_cast<const uint8_t*>(pointers[layer]);
    pages += group * (Tokens / Page);
    const int levels = precision[layer];
    int lane = threadIdx.x % Lanes, row = threadIdx.x / Lanes;
    using Extrema = typename std::conditional<Packed,uint32_t,float>::type;
    __shared__ Extrema lows[Rows][Width];
    __shared__ float highs[Packed ? 1 : Rows][Width];
    __shared__ float final_lo[Width], final_scale[Width], final_inv[Width];
    uint32_t values_packed[Repeats][Stripes / 2];
    float lo[Stripes], hi[Stripes];
    #pragma unroll
    for (int d = 0; d < Stripes; ++d) {
        lo[d] = INFINITY;
        hi[d] = -INFINITY;
    }
    #pragma unroll
    for (int i = 0; i < Repeats; ++i) {
        float values[Stripes];
        forward<false>(cache, pages, signs, fp8_bf16, row + i * Rows, lane, values);
        #pragma unroll
        for (int d = 0; d < Stripes; ++d) {
            lo[d] = fminf(lo[d], values[d]);
            hi[d] = fmaxf(hi[d], values[d]);
        }
        #pragma unroll
        for (int d = 0; d < Stripes / 2; ++d)
            values_packed[i][d] = uint32_t(bf_bits(values[2*d])) |
                                  (uint32_t(bf_bits(values[2*d + 1])) << 16);
    }
    #pragma unroll
    for (int d = 0; d < Stripes; ++d) {
        int col = column(lane,d);
        if constexpr (Packed) {
            lows[row][col] = uint32_t(bf_bits(lo[d])) | (uint32_t(bf_bits(hi[d])) << 16);
        } else {
            lows[row][col] = lo[d];
            highs[row][col] = hi[d];
        }
    }
    __syncthreads();
    if (threadIdx.x < Width) {
        int d = threadIdx.x;
        float a = INFINITY, b = -INFINITY;
        #pragma unroll
        for (int i = 0; i < Rows; ++i) {
            if constexpr (Packed) {
                const uint32_t pair = lows[i][d];
                a = fminf(a, bf_value(uint16_t(pair)));
                b = fmaxf(b, bf_value(uint16_t(pair >> 16)));
            } else {
                a = fminf(a, lows[i][d]);
                b = fmaxf(b, highs[i][d]);
            }
        }
        final_lo[d] = a;
        final_scale[d] = store_scale(minimum, scales, block * Width + d, a, b, levels);
        final_inv[d]=inverse_scale(final_scale[d]);
    }
    __syncthreads();
    codes += block * Tokens * Width;
    #pragma unroll
    for (int i = 0; i < Repeats; ++i) {
        int token = row + i * Rows;
        #pragma unroll
        for (int d = 0; d < Stripes; d+=2) {
            const int col=column(lane,d);
            const uint32_t values=values_packed[i][d/2];
            const uint8_t lo=code(bf_value(uint16_t(values)),final_lo[col],final_scale[col],final_inv[col],levels);
            const uint8_t hi=code(bf_value(uint16_t(values>>16)),final_lo[col+1],final_scale[col+1],final_inv[col+1],levels);
            const uint16_t bits=uint16_t(lo)|(uint16_t(hi)<<8);
            __builtin_memcpy(codes+token*Width+col,&bits,sizeof(bits));
        }
    }
}

struct QuantPart {const int64_t* pointers;const int* precision;uint8_t* codes;uint16_t* minimum;uint16_t* scales;};
template<int Threads>
__global__ __launch_bounds__(Threads) void compact_key(QuantPart k,const int64_t* pages,const uint16_t* unused,int groups){
 key_tile<Threads,true>(k.pointers,pages,unused,k.precision,nullptr,k.codes,k.minimum,k.scales,groups,blockIdx.x);
}
}
extern "C" int qwen_key_packed(QuantPart k, const int64_t* pages,
            const uint16_t* signs, int groups, int threads, hipStream_t stream) {
    if (groups<=0) return -1;
    if (threads==256) compact_key<256><<<12*groups,256,0,stream>>>(k,pages,signs,groups);
    else if (threads==512) compact_key<512><<<12*groups,512,0,stream>>>(k,pages,signs,groups);
    else if (threads==1024) compact_key<1024><<<12*groups,1024,0,stream>>>(k,pages,signs,groups);
    else return -2;
    return int(hipGetLastError());
}
