#include <type_traits>
#include <utility>
#include <hip/hip_fp16.h>
#include "qwen-d256-packed.h"
// Qwen FP8 attention cache. Each quantization group covers four 64-token pages.
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {
constexpr int Width = 256;
constexpr int Tokens = 256;
constexpr int Page = 64;
constexpr int Lanes = 32;
constexpr int Stripes = Width / Lanes;

__device__ __forceinline__ uint16_t bf_bits(float value) {
    uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u)
        return static_cast<uint16_t>((bits >> 16) | 0x40u);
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
    return lane * Stripes + stripe;
}


template<bool Finite>
__device__ __forceinline__ uint16_t front_bf_bits(float value) {
    if constexpr (Finite) {
        const uint32_t bits=__float_as_uint(value);
        return uint16_t((bits+0x7fffu+((bits>>16)&1u))>>16);
    }
    return bf_bits(value);
}

template<bool Finite>
__device__ __forceinline__ float front_round(float value) {
    return bf_value(front_bf_bits<Finite>(value));
}

template<bool Finite>
__device__ __forceinline__ void exchange_pair(float& a,float& b,int lane) {
    qwen_packed::butterfly_stripes<Lanes>(a,b,lane,
        [] __device__ (float f) { return front_bf_bits<Finite>(f); },
        [] __device__ (uint16_t bits) { return bf_value(bits); });
}

__device__ __forceinline__ float finite_e5m2(uint8_t bits,uint16_t sign) {
    // Finite E5M2 and IEEE binary16 share the exponent and its bias.
    __half_raw raw;
    raw.x=(uint16_t(bits)<<8)^(sign&0x8000u);
    return __half2float(__half(raw));
}
template<bool Finite>
__device__ __forceinline__ void transform_packed(const uint16_t (&samples)[Stripes/2],
        const uint16_t* signs,const uint16_t* lookup,int lane,float (&values)[Stripes]) {
    #pragma unroll
    for (int i=0;i<Stripes;i+=2) {
        const int d=column(lane,i);
        const uint16_t codes=samples[i/2];
        float a,b;
        if constexpr (Finite) {
            a=finite_e5m2(uint8_t(codes),signs[d]);
            b=finite_e5m2(uint8_t(codes>>8),signs[d+1]);
        } else {
            const uint16_t lo=lookup[uint8_t(codes)]^(signs[d]&0x8000u);
            const uint16_t hi=lookup[uint8_t(codes>>8)]^(signs[d+1]&0x8000u);
            a=bf_value(lo);
            b=bf_value(hi);
        }
        values[i]=a; values[i+1]=b;
    }
    // Eight adjacent lanes of each token live in a single thread.
    // Execute width-2/4/8 stages locally, then width-16 through 256
    // in the wave; the reference BF16 round point at each stage stays.
    #pragma unroll
    for (int step=1;step<Stripes;step*=2) {
        #pragma unroll
        for (int i=0;i<Stripes;++i) if (!(i&step)) {
            const float a=values[i],b=values[i+step];
            values[i]=front_round<Finite>(a+b);
            values[i+step]=front_round<Finite>(a-b);
        }
    }
    #pragma unroll
    for (int i=0;i<Stripes;i+=2) exchange_pair<Finite>(values[i],values[i+1],lane);
    #pragma unroll
    for (int i=0;i<Stripes;++i) values[i]=front_round<Finite>(values[i]*0.0625f);

}

__device__ __forceinline__ void transform_checked(const uint16_t (&samples)[Stripes/2],
        const uint16_t* signs,const uint16_t* lookup,int lane,float (&values)[Stripes]) {
    bool finite=true;
    #pragma unroll
    for (int i=0;i<Stripes/2;++i) {
        const uint16_t bits=samples[i];
        finite &= ((bits&0x7c)!=0x7c) && ((bits&0x7c00)!=0x7c00);
    }
    // A finite E5M2 input cannot overflow in a 256-point FP32/BF16 butterfly.
    // Vote for the complete wave to keep the wave shuffles valid on fallback.
    if (__all(finite)) transform_packed<true>(samples,signs,lookup,lane,values);
    else transform_packed<false>(samples,signs,lookup,lane,values);
}

template<bool ChannelMajor>
__device__ __forceinline__ void forward_row(const uint8_t* row,const uint16_t* signs,
        const uint16_t* lookup,int lane,float (&values)[Stripes]) {
    uint16_t samples[Stripes/2];
    if constexpr (!ChannelMajor) {
        uint2 chunk;
        __builtin_memcpy(&chunk,row+column(lane,0),sizeof(chunk));
        samples[0]=uint16_t(chunk.x);samples[1]=uint16_t(chunk.x>>16);
        samples[2]=uint16_t(chunk.y);samples[3]=uint16_t(chunk.y>>16);
    } else {
        #pragma unroll
        for (int i=0;i<Stripes;i+=2) {
            const int col=column(lane,i);
            samples[i/2]=uint16_t(row[col * Page]) |
                         uint16_t(row[(col + 1) * Page]) << 8;
        }
    }
    transform_checked(samples,signs,lookup,lane,values);
}

template<bool ChannelMajor>
__device__ __forceinline__ void forward(const uint8_t* cache,const int64_t* pages,
        const uint16_t* signs,const uint16_t* lookup,int token,int lane,float (&values)[Stripes]) {
    const auto* row=cache+physical<ChannelMajor>(pages[token/Page],token%Page,0);
    forward_row<ChannelMajor>(row,signs,lookup,lane,values);
}

__device__ __forceinline__ float store_scale(
        uint16_t* minimum, uint16_t* scales, int index, float lo, float hi, int levels) {
    const float scale = bf_round(fmaxf(bf_round(hi - lo), bf_round(1e-5f)) / float(levels - 1));
    minimum[index] = bf_bits(lo);
    scales[index] = bf_bits(scale);
    return scale;
}


// Existing BF16 affine coefficients allow reuse of the FP32 reciprocal.
__device__ __forceinline__ uint8_t code(float value,float lo,float inverse,int levels) {
    const float ratio=bf_round(bf_round(value-lo)*inverse);
    return static_cast<uint8_t>(min(levels,max(0,__float2int_rn(ratio))));
}

template<class F,int... Indices>
__device__ __forceinline__ void static_indices(F fn,std::integer_sequence<int,Indices...>) {
    (fn(std::integral_constant<int,Indices>{}),...);
}

template<int Threads,bool ChannelMajor>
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
    signs += layer * Width;
    const int levels = precision[layer];
    int lane = threadIdx.x % Lanes, row = threadIdx.x / Lanes;
    __shared__ uint32_t extrema[Rows][Width];
    __shared__ float final_lo[Width], final_inverse[Width];
    constexpr int Teams=Threads/Width;
    __shared__ uint32_t partial[Teams * Width];

    uint32_t values_packed[Repeats][Stripes / 2];
    float lo[Stripes], hi[Stripes];
    #pragma unroll
    for (int d = 0; d < Stripes; ++d) {
        lo[d] = INFINITY;
        hi[d] = -INFINITY;
    }
    auto precompute=[&](auto i) {
        float values[Stripes];
        forward<ChannelMajor>(cache, pages, signs, fp8_bf16, row + i * Rows, lane, values);
        #pragma unroll
        for (int d = 0; d < Stripes; ++d) {
            lo[d] = fminf(lo[d], values[d]);
            hi[d] = fmaxf(hi[d], values[d]);
        }
        auto save_pair=[&](auto d) {
            values_packed[i][d]=__float_as_uint(values[2*d])>>16 |
                                (__float_as_uint(values[2*d+1])&0xffff0000u);
        };
        static_indices(save_pair,std::make_integer_sequence<int,Stripes/2>{});
    };
    static_indices(precompute,std::make_integer_sequence<int,Repeats>{});
    #pragma unroll
    for (int d = 0; d < Stripes; ++d) {
        extrema[row][d*Lanes+lane] =
            uint32_t(bf_bits(lo[d])) | (uint32_t(bf_bits(hi[d])) << 16);
    }
    __syncthreads();
    {
        // Each workgroup uses two teams. Each first reduces
        // eight rows and then publishes one pair of BF16 extrema per feature.
        static_assert(Threads==Width*Teams && Teams>=2);
        const int feature=threadIdx.x%Width, team=threadIdx.x/Width;
        float lo=INFINITY,hi=-INFINITY;
        #pragma unroll
        for (int i=0;i<Rows/Teams;++i) {
            const uint32_t p=extrema[team*(Rows/Teams)+i][feature];
            lo=fminf(lo,bf_value(uint16_t(p)));
            hi=fmaxf(hi,bf_value(uint16_t(p>>16)));
        }
        partial[threadIdx.x]=uint32_t(bf_bits(lo))|uint32_t(bf_bits(hi))<<16;
        __syncthreads();
        if (team==0) {
            lo=INFINITY;
            hi=-INFINITY;
            #pragma unroll
            for (int j=0;j<Teams;++j) {
                const uint32_t p=partial[j*Width+feature];
                lo=fminf(lo,bf_value(uint16_t(p)));
                hi=fmaxf(hi,bf_value(uint16_t(p>>16)));
            }
            const int col=column(feature%Lanes,feature/Lanes);
            final_lo[feature]=lo;
            final_inverse[feature]=1.0f/store_scale(minimum,scales,block*Width+col,lo,hi,levels);
        }
    }
    __syncthreads();
    codes += block * Tokens * Width;
    // Keep quantization constants live for only one feature pair.
    auto write_feature=[&](auto pair_index) {
        const int d=2*pair_index;
        const int col=column(lane,d);
        const float a=final_lo[d*Lanes+lane],b=final_lo[(d+1)*Lanes+lane];
        const float ia=final_inverse[d*Lanes+lane],ib=final_inverse[(d+1)*Lanes+lane];
        auto write_row=[&](auto i) {
            const uint32_t values=values_packed[i][pair_index];
            const uint16_t bits=uint16_t(code(bf_value(uint16_t(values)),a,ia,levels))|
                uint16_t(code(bf_value(uint16_t(values>>16)),b,ib,levels))<<8;
            __builtin_memcpy(codes+(row+i*Rows)*Width+col,&bits,sizeof(bits));
        };
        static_indices(write_row,std::make_integer_sequence<int,Repeats>{});
    };
    static_indices(write_feature,std::make_integer_sequence<int,Stripes/2>{});
}

template<int Threads, bool ChannelMajor, int FixedGroups=0>
__device__ __forceinline__ void value_tile(
        const int64_t* pointers, const int64_t* pages, const uint16_t* signs,
        const int* precision, const uint16_t* fp8_bf16,
        uint8_t* codes, uint16_t* minimum, uint16_t* scales, int groups, int block) {
    constexpr int Rows=Threads/Lanes;
    static_assert(Tokens%Rows==0 && Page%Rows==0);
    const int groups_per_layer=FixedGroups>0 ? FixedGroups : groups;
    const int record=block*Rows+threadIdx.x/Lanes;
    const int layer_group=block/(Tokens/Rows);
    const int layer=layer_group/groups_per_layer, group=layer_group%groups_per_layer;
    const int first_token=(block%(Tokens/Rows))*Rows;
    const int64_t page=pages[group*(Tokens/Page)+first_token/Page];
    const auto* base=reinterpret_cast<const uint8_t*>(pointers[layer])+page*(Page*Width);
    const int row_in_page=(first_token%Page)+threadIdx.x/Lanes;
    const auto* row=base+(ChannelMajor ? row_in_page : row_in_page*Width);
    const int lane=threadIdx.x%Lanes;
    float values[Stripes], lo = INFINITY, hi = -INFINITY;
    forward_row<ChannelMajor>(row,signs+layer*Width,fp8_bf16,lane,values);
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
        const float scale = bf_round(fmaxf(bf_round(hi - lo), bf_round(1e-5f)) / float(levels - 1));
        const uint16_t low = bf_bits(lo), step = bf_bits(scale);
        minimum[record] = low;
        scales[record] = step;
        stats = uint32_t(low) | (uint32_t(step) << 16);
        inverse=1.0f/scale;
    }
    stats = __shfl(stats, 0, Lanes);
    inverse = __shfl(inverse, 0, Lanes);
    lo = bf_value(static_cast<uint16_t>(stats));
    uint32_t packed[2]={0,0};
    #pragma unroll
    for(int j=0;j<8;++j) packed[j/4]|=uint32_t(code(values[j],lo,inverse,levels))<<((j%4)*8);
    const uint2 wide=make_uint2(packed[0],packed[1]);
    __builtin_memcpy(codes+record*Width+column(lane,0),&wide,sizeof(wide));

}


struct QuantPart {
    const int64_t* pointers;
    const int* precision;
    uint8_t* codes;
    uint16_t* minimum;
    uint16_t* scales;
};
template<bool Key,bool ChannelMajor,int Threads,int FixedGroups=0>
__global__ __launch_bounds__(Threads) void pack(QuantPart q,const int64_t* pages,
        const uint16_t* signs,const uint16_t* lookup,int groups) {
    if constexpr (Key)
        key_tile<Threads,ChannelMajor>(q.pointers,pages,signs,q.precision,lookup,
                          q.codes,q.minimum,q.scales,groups,blockIdx.x);
    else
        value_tile<Threads,ChannelMajor,FixedGroups>(q.pointers,pages,signs,q.precision,lookup,
                          q.codes,q.minimum,q.scales,groups,blockIdx.x);
}
}

extern "C" int qwen_pack(const int64_t* pointers,const int64_t* pages,
        const uint16_t* signs,const int* precision,const uint16_t* lookup,
        uint8_t* codes,uint16_t* minimum,uint16_t* scales,
        int layers,int groups,int key,int channel_major,hipStream_t stream) {
    if (layers!=12 || groups<=0 || groups>80) return -1;
    const int tiles=layers*groups;
    const QuantPart q{pointers,precision,codes,minimum,scales};
    if (key && channel_major)
        pack<true,true,512><<<tiles,512,0,stream>>>(q,pages,signs,lookup,groups);
    else if (key)
        pack<true,false,512><<<tiles,512,0,stream>>>(q,pages,signs,lookup,groups);
    else if (channel_major && groups==8)
        pack<false,true,128,8><<<tiles*64,128,0,stream>>>(q,pages,signs,lookup,groups);
    else if (channel_major && groups==11)
        pack<false,true,128,11><<<tiles*64,128,0,stream>>>(q,pages,signs,lookup,groups);
    else if (channel_major)
        pack<false,true,128><<<tiles*64,128,0,stream>>>(q,pages,signs,lookup,groups);
    else if (groups==8)
        pack<false,false,512,8><<<tiles*16,512,0,stream>>>(q,pages,signs,lookup,groups);
    else
        pack<false,false,512><<<tiles*16,512,0,stream>>>(q,pages,signs,lookup,groups);
    return int(hipGetLastError());
}

extern "C" int qwen_front_fuses_key() {
    return 1;
}

// Keep the established ABI for integrations with older page runtimes.
extern "C" int qwen_pack_key_split(const int64_t* pointers,const int64_t* pages,
        const uint16_t* signs,const int* precision,const uint16_t* lookup,
        uint8_t* codes,uint16_t* minimum,uint16_t* scales,uint16_t*,
        int layers,int groups,int threads,hipStream_t stream) {
    if (threads!=256 && threads!=512) return -2;
    return qwen_pack(pointers,pages,signs,precision,lookup,codes,minimum,scales,
                     layers,groups,1,0,stream);
}
