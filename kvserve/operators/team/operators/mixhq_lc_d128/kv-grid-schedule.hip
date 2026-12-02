#include <hip/hip_runtime.h>
#include <stdint.h>
#include <cmath>

struct BF {
    uint16_t bits;
    __device__ explicit BF(float x) {
        const uint32_t raw = __float_as_uint(x);
        bits = (raw & 0x7fffffffU)>0x7f800000U ? 0x7fc0U
            : uint16_t((raw+0x7fffU+((raw>>16)&1U))>>16);
    }
    __device__ operator float() const { return __uint_as_float(uint32_t(bits)<<16); }
};
static_assert(sizeof(BF)==2);
namespace {
constexpr int Tokens = 256;
constexpr int Heads = 8;
constexpr int Dim = 128;
constexpr int Width = Heads * Dim;

__device__ __forceinline__ float rounded(float x) { return float(BF(x)); }

__device__ __forceinline__ void load_transform(const int64_t* layer,
    const int64_t* pages, int token, int head, int lane, float (&values)[4]) {
    const auto* cache = reinterpret_cast<const BF*>(layer[0]);
    const auto* signs = reinterpret_cast<const BF*>(layer[1]) + head * Dim;
    const auto* order = reinterpret_cast<const int64_t*>(layer[2]);
    const int64_t offset = pages[token / 64] * layer[5] +
        order[head] * layer[6] + (token % 64) * layer[7];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane + i * 32;
        float a = rounded(float(cache[offset + d]) * float(signs[d]));
        #pragma unroll
        for (int step = 1; step < 32; step *= 2) {
            const float b = __shfl_xor(a, step, 32);
            a = rounded((lane & step) ? b - a : a + b);
        }
        values[i] = a;
    }
    const float a = rounded(values[0] + values[1]);
    const float b = rounded(values[0] - values[1]);
    const float c = rounded(values[2] + values[3]);
    const float d = rounded(values[2] - values[3]);
    constexpr float norm = 0.08838834764831845f;
    values[0] = rounded(rounded(a + c) * norm);
    values[1] = rounded(rounded(b + d) * norm);
    values[2] = rounded(rounded(a - c) * norm);
    values[3] = rounded(rounded(b - d) * norm);
}

__device__ __forceinline__ float write_stats(const int64_t* section,
    int index, float lo, float hi) {
    const BF scale(fmaxf(rounded(hi - lo), rounded(1e-5f)) / float(section[10] - 1));
    reinterpret_cast<BF*>(section[2])[index] = BF(lo);
    reinterpret_cast<BF*>(section[3])[index] = scale;
    reinterpret_cast<BF*>(section[4])[index] = BF(hi);
    reinterpret_cast<BF*>(section[5])[index] = scale;
    return float(scale);
}

// One lane owns a contiguous BF16 pair. The first butterfly is local,
// then each lane exchange carries both rounded BF16 values in one word.
__device__ __forceinline__ uint32_t pack_bf16(float a, float b) {
    return (__float_as_uint(rounded(a)) >> 16) |
        (__float_as_uint(rounded(b)) & 0xffff0000u);
}
__device__ __forceinline__ float low_bf16(uint32_t p) {
    return __uint_as_float(p << 16);
}
__device__ __forceinline__ float high_bf16(uint32_t p) {
    return __uint_as_float(p & 0xffff0000u);
}
template<int Step>
__device__ __forceinline__ uint32_t packed_step(uint32_t values, int lane) {
    constexpr int pattern = (Step << 10) | 31;
    const uint32_t other = __hip_ds_swizzle(values, pattern);
    const float a = low_bf16(values), b = high_bf16(values);
    const float x = low_bf16(other), y = high_bf16(other);
    return (lane & Step) ? pack_bf16(x - a, y - b) : pack_bf16(a + x, b + y);
}

__device__ __forceinline__ void load_transform_packed(const int64_t* layer,
    const int64_t* pages, int token, int head, int lane, float (&values)[4]) {
    const auto* cache = reinterpret_cast<const BF*>(layer[0]);
    const auto* signs = reinterpret_cast<const BF*>(layer[1]) + head * Dim;
    const auto* order = reinterpret_cast<const int64_t*>(layer[2]);
    const int64_t offset = pages[token / 64] * layer[5] +
        order[head] * layer[6] + (token % 64) * layer[7];
    uint32_t pairs[2];
    #pragma unroll
    for (int group = 0; group < 2; ++group) {
        const int d = lane * 2 + group * 64;
        uint32_t x, sign;
        __builtin_memcpy(&x, __builtin_assume_aligned(cache + offset + d, 4), 4);
        __builtin_memcpy(&sign, __builtin_assume_aligned(signs + d, 4), 4);
        const float a = rounded(low_bf16(x) * low_bf16(sign));
        const float b = rounded(high_bf16(x) * high_bf16(sign));
        uint32_t word = pack_bf16(a + b, a - b);
        word = packed_step<1>(word, lane);
        word = packed_step<2>(word, lane);
        word = packed_step<4>(word, lane);
        word = packed_step<8>(word, lane);
        pairs[group] = packed_step<16>(word, lane);
    }
    const float a = low_bf16(pairs[0]), b = high_bf16(pairs[0]);
    const float c = low_bf16(pairs[1]), d = high_bf16(pairs[1]);
    constexpr float norm = 0.08838834764831845f;
    values[0] = rounded(rounded(a + c) * norm);
    values[1] = rounded(rounded(b + d) * norm);
    values[2] = rounded(rounded(a - c) * norm);
    values[3] = rounded(rounded(b - d) * norm);
}

template<bool Packed>
__device__ __forceinline__ int column(int lane, int d) {
    if constexpr (Packed) return 2 * lane + d % 2 + 64 * (d / 2);
    return lane + 32 * d;
}

template<bool Packed>
__device__ __forceinline__ void transform_head(const int64_t* layer,
    const int64_t* pages, int token, int head, int lane, float (&values)[4]) {
    if constexpr (Packed) load_transform_packed(layer, pages, token, head, lane, values);
    else load_transform(layer, pages, token, head, lane, values);
}

// BF16 inputs have <=8 significant bits. A normal BF16 rounding midpoint
// has an odd 9-bit significand. A BF16/BF16 ratio cannot land there, and
// its minimum relative distance is >1/(255*512), far above the combined
// roundoff of FP32 reciprocal/multiply/divide. Ratios too small to be
// normal round to code zero either way. Use the old division outside the
// normal reciprocal band, including nonfinite scales.
template<bool Reciprocal>
__device__ __forceinline__ float inverse_scale(float scale) {
    if constexpr (Reciprocal) {
        if (scale >= 0x1p-30f && scale <= 0x1p30f) return 1.0f / scale;
    }
    return 0.0f;
}

template<bool Reciprocal>
__device__ __forceinline__ uint8_t quantize(float val, float lo, float scale,
    float inverse, int levels) {
    const float diff = rounded(val - lo);
    float ratio;
    if constexpr (Reciprocal) {
        ratio = rounded(inverse > 0.0f ? diff * inverse : diff / scale);
    } else {
        ratio = rounded(diff / scale);
    }
    return uint8_t(min(levels, max(0, __float2int_rn(ratio))));
}

// Fixed-geometry experiments for the Chapter 4 K path.
// All paths reuse the existing BF16 rounding and MixHQ arithmetic.
__device__ __forceinline__ uint32_t bits_pair(float lo, float hi) {
    return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u);
}

template<int Step, bool Quad>
__device__ __forceinline__ uint32_t key_step(uint32_t word, int lane) {
    if constexpr (!Quad || Step > 2) {
        return packed_step<Step>(word, lane);
    } else {
        constexpr int control = Step == 1 ? 0xb1 : 0x4e;
        const uint32_t other = __builtin_amdgcn_mov_dpp(word, control, 0xf, 0xf, false);
        const float a = low_bf16(word), b = high_bf16(word);
        const float x = low_bf16(other), y = high_bf16(other);
        return (lane & Step) ? pack_bf16(x-a,y-b) : pack_bf16(a+x,b+y);
    }
}

template<bool SignBits, bool Quad>
__device__ __forceinline__ uint32_t pair_transform(uint32_t x, uint32_t sign, int lane) {
    float a, b;
    if constexpr (SignBits) {
        // The plan verifies Rademacher signs. Both butterfly outputs are
        // rounded by pack_bf16, including canonicalization of NaN results.
        const uint32_t adjusted = x ^ (sign & 0x80008000u);
        a = low_bf16(adjusted);
        b = high_bf16(adjusted);
    } else {
        a = rounded(low_bf16(x) * low_bf16(sign));
        b = rounded(high_bf16(x) * high_bf16(sign));
    }
    uint32_t word = pack_bf16(a + b, a - b);
    word = key_step<1,Quad>(word, lane);
    word = key_step<2,Quad>(word, lane);
    word = key_step<4,Quad>(word, lane);
    word = key_step<8,Quad>(word, lane);
    return key_step<16,Quad>(word, lane);
}

struct KeyRow {
    const uint32_t* cache;
    const int64_t* pages;
    int64_t page_stride;
    int64_t row_stride;
    uint32_t sign0;
    uint32_t sign1;
};

__device__ __forceinline__ KeyRow key_row(const int64_t* layer, const int64_t* pages,
                                         int head, int lane) {
    const auto* order = reinterpret_cast<const int64_t*>(layer[2]);
    const auto* cache = reinterpret_cast<const BF*>(layer[0]) + order[head] * layer[6];
    const auto* signs = reinterpret_cast<const uint32_t*>(layer[1]) + head * (Dim / 2);
    return {reinterpret_cast<const uint32_t*>(cache) + lane, pages, layer[5] / 2,
            layer[7] / 2, signs[lane], signs[lane + 32]};
}

template<bool SignBits, bool Quad>
__device__ __forceinline__ void key_transform(const KeyRow& row, int token, int lane,
                                               uint32_t (&result)[2]) {
    const auto* src = row.cache + row.pages[token / 64] * row.page_stride
        + (token % 64) * row.row_stride;
    const uint32_t ab = pair_transform<SignBits,Quad>(src[0], row.sign0, lane);
    const uint32_t cd = pair_transform<SignBits,Quad>(src[32], row.sign1, lane);
    const float a = low_bf16(ab), b = high_bf16(ab);
    const float c = low_bf16(cd), d = high_bf16(cd);
    constexpr float norm = 0.08838834764831845f;
    result[0] = pack_bf16(rounded(a + c) * norm, rounded(b + d) * norm);
    result[1] = pack_bf16(rounded(a - c) * norm, rounded(b - d) * norm);
}

__device__ __forceinline__ void key_extrema(const uint32_t (&value)[2],
                                            float (&lo)[4], float (&hi)[4]) {
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        const float x = (d & 1) ? high_bf16(value[d / 2]) : low_bf16(value[d / 2]);
        lo[d] = fminf(lo[d], x);
        hi[d] = fmaxf(hi[d], x);
    }
}

// The bounded path uses the same BF16 round-to-nearest-even arithmetic.
// If either half-wave sees large or nonfinite input, use the reference path.
__device__ __forceinline__ uint32_t round_bits_finite(float x) {
    const uint32_t raw = __float_as_uint(x);
    return raw + 0x7fffu + ((raw >> 16) & 1u);
}

__device__ __forceinline__ uint32_t pair_finite(float a, float b) {
    return (round_bits_finite(a) >> 16) | (round_bits_finite(b) & 0xffff0000u);
}

template<int Step, bool Quad>
__device__ __forceinline__ uint32_t finite_step(uint32_t word, int lane) {
    uint32_t other;
    if constexpr (Quad && Step <= 2) {
        constexpr int control = Step == 1 ? 0xb1 : 0x4e;
        other = __builtin_amdgcn_mov_dpp(word,control,0xf,0xf,false);
    } else {
        other = __hip_ds_swizzle(word,(Step << 10) | 31);
    }
    const float a = low_bf16(word), b = high_bf16(word);
    const float x = low_bf16(other), y = high_bf16(other);
    return (lane & Step) ? pair_finite(x-a,y-b) : pair_finite(a+x,b+y);
}

template<bool Quad>
__device__ __forceinline__ uint32_t finite_half(uint32_t word, int lane) {
    const float a = low_bf16(word), b = high_bf16(word);
    word = pair_finite(a+b,a-b);
    word = finite_step<1,Quad>(word,lane);
    word = finite_step<2,Quad>(word,lane);
    word = finite_step<4,Quad>(word,lane);
    word = finite_step<8,Quad>(word,lane);
    return finite_step<16,Quad>(word,lane);
}


__device__ __forceinline__ uint32_t key_pair_too_large(uint32_t word) {
    // Exponent >=192 or a nonfinite value has bits 14 and 13 set.
    return (word & (word<<1)) & 0x40004000u;
}

__device__ __forceinline__ bool key_pair_bounded(uint32_t word) {
    return key_pair_too_large(word) == 0;
}

template<bool Quad,bool BoundedTransform>
__device__ __forceinline__ bool key_bounded_transform(
        const KeyRow& row,int token,int lane,uint32_t (&result)[2]) {
    const auto* src = row.cache + row.pages[token/64]*row.page_stride
        + (token%64)*row.row_stride;
    const uint32_t x=src[0], y=src[32];
    const bool safe=key_pair_bounded(x)&&key_pair_bounded(y);
    if constexpr (BoundedTransform) {
        if (__all(safe)) {
            const uint32_t ab=finite_half<Quad>(x^(row.sign0&0x80008000u),lane);
            const uint32_t cd=finite_half<Quad>(y^(row.sign1&0x80008000u),lane);
            const float a=low_bf16(ab), b=high_bf16(ab);
            const float c=low_bf16(cd), d=high_bf16(cd);
            constexpr float norm=0.08838834764831845f;
            const uint32_t sum=pair_finite(a+c,b+d), diff=pair_finite(a-c,b-d);
            result[0]=pair_finite(low_bf16(sum)*norm,high_bf16(sum)*norm);
            result[1]=pair_finite(low_bf16(diff)*norm,high_bf16(diff)*norm);
            return true;
        }
    }
    key_transform<true,Quad>(row,token,lane,result);
    return false;
}

__device__ __forceinline__ float key_finite_round(float x) {
    return __uint_as_float(round_bits_finite(x)&0xffff0000u);
}

template<bool Fast>
__device__ __forceinline__ uint8_t key_bounded_quant(float v,float lo,float sc,float iv,int levels) {
    if constexpr (Fast) {
        const float ratio=key_finite_round(key_finite_round(v-lo)*iv);
        return uint8_t(min(levels,max(0,__float2int_rn(ratio))));
    } else {
        return quantize<true>(v,lo,sc,iv,levels);
    }
}

template<int Repeat,int Rows,bool Fast>
__device__ __forceinline__ void key_store_codes(
        uint16_t* q,int row,const uint32_t (&packed)[Repeat][2],
        const float (&mn)[4],const float (&sc)[4],const float (&iv)[4],int levels) {
    #pragma unroll
    for (int i=0;i<Repeat;++i) {
        auto* dst=q+(row+i*Rows)*(Width/2);
        #pragma unroll
        for (int g=0;g<2;++g) {
            const uint32_t pair=packed[i][g];
            const auto a=key_bounded_quant<Fast>(low_bf16(pair),mn[2*g],sc[2*g],iv[2*g],levels);
            const auto b=key_bounded_quant<Fast>(high_bf16(pair),mn[2*g+1],sc[2*g+1],iv[2*g+1],levels);
            dst[32*g]=uint16_t(a)|(uint16_t(b)<<8);
        }
    }
}


template<int Repeat,bool Quad,bool Finite>
__device__ __forceinline__ void key_transform_loaded(uint32_t (&packed)[Repeat][2],
        const KeyRow& input,int lane,float (&lo)[4],float (&hi)[4]) {
    constexpr float norm=0.08838834764831845f;
    #pragma unroll
    for (int i=0;i<Repeat;++i) {
        const uint32_t x=packed[i][0], y=packed[i][1];
        uint32_t ab, cd;
        if constexpr (Finite) {
            ab=finite_half<Quad>(x^(input.sign0&0x80008000u),lane);
            cd=finite_half<Quad>(y^(input.sign1&0x80008000u),lane);
        } else {
            ab=pair_transform<true,Quad>(x,input.sign0,lane);
            cd=pair_transform<true,Quad>(y,input.sign1,lane);
        }
        const float a=low_bf16(ab), b=high_bf16(ab);
        const float c=low_bf16(cd), d=high_bf16(cd);
        if constexpr (Finite) {
            const uint32_t sum=pair_finite(a+c,b+d), diff=pair_finite(a-c,b-d);
            packed[i][0]=pair_finite(low_bf16(sum)*norm,high_bf16(sum)*norm);
            packed[i][1]=pair_finite(low_bf16(diff)*norm,high_bf16(diff)*norm);
        } else {
            packed[i][0]=pack_bf16(rounded(a+c)*norm,rounded(b+d)*norm);
            packed[i][1]=pack_bf16(rounded(a-c)*norm,rounded(b-d)*norm);
        }
        key_extrema(packed[i],lo,hi);
    }
}

template<int Threads, int Tile, bool Split, int Flags = 0>
__global__ __launch_bounds__(Threads) void key_tile(const int64_t* layers, const int64_t* sections,
        const int64_t* heads, const int64_t* pages, uint32_t* data, uint32_t* stats) {
    constexpr int Rows = Threads / 32;
    constexpr bool FastTransform = (Flags & 8) != 0;
    constexpr bool FastQuant = (Flags & 16) != 0;
    constexpr bool Wave = (Flags & 4) != 0;
    constexpr int LdsRows = Rows / (Wave ? 2 : 1);
    constexpr int Repeat = Tile / Rows;
    constexpr int Tiles = Tokens / Tile;
    static_assert(Tile % Rows == 0);
    const int key = blockIdx.x / Tiles, tile = blockIdx.x % Tiles;
    const int head = key % Heads, layer_id = key / Heads;
    const int lane = threadIdx.x % 32, row = threadIdx.x / 32;
    const auto* layer = layers + layer_id * 11;
    const KeyRow input = key_row(layer, pages, head, lane);
    const auto* map = heads + key * 2;
    const auto* section = sections + map[0] * 12;
    __shared__ uint32_t extrema[LdsRows][Dim];
    __shared__ float final_lo[Split ? 1 : Dim], scale[Split ? 1 : Dim], inverse[Split ? 1 : Dim];
    uint32_t packed[Split ? 1 : Repeat][2];
    bool rows_bounded = true;
    float lo[4] = {INFINITY, INFINITY, INFINITY, INFINITY};
    float hi[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    if constexpr (Flags & 32) {
        static_assert(!Split && Tiles==1);
        uint32_t bad=0;
        #pragma unroll
        for (int i=0;i<Repeat;++i) {
            const int token=row+i*Rows;
            const auto* src=input.cache+input.pages[token/64]*input.page_stride
                             +(token%64)*input.row_stride;
            packed[i][0]=src[0];
            packed[i][1]=src[32];
            bad |= key_pair_too_large(packed[i][0])|key_pair_too_large(packed[i][1]);
        }
        rows_bounded=__all(bad==0);
        if (rows_bounded) key_transform_loaded<Repeat,(Flags&2)!=0,true>(packed,input,lane,lo,hi);
        else key_transform_loaded<Repeat,(Flags&2)!=0,false>(packed,input,lane,lo,hi);
    } else {
    #pragma unroll
    for (int i = 0; i < Repeat; ++i) {
        const int token = tile * Tile + row + i * Rows;
        uint32_t x[2];
        if constexpr (FastTransform) {
            const bool bounded=key_bounded_transform<(Flags&2)!=0,true>(input,token,lane,x);
            if constexpr (FastQuant) rows_bounded &= bounded;
        } else {
            key_transform<true,(Flags&2)!=0>(input,token,lane,x);
        }
        key_extrema(x, lo, hi);
        if constexpr (Split) {
            auto* dst = data + (key * Tokens + token) * (Dim / 2) + lane;
            dst[0] = x[0];
            dst[32] = x[1];
        } else {
            packed[i][0] = x[0];
            packed[i][1] = x[1];
        }
    }
    }
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        uint32_t e = bits_pair(lo[d], hi[d]);
        if constexpr (Wave) {
            const uint32_t other = __shfl_xor(e,32,64);
            e = bits_pair(fminf(lo[d],low_bf16(other)),fmaxf(hi[d],high_bf16(other)));
            if ((row & 1) == 0)
                extrema[row/2][column<true>(lane,d)] = e;
        } else {
            extrema[row][column<true>(lane,d)] = e;
        }
    }
    __syncthreads();
    if (threadIdx.x < Dim) {
        const int d = threadIdx.x;
        float minval = INFINITY, maxval = -INFINITY;
        #pragma unroll
        for (int r = 0; r < LdsRows; ++r) {
            const uint32_t e = extrema[r][d];
            minval = fminf(minval, low_bf16(e));
            maxval = fmaxf(maxval, high_bf16(e));
        }
        if constexpr (Split) {
            stats[(key * Tiles + tile) * Dim + d] = bits_pair(minval, maxval);
        } else {
            final_lo[d] = minval;
            scale[d] = write_stats(section, map[1] * Dim + d, minval, maxval);
            inverse[d] = inverse_scale<true>(scale[d]);
        }
    }
    if constexpr (!Split) {
        __syncthreads();
        const int levels = section[10];
        float mn[4], sc[4], iv[4];
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            const int col = column<true>(lane, d);
            mn[d] = final_lo[col];
            sc[d] = scale[col];
            iv[d] = inverse[col];
        }
        auto* q = reinterpret_cast<uint16_t*>(layer[4]) + head * (Dim / 2) + lane;
        if constexpr (FastQuant) {
            bool quant_safe=rows_bounded;
            #pragma unroll
            for (int i=0;i<4;++i)
                quant_safe &= iv[i]>0.0f && fabsf(mn[i])<0x1p90f;
            if (__all(quant_safe)) {
                key_store_codes<Repeat,Rows,true>(q,row,packed,mn,sc,iv,levels);
                return;
            }
        }
        key_store_codes<Repeat,Rows,false>(q,row,packed,mn,sc,iv,levels);
    }
}

template<int Threads, int Tile, bool Split, int Flags = 0>
__device__ __forceinline__ void key_front_in_grid(const int64_t* layers, const int64_t* sections,
        const int64_t* heads, const int64_t* pages, uint32_t* data,uint32_t* stats,int logical) {
    constexpr int Rows = Threads / 32;
    constexpr bool FastTransform = (Flags & 8) != 0;
    constexpr bool FastQuant = (Flags & 16) != 0;
    constexpr bool Wave = (Flags & 4) != 0;
    constexpr int LdsRows = Rows / (Wave ? 2 : 1);
    constexpr int Repeat = Tile / Rows;
    constexpr int Tiles = Tokens / Tile;
    static_assert(Tile % Rows == 0);
    const int key = logical / Tiles, tile = logical % Tiles;
    const int head = key % Heads, layer_id = key / Heads;
    const int lane = threadIdx.x % 32, row = threadIdx.x / 32;
    const auto* layer = layers + layer_id * 11;
    const KeyRow input = key_row(layer, pages, head, lane);
    const auto* map = heads + key * 2;
    const auto* section = sections + map[0] * 12;
    __shared__ uint32_t extrema[LdsRows][Dim];
    __shared__ float final_lo[Split ? 1 : Dim], scale[Split ? 1 : Dim], inverse[Split ? 1 : Dim];
    uint32_t packed[Split ? 1 : Repeat][2];
    bool rows_bounded = true;
    float lo[4] = {INFINITY, INFINITY, INFINITY, INFINITY};
    float hi[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    if constexpr (Flags & 32) {
        static_assert(!Split && Tiles==1);
        uint32_t bad=0;
        #pragma unroll
        for (int i=0;i<Repeat;++i) {
            const int token=row+i*Rows;
            const auto* src=input.cache+input.pages[token/64]*input.page_stride
                             +(token%64)*input.row_stride;
            packed[i][0]=src[0];
            packed[i][1]=src[32];
            bad |= key_pair_too_large(packed[i][0])|key_pair_too_large(packed[i][1]);
        }
        rows_bounded=__all(bad==0);
        if (rows_bounded) key_transform_loaded<Repeat,(Flags&2)!=0,true>(packed,input,lane,lo,hi);
        else key_transform_loaded<Repeat,(Flags&2)!=0,false>(packed,input,lane,lo,hi);
    } else {
    #pragma unroll
    for (int i = 0; i < Repeat; ++i) {
        const int token = tile * Tile + row + i * Rows;
        uint32_t x[2];
        if constexpr (FastTransform) {
            const bool bounded=key_bounded_transform<(Flags&2)!=0,true>(input,token,lane,x);
            if constexpr (FastQuant) rows_bounded &= bounded;
        } else {
            key_transform<true,(Flags&2)!=0>(input,token,lane,x);
        }
        key_extrema(x, lo, hi);
        if constexpr (Split) {
            auto* dst = data + (key * Tokens + token) * (Dim / 2) + lane;
            dst[0] = x[0];
            dst[32] = x[1];
        } else {
            packed[i][0] = x[0];
            packed[i][1] = x[1];
        }
    }
    }
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        uint32_t e = bits_pair(lo[d], hi[d]);
        if constexpr (Wave) {
            const uint32_t other = __shfl_xor(e,32,64);
            e = bits_pair(fminf(lo[d],low_bf16(other)),fmaxf(hi[d],high_bf16(other)));
            if ((row & 1) == 0)
                extrema[row/2][column<true>(lane,d)] = e;
        } else {
            extrema[row][column<true>(lane,d)] = e;
        }
    }
    __syncthreads();
    if (threadIdx.x < Dim) {
        const int d = threadIdx.x;
        float minval = INFINITY, maxval = -INFINITY;
        #pragma unroll
        for (int r = 0; r < LdsRows; ++r) {
            const uint32_t e = extrema[r][d];
            minval = fminf(minval, low_bf16(e));
            maxval = fmaxf(maxval, high_bf16(e));
        }
        if constexpr (Split) {
            stats[(key * Tiles + tile) * Dim + d] = bits_pair(minval, maxval);
        } else {
            final_lo[d] = minval;
            scale[d] = write_stats(section, map[1] * Dim + d, minval, maxval);
            inverse[d] = inverse_scale<true>(scale[d]);
        }
    }
    if constexpr (!Split) {
        __syncthreads();
        const int levels = section[10];
        float mn[4], sc[4], iv[4];
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            const int col = column<true>(lane, d);
            mn[d] = final_lo[col];
            sc[d] = scale[col];
            iv[d] = inverse[col];
        }
        auto* q = reinterpret_cast<uint16_t*>(layer[4]) + head * (Dim / 2) + lane;
        if constexpr (FastQuant) {
            bool quant_safe=rows_bounded;
            #pragma unroll
            for (int i=0;i<4;++i)
                quant_safe &= iv[i]>0.0f && fabsf(mn[i])<0x1p90f;
            if (__all(quant_safe)) {
                key_store_codes<Repeat,Rows,true>(q,row,packed,mn,sc,iv,levels);
                return;
            }
        }
        key_store_codes<Repeat,Rows,false>(q,row,packed,mn,sc,iv,levels);
    }
}
template<int Delta>
__device__ __forceinline__ float v_group_xor(float x) {
    uint32_t word=__float_as_uint(x);
    if constexpr (Delta<=2) {
        constexpr int control=Delta==1?0xb1:0x4e;
        return __uint_as_float(__builtin_amdgcn_mov_dpp(word,control,0xf,0xf,false));
    }
    return __uint_as_float(__hip_ds_swizzle(word,(Delta<<10)|31));
}

template<int Delta>
__device__ __forceinline__ void v_group_fast_reduce(float& lo,float& hi) {
    lo=fminf(lo,v_group_xor<Delta>(lo));
    hi=fmaxf(hi,v_group_xor<Delta>(hi));
    if constexpr (Delta>1) v_group_fast_reduce<Delta/2>(lo,hi);
}

template<bool Fast>
__device__ __forceinline__ float v_tile_round(float x) {
    if constexpr (Fast) return key_finite_round(x);
    return rounded(x);
}

template<int Step,int Lanes,bool Fast,bool Dpp>
__device__ __forceinline__ uint32_t v_tile_pair_step(uint32_t x,int lane) {
    uint32_t y;
    if constexpr (Dpp && Step<=2) {
        constexpr int control=Step==1?0xb1:0x4e;
        y=__builtin_amdgcn_mov_dpp(x,control,0xf,0xf,false);
    } else if constexpr (Dpp) {
        y=__hip_ds_swizzle(x,(Step<<10)|31);
    } else {
        y=__shfl_xor(x,Step,Lanes);
    }
    const float a=low_bf16(x),b=high_bf16(x),c=low_bf16(y),d=high_bf16(y);
    if constexpr (Fast)
        return (lane&Step)?pair_finite(c-a,d-b):pair_finite(a+c,b+d);
    return (lane&Step)?pack_bf16(c-a,d-b):pack_bf16(a+c,b+d);
}

template<int Step,int Lanes,bool Fast,bool Dpp>
__device__ __forceinline__ uint32_t v_tile_pair_exchange(uint32_t x,int lane) {
    x=v_tile_pair_step<Step,Lanes,Fast,Dpp>(x,lane);
    if constexpr (2*Step<Lanes)
        return v_tile_pair_exchange<2*Step,Lanes,Fast,Dpp>(x,lane);
    return x;
}

template<int Lanes,bool Split,bool Fast,bool Dpp>
__device__ __forceinline__ void v_tile_transform(const uint32_t (&raw)[Dim/Lanes/2],
    const uint32_t (&sign)[Dim/Lanes/2],int lane,float (&values)[Dim/Lanes]) {
    constexpr int Local=Dim/Lanes, Span=Split?Local/2:Local;
    #pragma unroll
    for (int i=0;i<Local/2;++i) {
        if constexpr (Fast) {
            const uint32_t v=raw[i]^(sign[i]&0x80008000u);
            values[2*i]=low_bf16(v);
            values[2*i+1]=high_bf16(v);
        } else {
            values[2*i]=rounded(low_bf16(raw[i])*low_bf16(sign[i]));
            values[2*i+1]=rounded(high_bf16(raw[i])*high_bf16(sign[i]));
        }
    }
    #pragma unroll
    for (int step=1;step<Span;step*=2) {
        #pragma unroll
        for (int j=0;j<Local;++j) {
            if (!(j&step)) {
                const float a=values[j],b=values[j+step];
                values[j]=v_tile_round<Fast>(a+b);
                values[j+step]=v_tile_round<Fast>(a-b);
            }
        }
    }
    #pragma unroll
    for (int i=0;i<Local/2;++i) {
        const uint32_t x=v_tile_pair_exchange<1,Lanes,Fast,Dpp>(
            bits_pair(values[2*i],values[2*i+1]),lane);
        values[2*i]=low_bf16(x);
        values[2*i+1]=high_bf16(x);
    }
    if constexpr (Split) {
        #pragma unroll
        for (int j=0;j<Span;++j) {
            const float a=values[j],b=values[j+Span];
            values[j]=v_tile_round<Fast>(a+b);
            values[j+Span]=v_tile_round<Fast>(a-b);
        }
    }
    constexpr float norm=0.08838834764831845f;
    #pragma unroll
    for (int j=0;j<Local;++j) values[j]=v_tile_round<Fast>(values[j]*norm);
}


template<int Step,bool Packed>
__device__ __forceinline__ void v_merge_head_extrema(float& lo,float& hi) {
    if constexpr (Packed) {
        const uint32_t other=__shfl_xor(bits_pair(lo,hi),Step,64);
        lo=fminf(lo,low_bf16(other));
        hi=fmaxf(hi,high_bf16(other));
    } else {
        lo=fminf(lo,__shfl_xor(lo,Step,64));
        hi=fmaxf(hi,__shfl_xor(hi,Step,64));
    }
    if constexpr (Step<32) v_merge_head_extrema<2*Step,Packed>(lo,hi);
}

__device__ __forceinline__ float v_group_scale(const int64_t* section,float lo,float hi) {
    return rounded(fmaxf(rounded(hi-lo),rounded(1e-5f))/float(section[10]-1));
}
template<int Lanes,bool Split,int Stats,int Occ,bool Dpp,bool WideRead=false,bool WideWrite=false>
__device__ __forceinline__ void value_front_in_wave(
    const int64_t* layers,const int64_t* sections,const int64_t* maps,const int64_t* pages,int logical) {
    constexpr int Local=Dim/Lanes, Span=Split?Local/2:Local;
    const int token=logical%Tokens,layer_id=logical/Tokens,tid=threadIdx.x%64;
    const int head=tid/Lanes,lane=tid%Lanes;
    const auto* map=maps+2*layer_id;
    const int first_heads=map[1],group=head>=first_heads;
    const auto* layer=layers+11*layer_id;
    const auto* cache=reinterpret_cast<const BF*>(layer[0]);
    const auto* signs=reinterpret_cast<const BF*>(layer[1])+head*Dim;
    const auto* order=reinterpret_cast<const int64_t*>(layer[2]);
    const int64_t offset=pages[token/64]*layer[5]+order[head]*layer[6]+(token%64)*layer[7];
    uint32_t raw[Local/2], sign[Local/2];
    bool safe=true;
    if constexpr (WideRead) {
        static_assert(Lanes==8);
        #pragma unroll
        for (int block=0;block<2;++block) {
            const int d=lane*Span+(Split?64:8)*block;
            const uint4 x=*reinterpret_cast<const uint4*>(cache+offset+d);
            const uint4 y=*reinterpret_cast<const uint4*>(signs+d);
            raw[4*block]=x.x; raw[4*block+1]=x.y;
            raw[4*block+2]=x.z; raw[4*block+3]=x.w;
            sign[4*block]=y.x; sign[4*block+1]=y.y;
            sign[4*block+2]=y.z; sign[4*block+3]=y.w;
            safe &= key_pair_bounded(x.x) && key_pair_bounded(x.y) && key_pair_bounded(x.z) && key_pair_bounded(x.w);
        }
    } else {
        #pragma unroll
        for (int i=0;i<Local/2;++i) {
            const int d=lane*Span+(2*i)%Span+64*((2*i)/Span);
            __builtin_memcpy(&raw[i],__builtin_assume_aligned(cache+offset+d,4),4);
            __builtin_memcpy(&sign[i],__builtin_assume_aligned(signs+d,4),4);
            safe &= key_pair_bounded(raw[i]);
        }
    }
    safe=__all(safe);
    float values[Local];
    if (safe) v_tile_transform<Lanes,Split,true,Dpp>(raw,sign,lane,values);
    else v_tile_transform<Lanes,Split,false,Dpp>(raw,sign,lane,values);
    float lo=values[0],hi=values[0];
    #pragma unroll
    for (int j=1;j<Local;++j) {
        lo=fminf(lo,values[j]);
        hi=fmaxf(hi,values[j]);
    }
    v_group_fast_reduce<Lanes/2>(lo,hi);
    const auto* section=sections+(map[0]+group)*12;
    const bool owner=head==(group?first_heads:0);
    float mn=0,sc=0,iv=0;
    if constexpr (Stats>=2) {
        static_assert(Heads*Lanes==64);
        if constexpr (Stats==2 || Stats==5) {
            const float own_lo=lo,own_hi=hi;
            lo=INFINITY;
            hi=-INFINITY;
            #pragma unroll
            for (int h=0;h<Heads;++h) {
                const float x=__shfl(own_lo,h*Lanes,64), y=__shfl(own_hi,h*Lanes,64);
                if ((h>=first_heads)==bool(group)) {
                    lo=fminf(lo,x);
                    hi=fmaxf(hi,y);
                }
            }
        } else {
            float lower0=group?INFINITY:lo, upper0=group?-INFINITY:hi;
            float lower1=group?lo:INFINITY, upper1=group?hi:-INFINITY;
            v_merge_head_extrema<8,Stats==3>(lower0,upper0);
            v_merge_head_extrema<8,Stats==3>(lower1,upper1);
            lo=group?lower1:lower0;
            hi=group?upper1:upper0;
        }
        if (lane==0 && (Stats==2 || owner)) {
            mn=lo;
            sc=owner?write_stats(section,token,lo,hi):v_group_scale(section,lo,hi);
            iv=inverse_scale<true>(sc);
        }
    } else {
        __shared__ float head_lo[Heads],head_hi[Heads];
        if (lane==0) {
            head_lo[head]=lo;
            head_hi[head]=hi;
        }
        __syncthreads();
        if constexpr (Stats==1) {
            if (lane<Heads) {
                const bool use=((lane>=first_heads)==bool(group));
                lo=use?head_lo[lane]:INFINITY;
                hi=use?head_hi[lane]:-INFINITY;
                v_group_fast_reduce<4>(lo,hi);
            }
            if (lane==0) {
                mn=lo;
                sc=owner?write_stats(section,token,lo,hi):v_group_scale(section,lo,hi);
                iv=inverse_scale<true>(sc);
            }
        } else {
            __shared__ float group_lo[2],group_scale[2],group_inv[2];
            if (tid<(first_heads==Heads?8:16)) {
                const int stat_group=tid/8,h=tid%8;
                const bool use=((h>=first_heads)==bool(stat_group));
                lo=use?head_lo[h]:INFINITY;
                hi=use?head_hi[h]:-INFINITY;
                v_group_fast_reduce<4>(lo,hi);
                if (h==0) {
                    const auto* dst=sections+(map[0]+stat_group)*12;
                    group_lo[stat_group]=lo;
                    group_scale[stat_group]=write_stats(dst,token,lo,hi);
                    group_inv[stat_group]=inverse_scale<true>(group_scale[stat_group]);
                }
            }
            __syncthreads();
            mn=group_lo[group];
            sc=group_scale[group];
            iv=group_inv[group];
        }
    }
    if constexpr (Stats>=3) {
        const int scale_lane=(group?first_heads:0)*Lanes;
        mn=__shfl(mn,scale_lane,64);
        sc=__shfl(sc,scale_lane,64);
        iv=__shfl(iv,scale_lane,64);
    } else if constexpr (Stats!=0) {
        mn=__shfl(mn,0,Lanes);
        sc=__shfl(sc,0,Lanes);
        iv=__shfl(iv,0,Lanes);
    }
    auto* q=reinterpret_cast<uint8_t*>(layer[4])+token*Width+head*Dim;
    const bool fast=safe&&iv>0.0f&&fabsf(mn)<0x1p90f;
    uint32_t words[Local/4];
    #pragma unroll
    for (int i=0;i<Local;i+=4) {
        uint32_t word=0;
        #pragma unroll
        for (int j=0;j<4;++j) {
            const uint8_t code=fast?key_bounded_quant<true>(values[i+j],mn,sc,iv,section[10])
                                   :key_bounded_quant<false>(values[i+j],mn,sc,iv,section[10]);
            word|=uint32_t(code)<<(8*j);
        }
        if constexpr (WideWrite) words[i/4]=word;
        else {
            const int d=lane*Span+i%Span+64*(i/Span);
            __builtin_memcpy(__builtin_assume_aligned(q+d,4),&word,4);
        }
    }
    if constexpr (WideWrite) {
        static_assert(Lanes==8);
        if constexpr (Split) {
            *reinterpret_cast<uint2*>(q+lane*8)=make_uint2(words[0],words[1]);
            *reinterpret_cast<uint2*>(q+64+lane*8)=make_uint2(words[2],words[3]);
        } else {
            *reinterpret_cast<uint4*>(q+lane*16)=make_uint4(words[0],words[1],words[2],words[3]);
        }
    }
}
// Keep the original K workgroup. Each wave in a V workgroup handles one token.
template<int Group,bool ValueFirst>
__global__ __launch_bounds__(1024,1) void kv_front_grid(
    const int64_t* kl,const int64_t* ks,const int64_t* km,
    const int64_t* vl,const int64_t* vs,const int64_t* vm,const int64_t* pages) {
    const int span=3*Group;
    const int batch=blockIdx.x/span,slot=blockIdx.x%span;
    const bool value=ValueFirst?slot<2*Group:slot>=Group;
    if (value) {
        const int id=2*Group*batch+(ValueFirst?slot:slot-Group);
        value_front_in_wave<8,false,5,1,true,true,true>(vl,vs,vm,pages,id*16+threadIdx.x/64);
    } else {
        const int id=Group*batch+(ValueFirst?slot-2*Group:slot);
        key_front_in_grid<1024,256,false,59>(kl,ks,km,pages,nullptr,nullptr,id);
    }
}

template<int Threads>
__global__ __launch_bounds__(Threads,1) void v_grouped_front(
    const int64_t* vl,const int64_t* vs,const int64_t* vm,const int64_t* pages) {
    constexpr int Waves=Threads/64;
    value_front_in_wave<8,false,5,1,true,true,true>(vl,vs,vm,pages,blockIdx.x*Waves+threadIdx.x/64);
}

template<int Layout,int Threads,bool Marked>
__global__ __launch_bounds__(Threads,1) void kv_front_schedule(
    const int64_t* kl,const int64_t* ks,const int64_t* km,
    const int64_t* vl,const int64_t* vs,const int64_t* vm,const int64_t* pages,
    uint64_t* clocks) {
    constexpr int Waves=Threads/64;
    constexpr int KBlocks=128,VBlocks=4096/Waves;
    const int block=blockIdx.x;
    int id;
    bool value;
    if constexpr (Layout==1) {
        value=block<VBlocks;
        id=value?block:block-VBlocks;
    } else if constexpr (Layout==2 || Layout==3) {
        static_assert(Threads==1024);
        constexpr int Group=Layout==2?32:64;
        const int batch=block/(3*Group),slot=block%(3*Group);
        value=slot>=Group;
        id=value?2*Group*batch+slot-Group:Group*batch+slot;
    } else if constexpr (Layout==4) {
        static_assert(Threads==1024);
        value=block>=120 && block<120+VBlocks;
        id=value?block-120:block<120?block:block-VBlocks;
    } else if constexpr (Layout==5) {
        static_assert(Threads==1024);
        value=(block>=96 && block<224) || block>=256;
        id=value?(block<224?block-96:block-128):block<96?block:block-128;
    } else {
        value=block>=KBlocks;
        id=value?block-KBlocks:block;
        if constexpr (Layout==6)
            if (value) id=(15-id/16)*16+id%16;
        if constexpr (Layout==7)
            if (value) id=(id%16)*16+id/16;
        if constexpr (Layout==8)
            if (value) id=VBlocks-1-id;
        if constexpr (Layout==9)
            if (!value) id=(id%16)*8+id/16;
    }
    if constexpr (Marked) {
        if (threadIdx.x==0) {
            clocks[3*block]=value;
            clocks[3*block+1]=wall_clock64();
        }
    }
    if (value) {
        value_front_in_wave<8,false,5,1,true,true,true>(vl,vs,vm,pages,id*Waves+threadIdx.x/64);
    } else {
        key_front_in_grid<Threads,256,false,59>(kl,ks,km,pages,nullptr,nullptr,id);
    }
    if constexpr (Marked) {
        __syncthreads();
        if (threadIdx.x==0) clocks[3*block+2]=wall_clock64();
    }
}

template<int Layout,int Threads>
void kv_launch_schedule(const int64_t* kl,const int64_t* ks,const int64_t* km,
    const int64_t* vl,const int64_t* vs,const int64_t* vm,const int64_t* pages,
    uint64_t* clocks,hipStream_t stream) {
    constexpr int blocks=128+4096/(Threads/64);
    if (clocks) kv_front_schedule<Layout,Threads,true><<<blocks,Threads,0,stream>>>(kl,ks,km,vl,vs,vm,pages,clocks);
    else kv_front_schedule<Layout,Threads,false><<<blocks,Threads,0,stream>>>(kl,ks,km,vl,vs,vm,pages,clocks);
}

}
extern "C" int p0_key_focus(const int64_t* layers,const int64_t* sections,
    const int64_t* heads,const int64_t* pages,uint32_t* data,uint32_t* stats,
    int blocks,int mode,hipStream_t stream) {
    switch(mode) {
        case 19: key_tile<1024,256,false,25><<<blocks,1024,0,stream>>>(layers,sections,heads,pages,data,stats); break;
        case 20: key_tile<1024,256,false,27><<<blocks,1024,0,stream>>>(layers,sections,heads,pages,data,stats); break;
        case 21: key_tile<1024,256,false,57><<<blocks,1024,0,stream>>>(layers,sections,heads,pages,data,stats); break;
        case 22: key_tile<1024,256,false,59><<<blocks,1024,0,stream>>>(layers,sections,heads,pages,data,stats); break;
        case 23: key_tile<1024,256,false,61><<<blocks,1024,0,stream>>>(layers,sections,heads,pages,data,stats); break;
        case 24: key_tile<512,256,false,57><<<blocks,512,0,stream>>>(layers,sections,heads,pages,data,stats); break;
        default: return -1;
    }
    return int(hipGetLastError());
}

extern "C" int p0_kv_front_grid(const int64_t* kl,const int64_t* ks,const int64_t* km,
    const int64_t* vl,const int64_t* vs,const int64_t* vm,const int64_t* pages,int mode,hipStream_t stream) {
    switch(mode) {
    case 190: v_grouped_front<256><<<4096/(256/64),256,0,stream>>>(vl,vs,vm,pages); break;
    case 191: v_grouped_front<512><<<4096/(512/64),512,0,stream>>>(vl,vs,vm,pages); break;
    case 192: v_grouped_front<1024><<<4096/(1024/64),1024,0,stream>>>(vl,vs,vm,pages); break;
    case 193: kv_front_grid<1,false><<<384,1024,0,stream>>>(kl,ks,km,vl,vs,vm,pages); break;
    case 194: kv_front_grid<2,false><<<384,1024,0,stream>>>(kl,ks,km,vl,vs,vm,pages); break;
    case 195: kv_front_grid<4,false><<<384,1024,0,stream>>>(kl,ks,km,vl,vs,vm,pages); break;
    case 196: kv_front_grid<8,false><<<384,1024,0,stream>>>(kl,ks,km,vl,vs,vm,pages); break;
    case 197: kv_front_grid<16,false><<<384,1024,0,stream>>>(kl,ks,km,vl,vs,vm,pages); break;
    case 198: kv_front_grid<4,true><<<384,1024,0,stream>>>(kl,ks,km,vl,vs,vm,pages); break;
    case 199: kv_front_grid<8,true><<<384,1024,0,stream>>>(kl,ks,km,vl,vs,vm,pages); break;
    case 200: kv_front_grid<128,false><<<384,1024,0,stream>>>(kl,ks,km,vl,vs,vm,pages); break;
    default: return -1;
    }
    return int(hipGetLastError());
}

extern "C" int p0_kv_grid_schedule(const int64_t* kl,const int64_t* ks,const int64_t* km,
    const int64_t* vl,const int64_t* vs,const int64_t* vm,const int64_t* pages,
    int mode,uint64_t* clocks,hipStream_t stream) {
    switch(mode) {
    case 220: kv_launch_schedule<0,1024>(kl,ks,km,vl,vs,vm,pages,clocks,stream); break;
    case 221: kv_launch_schedule<1,1024>(kl,ks,km,vl,vs,vm,pages,clocks,stream); break;
    case 222: kv_launch_schedule<2,1024>(kl,ks,km,vl,vs,vm,pages,clocks,stream); break;
    case 223: kv_launch_schedule<3,1024>(kl,ks,km,vl,vs,vm,pages,clocks,stream); break;
    case 224: kv_launch_schedule<4,1024>(kl,ks,km,vl,vs,vm,pages,clocks,stream); break;
    case 225: kv_launch_schedule<5,1024>(kl,ks,km,vl,vs,vm,pages,clocks,stream); break;
    case 226: kv_launch_schedule<6,1024>(kl,ks,km,vl,vs,vm,pages,clocks,stream); break;
    case 227: kv_launch_schedule<7,1024>(kl,ks,km,vl,vs,vm,pages,clocks,stream); break;
    case 228: kv_launch_schedule<8,1024>(kl,ks,km,vl,vs,vm,pages,clocks,stream); break;
    case 229: kv_launch_schedule<0,512>(kl,ks,km,vl,vs,vm,pages,clocks,stream); break;
    case 230: kv_launch_schedule<9,1024>(kl,ks,km,vl,vs,vm,pages,clocks,stream); break;
    default: return -1;
    }
    return int(hipGetLastError());
}
