// Reuse the measured LC1663 encoder from the shared operator source.
// Keep the P/D wire contract: contiguous K/V frames, aligned V offset,
// original/raw fallback, and scale/minimum/tail bytes after each LC frame.
#include "qwen-opt67-tuned.hip"

namespace {
struct EncodePart {
    const byte* raw;
    byte* slots;
    unsigned short* sizes;
    int* offsets;
};

__device__ __forceinline__ int frame_length(EncodePart part, int chunks) {
    return 8 + 2*chunks + part.offsets[chunks-1] + part.sizes[chunks-1];
}

__device__ __forceinline__ void copy_span(byte* dst, const byte* src, int length) {
    const int tid=threadIdx.x;
    if ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 3u) {
        for (int i=tid;i<length;i+=blockDim.x) dst[i]=src[i];
    } else {
        for (int i=tid;i<length/4;i+=blockDim.x)
            reinterpret_cast<uint32_t*>(dst)[i]=reinterpret_cast<const uint32_t*>(src)[i];
        const int end=length&~3;
        if (tid<length-end) dst[end+tid]=src[end+tid];
    }
}

template<int Threads>
__global__ __launch_bounds__(Threads) void finish_pair(
        EncodePart key,EncodePart value,int chunks,int suffix,byte* wire,int* lengths) {
    const bool is_value=blockIdx.x&1;
    const int chunk=blockIdx.x/2;
    const EncodePart part=is_value ? value : key;
    const int header=8+2*chunks;
    const int total_key=frame_length(key,chunks);
    const int total_value=frame_length(value,chunks);
    const int offset=chunk<chunks ? part.offsets[chunk] : 0;
    const int symbols=chunks*CS;
    const int used_key=min(total_key,symbols);
    const int used_value=min(total_value,symbols);
    const int value_offset=(used_key+suffix+7)&~7;
    if (blockIdx.x==0 && threadIdx.x==0) {
        lengths[0]=used_key;
        lengths[1]=used_value;
    }
    if (blockIdx.x==2*chunks) {
        if (threadIdx.x<value_offset-used_key-suffix)
            wire[used_key+suffix+threadIdx.x]=0;
        return;
    }
    const int total=is_value ? total_value : total_key;
    const int used=is_value ? used_value : used_key;
    byte* frame=wire+(is_value ? value_offset : 0);
    if (total<symbols) {
        const int length=part.sizes[chunk];
        if (threadIdx.x==0) {
            if (chunk==0) *reinterpret_cast<int64_t*>(frame)=symbols;
            reinterpret_cast<unsigned short*>(frame+8)[chunk]=length;
        }
        p0_chunk_stage::p0_compact_copy<16,Threads>(
            frame+header+offset,part.slots+chunk*CS,length);
    } else {
        copy_span(frame+chunk*CS,part.raw+chunk*CS,CS);
    }
    const int start=chunk*CS;
    if (start<suffix)
        copy_span(frame+used+start,part.raw+symbols+start,min(CS,suffix-start));
}

template<int Items>
__global__ __launch_bounds__(qwen_frame::Threads) void scan_short(
        const unsigned short* sizes,int* offsets,int chunks) {
    __shared__ int wave_totals[qwen_frame::Threads/WS];
    const int tid=threadIdx.x;
    const int first=tid*Items;
    const int lane=tid%WS, wave=tid/WS;
    int lengths[Items]={};
    if (first+Items<=chunks) {
        if constexpr (Items==4) {
            const uint2 packed=reinterpret_cast<const uint2*>(sizes)[tid];
            lengths[0]=packed.x&65535;
            lengths[1]=packed.x>>16;
            lengths[2]=packed.y&65535;
            lengths[3]=packed.y>>16;
        } else {
            const uint32_t packed=reinterpret_cast<const uint32_t*>(sizes)[tid];
            lengths[0]=packed&65535;
            lengths[1]=packed>>16;
        }
    } else {
        #pragma unroll
        for (int i=0;i<Items;++i)
            if (first+i<chunks) lengths[i]=sizes[first+i];
    }
    int count=0;
    #pragma unroll
    for (int i=0;i<Items;++i) count+=lengths[i];
    int prefix=count;
    prefix+=__builtin_amdgcn_update_dpp(0,prefix,0x111,0xf,0xf,false);
    prefix+=__builtin_amdgcn_update_dpp(0,prefix,0x112,0xf,0xf,false);
    prefix+=__builtin_amdgcn_update_dpp(0,prefix,0x114,0xf,0xf,false);
    prefix+=__builtin_amdgcn_update_dpp(0,prefix,0x118,0xf,0xf,false);
    const int a=__shfl(prefix,15,WS),b=__shfl(prefix,31,WS),c=__shfl(prefix,47,WS);
    prefix+=(lane>=16 ? a : 0)+(lane>=32 ? b : 0)+(lane>=48 ? c : 0);
    if (lane==WS-1) wave_totals[wave]=prefix;
    __syncthreads();
    prefix-=count;
    #pragma unroll
    for (int w=0;w<3;++w) prefix+=w<wave ? wave_totals[w] : 0;
    #pragma unroll
    for (int i=0;i<Items;++i) {
        if (first+i<chunks) offsets[first+i]=prefix;
        prefix+=lengths[i];
    }
}

}

extern "C" int qwen_lc_stage(EncodePart part,int chunks,hipStream_t stream) {
    if (chunks<=0 || chunks>qwen_frame::MaxChunks) return -1;
    p0_chunk_stage::qwen_encode_chunk<1663><<<chunks,TPB,0,stream>>>(part.raw,part.slots,part.sizes);
    if (chunks>qwen_frame::Threads && chunks<=2*qwen_frame::Threads)
        scan_short<2><<<1,qwen_frame::Threads,0,stream>>>(part.sizes,part.offsets,chunks);
    else if (chunks>2*qwen_frame::Threads && chunks<=4*qwen_frame::Threads)
        scan_short<4><<<1,qwen_frame::Threads,0,stream>>>(part.sizes,part.offsets,chunks);
    else
        qwen_frame::scan<<<1,qwen_frame::Threads,0,stream>>>(part.sizes,part.offsets,chunks);
    return int(hipGetLastError());
}

extern "C" int qwen_lc_finish_pair(EncodePart key,EncodePart value,int chunks,int suffix,
                                  byte* wire,int* lengths,hipStream_t stream) {
    if (chunks<=0 || chunks>qwen_frame::MaxChunks || suffix<0 || suffix>chunks*CS) return -1;
    finish_pair<qwen_frame::Threads><<<2*chunks+1,qwen_frame::Threads,0,stream>>>(
        key,value,chunks,suffix,wire,lengths);
    return int(hipGetLastError());
}
