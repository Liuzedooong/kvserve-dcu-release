#pragma once
#include <type_traits>
#include <stdint.h>
// KVServe source qwen-opt67-tuned.hip lines 1-32
// 针对 KVServe 固定链的 LC runtime：位流与原实现逐字节一致。
//
// 优化点：
//  1. 按编译期链特化 kernel，去掉 67 路 switch 带来的寄存器溢出和 scratch；
//  2. 原 __launch_bounds__(TPB, 2) 在 LDS 只够 1 block/CU 时反而压低寄存器预算造成溢出；
//     现 LDS 足够 2 block/CU，寄存器预算 128 也够用，不再溢出；
//  3. chunk 改为按 blockIdx 静态轮转分配，去掉全局原子计数器和 d_reset kernel，
//     跨调用不再残留任何设备端状态；grid 按实际 occupancy 取满驻留数；
//  4. 设备属性只查一次；carry 清零与输出长度回读都改为流上异步。
//  5. BIT_8 + RZE_2 融合（lc_fused_p0.h），TUPL8_1 合并进读写两端，g2s 不再借第二块 LDS：
//     LDS 从 48 KiB 降到约 26 KiB，每 CU 驻留 1 -> 2 个 block。
//  6. RE 第 2、3 级改在单个 wave 内完成；跨 chunk 偏移传播只等到最近的包含前缀；
//     编码预取下一块输入到寄存器。
//
// 其他链仍走 lc.h 里的通用 kernel。

#define USE_GPU

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <chrono>
#include "lc.h"

#ifdef LC_PROF
// 融合函数内部的分段计时（见 lc_fused_p0.h 中的 FX_HOOK）
static __device__ unsigned long long g_fx_prof[16];
#define FX_HOOK_DECL unsigned long long _fxt = clock64();
#define FX_HOOK(k) { __syncthreads(); if (threadIdx.x == 0) { const unsigned long long _n = clock64(); atomicAdd(&g_fx_prof[k], _n - _fxt); _fxt = _n; } }
#endif
#include "lc_fused_p0.h"
// KVServe source qwen-opt67-tuned.hip lines 176-195
template<int Byte>
static __device__ __forceinline__ void p0_tupl_byte_pair(
        unsigned int* dst, unsigned int a, unsigned int b,
        unsigned int c, unsigned int d, int lane) {
  constexpr unsigned int select = Byte | ((Byte+4)<<8) | ((Byte+1)<<16) | ((Byte+5)<<24);
  const unsigned int ab = __builtin_amdgcn_perm(b,a,select);
  const unsigned int cd = __builtin_amdgcn_perm(d,c,select);
  dst[Byte*(CS/32)+lane] = __builtin_amdgcn_perm(cd,ab,0x05040100u);
  dst[(Byte+1)*(CS/32)+lane] = __builtin_amdgcn_perm(cd,ab,0x07060302u);
}
static __device__ __forceinline__ void p0_tupl_store_perm(byte* dst,
        const unsigned long long (&raw)[4]) {
  auto* out = reinterpret_cast<unsigned int*>(dst);
  int lane = threadIdx.x;
  p0_tupl_byte_pair<0>(out, raw[0], raw[1], raw[2], raw[3], lane);
  p0_tupl_byte_pair<2>(out, raw[0], raw[1], raw[2], raw[3], lane);
  out += 4*(CS/32);
  p0_tupl_byte_pair<0>(out, raw[0]>>32, raw[1]>>32, raw[2]>>32, raw[3]>>32, lane);
  p0_tupl_byte_pair<2>(out, raw[0]>>32, raw[1]>>32, raw[2]>>32, raw[3]>>32, lane);
}
// KVServe source qwen-opt67-tuned.hip lines 1774-2058
namespace p0_chunk_stage {


template<bool Mbcnt>
__device__ __forceinline__ int p0_lc_count_before(uint64_t mask,int lane) {
    if constexpr (Mbcnt) {
        const unsigned lo=__builtin_amdgcn_mbcnt_lo(uint32_t(mask),0);
        return __builtin_amdgcn_mbcnt_hi(uint32_t(mask>>32),lo);
    }
    return __popcll(mask&((uint64_t{1}<<lane)-1));
}
template<bool Ballot,bool Mbcnt>
__device__ __forceinline__ bool p0_re_first(const byte* bitmap,byte* out,int& cap,byte* next,int* work) {
    const int tid=threadIdx.x, lane=tid%WS, wave=tid/WS;
    constexpr int Waves=TPB/WS;
    const int i=2*tid;
    const int a=bitmap[i], b=bitmap[i+1];
    const int prev=tid ? bitmap[i-1] : 0;
    const bool c0=a!=prev, c1=b!=a;
    const int count=int(c0)+int(c1);
    int exclusive, total;
    if constexpr (Ballot) {
        const uint64_t m0=__ballot(c0), m1=__ballot(c1);
        exclusive=p0_lc_count_before<Mbcnt>(m0,lane)+p0_lc_count_before<Mbcnt>(m1,lane);
        if (lane==0) work[wave]=__popcll(m0)+__popcll(m1);
        __syncthreads();
        total=0;
        #pragma unroll
        for (int w=0;w<Waves;++w) {
            const int n=work[w];
            if (w<wave) exclusive+=n;
            total+=n;
        }
    } else {
        const int incl=block_prefix_sum(count,work);
        if (tid==TPB-1) work[WS]=incl;
        __syncthreads();
        exclusive=incl-count;
        total=work[WS];
    }
    if (total>cap) return false;
    if (c0) out[exclusive]=static_cast<byte>(a);
    if (c1) out[exclusive+int(c0)]=static_cast<byte>(b);
    int packed=(int(c0)|(int(c1)<<1))<<(2*(lane&3));
    packed|=__shfl_xor(packed,1,WS);
    packed|=__shfl_xor(packed,2,WS);
    if ((tid&3)==0) next[tid/4]=static_cast<byte>(packed);
    cap=total;
    return true;
}

}

namespace p0_chunk_stage {
template<bool Mbcnt>
static __device__ inline int p0_re_tail_ballot(const byte* const bm2, byte* const out, int wpos, const int avail)
{
  const int lane = threadIdx.x % WS;

  // 第 2 级：每 lane 2 个元素
  const int e0 = 2 * lane;
  const int b0 = bm2[e0];
  const int b1 = bm2[e0 + 1];
  const int p0 = (lane == 0) ? 0 : bm2[e0 - 1];
  const int nr0 = (b0 != p0);
  const int nr1 = (b1 != b0);
  const uint64_t m0=__ballot(nr0), m1=__ballot(nr1);
  const int total2=__popcll(m0)+__popcll(m1);
  if (total2 > avail - wpos) return -1;
  int loc=wpos+p0_lc_count_before<Mbcnt>(m0,lane)+p0_lc_count_before<Mbcnt>(m1,lane);
  if (nr0) out[loc++] = (byte)b0;
  if (nr1) out[loc] = (byte)b1;
  wpos += total2;
  // 第 2 级的 bitmap：字节 b 覆盖元素 8b..8b+7，即 lane 4b..4b+3
  int v = (nr0 | (nr1 << 1)) << (2 * (lane & 3));
  v |= __shfl_xor(v, 1);
  v |= __shfl_xor(v, 2);

  // 第 3 级：输入为上面的 16 个 bitmap 字节，元素 l 在 lane 4l
  const int x = __shfl(v, 4 * (lane & 15)) & 0xFF;
  const int px = (lane == 0) ? 0 : (__shfl(v, 4 * ((lane - 1) & 15)) & 0xFF);
  const bool nr = (lane < 16) && (x != px);
  const int m3 = (int)(__ballot(nr) & 0xFFFFULL);
  const int total3 = __popc(m3);
  if (total3 > avail - wpos) return -1;
  if (nr) out[wpos + __popc(m3 & ((1 << lane) - 1))] = (byte)x;
  wpos += total3;

  // 末级 bitmap（2 字节）
  if (wpos >= avail - 2) return -1;
  if (lane < 2) out[wpos + lane] = (byte)(m3 >> (8 * lane));
  wpos += 2;
  return wpos;
}


template<int K>
__device__ __forceinline__ void p0_lc_perm_stage(unsigned int (&x)[4],int lane) {
    static_assert(K==8||K==16);
    constexpr uint32_t Lower=K==16 ? 0x03020706u : 0x03070105u;
    constexpr uint32_t Upper=K==16 ? 0x05040100u : 0x06020400u;
    const uint32_t select=(lane&K)?Upper:Lower;
    #pragma unroll
    for (int j=0;j<4;++j) x[j]=__builtin_amdgcn_perm(fx_xor_lane<K>(x[j]),x[j],select);
}
__device__ __forceinline__ void p0_lc_net_perm(unsigned long long& a0,unsigned long long& a1,int lane) {
    unsigned int x[4]={uint32_t(a1>>32),uint32_t(a0>>32),uint32_t(a1),uint32_t(a0)};
    p0_lc_perm_stage<16>(x,lane);
    p0_lc_perm_stage<8>(x,lane);
    fx_net_stage<4>(x,lane);
    fx_net_stage<2>(x,lane);
    fx_net_stage<1>(x,lane);
    a0=x[0]|(static_cast<unsigned long long>(x[1])<<32);
    a1=x[2]|(static_cast<unsigned long long>(x[3])<<32);
}

template<bool Dpp>
__device__ __forceinline__ int p0_lc_ze_exclusive(int count,int* work,int& total) {
    constexpr int Waves=TPB/WS;
    const int lane=threadIdx.x%WS,wave=threadIdx.x/WS;
    int inclusive=count;
    if constexpr (Dpp) {
        inclusive+=__builtin_amdgcn_update_dpp(0,inclusive,0x111,0xf,0xf,false);
        inclusive+=__builtin_amdgcn_update_dpp(0,inclusive,0x112,0xf,0xf,false);
        inclusive+=__builtin_amdgcn_update_dpp(0,inclusive,0x114,0xf,0xf,false);
        inclusive+=__builtin_amdgcn_update_dpp(0,inclusive,0x118,0xf,0xf,false);
        const int group=lane/16;
        const int a=__shfl(inclusive,15,WS),b=__shfl(inclusive,31,WS),c=__shfl(inclusive,47,WS);
        inclusive+=(group>=1?a:0)+(group>=2?b:0)+(group>=3?c:0);
    } else {
        inclusive=fx_wave_scan(count);
    }
    if (lane==WS-1) work[wave]=inclusive;
    __syncthreads();
    int before=0;
    total=0;
    #pragma unroll
    for (int w=0;w<Waves;++w) {
        const int n=work[w];
        before+=w<wave?n:0;
        total+=n;
    }
    return inclusive+before-count;
}
template<int Flags>
static __device__ inline bool p0_lc_rze(int& csize, const unsigned long long (&raw)[4],
                                                        byte* const out, byte* const temp)
{
  const int tid = threadIdx.x;
  const int subwarp = tid / 32;
  const int sublane = tid % 32;
  const int extra = 0;
  const int avail = CS - 2 - extra;
  int* const temp_w = (int*)temp;
  byte* const bitmap = (byte*)&temp_w[WS + 1];
  int* const slot = (int*)((Flags&8) ? out : temp + FX_SLOT_OFF);
  unsigned short* const dataout = (unsigned short*)out;
  FX_HOOK_DECL

  // 1) 转置，每线程持有 4 个输出 64 位字
  unsigned long long v[4];
  int s[4];
#pragma unroll
  for (int it = 0; it < 2; it++) {
    const int i = subwarp * 64 + sublane + it * TPB * 2;
    unsigned long long a0 = raw[2 * it];
    unsigned long long a1 = raw[2 * it + 1];
    if constexpr (Flags&32) p0_lc_net_perm(a0,a1,sublane);
    else fx_bit8_net(a0,a1,sublane);
    const int k = i / 64;
    v[2 * it] = a0;
    s[2 * it] = fx_slot(k, sublane);
    v[2 * it + 1] = a1;
    s[2 * it + 1] = fx_slot(k, sublane + 32);
  }
  if constexpr (Flags&8) __syncthreads();
#pragma unroll
  for (int r = 0; r < 4; r++) slot[s[r]] = fx_nz4(v[r]);
  __syncthreads();
  FX_HOOK(0)

  // 2) 线程 t 负责 bitmap 字 t（words 16t..16t+15 = 64 位字 4t..4t+3），同 d_ZEencodebyteshort
  const int j = tid / 8;
  int sidx[4];
  int bmp = 0;
#pragma unroll
  for (int r = 0; r < 4; r++) {
    sidx[r] = fx_slot(4 * (tid % 8) + r, j);
    bmp |= slot[sidx[r]] << (4 * r);
  }
  ((unsigned short*)bitmap)[tid] = (unsigned short)bmp;
  const int cnt = __popc(bmp);
  int pos, zero_total=0;
  if constexpr (Flags&512) {
    pos=p0_lc_ze_exclusive<(Flags&1024)!=0>(cnt,temp_w,zero_total);
  } else {
    pos=block_prefix_sum(cnt,temp_w);
    if (tid==TPB-1) temp_w[WS]=pos;
    pos-=cnt;
  }
#pragma unroll
  for (int r = 0; r < 4; r++) slot[sidx[r]] = pos + __popc(bmp & ((1 << (4 * r)) - 1));
  __syncthreads();
  FX_HOOK(1)

  // With aliased scratch, finish every slot load before any output store.
  int offsets[4];
#pragma unroll
  for (int r=0;r<4;++r) offsets[r]=slot[s[r]];
  if constexpr (Flags&8) __syncthreads();
#pragma unroll
  for (int r = 0; r < 4; r++) {
    int p = offsets[r];
    if constexpr (Flags&256) {
      if (fx_nz4(v[r])==15) {
        if (!(p&3)) {
          *reinterpret_cast<unsigned long long*>(dataout+p)=v[r];
        } else if (!(p&1)) {
          auto* dst=reinterpret_cast<uint32_t*>(dataout+p);
          dst[0]=uint32_t(v[r]);
          dst[1]=uint32_t(v[r]>>32);
        } else {
          dataout[p]=static_cast<unsigned short>(v[r]);
          *reinterpret_cast<uint32_t*>(dataout+p+1)=uint32_t(v[r]>>16);
          dataout[p+3]=static_cast<unsigned short>(v[r]>>48);
        }
        continue;
      }
    }
#pragma unroll
    for (int w = 0; w < 4; w++) {
      const unsigned short val = (unsigned short)(v[r] >> (16 * w));
      if (val != 0) dataout[p++] = val;
    }
  }
  FX_HOOK(2)
  int wpos = (Flags&512)?zero_total:temp_w[WS];

  // 4) 位图重复消除与长度字段（d_RZE<unsigned short> 中零消除之后的步骤）
  wpos *= sizeof(unsigned short);
  if (wpos >= avail) return false;
  if constexpr (!(Flags&2)) __syncthreads();
  FX_HOOK(3)

  // check if not all zeros
  if (wpos != 0) {
    // 第 1 级（1024 字节）：原实现
    int cnt = avail - wpos;
    if constexpr (Flags&2) {
      auto* re_work=reinterpret_cast<int*>(temp+FX_RED_OFF);
      if (!p0_re_first<(Flags&16)!=0,(Flags&64)!=0>(bitmap,out+wpos,cnt,bitmap+1024,re_work)) return false;
    } else {
      if (!d_REencode<byte, 2048 / sizeof(unsigned short), true>(&bitmap[0], 2048 / sizeof(unsigned short), &out[wpos], cnt, &bitmap[2048 / sizeof(unsigned short)], temp_w)) return false;
    }
    wpos += cnt;
    __syncthreads();
    FX_HOOK(4)

    // 第 2、3 级与末级 bitmap：单个 wave 完成，结果经 LDS 广播（省掉约 5 次全块同步）
    if (tid < WS) {
      int r;
      if constexpr (Flags&4)
        r=p0_re_tail_ballot<(Flags&64)!=0>(bitmap+1024,out,wpos,avail);
      else
        r=fx_re_tail_encode_wave(bitmap+1024,out,wpos,avail);
      if (tid == 0) temp_w[WS] = r;
    }
    __syncthreads();
    wpos = temp_w[WS];
    if (wpos < 0) return false;
    FX_HOOK(5)
  }
  FX_HOOK(6)

  // output old csize and update csize
  const int new_size = wpos + 2 + extra;
  if (tid == 0) {
    out[new_size - 2] = csize;  // bottom byte
    out[new_size - 1] = csize >> 8;  // second byte
  }
  csize = new_size;
  return true;
}

}
#include <hip/hip_fp16.h>
// KVServe source qwen-opt70-restore.hip lines 2982-3310
template<int Scan>
__device__ __forceinline__ int p0_bitmap_exclusive(int value,int* carry) {
    if constexpr (Scan==0) return block_prefix_sum(value,carry)-value;
    static_assert(TPB==512 && WS==64);
    const int lane=threadIdx.x%WS,wave=threadIdx.x/WS;
    const int inclusive=fx_wave_scan(value);
    if (lane==WS-1) carry[wave]=inclusive;
    __syncthreads();
    int before=0;
    #pragma unroll
    for (int i=0;i<TPB/WS-1;++i)
        before+=i<wave?carry[i]:0;
    return before+inclusive-value;
}

template<bool Branchless> __device__ __forceinline__ unsigned long long p0_bitmap_load_four(const unsigned short*,unsigned);
// One aligned 32-bit load returns two adjacent LC words. Two loads
// cover a four-word run when it begins on a 32-bit boundary.
template<int Mode>
__device__ __forceinline__ unsigned long long p0_restore_pair_load(
        const unsigned short* data,unsigned packed) {
    const unsigned mask=packed&15u,at=packed>>4;
    const unsigned count=__popc(mask);
    if (count==0) return 0;
    if (at>CS/sizeof(uint16_t)-6)
        return p0_bitmap_load_four<true>(data,packed);
    const auto* aligned=reinterpret_cast<const uint32_t*>(data)+(at>>1);
    const uint32_t a=aligned[0];
    const uint32_t b=(Mode&2) && count+(at&1u)<=2?0:aligned[1];
    const uint32_t c=count+(at&1u)>4?aligned[2]:0;
    const unsigned shift=(at&1u)*16;
    const uint32_t lo=__builtin_amdgcn_alignbit(b,a,shift);
    const uint32_t hi=__builtin_amdgcn_alignbit(c,b,shift);
    uint32_t selector[4];
    #pragma unroll
    for (unsigned i=0;i<4;++i) {
        const unsigned offset=__popc(mask&((1u<<i)-1u));
        selector[i]=(mask&(1u<<i))?0x0100u+0x0202u*offset:0x0c0cu;
    }
    if constexpr (Mode&1) {
        const uint32_t x=__builtin_amdgcn_perm(hi,lo,selector[0]|(selector[1]<<16));
        const uint32_t y=__builtin_amdgcn_perm(hi,lo,selector[2]|(selector[3]<<16));
        return uint64_t(x)|(uint64_t(y)<<32);
    } else {
        const uint64_t words=uint64_t(lo)|(uint64_t(hi)<<32);
        uint64_t out=0;
        #pragma unroll
        for (unsigned i=0;i<4;++i) {
            const unsigned offset=__popc(mask&((1u<<i)-1u));
            out|=((mask&(1u<<i))?((words>>(16*offset))&65535u):0u)<<(16*i);
        }
        return out;
    }
}

template<int Scan>
__device__ __forceinline__ int p0_bitmap_scan_dpp(int value,int* carry) {
    if constexpr (Scan<=1) return p0_bitmap_exclusive<Scan>(value,carry);
    constexpr int Waves=TPB/WS;
    const int lane=threadIdx.x%WS,wave=threadIdx.x/WS;
    int running=value;
    running+=__builtin_amdgcn_update_dpp(0,running,0x111,0xf,0xf,false);
    running+=__builtin_amdgcn_update_dpp(0,running,0x112,0xf,0xf,false);
    running+=__builtin_amdgcn_update_dpp(0,running,0x114,0xf,0xf,false);
    running+=__builtin_amdgcn_update_dpp(0,running,0x118,0xf,0xf,false);
    if constexpr (Scan==3 || Scan==4) {
        // Build a pair of adjacent DPP rows, then propagate the first pair.
        running+=__builtin_amdgcn_update_dpp(0,running,0x142,0xa,0xf,false);
        running+=__builtin_amdgcn_update_dpp(0,running,0x143,0xc,0xf,false);
    } else {
    const int q=lane>>4;
    const int p0=__shfl(running,15,WS),p1=__shfl(running,31,WS),p2=__shfl(running,47,WS);
    running+=(q>=1?p0:0)+(q>=2?p1:0)+(q>=3?p2:0);
    }
    if (lane==WS-1) carry[wave]=running;
    __syncthreads();
    if constexpr (Scan==4) {
        // Each 8-lane subgroup holds one copy of the eight wave totals.
        const int row=lane&7;
        int prefix=carry[row];
        prefix+=__builtin_amdgcn_update_dpp(0,prefix,0x111,0xf,0xf,false)*(row>=1);
        prefix+=__builtin_amdgcn_update_dpp(0,prefix,0x112,0xf,0xf,false)*(row>=2);
        prefix+=__builtin_amdgcn_update_dpp(0,prefix,0x114,0xf,0xf,false)*(row>=4);
        return running-value+(wave?__shfl(prefix,wave-1,WS):0);
    }
    int before=0;
    #pragma unroll
    for (int i=0;i<Waves-1;++i)
        before+=i<wave?carry[i]:0;
    return running+before-value;
}

template<int Scan>
__device__ __forceinline__ int p0_bitmap_pair(
        const byte* data,const byte* upper,int* carry) {
    const int tid=threadIdx.x;
    const unsigned mask=(upper[tid/4]>>(2*(tid%4)))&3u;
    const int before=p0_bitmap_scan_dpp<Scan>(__popc(mask),carry);
    // A zero bit repeats the preceding value, or zero before the first value.
    const int a=before+int(mask&1u)-1;
    const int b=before+__popc(mask)-1;
    const unsigned lo=a<0?0:data[a];
    const unsigned hi=b==a?lo:(b<0?0:data[b]);
    return lo|(hi<<8);
}

template<bool Branchless>
__device__ __forceinline__ unsigned long long p0_bitmap_load_four(
        const unsigned short* data,unsigned packed) {
    const unsigned mask=packed&15u;
    const unsigned at=packed>>4;
    unsigned long long value=0;
    #pragma unroll
    for (int word=0;word<4;++word) {
        const unsigned index=at+__popc(mask&((1u<<word)-1u));
        const bool present=(mask&(1u<<word))!=0;
        if constexpr (Branchless) {
            const unsigned bits=data[present?index:0u];
            value|=static_cast<unsigned long long>(present?bits:0u)<<(16*word);
        } else if (present) {
            value|=static_cast<unsigned long long>(data[index])<<(16*word);
        }
    }
    return value;
}

// LC stores each group's nonzero uint16_t words next to each other.
// Read that short run, then restore zero positions in registers.
template<int Reader>
__device__ __forceinline__ unsigned long long p0_restore_load_run(
        const unsigned short* data,unsigned packed) {
    const unsigned mask=packed&15u,at=packed>>4;
    if (at>CS/sizeof(uint16_t)-8)
        return p0_bitmap_load_four<true>(data,packed);
    uint32_t lo,hi;
    if constexpr (Reader&2) {
        const auto* aligned=reinterpret_cast<const uint64_t*>(data)+(at>>2);
        const uint64_t a=aligned[0],b=aligned[1];
        const unsigned shift=(at&3u)*16;
        lo=__builtin_amdgcn_alignbit(uint32_t(a>>32),uint32_t(a),shift);
        hi=__builtin_amdgcn_alignbit(uint32_t(b),uint32_t(a>>32),shift);
        if (shift>=32) {
            lo=__builtin_amdgcn_alignbit(uint32_t(b),uint32_t(a>>32),shift-32);
            hi=__builtin_amdgcn_alignbit(uint32_t(b>>32),uint32_t(b),shift-32);
        }
    } else {
        const auto* aligned=reinterpret_cast<const uint32_t*>(data)+(at>>1);
        const uint32_t a=aligned[0],b=aligned[1];
        const uint32_t c=aligned[2];
        const unsigned shift=(at&1u)*16;
        lo=__builtin_amdgcn_alignbit(b,a,shift);
        hi=__builtin_amdgcn_alignbit(c,b,shift);
    }
    if constexpr (Reader&1) {
        uint32_t selector[4],present[4];
        #pragma unroll
        for (unsigned i=0;i<4;++i) {
            const unsigned offset=__popc(mask&((1u<<i)-1u));
            selector[i]=0x0100u+0x0202u*offset;
            present[i]=0u-((mask>>i)&1u);
        }
        const uint32_t a=__builtin_amdgcn_perm(hi,lo,selector[0]|(selector[1]<<16));
        const uint32_t b=__builtin_amdgcn_perm(hi,lo,selector[2]|(selector[3]<<16));
        return uint64_t(a&((present[0]&65535u)|(present[1]<<16)))|
            (uint64_t(b&((present[2]&65535u)|(present[3]<<16)))<<32);
    } else {
        const uint64_t words=uint64_t(lo)|(uint64_t(hi)<<32);
        uint64_t result=0;
        #pragma unroll
        for (unsigned i=0;i<4;++i) {
            const unsigned offset=__popc(mask&((1u<<i)-1u));
            const unsigned bits=unsigned(words>>(16*offset))&65535u;
            result|=uint64_t((mask&(1u<<i))?bits:0u)<<(16*i);
        }
        return result;
    }
}

// The next word after the nonzero stream is inside the compressed frame,
// since the frame ends with at least its two-byte original-size field.
// A missing position may read that word, and the bitmap masks it to zero.
template<int Mode>
__device__ __forceinline__ unsigned long long p0_restore_zero_expand(
        const unsigned short* data,unsigned packed) {
    const unsigned mask=packed&15u,at=packed>>4;
    uint32_t word[4];
    #pragma unroll
    for (unsigned i=0;i<4;++i) {
        const unsigned rank=__popc(mask&((1u<<i)-1u));
        const bool present=(mask&(1u<<i))!=0;
        word[i]=data[at+rank];
        if constexpr ((Mode&1)==0)
            word[i]&=0u-unsigned(present);
    }
    if constexpr (Mode&1) {
        // v_perm selects two little-endian bytes from each input or zero.
        const unsigned m0=(mask&1u)?0x0100u:0x0c0cu;
        const unsigned m1=(mask&2u)?0x0504u:0x0c0cu;
        const unsigned m2=(mask&4u)?0x0100u:0x0c0cu;
        const unsigned m3=(mask&8u)?0x0504u:0x0c0cu;
        const uint32_t lo=__builtin_amdgcn_perm(word[1],word[0],m0|(m1<<16));
        const uint32_t hi=__builtin_amdgcn_perm(word[3],word[2],m2|(m3<<16));
        return uint64_t(lo)|(uint64_t(hi)<<32);
    } else {
        const uint32_t lo=word[0]|(word[1]<<16),hi=word[2]|(word[3]<<16);
        return uint64_t(lo)|(uint64_t(hi)<<32);
    }
}

template<bool Dpp>
__device__ __forceinline__ int p0_ingress_decode_tail(const byte* in,int end,byte* bitmap) {
    if constexpr (!Dpp) return fx_re_tail_decode_wave(in,end,bitmap);
    const int lane=threadIdx.x%WS;
    int end3=end-2;
    const unsigned m3=unsigned(in[end3])|(unsigned(in[end3+1])<<8);
    const int start3=end3-__popc(m3);
    unsigned bitmap2=0;
    if (lane<16) {
        const int rank=__popc(m3&((2u<<lane)-1u));
        if (rank) bitmap2=in[start3+rank-1];
    }
    const int count=__popc(bitmap2);
    int scan=count;
    scan+=__builtin_amdgcn_update_dpp(0,scan,0x111,0xf,0xf,false);
    scan+=__builtin_amdgcn_update_dpp(0,scan,0x112,0xf,0xf,false);
    scan+=__builtin_amdgcn_update_dpp(0,scan,0x114,0xf,0xf,false);
    scan+=__builtin_amdgcn_update_dpp(0,scan,0x118,0xf,0xf,false);
    const int start2=start3-__shfl(scan,15,WS);
    const int owner=lane/4;
    const unsigned mask=__shfl(bitmap2,owner,WS);
    const int before=__shfl(scan-count,owner,WS);
    const int shift=2*(lane%4);
    const int rank0=before+__popc(mask&((2u<<shift)-1u));
    const int rank1=before+__popc(mask&((4u<<shift)-1u));
    const unsigned v0=rank0?in[start2+rank0-1]:0;
    const unsigned v1=rank1?in[start2+rank1-1]:0;
    reinterpret_cast<uint16_t*>(bitmap)[lane]=uint16_t(v0|(v1<<8));
    int total=__popc(v0)+__popc(v1);
    #pragma unroll
    for (int step=WS/2;step;step/=2) total+=__shfl_xor(total,step,WS);
    return start2-total;
}

template<int Scan,bool Fused,bool Branchless,bool Short,bool Compact=false,int Reader=0,int Tail=0,bool InPlace=true>
__device__ __forceinline__ void p0_bitmap_lc_decode(
        int& size,byte* in,unsigned long long* output,byte* temp) {
    const int tid=threadIdx.x;
    const int end=size-2;
    size=int(in[end])|(int(in[end+1])<<8);
    if (end==0) {
        if constexpr (InPlace) __syncthreads();
        for (int i=tid;i<CS/8;i+=TPB) output[i]=0;
        return;
    }
    auto* carry=reinterpret_cast<int*>(temp);
    auto* bitmap=temp+WS*sizeof(int);
    auto* shared_rpos=reinterpret_cast<int*>(temp+FX_RED_OFF);
    if (tid<WS) {
        const int r=p0_ingress_decode_tail<Tail!=0>(in,end,bitmap+1024);
        if (tid==0) *shared_rpos=r;
    }
    __syncthreads();
    const int rpos=*shared_rpos;
    int bmp;
    if constexpr (Fused) {
        bmp=p0_bitmap_pair<Scan>(in+rpos,bitmap+1024,carry);
    } else {
        d_REdecode<byte,1024>(1024,in+rpos,bitmap+1024,bitmap,carry);
        __syncthreads();
        bmp=reinterpret_cast<const unsigned short*>(bitmap)[tid];
    }
    // The second scan uses disjoint carry storage, so early lanes can enter
    // it while other waves finish reading the first scan's carry.
    auto* expand_carry=reinterpret_cast<int*>(temp+FX_RED_OFF)+4;
    const int pos=p0_bitmap_scan_dpp<Scan>(__popc(bmp),expand_carry);
    using Slot=typename std::conditional<Short,uint16_t,uint32_t>::type;
    auto* slot=reinterpret_cast<Slot*>(temp+FX_SLOT_OFF);
    if constexpr (Compact) {
        const int group=tid%8,column=tid/8;
        auto* compact=reinterpret_cast<uint32_t*>(slot);
        compact[group*64+(column^(group*4))]=(uint32_t(pos)<<16)|uint32_t(bmp);
    } else {
        #pragma unroll
        for (int i=0;i<4;++i) {
            const int off=pos+__popc(bmp&((1<<(4*i))-1));
            slot[fx_slot(4*(tid%8)+i,tid/8)]=Slot((off<<4)|((bmp>>(4*i))&15));
        }
    }
    __syncthreads();

    unsigned long long expanded[4];
    const int sublane=tid%32,subwarp=tid/32;
    const auto* data=reinterpret_cast<const unsigned short*>(in);
    #pragma unroll
    for (int i=0;i<2;++i) {
        const int k=subwarp+i*(TPB/32);
        #pragma unroll
        for (int h=0;h<2;++h) {
            const int column=sublane+32*h;
            uint32_t entry;
            if constexpr (Compact) {
                const int group=k/4,shift=4*(k%4);
                const auto* compact=reinterpret_cast<const uint32_t*>(slot);
                const uint32_t meta=compact[group*64+(column^(group*4))];
                const unsigned bitmap=meta&65535u;
                const unsigned offset=(meta>>16)+__popc(bitmap&((1u<<shift)-1u));
                entry=(offset<<4)|((bitmap>>shift)&15u);
            } else {
                entry=slot[fx_slot(k,column)];
            }
            if constexpr (Reader>=9)
                expanded[2*i+h]=p0_restore_zero_expand<Reader-9>(data,entry);
            else if constexpr (Reader>=5)
                expanded[2*i+h]=p0_restore_pair_load<Reader-5>(data,entry);
            else if constexpr (Reader)
                expanded[2*i+h]=p0_restore_load_run<Reader-1>(data,entry);
            else
                expanded[2*i+h]=p0_bitmap_load_four<Branchless>(data,entry);
        }
    }
    if constexpr (InPlace) __syncthreads();
    #pragma unroll
    for (int i=0;i<2;++i) {
        const int at=subwarp*64+sublane+i*TPB*2;
        fx_bit8_net(expanded[2*i],expanded[2*i+1],sublane);
        output[at]=expanded[2*i];
        output[at+32]=expanded[2*i+1];
    }
}
// KVServe source compact140.hip lines 20-68
// Same LC70 Mode4 inverse path, adapted to independent native-L3 page packets.
template<int Layout>
__device__ __forceinline__ void opt140_expand(
        int& size, byte* in, unsigned long long* output, byte* temp) {
    const int tid=threadIdx.x;
    const int end=size-2;
    size=int(in[end])|(int(in[end+1])<<8);
    if (end==0) {
        __syncthreads();
        for (int i=tid;i<CS/8;i+=TPB) output[i]=0;
        return;
    }
    auto* carry=reinterpret_cast<int*>(temp);
    auto* bitmap=temp+WS*sizeof(int);
    auto* rpos=reinterpret_cast<int*>(temp+FX_RED_OFF);
    if (tid<WS) {
        const int start=p0_ingress_decode_tail<true>(in,end,bitmap+1024);
        if (tid==0) *rpos=start;
    }
    __syncthreads();
    const unsigned bmp=p0_bitmap_pair<3>(in+*rpos,bitmap+1024,carry);
    const int pos=p0_bitmap_scan_dpp<3>(__popc(bmp),rpos+4);
    const auto* data=reinterpret_cast<const unsigned short*>(in);
    auto* stripe=reinterpret_cast<unsigned long long*>(temp);
    const int source_column=tid/8;
    const int source_row=4*(tid%8);
    __syncthreads();
    #pragma unroll
    for (unsigned row=0; row<4; ++row) {
        const unsigned mask=(bmp>>(4*row))&15u;
        const int offset=pos+__popc(bmp&((1u<<(4*row))-1u));
        const int r=source_row+row;
        const int address=r*16+(source_column/8)*2+(source_column&1);
        if((source_column&6)==6)stripe[address]=p0_restore_zero_expand<0>(data,(offset<<4)|mask);
    }
    __syncthreads();
    const int lane=tid%32, wave=tid/32;
    #pragma unroll
    for (int i=0; i<2; ++i) {
        const int row=wave+i*(TPB/32);
        const int address0=row*16+(lane/8)*2+(lane&1);
        const int address1=row*16+((lane+32)/8)*2+(lane&1);
        unsigned long long lo=0,hi=0;if((lane&6)==6){lo=stripe[address0];hi=stripe[address1];}
        fx_bit8_net(lo,hi,lane);
        const int at=row*64+lane;
        output[at]=lo;
        output[at+32]=hi;
    }
}
// KVServe source compact140.hip lines 186-201
__device__ __forceinline__ void unpack_codes(const byte* q,unsigned (&result)[8]){
 const auto* src=reinterpret_cast<const uint32_t*>(q);unsigned words[8],lohi[4][2];
 #pragma unroll
 for(int i=0;i<8;i++)words[i]=src[i*(CS/32)+threadIdx.x];
 #pragma unroll
 for(int i=0;i<4;i++){
  lohi[i][0]=__builtin_amdgcn_perm(words[2*i+1],words[2*i],0x05010400u);
  lohi[i][1]=__builtin_amdgcn_perm(words[2*i+1],words[2*i],0x07030602u);
 }
 #pragma unroll
 for(int i=0;i<4;i++){
  unsigned mask=(i&1)?0x07060302u:0x05040100u;
  result[2*i]=__builtin_amdgcn_perm(lohi[1][i/2],lohi[0][i/2],mask);
  result[2*i+1]=__builtin_amdgcn_perm(lohi[3][i/2],lohi[2][i/2],mask);
 }
}
namespace s5 {
// KVServe source keycompare.hip lines 6-17
__device__ __forceinline__ uint16_t bf(float x){unsigned b=__float_as_uint(x);return (b+0x7fff+((b>>16)&1))>>16;}
__device__ __forceinline__ float fv(uint16_t x){return __uint_as_float(unsigned(x)<<16);}
__device__ __forceinline__ float br(float x){return fv(bf(x));}
__device__ __forceinline__ uint8_t quant(float x,float lo,float inv,int levels){return min(levels-1,max(0,__float2int_rn(br(br(x-lo)*inv))));}

__device__ __forceinline__ uint8_t quant23(float x,float lo,float inv,int levels){
 float y=br(x-lo)*inv;
 // Exact midpoints of the BF16 rounding bins at 0.5 and 1.5.
 // Ties at 0.501953125 round to 0.5 (then integer zero).
 // Ties at 1.49609375 round to 1.5 (then integer two).
 return uint8_t((y>0.501953125f)+((levels==3)&&(y>=1.49609375f)));
}
}
