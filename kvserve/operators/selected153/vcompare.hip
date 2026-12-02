#include "qwen-opt67-tuned.hip"
#include <hip/hip_fp16.h>

namespace p0_chunk_stage {
__device__ __forceinline__ unsigned even147(unsigned x){
 x&=0x55555555u;x=(x|(x>>1))&0x33333333u;x=(x|(x>>2))&0x0f0f0f0fu;
 x=(x|(x>>4))&0x00ff00ffu;return (x|(x>>8))&0xffffu;
}
template<int Flags>
static __device__ inline bool lc_planes147(int& csize, const unsigned long long (&raw)[4],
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
    // Input already consists of the exact LC bitplanes.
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
namespace value_fusion {
__device__ __forceinline__ float val(uint8_t b){return __half2float(__ushort_as_half(uint16_t(b)<<8));}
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

struct QuantPart{const int64_t* pointers;const int* precision;uint8_t* codes;uint16_t* minimum;uint16_t* scale;};

using namespace p0_chunk_stage;

}
namespace mixedencode {
using namespace p0_chunk_stage;
using namespace value_fusion;
template<int Flags=1663,int PageSide=0>
__device__ __forceinline__ void key(int block,const byte* symbols,byte* payload,unsigned short* sizes,int padded,byte* a,byte* temp){
    auto* abuf=reinterpret_cast<long long*>(a);
    static_assert(PageSide >= -1 && PageSide <= 1, "Invalid page side");
    // Keep the original LC arithmetic; select disjoint K/V chunks per page.
    const int chunk = PageSide < 0 ? int(block)
        : int(block) / 12 * 24 + PageSide * 12 + int(block) % 12;
    const int tid = threadIdx.x;
    const auto* from=reinterpret_cast<const uint4*>(symbols+(int(block)%12*padded+int(block)/12)*CS)+2*tid;
    const uint4 p=from[0], q=from[1];
    const unsigned long long raw[4]={
        p.x|(static_cast<unsigned long long>(p.y)<<32),p.z|(static_cast<unsigned long long>(p.w)<<32),
        q.x|(static_cast<unsigned long long>(q.y)<<32),q.z|(static_cast<unsigned long long>(q.w)<<32),
    };
    p0_tupl_store_perm(a,raw);
    __syncthreads();
    int length=CS;
    bool good;
    if constexpr (Flags&126) {
        unsigned long long transformed[4];
        fx_bit8_load(reinterpret_cast<const unsigned long long*>(a),transformed);
        good=p0_lc_rze<Flags>(length,transformed,a,temp);
    } else {
        good=fx_bit8_rze2_encode(length,reinterpret_cast<const unsigned long long*>(a),a,temp);
    }
    __syncthreads();
    auto* dst=reinterpret_cast<uint4*>(payload+chunk*CS);
    if constexpr (Flags&1) {
        if (!good || length>=CS) {
            length=CS;
            dst[2*tid]=p;
            dst[2*tid+1]=q;
        }
    } else {
        if (!good || length>=CS) {
            length=CS;
            #pragma unroll
            for (int j=0;j<4;++j) abuf[4*tid+j]=raw[j];
        }
        __syncthreads();
    }
    if (tid==0) sizes[chunk]=length;
    if (!(Flags&1) || (good && length<CS)) {
        const auto* src=reinterpret_cast<const uint4*>(a);
        const int words=length/16;
        if constexpr (Flags&128) {
            if (tid<words) dst[tid]=src[tid];
            if (tid+TPB<words) dst[tid+TPB]=src[tid+TPB];
        } else {
            for (int i=tid;i<words;i+=TPB) dst[i]=src[i];
        }
        if (tid<(length&15)) {
            const int i=(length&~15)+tid;
            payload[chunk*CS+i]=a[i];
        }
    }
}
template<int Flags=1663>
__device__ __forceinline__ void value_fallback147(int block,QuantPart part,const int64_t* pages,int groups,byte* payload,unsigned short* sizes,byte* a,byte* temp){
 auto* abuf=reinterpret_cast<long long*>(a);
 const int tid=threadIdx.x;
 int page=block%(groups*4),layer=block/(groups*4);
 int row=(threadIdx.x%16)*4,channel=threadIdx.x/16,warp=threadIdx.x/64;
 const uint8_t* src=reinterpret_cast<const uint8_t*>(part.pointers[layer])+pages[page]*16384;
 uint32_t packed[8];float low[4],high[4];
 #pragma unroll
 for(int r=0;r<4;r++){low[r]=INFINITY;high[r]=-INFINITY;}
 #pragma unroll
 for(int d=0;d<8;d++){
  packed[d]=*reinterpret_cast<const uint32_t*>(src+(channel+d*32)*64+row);
  #pragma unroll
  for(int r=0;r<4;r++){float x=val(uint8_t(packed[d]>>(r*8)));low[r]=fminf(low[r],x);high[r]=fmaxf(high[r],x);}
 }
 #pragma unroll
 for(int r=0;r<4;r++){
  low[r]=fminf(low[r],__shfl_xor(low[r],16,64));low[r]=fminf(low[r],__shfl_xor(low[r],32,64));
  high[r]=fmaxf(high[r],__shfl_xor(high[r],16,64));high[r]=fmaxf(high[r],__shfl_xor(high[r],32,64));
 }
 float (*lows)[64]=reinterpret_cast<float (*)[64]>(temp);float (*highs)[64]=lows+8;float* lower=&highs[8][0];float* inverse=lower+64;
 uint8_t* scratch=a;
 if(channel%4==0){
  #pragma unroll
  for(int r=0;r<4;r++){lows[warp][row+r]=low[r];highs[warp][row+r]=high[r];}
 }
 __syncthreads();
 if(threadIdx.x<64){
  int r=threadIdx.x;float lo=INFINITY,hi=-INFINITY;
  #pragma unroll
  for(int w=0;w<8;w++){lo=fminf(lo,lows[w][r]);hi=fmaxf(hi,highs[w][r]);}
  float scale=br(fmaxf(br(hi-lo),br(1e-5f))/float(part.precision[layer]-1));
  lower[r]=lo;inverse[r]=1.f/scale;
  int ix=(layer*groups*4+page)*64+r;part.minimum[ix]=bf(lo);part.scale[ix]=bf(scale);
 }
 __syncthreads();
 #pragma unroll
 for(int d=0;d<8;d++){
  int col=channel+d*32;
  #pragma unroll
  for(int r=0;r<4;r++){
   int token=row+r;int at=(token*64+((col/4)^(token&31)))*4+(col&3);
   scratch[at]=quant(val(uint8_t(packed[d]>>(8*r))),lower[token],inverse[token],part.precision[layer]);
  }
 }
 __syncthreads();

 uint4 p,q;
 uint32_t* pp=reinterpret_cast<uint32_t*>(&p);uint32_t* qq=reinterpret_cast<uint32_t*>(&q);
 const auto* words=reinterpret_cast<const uint32_t*>(a);
 #pragma unroll
 for(int j=0;j<8;j++){
  int ix=tid*8+j,token=ix/64,col=ix%64;
  uint32_t word=words[token*64+(col^(token&31))];
  if(j<4)pp[j]=word;else qq[j-4]=word;
 }
 if(part.codes){auto* codeout=reinterpret_cast<uint4*>(part.codes)+(layer*groups*4+page)*1024;
 codeout[2*tid]=p;codeout[2*tid+1]=q;}
 const int chunk=page*24+12+layer;
    const unsigned long long raw[4]={
        p.x|(static_cast<unsigned long long>(p.y)<<32),p.z|(static_cast<unsigned long long>(p.w)<<32),
        q.x|(static_cast<unsigned long long>(q.y)<<32),q.z|(static_cast<unsigned long long>(q.w)<<32),
    };
    __syncthreads();
    p0_tupl_store_perm(a,raw);
    __syncthreads();
    int length=CS;
    bool good;
    if constexpr (Flags&126) {
        unsigned long long transformed[4];
        fx_bit8_load(reinterpret_cast<const unsigned long long*>(a),transformed);
        good=p0_lc_rze<Flags>(length,transformed,a,temp);
    } else {
        good=fx_bit8_rze2_encode(length,reinterpret_cast<const unsigned long long*>(a),a,temp);
    }
    __syncthreads();
    auto* dst=reinterpret_cast<uint4*>(payload+chunk*CS);
    if constexpr (Flags&1) {
        if (!good || length>=CS) {
            length=CS;
            dst[2*tid]=p;
            dst[2*tid+1]=q;
        }
    } else {
        if (!good || length>=CS) {
            length=CS;
            #pragma unroll
            for (int j=0;j<4;++j) abuf[4*tid+j]=raw[j];
        }
        __syncthreads();
    }
    if (tid==0) sizes[chunk]=length;
    if (!(Flags&1) || (good && length<CS)) {
        const auto* src=reinterpret_cast<const uint4*>(a);
        const int words=length/16;
        if constexpr (Flags&128) {
            if (tid<words) dst[tid]=src[tid];
            if (tid+TPB<words) dst[tid+TPB]=src[tid+TPB];
        } else {
            for (int i=tid;i<words;i+=TPB) dst[i]=src[i];
        }
        if (tid<(length&15)) {
            const int i=(length&~15)+tid;
            payload[chunk*CS+i]=a[i];
        }
    }
}
template<bool Swizzle,int Flags=1663>
__device__ __forceinline__ void value(int block,QuantPart part,const int64_t* pages,int groups,byte* payload,unsigned short* sizes,byte* a,byte* temp){
 if(part.precision[block/(groups*4)]<2 || part.precision[block/(groups*4)]>3 || part.codes){__builtin_trap();return;}
 auto* abuf=reinterpret_cast<long long*>(a);
 const int tid=threadIdx.x;
 int page=block%(groups*4),layer=block/(groups*4);
 int row=(threadIdx.x%16)*4,channel=threadIdx.x/16,warp=threadIdx.x/64;
 const uint8_t* src=reinterpret_cast<const uint8_t*>(part.pointers[layer])+pages[page]*16384;
 uint32_t packed[8];float low[4],high[4];
 #pragma unroll
 for(int r=0;r<4;r++){low[r]=INFINITY;high[r]=-INFINITY;}
 #pragma unroll
 for(int d=0;d<8;d++){
  packed[d]=*reinterpret_cast<const uint32_t*>(src+(channel+d*32)*64+row);
  #pragma unroll
  for(int r=0;r<4;r++){float x=val(uint8_t(packed[d]>>(r*8)));low[r]=fminf(low[r],x);high[r]=fmaxf(high[r],x);}
 }
 #pragma unroll
 for(int r=0;r<4;r++){
  low[r]=fminf(low[r],__shfl_xor(low[r],16,64));low[r]=fminf(low[r],__shfl_xor(low[r],32,64));
  high[r]=fmaxf(high[r],__shfl_xor(high[r],16,64));high[r]=fmaxf(high[r],__shfl_xor(high[r],32,64));
 }
 float (*lows)[64]=reinterpret_cast<float (*)[64]>(temp);float (*highs)[64]=lows+8;float* lower=&highs[8][0];float* inverse=lower+64;
 uint8_t* scratch=a;
 if(channel%4==0){
  #pragma unroll
  for(int r=0;r<4;r++){lows[warp][row+r]=low[r];highs[warp][row+r]=high[r];}
 }
 __syncthreads();
 if(threadIdx.x<64){
  int r=threadIdx.x;float lo=INFINITY,hi=-INFINITY;
  #pragma unroll
  for(int w=0;w<8;w++){lo=fminf(lo,lows[w][r]);hi=fmaxf(hi,highs[w][r]);}
  float scale=br(fmaxf(br(hi-lo),br(1e-5f))/float(part.precision[layer]-1));
  lower[r]=lo;inverse[r]=1.f/scale;
  int ix=(layer*groups*4+page)*64+r;part.minimum[ix]=bf(lo);part.scale[ix]=bf(scale);
 }
 __syncthreads();
 unsigned interleaved[2]={0,0};
 #pragma unroll
 for(int d=0;d<8;d++){
  #pragma unroll
  for(int r=0;r<4;r++){
   int token=row+r;
   unsigned q=quant23(val(uint8_t(packed[d]>>(8*r))),lower[token],inverse[token],part.precision[layer]);
   interleaved[d&1]|=q<<(2*((3-r)*4+3-d/2));
  }
 }
 #pragma unroll
 for(int side=0;side<2;side++){
  #pragma unroll
  for(int bit=0;bit<2;bit++){
   int ix=((bit*4+row/16)*64+channel+side*32)*4+3-(row%16)/4;
   if constexpr(Swizzle)ix^=(ix>>4)&63;
   reinterpret_cast<unsigned short*>(a)[ix]=even147(interleaved[side]>>bit);
  }
 }
 __syncthreads();
 unsigned long long planes[4]={};
 const int subwarp=tid/32,lane=tid%32;
 if((lane&6)==6){
  #pragma unroll
  for(int it=0;it<2;it++){
   #pragma unroll
   for(int side=0;side<2;side++){
    int cbase=(side?0:32)+(3-lane/8)*8+subwarp/4+it*4;
    int word=((7-lane%8)*4+subwarp%4)*64+cbase;
    if constexpr(Swizzle){
     unsigned long long v=0;
     #pragma unroll
     for(int h=0;h<4;h++){int ix=word*4+h;ix^=(ix>>4)&63;v|=static_cast<unsigned long long>(reinterpret_cast<unsigned short*>(a)[ix])<<(16*h);}
     planes[2*it+side]=v;
    }else planes[2*it+side]=reinterpret_cast<unsigned long long*>(a)[word];
   }
  }
 }
 // lc_planes147 completes all input reads before reusing the same scratch as slots.
 const int chunk=page*24+12+layer;
 int length=CS;bool good=lc_planes147<Flags>(length,planes,a,temp);
 __syncthreads();
 auto* dst=reinterpret_cast<uint4*>(payload+chunk*CS);
 if(!good || length>=CS){
  // Safe original-byte fallback; small alphabets normally cannot reach this bound.
  length=CS;
  #pragma unroll
  for(int j=0;j<32;j++){
   int g=tid*32+j,token=g/256,col=g%256,ix=(layer*groups*4+page)*64+token;
   payload[chunk*CS+g]=quant(val(src[col*64+token]),fv(part.minimum[ix]),1.f/fv(part.scale[ix]),part.precision[layer]);
  }
 }else{
  const auto* from=reinterpret_cast<const uint4*>(a);
  for(int i=tid;i<length/16;i+=TPB)dst[i]=from[i];
  if(tid<(length&15)){int i=(length&~15)+tid;payload[chunk*CS+i]=a[i];}
 }
 if(tid==0)sizes[chunk]=length;
}

template<int Order,int Occupancy>
__global__ __launch_bounds__(512,Occupancy) void run(const byte* codes,QuantPart part,const int64_t* pages,int groups,int count,byte* payload,unsigned short* sizes){
 alignas(16) __shared__ long long buf[CS/8];
 __shared__ long long tmp[(FX_SLOT_OFF<4608?4608:FX_SLOT_OFF)/8];
 byte* a=reinterpret_cast<byte*>(buf);byte* temp=reinterpret_cast<byte*>(tmp);
 int b=blockIdx.x;bool iskey;int logical;
 if constexpr(Order==1){
  if(count==groups*4){iskey=(b%2)==0;logical=b/2;}
  else{iskey=b<count*12;logical=iskey?b:b-count*12;}
 }else{iskey=b<count*12;logical=iskey?b:b-count*12;}
 if(iskey)key(logical,codes,payload,sizes,groups*4,a,temp);
 else value<false>(logical,part,pages,groups,payload,sizes,a,temp);
}
}
extern "C" int headmix_mixed_0_2(const byte* codes,value_fusion::QuantPart part,const int64_t* pages,int groups,int count,byte* payload,unsigned short* sizes,hipStream_t stream){
 if(groups<1||groups>8||count<1||count>groups*4)return -1;
 mixedencode::run<0,2><<<12*(count+groups*4),512,0,stream>>>(codes,part,pages,groups,count,payload,sizes);
 return int(hipGetLastError());}
extern "C" int headmix_mixed_1_2(const byte* codes,value_fusion::QuantPart part,const int64_t* pages,int groups,int count,byte* payload,unsigned short* sizes,hipStream_t stream){
 if(groups<1||groups>8||count<1||count>groups*4)return -1;
 mixedencode::run<1,2><<<12*(count+groups*4),512,0,stream>>>(codes,part,pages,groups,count,payload,sizes);
 return int(hipGetLastError());}
extern "C" int headmix_mixed_0_3(const byte* codes,value_fusion::QuantPart part,const int64_t* pages,int groups,int count,byte* payload,unsigned short* sizes,hipStream_t stream){
 if(groups<1||groups>8||count<1||count>groups*4)return -1;
 mixedencode::run<0,3><<<12*(count+groups*4),512,0,stream>>>(codes,part,pages,groups,count,payload,sizes);
 return int(hipGetLastError());}
extern "C" int headmix_mixed_1_3(const byte* codes,value_fusion::QuantPart part,const int64_t* pages,int groups,int count,byte* payload,unsigned short* sizes,hipStream_t stream){
 if(groups<1||groups>8||count<1||count>groups*4)return -1;
 mixedencode::run<1,3><<<12*(count+groups*4),512,0,stream>>>(codes,part,pages,groups,count,payload,sizes);
 return int(hipGetLastError());}
