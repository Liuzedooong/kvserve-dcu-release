#include "qwen-opt67-tuned.hip"
#include <hip/hip_fp16.h>
namespace value_fusion {
__device__ __forceinline__ float val(uint8_t b){return __half2float(__ushort_as_half(uint16_t(b)<<8));}
__device__ __forceinline__ uint16_t bf(float x){unsigned b=__float_as_uint(x);return (b+0x7fff+((b>>16)&1))>>16;}
__device__ __forceinline__ float fv(uint16_t x){return __uint_as_float(unsigned(x)<<16);}
__device__ __forceinline__ float br(float x){return fv(bf(x));}
__device__ __forceinline__ uint8_t quant(float x,float lo,float inv,int levels){return min(levels-1,max(0,__float2int_rn(br(br(x-lo)*inv))));}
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
__device__ __forceinline__ void value(int block,QuantPart part,const int64_t* pages,int groups,byte* payload,unsigned short* sizes,byte* a,byte* temp){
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
 else value(logical,part,pages,groups,payload,sizes,a,temp);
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
