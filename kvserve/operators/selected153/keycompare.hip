#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
namespace {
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
template<int Columns>
__global__ __launch_bounds__(256) void key_tile(QuantPart p,const int64_t* pages,int groups){
 constexpr int Lanes=Columns/4,Rows=256/Lanes,Repeats=256/Rows;
 int tile=blockIdx.x%(256/Columns),lg=blockIdx.x/(256/Columns),layer=lg/groups,group=lg%groups;
 if(p.precision[layer]<2||p.precision[layer]>3){__builtin_trap();return;}
 int lane=threadIdx.x%Lanes,row=threadIdx.x/Lanes,col=tile*Columns+lane*4;
 const uint8_t* src=reinterpret_cast<const uint8_t*>(p.pointers[layer]);
 uint32_t packed[Repeats];float lo[4],hi[4];
 #pragma unroll
 for(int d=0;d<4;d++){lo[d]=INFINITY;hi[d]=-INFINITY;}
 #pragma unroll
 for(int i=0;i<Repeats;i++){
  int token=row+i*Rows;int64_t physical=pages[group*4+token/64];
  packed[i]=*reinterpret_cast<const uint32_t*>(src+physical*16384+(token%64)*256+col);
  #pragma unroll
  for(int d=0;d<4;d++){float x=val(uint8_t(packed[i]>>(d*8)));lo[d]=fminf(lo[d],x);hi[d]=fmaxf(hi[d],x);}
 }
 __shared__ uint32_t extrema[Rows][Columns];
 __shared__ float lower[Columns],inverse[Columns];
 #pragma unroll
 for(int d=0;d<4;d++)extrema[row][lane*4+d]=unsigned(bf(lo[d]))|(unsigned(bf(hi[d]))<<16);
 __syncthreads();
 if(threadIdx.x<Columns){
  int c=threadIdx.x;float low=INFINITY,high=-INFINITY;
  #pragma unroll
  for(int r=0;r<Rows;r++){unsigned x=extrema[r][c];low=fminf(low,fv(uint16_t(x)));high=fmaxf(high,fv(uint16_t(x>>16)));}
  float scale=br(fmaxf(br(high-low),br(1e-5f))/float(p.precision[layer]-1));
  lower[c]=low;inverse[c]=1.f/scale;
  p.minimum[lg*256+tile*Columns+c]=bf(low);p.scale[lg*256+tile*Columns+c]=bf(scale);
 }
 __syncthreads();
 #pragma unroll
 for(int i=0;i<Repeats;i++){
  uint32_t result=0;
  #pragma unroll
  for(int d=0;d<4;d++)result|=uint32_t(quant23(val(uint8_t(packed[i]>>(d*8))),lower[lane*4+d],inverse[lane*4+d],p.precision[layer]))<<(8*d);
  *reinterpret_cast<uint32_t*>(p.codes+lg*65536+(row+i*Rows)*256+col)=result;
 }
}
__global__ __launch_bounds__(256) void value_tile(QuantPart p,const int64_t* pages,int groups){
 int page=blockIdx.x%(groups*4),layer=blockIdx.x/(groups*4);
 int row=(threadIdx.x%16)*4,channel=threadIdx.x/16,warp=threadIdx.x/64;
 const uint8_t* src=reinterpret_cast<const uint8_t*>(p.pointers[layer])+pages[page]*16384;
 uint32_t packed[16];float low[4],high[4];
 #pragma unroll
 for(int r=0;r<4;r++){low[r]=INFINITY;high[r]=-INFINITY;}
 #pragma unroll
 for(int d=0;d<16;d++){
  packed[d]=*reinterpret_cast<const uint32_t*>(src+(channel+d*16)*64+row);
  #pragma unroll
  for(int r=0;r<4;r++){float x=val(uint8_t(packed[d]>>(r*8)));low[r]=fminf(low[r],x);high[r]=fmaxf(high[r],x);}
 }
 #pragma unroll
 for(int r=0;r<4;r++){
  low[r]=fminf(low[r],__shfl_xor(low[r],16,64));low[r]=fminf(low[r],__shfl_xor(low[r],32,64));
  high[r]=fmaxf(high[r],__shfl_xor(high[r],16,64));high[r]=fmaxf(high[r],__shfl_xor(high[r],32,64));
 }
 __shared__ float lows[4][64],highs[4][64],lower[64],inverse[64];
 alignas(16) __shared__ uint8_t scratch[16384];
 if(channel%4==0){
  #pragma unroll
  for(int r=0;r<4;r++){lows[warp][row+r]=low[r];highs[warp][row+r]=high[r];}
 }
 __syncthreads();
 if(threadIdx.x<64){
  int r=threadIdx.x;float lo=INFINITY,hi=-INFINITY;
  #pragma unroll
  for(int w=0;w<4;w++){lo=fminf(lo,lows[w][r]);hi=fmaxf(hi,highs[w][r]);}
  float scale=br(fmaxf(br(hi-lo),br(1e-5f))/float(p.precision[layer]-1));
  lower[r]=lo;inverse[r]=1.f/scale;
  int ix=(layer*groups*4+page)*64+r;p.minimum[ix]=bf(lo);p.scale[ix]=bf(scale);
 }
 __syncthreads();
 #pragma unroll
 for(int d=0;d<16;d++){
  int col=channel+d*16;
  #pragma unroll
  for(int r=0;r<4;r++){
   int token=row+r;int at=(token*64+((col/4)^(token&31)))*4+(col&3);
   scratch[at]=quant(val(uint8_t(packed[d]>>(8*r))),lower[token],inverse[token],p.precision[layer]);
  }
 }
 __syncthreads();
 auto* words=reinterpret_cast<const uint32_t*>(scratch);
 auto* dst=reinterpret_cast<uint32_t*>(p.codes)+(layer*groups*4+page)*4096;
 for(int ix=threadIdx.x;ix<4096;ix+=256){int token=ix/64,col=ix%64;dst[ix]=words[token*64+(col^(token&31))];}
}
}
extern "C" int headmix_key_tile(QuantPart p,const int64_t* pages,const uint16_t*,int groups,int columns,hipStream_t stream){
 if(groups<1||groups>8)return -1;
 if(columns==32)key_tile<32><<<12*groups*8,256,0,stream>>>(p,pages,groups);
 else if(columns==64)key_tile<64><<<12*groups*4,256,0,stream>>>(p,pages,groups);
 else if(columns==128)key_tile<128><<<12*groups*2,256,0,stream>>>(p,pages,groups);
 else return -2;
 return int(hipGetLastError());
}
extern "C" int headmix_value_tile(QuantPart p,const int64_t* pages,const uint16_t*,int groups,int,hipStream_t stream){
 if(groups<1||groups>8)return -1;
 value_tile<<<12*groups*4,256,0,stream>>>(p,pages,groups);return int(hipGetLastError());
}

__global__ void quant23_test(unsigned* errors){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=33554432u)return;
 float x=val(uint8_t(i)),lo=val(uint8_t(i>>8)),hi=val(uint8_t(i>>16));int levels=2+(i>>24);
 float scale=br(fmaxf(br(hi-lo),br(1e-5f))/float(levels-1));float inv=1.f/scale;
 auto ref=quant(x,lo,inv,levels),got=quant23(x,lo,inv,levels);
 if(ref!=got){atomicAdd(errors,1u);atomicMin(errors+1,i);}
}
extern "C" int headmix_quant23_test(unsigned* errors,hipStream_t stream){
 quant23_test<<<131072,256,0,stream>>>(errors);return int(hipGetLastError());
}
