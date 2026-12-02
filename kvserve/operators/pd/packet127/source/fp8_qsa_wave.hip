#include "fp8_headmix_encode_direct.hip"
namespace fastqsa {
__device__ int magnitude(unsigned bits,unsigned maximum){
 int e=bits>>7,me=maximum>>7;
 int mant=(bits&127)+(e?128:0),mm=(maximum&127)+(me?128:0);
 int shift=min(12,max(me,1)-max(e,1));
 unsigned lhs=mant*14;int code=0;
 #pragma unroll
 for(int k=0;k<7;k++)code+=lhs>=unsigned(mm*(2*k+1))<<shift;
 return maximum?code:0;
}
__global__ __launch_bounds__(256) void pack(byte* wire,const int64_t* qsa,const int64_t* rows,int count){
 int slot=blockIdx.y,group=blockIdx.x*4+threadIdx.x/64,lane=threadIdx.x%64;
 const auto* src=reinterpret_cast<const uint32_t*>(qsa[group/16])+rows[slot]*1024+(group%16)*64;
 unsigned packed=src[lane],a=packed&65535,b=packed>>16;
 unsigned maximum=max(a&32767u,b&32767u);
 for(int step=32;step;step/=2)maximum=max(maximum,__shfl_xor(maximum,step,64));
 int qa,qb;
 if(maximum<32640){qa=magnitude(a&32767u,maximum);qb=magnitude(b&32767u,maximum);}
 else{
  // Preserve the original arithmetic for Inf/NaN, outside finite fast path.
  float x=__uint_as_float(a<<16),y=__uint_as_float(b<<16),peak=fmaxf(fabsf(x),fabsf(y));
  for(int step=32;step;step/=2)peak=fmaxf(peak,__shfl_xor(peak,step,64));
  maximum=__float_as_uint(peak)>>16;qa=0;qb=0;
  if(peak>0){
   #pragma unroll
   for(int k=0;k<7;k++){qa+=double(fabsf(x))*14.0>=double(peak)*double(2*k+1);qb+=double(fabsf(y))*14.0>=double(peak)*double(2*k+1);}
  }
 }
 qa=(a&32768u)?-qa:qa;qb=(b&32768u)?-qb:qb;
 byte* dst=wire+int64_t(slot)*page67::Capacity+15424+group*68;
 dst[lane]=byte((qa+8)|((qb+8)<<4));
 if(lane==0){float peak=__uint_as_float(maximum<<16);*reinterpret_cast<float*>(dst+64)=peak>0?peak/7.f:1.f;}
}
__global__ void check_math(int* errors){
 unsigned bits=blockIdx.x*256+threadIdx.x;
 if(bits>=32640)return;
 for(int j=0;j<32;j++){
  unsigned maximum=bits+(32639-bits)*j/31;
  float x=__uint_as_float(bits<<16),peak=__uint_as_float(maximum<<16);int expected=0;
  if(peak>0){for(int k=0;k<7;k++)expected+=double(x)*14.0>=double(peak)*double(2*k+1);}
  if(magnitude(bits,maximum)!=expected)atomicAdd(errors,1);
 }
}
}
extern "C" int headmix_qsa_test(int* errors,hipStream_t stream){fastqsa::check_math<<<128,256,0,stream>>>(errors);return int(hipGetLastError());}
extern "C" int headmix_finish_fast(const byte* slots,const unsigned short* sizes,byte* wire,int* used,
 const uint16_t* km,const uint16_t* ks,const uint16_t* vm,const uint16_t* vs,
 const int64_t* qsa,const int64_t* rows,int count,int padded,hipStream_t stream){
 if(count<1||count>32||padded<count||padded>32||padded%4)return -1;
 page67::metadata<<<dim3(30,count),256,0,stream>>>(wire,km,ks,vm,vs,qsa,rows,count,padded);
 fastqsa::pack<<<dim3(48,count),256,0,stream>>>(wire,qsa,rows,count);
 page67::compact_pages<<<dim3(24,count),128,0,stream>>>(slots,sizes,wire,used,count);
 return int(hipGetLastError());
}
