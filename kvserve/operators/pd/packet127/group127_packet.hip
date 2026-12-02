#include "group127_qsa_wave.hip"
namespace packetfast {
using namespace page67;
using fastqsa::magnitude;
__device__ __forceinline__ void meta(int block,byte* wire,const uint16_t* km,const uint16_t* ks,const uint16_t* vm,const uint16_t* vs,const int64_t* qsa,const int64_t* rows,int count,int padded){
 int slot=blockIdx.y, ix=block*256+threadIdx.x;
 if(slot>=count)return;
 byte* packet=wire+int64_t(slot)*Capacity;
 // One thread owns the entire header: avoid zeroing racing magic/version stores.
 if(ix<7680){
  int layer,at;uint16_t value;
  if(ix<6144){int side=ix/3072;layer=ix/256%12;at=ix%256;
   value=(side?ks:km)[(layer*(padded/4)+slot/4)*256+at];
  }else{int side=(ix-6144)/768;layer=(ix-6144)/64%12;at=ix%64;
   value=(side?vs:vm)[layer*padded*64+slot*64+at];}
  if(slot%4==0||ix>=6144){int at=slot%4==0?ix:ix-6144;reinterpret_cast<uint16_t*>(packet+64)[at]=value;}
 }

}
__device__ __forceinline__ void qpack(int block,byte* wire,const int64_t* qsa,const int64_t* rows,int count){
 int slot=blockIdx.y,group=block*4+threadIdx.x/64,lane=threadIdx.x%64;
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
 byte* dst=wire+int64_t(slot)*page67::Capacity+64+(slot%4==0?12288:0)+3072+group*66;
 dst[lane]=byte((qa+8)|((qb+8)<<4));
 if(lane==0)*reinterpret_cast<uint16_t*>(dst+64)=uint16_t(maximum);
}
__device__ __forceinline__ void compact(int block,const byte* slots,const unsigned short* sizes,byte* wire,int* used,int count){
 int object=blockIdx.y,chunk=block,tid=threadIdx.x,lane=tid%64;
 sizes+=object*Chunks;slots+=int64_t(object)*Chunks*CS;
 byte* packet=wire+int64_t(object)*Capacity;int Frame=64+(object%4==0?12288:0)+3072+12672;byte* frame=packet+Frame;
 int prefix=0;
 const auto* pairs=reinterpret_cast<const uint32_t*>(sizes);
 for(int i=lane;i<Chunks/2;i+=64){uint32_t p=pairs[i];prefix+=(2*i<chunk?int(p&65535u):0)+(2*i+1<chunk?int(p>>16):0);}
 for(int step=32;step;step/=2)prefix+=__shfl_xor(prefix,step,64);
 int length=sizes[chunk];
 if(tid==0){
  if(chunk==0)*reinterpret_cast<int64_t*>(frame)=int64_t(Chunks)*CS;
  reinterpret_cast<unsigned short*>(frame+8)[chunk]=length;
  if(chunk==Chunks-1){for(int j=0;j<32;j++)reinterpret_cast<uint16_t*>(packet)[j]=0;reinterpret_cast<uint64_t*>(packet)[0]=Magic;reinterpret_cast<int*>(packet)[2]=4;reinterpret_cast<int*>(packet)[5]=-(object%4)*Capacity;reinterpret_cast<int*>(packet)[6]=object%4==0?12288:0;reinterpret_cast<int*>(packet)[7]=min(4,count-(object/4)*4);int bytes=56+prefix+length;used[object]=Frame+bytes;reinterpret_cast<int*>(packet)[3]=Frame+bytes;reinterpret_cast<int*>(packet)[4]=bytes;}
 }
 p0_chunk_stage::p0_compact_copy<16,256>(frame+56+prefix,slots+chunk*CS,length);
}
__global__ __launch_bounds__(256) void finish(const byte* slots,const unsigned short* sizes,byte* wire,int* used,const uint16_t* km,const uint16_t* ks,const uint16_t* vm,const uint16_t* vs,const int64_t* qsa,const int64_t* rows,int count,int padded){
 int block=blockIdx.x;
 if(block<30)meta(block,wire,km,ks,vm,vs,qsa,rows,count,padded);
 else if(block<78)qpack(block-30,wire,qsa,rows,count);
 else compact(block-78,slots,sizes,wire,used,count);
}
__global__ __launch_bounds__(256) void compact_only(const byte* slots,const unsigned short* sizes,byte* wire,int* used,int count){compact(blockIdx.x,slots,sizes,wire,used,count);}
}
extern "C" int headmix_finish_packetfast(const byte* slots,const unsigned short* sizes,byte* wire,int* used,const uint16_t* km,const uint16_t* ks,const uint16_t* vm,const uint16_t* vs,const int64_t* qsa,const int64_t* rows,int count,int padded,hipStream_t stream){
 if(count<1||count>32||padded<count||padded>32||padded%4)return -1;
#if PACKET_MODE == 1
 packetfast::finish<<<dim3(102,count),256,0,stream>>>(slots,sizes,wire,used,km,ks,vm,vs,qsa,rows,count,padded);
#elif PACKET_MODE == 2
 packetfast::finish<<<dim3(78,count),256,0,stream>>>(slots,sizes,wire,used,km,ks,vm,vs,qsa,rows,count,padded);
 packetfast::compact_only<<<dim3(24,count),256,0,stream>>>(slots,sizes,wire,used,count);
#else
 page67::metadata<<<dim3(30,count),256,0,stream>>>(wire,km,ks,vm,vs,qsa,rows,count,padded);
 fastqsa::pack<<<dim3(48,count),256,0,stream>>>(wire,qsa,rows,count);
 packetfast::compact_only<<<dim3(24,count),256,0,stream>>>(slots,sizes,wire,used,count);
#endif
 return int(hipGetLastError());
}
