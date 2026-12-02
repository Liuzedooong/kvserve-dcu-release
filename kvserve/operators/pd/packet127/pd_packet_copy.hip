#include <hip/hip_runtime.h>
#include <stdint.h>
// Descriptors stay in mapped, pinned host memory until the stream is fenced.
// Keep the 4-page anchor geometry in the receive arena; transfer only used bytes.
__global__ void copy_packets(const uint8_t* src,uint8_t* dst,const int64_t* desc,
                            int count,int capacity,int inverse){
  int p=blockIdx.y;
  if(p>=count)return;
  int64_t n=desc[p*2],off=desc[p*2+1];
  int64_t x=(int64_t)blockIdx.x*1024+threadIdx.x*4;
  const uint8_t* s=src+(inverse?off:(int64_t)p*capacity);
  uint8_t* d=dst+(inverse?(int64_t)p*capacity:off);
  if(x+4<=n && !((uintptr_t)s&3) && !((uintptr_t)d&3))
    *(uint32_t*)(d+x)=*(const uint32_t*)(s+x);
  else for(int i=0;i<4;i++)if(x+i<n)d[x+i]=s[x+i];
}
extern "C" int pd_copy_packets(const void* src,void* dst,const void* desc,
                              int count,int capacity,int max_bytes,int inverse,void* stream){
  if(count<=0||count>256||max_bytes<=0||max_bytes>capacity)return -1;
  copy_packets<<<dim3((max_bytes+1023)/1024,count),256,0,(hipStream_t)stream>>>(
    (const uint8_t*)src,(uint8_t*)dst,(const int64_t*)desc,count,capacity,inverse);
  return hipGetLastError();
}
