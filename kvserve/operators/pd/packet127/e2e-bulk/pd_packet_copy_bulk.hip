#include <hip/hip_runtime.h>
#include <stdint.h>
__global__ void copy_bulk(const uint8_t* src,uint8_t* dst,const int64_t* desc,
                         int count,int capacity,int inverse){
 int p=blockIdx.y;if(p>=count)return;
 int64_t n=desc[p*2],off=desc[p*2+1];
 const uint8_t* s=src+(inverse?off:(int64_t)p*capacity);
 uint8_t* d=dst+(inverse?(int64_t)p*capacity:off);
 int64_t start=int64_t(blockIdx.x)*4096+threadIdx.x*4;
 #pragma unroll
 for(int j=0;j<4;++j){
  int64_t x=start+j*1024;
  if(x+4<=n&&!((uintptr_t)s&3)&&!((uintptr_t)d&3))
   *(uint32_t*)(d+x)=*(const uint32_t*)(s+x);
  else for(int i=0;i<4;++i)if(x+i<n)d[x+i]=s[x+i];
 }
}
extern "C" int pd_copy_packets(const void* src,void* dst,const void* desc,
 int count,int capacity,int max_bytes,int inverse,void* stream){
 if(count<=0||count>512||max_bytes<=0||max_bytes>capacity)return -1;
 copy_bulk<<<dim3((max_bytes+4095)/4096,count),256,0,(hipStream_t)stream>>>(
  (const uint8_t*)src,(uint8_t*)dst,(const int64_t*)desc,count,capacity,inverse);
 return int(hipGetLastError());
}
