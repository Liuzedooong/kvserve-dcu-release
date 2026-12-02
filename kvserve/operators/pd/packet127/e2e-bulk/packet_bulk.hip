#include <hip/hip_runtime.h>
#include <stdint.h>
__global__ void offsets_kernel(const int* lengths,int64_t* offsets,int count){
 int i=threadIdx.x+blockIdx.x*blockDim.x;if(i>=count)return;
 int64_t at=0;for(int j=0;j<i;++j)at+=lengths[j];offsets[i]=at;
}
__global__ void compact_kernel(const uint8_t* in,uint8_t* out,const int* lengths,
                               const int64_t* offsets,int capacity){
 int row=blockIdx.y;int n=lengths[row];int begin=blockIdx.x*16384;
 if(begin>=n)return;
 int64_t to=offsets[row];
 for(int j=begin+threadIdx.x;j<n&&j<begin+16384;j+=blockDim.x)
  out[to+j]=in[int64_t(row)*capacity+j];
}
extern "C" int pd_bulk_copy_lengths(int* target,const int* source,int count,hipStream_t stream){
 return int(hipMemcpyAsync(target,source,count*sizeof(int),hipMemcpyDeviceToDevice,stream));
}
extern "C" int pd_bulk_compact(const uint8_t* in,uint8_t* out,const int* lengths,
                                int64_t* offsets,int count,int capacity,hipStream_t stream){
 offsets_kernel<<<(count+255)/256,256,0,stream>>>(lengths,offsets,count);
 compact_kernel<<<dim3((capacity+16383)/16384,count),256,0,stream>>>(in,out,lengths,offsets,capacity);
 return int(hipGetLastError());
}
