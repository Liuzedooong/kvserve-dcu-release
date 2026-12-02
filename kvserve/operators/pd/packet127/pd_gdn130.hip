#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>
// v130 vectorized INT4 arithmetic, adapted to the existing P/D room header.
// TP-dependent sizes are runtime dimensions, never hard-coded TP4 shapes.
__device__ int q4(float x,float scale){float q=x/scale;return max(-7,min(7,int(q<0?-floorf(-q+.5f):floorf(q+.5f))))+8;}
__global__ void pack(const float* state,uint8_t* wire,const int64_t* args,
                     int64_t ls,int64_t ss,int groups,int row,int layers,int* done){
 int layer=blockIdx.y,tid=threadIdx.x,g=blockIdx.x*8+tid/32,lane=tid%32;
 if(g>=groups)return;
 const float* src=state+layer*ls+args[0]*ss+g*128+lane*4;
 float4 v=*(const float4*)src;
 float peak=fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w)));
 for(int s=16;s;s>>=1)peak=fmaxf(peak,__shfl_xor(peak,s,32));
 float scale=peak>0?peak/7.f:1.f;
 uint8_t* p=wire+(int64_t)layer*row;
 uint16_t codes=q4(v.x,scale)|(q4(v.y,scale)<<4)|(q4(v.z,scale)<<8)|(q4(v.w,scale)<<12);
 ((uint16_t*)(p+8+groups*4))[g*32+lane]=codes;
 if(!lane)((float*)(p+8))[g]=scale;
 if(!blockIdx.x&&!tid){*(int64_t*)p=args[1];if(!layer)*done=row*layers;}
}
__global__ void unpack(float* state,const uint8_t* wire,const int64_t* args,
                       int64_t ls,int64_t ss,int groups,int row,int* done){
 int layer=blockIdx.y,index=(blockIdx.x*256+threadIdx.x)*8;
 if(index>=groups*128)return;
 const uint8_t* p=wire+(int64_t)layer*row;
 if(*(const int64_t*)p!=args[1]){if(!index)atomicExch(done,1);return;}
 uint32_t codes=((const uint32_t*)(p+8+groups*4))[index/8];
 float scale=((const float*)(p+8))[index/128],v[8];
 for(int i=0;i<8;i++)v[i]=(int((codes>>(i*4))&15)-8)*scale;
 float4* dst=(float4*)(state+layer*ls+args[0]*ss+index);
 dst[0]=make_float4(v[0],v[1],v[2],v[3]);dst[1]=make_float4(v[4],v[5],v[6],v[7]);
}
extern "C" int pd_gdn130(float* state,uint8_t* wire,const int64_t* args,int64_t ls,int64_t ss,
                         int groups,int row,int layers,int* done,int encode,hipStream_t stream){
 if(groups<=0||groups%2||row!=8+groups*68||layers<=0)return -1;
 if(encode)pack<<<dim3((groups+7)/8,layers),256,0,stream>>>(state,wire,args,ls,ss,groups,row,layers,done);
 else{hipError_t e=hipMemsetAsync(done,0,4,stream);if(e)return e;
 unpack<<<dim3((groups*128+2047)/2048,layers),256,0,stream>>>(state,wire,args,ls,ss,groups,row,done);}
 return hipGetLastError();
}

// Append to pd_gdn130.hip. Same v130 INT4 group128 arithmetic, BF16 conv input.
__device__ float loadbf(uint16_t x){return __uint_as_float(uint32_t(x)<<16);}
__device__ uint16_t storebf(float x){unsigned u=__float_as_uint(x);return uint16_t((u+0x7fff+((u>>16)&1))>>16);}
__global__ void convpack(const uint16_t* state,uint8_t* wire,const int64_t* args,
 int64_t ls,int64_t ss,int groups,int row,int layers,int* done){
 int layer=blockIdx.y,tid=threadIdx.x,g=blockIdx.x*8+tid/32,lane=tid%32;
 if(g>=groups)return;
 uint2 x=((const uint2*)(state+layer*ls+args[0]*ss+g*128))[lane];
 float v[4]={loadbf(x.x&65535),loadbf(x.x>>16),loadbf(x.y&65535),loadbf(x.y>>16)};
 float peak=fmaxf(fmaxf(fabsf(v[0]),fabsf(v[1])),fmaxf(fabsf(v[2]),fabsf(v[3])));
 for(int step=16;step;step>>=1)peak=fmaxf(peak,__shfl_xor(peak,step,32));
 float scale=peak>0?peak/7.f:1.f;
 uint8_t* p=wire+(int64_t)layer*row;
 uint16_t codes=q4(v[0],scale)|(q4(v[1],scale)<<4)|(q4(v[2],scale)<<8)|(q4(v[3],scale)<<12);
 ((uint16_t*)(p+8+groups*4))[g*32+lane]=codes;
 if(!lane)((float*)(p+8))[g]=scale;
 if(!blockIdx.x&&!tid){*(int64_t*)p=args[1];if(!layer)*done=row*layers;}
}
__global__ void convunpack(uint16_t* state,const uint8_t* wire,const int64_t* args,
 int64_t ls,int64_t ss,int groups,int row,int* done){
 int layer=blockIdx.y,index=(blockIdx.x*256+threadIdx.x)*8;
 if(index>=groups*128)return;
 const uint8_t* p=wire+(int64_t)layer*row;
 if(*(const int64_t*)p!=args[1]){if(!index)atomicExch(done,1);return;}
 unsigned codes=((const unsigned*)(p+8+groups*4))[index/8];
 float scale=((const float*)(p+8))[index/128];unsigned values[4];
 for(int i=0;i<4;i++)values[i]=unsigned(storebf((int((codes>>(i*8))&15)-8)*scale))|
   (unsigned(storebf((int((codes>>(i*8+4))&15)-8)*scale))<<16);
 ((uint4*)(state+layer*ls+args[0]*ss+index))[0]=make_uint4(values[0],values[1],values[2],values[3]);
}
extern "C" int pd_conv130(uint16_t* state,uint8_t* wire,const int64_t* args,int64_t ls,int64_t ss,
 int groups,int row,int layers,int* done,int encode,hipStream_t stream){
 if(groups<=0||groups%2||row!=8+groups*68||layers<=0)return -1;
 if(encode)convpack<<<dim3((groups+7)/8,layers),256,0,stream>>>(state,wire,args,ls,ss,groups,row,layers,done);
 else{hipError_t e=hipMemsetAsync(done,0,4,stream);if(e)return e;
 convunpack<<<dim3((groups*128+2047)/2048,layers),256,0,stream>>>(state,wire,args,ls,ss,groups,row,done);}
 return hipGetLastError();
}
