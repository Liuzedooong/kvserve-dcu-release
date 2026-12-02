#include "fp8_headmix.h"
#include "qwen-opt70-restore.hip"

#include <hip/hip_fp16.h>
// Specialized to the BF16-rounded output of dequantization. Exactness against
// the generic FP8 converter is checked for every 16-bit BF16 bit pattern.
__device__ __forceinline__ uint8_t headmix_fp8_bf16(float x){
 if(isnan(x))return 0x7f;
 float v=copysignf(fminf(fabsf(x),57344.0f),x);
 unsigned h=__half_as_ushort(__float2half_rn(v));
 return uint8_t((h+127+((h>>8)&1))>>8);
}
__global__ void test_conversion(int* mismatches){
 unsigned bits=blockIdx.x*blockDim.x+threadIdx.x;
 if(bits<65536){float x=__uint_as_float(bits<<16);if(headmix_fp8(x)!=headmix_fp8_bf16(x))atomicAdd(mismatches,1);}
}
extern "C" int headmix_test_conversion(int* result,hipStream_t stream){
 test_conversion<<<256,256,0,stream>>>(result);return int(hipGetLastError());}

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


namespace page67 {
constexpr int Frame=28480,Capacity=421760;
constexpr uint64_t Magic=0x47434c383357514bULL;
__device__ __forceinline__ uint16_t qsa_value(const byte* packet,int layer,int i){
 const byte* group=packet+64+reinterpret_cast<const int*>(packet)[6]+3072+(layer*16+i/128)*66;
 int packed=group[(i%128)/2];int q=((i&1)?(packed>>4):(packed&15))-8;
 return qwen_writeback::bf_bits(float(q)*(qwen_writeback::bf_value(*reinterpret_cast<const uint16_t*>(group+64))>0?qwen_writeback::bf_value(*reinterpret_cast<const uint16_t*>(group+64))/7.f:1.f));
}

template<bool Key>
__device__ void write_page(const byte* symbols,const byte* packet,const int64_t* bases,
 const uint16_t* signs,int64_t target,int layer){
 int lane=threadIdx.x%32;
 auto* dst=reinterpret_cast<uint8_t*>(bases[layer*2+(Key?0:1)]);
 const uint16_t* km=reinterpret_cast<const uint16_t*>(packet+reinterpret_cast<const int*>(packet)[5]+64);
 const uint16_t* ks=km+3072;const uint16_t* vm=reinterpret_cast<const uint16_t*>(packet+64+reinterpret_cast<const int*>(packet)[6]);const uint16_t* vs=vm+768;
 float lower[8],factor[8];
 for(int d=0;d<8;d++){int col=lane+d*32;
  if constexpr(Key){lower[d]=qwen_writeback::bf_value(km[layer*256+col]);factor[d]=qwen_writeback::bf_value(ks[layer*256+col]);}}
 for(int row=threadIdx.x/32;row<64;row+=TPB/32){
  float v[8],lo=0,step=0;
  if constexpr(!Key){lo=qwen_writeback::bf_value(vm[layer*64+row]);step=qwen_writeback::bf_value(vs[layer*64+row]);}
  for(int d=0;d<8;d++){int col=lane+d*32;
   v[d]=qwen_writeback::bf_round(qwen_writeback::bf_round(float(symbols[row*256+col])*(Key?factor[d]:step))+(Key?lower[d]:lo));}
  for(int d=0;d<8;d++){int col=lane+d*32;int at=Key?row*256+col:col*64+row;dst[target*16384+at]=headmix_fp8_bf16(v[d]);}
 }
}
// Reuse the other LC scratch buffer, swizzle its word columns, then issue
// contiguous four-byte V stores. No extra global tensor or shared allocation.
__device__ void write_v_contiguous(const byte* symbols,byte* scratch,const byte* packet,
 const int64_t* bases,int64_t target,int layer){
 int lane=threadIdx.x%32;
 auto* vm=reinterpret_cast<const uint16_t*>(packet+64+reinterpret_cast<const int*>(packet)[6]);
 auto* vs=vm+768;
 for(int row=threadIdx.x/32;row<64;row+=TPB/32){
  float lo=qwen_writeback::bf_value(vm[layer*64+row]);
  float scale=qwen_writeback::bf_value(vs[layer*64+row]);
  for(int d=0;d<8;d++){
   int col=lane+d*32;
   float x=qwen_writeback::bf_round(qwen_writeback::bf_round(float(symbols[row*256+col])*scale)+lo);
   int at=(row*64+((col/4)^(row&31)))*4+(col&3);
   scratch[at]=headmix_fp8_bf16(x);
  }
 }
 __syncthreads();
 auto* words=reinterpret_cast<const uint32_t*>(scratch);
 auto* dst=reinterpret_cast<uint32_t*>(bases[layer*2+1])+target*4096;
 for(int at=threadIdx.x;at<4096;at+=TPB){
  int col=at/16,row=(at%16)*4;uint32_t packed=0;
  #pragma unroll
  for(int d=0;d<4;d++){
   uint32_t word=words[(row+d)*64+((col/4)^((row+d)&31))];
   packed|=((word>>((col&3)*8))&255u)<<(d*8);
  }
  dst[at]=packed;
 }
}

__device__ void write_key_lut(const byte* symbols,byte* table,const byte* packet,const int64_t* bases,int64_t target,int layer,int levels=16){
 const auto* km=reinterpret_cast<const uint16_t*>(packet+reinterpret_cast<const int*>(packet)[5]+64)+layer*256;
 const auto* ks=km+3072;
 for(int i=threadIdx.x;i<levels*256;i+=TPB){
  int col=i%256,q=i/256;
  float x=qwen_writeback::bf_round(qwen_writeback::bf_round(float(q)*qwen_writeback::bf_value(ks[col]))+qwen_writeback::bf_value(km[col]));
  table[i]=headmix_fp8_bf16(x);
 }
 __syncthreads();
 auto* dst=reinterpret_cast<uint32_t*>(bases[layer*2])+target*4096;
 const auto* source=reinterpret_cast<const uint32_t*>(symbols);
 for(int ix=threadIdx.x;ix<4096;ix+=TPB){
  unsigned codes=source[ix],packed=0;int col=(ix%64)*4;
  #pragma unroll
  for(int d=0;d<4;d++)packed|=unsigned(table[((codes>>(8*d))&255u)*256+col+d])<<(8*d);
  dst[ix]=packed;
 }
}
__device__ void write_v_lut(const byte* symbols,byte* scratch,const byte* packet,const int64_t* bases,int64_t target,int layer){
 const auto* vm=reinterpret_cast<const uint16_t*>(packet+64+reinterpret_cast<const int*>(packet)[6])+layer*64;const auto* vs=vm+768;
 for(int i=threadIdx.x;i<1024;i+=TPB){
  int row=i/16,q=i%16;
  float x=qwen_writeback::bf_round(qwen_writeback::bf_round(float(q)*qwen_writeback::bf_value(vs[row]))+qwen_writeback::bf_value(vm[row]));
  scratch[i]=headmix_fp8_bf16(x);
 }
 __syncthreads();
 unsigned lookup[4][4];int lane=threadIdx.x%32;
 #pragma unroll
 for(int r=0;r<4;r++){
  int row=threadIdx.x/32+r*(TPB/32);
  #pragma unroll
  for(int j=0;j<4;j++)lookup[r][j]=reinterpret_cast<const uint32_t*>(scratch)[row*4+j];
 }
 __syncthreads();
 #pragma unroll
 for(int r=0;r<4;r++){
  int row=threadIdx.x/32+r*(TPB/32);
  #pragma unroll
  for(int d=0;d<8;d++){
   int col=lane+d*32,q=symbols[row*256+col];
   unsigned word=q<4?lookup[r][0]:q<8?lookup[r][1]:q<12?lookup[r][2]:lookup[r][3];
   int at=(row*64+((col/4)^(row&31)))*4+(col&3);
   scratch[at]=uint8_t(word>>((q&3)*8));
  }
 }
 __syncthreads();
 auto* words=reinterpret_cast<const uint32_t*>(scratch);
 auto* dst=reinterpret_cast<uint32_t*>(bases[layer*2+1])+target*4096;
 for(int at=threadIdx.x;at<4096;at+=TPB){
  int col=at/16,row=(at%16)*4;uint32_t packed=0;
  #pragma unroll
  for(int d=0;d<4;d++)packed|=((words[(row+d)*64+((col/4)^((row+d)&31))]>>((col&3)*8))&255u)<<(d*8);
  dst[at]=packed;
 }
}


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
__device__ void write_key_registers(const byte* codes,byte* table,const byte* packet,const int64_t* bases,int64_t target,int layer,int levels=16){
 const auto* km=reinterpret_cast<const uint16_t*>(packet+reinterpret_cast<const int*>(packet)[5]+64)+layer*256;const auto* ks=km+3072;
 for(int i=threadIdx.x;i<levels*256;i+=TPB){
  int col=i%256,q=i/256;
  float x=qwen_writeback::bf_round(qwen_writeback::bf_round(float(q)*qwen_writeback::bf_value(ks[col]))+qwen_writeback::bf_value(km[col]));
  table[i]=headmix_fp8_bf16(x);
 }
 __syncthreads();
 unsigned values[8];unpack_codes(codes,values);
 auto* dst=reinterpret_cast<uint4*>(bases[layer*2])+target*1024+threadIdx.x*2;
 unsigned packed_values[8];
 #pragma unroll
 for(int i=0;i<8;i++){
  unsigned result=0;int col=(threadIdx.x%8)*32+i*4;
  #pragma unroll
  for(int d=0;d<4;d++)result|=unsigned(table[((values[i]>>(8*d))&255)*256+col+d])<<(8*d);
  packed_values[i]=result;
 }
 dst[0]=make_uint4(packed_values[0],packed_values[1],packed_values[2],packed_values[3]);
 dst[1]=make_uint4(packed_values[4],packed_values[5],packed_values[6],packed_values[7]);
}
template<bool Low>
__device__ void write_value_registers(const byte* codes,byte* scratch,const byte* packet,const int64_t* bases,int64_t target,int layer){
 unsigned values[8];unpack_codes(codes,values);__syncthreads();
 const auto* vm=reinterpret_cast<const uint16_t*>(packet+64+reinterpret_cast<const int*>(packet)[6])+layer*64;const auto* vs=vm+768;
 for(int i=threadIdx.x;i<(Low?256:1024);i+=TPB){
  int row=i/(Low?4:16),q=i%(Low?4:16);
  float x=qwen_writeback::bf_round(qwen_writeback::bf_round(float(q)*qwen_writeback::bf_value(vs[row]))+qwen_writeback::bf_value(vm[row]));
  scratch[row*16+q]=headmix_fp8_bf16(x);
 }
 __syncthreads();
 const int row=threadIdx.x/8;unsigned lookup[4];
 #pragma unroll
 for(int i=0;i<(Low?1:4);i++)lookup[i]=reinterpret_cast<const unsigned*>(scratch)[row*4+i];

 __syncthreads();
 auto* words=reinterpret_cast<unsigned*>(scratch);
 #pragma unroll
 for(int i=0;i<8;i++){
  unsigned result=0;
  #pragma unroll
  for(int d=0;d<4;d++){
   int q=(values[i]>>(8*d))&255;unsigned word=Low?lookup[0]:q<4?lookup[0]:q<8?lookup[1]:q<12?lookup[2]:lookup[3];
   result|=((word>>((q&3)*8))&255u)<<(8*d);
  }
  int col=threadIdx.x%8*8+i;words[row*64+(col^(row&31))]=result;
 }
 __syncthreads();
 auto* dst=reinterpret_cast<unsigned*>(bases[layer*2+1])+target*4096;
 for(int at=threadIdx.x;at<4096;at+=TPB){
  int col=at/16,row=(at%16)*4;unsigned packed=0;
  #pragma unroll
  for(int d=0;d<4;d++)packed|=((words[(row+d)*64+((col/4)^((row+d)&31))]>>((col&3)*8))&255u)<<(d*8);
  dst[at]=packed;
 }
}

template<bool Resident=false,bool FusedQSA=false>
__global__ __launch_bounds__(TPB,RESTORE_OCC) void restore(const byte* wire,const int64_t* pairs,
 const int64_t* bases,const uint16_t* signs,int* error,int count,const int64_t* limits=nullptr,int layer_base=0,const int64_t* qsa=nullptr){
 // Interleave K/V work for the same layer without changing serialized chunk order.
 int entry=blockIdx.y,layer=layer_base+blockIdx.x/2;bool key=(blockIdx.x%2)==0;
#if RESTORE_ORDER == 1
 layer=layer_base+blockIdx.x%(gridDim.x/2); key=blockIdx.x<(gridDim.x/2);
#elif RESTORE_ORDER == 2
 int linear=blockIdx.y*gridDim.x+blockIdx.x;
 entry=linear%count;int side_layer=linear/count;
 layer=layer_base+side_layer/2;key=side_layer%2==0;
#endif
 int chunk=layer+(key?0:12);
 if(signs[layer]<1||signs[layer]>4){if(threadIdx.x==0)atomicExch(error,140);return;}
 const byte* packet=wire+pairs[entry*2];int64_t row=pairs[entry*2+1];
 const int* h=reinterpret_cast<const int*>(packet);
 const int Frame=64+h[6]+3072+12672;
 if(reinterpret_cast<const uint64_t*>(packet)[0]!=Magic||h[2]!=4||h[3]!=Frame+h[4]||h[3]>Capacity||h[4]<56){if(threadIdx.x==0)atomicExch(error,10);return;}
 const byte* anchor=packet+h[5];
 if(h[5]>0||h[5]<-3*Capacity||h[5]%Capacity||anchor<wire||(h[6]!=0&&h[6]!=12288)||*reinterpret_cast<const uint64_t*>(anchor)!=Magic||reinterpret_cast<const int*>(anchor)[6]!=12288){if(threadIdx.x==0)atomicExch(error,127);return;}
 if constexpr(Resident){if(h[3]!=limits[entry]){if(threadIdx.x==0)atomicExch(error,13);return;}}
 const byte* frame=packet+Frame;const auto* sizes=reinterpret_cast<const unsigned short*>(frame+8);
 int offset=0;
#if FRAME_SCAN
 const int scan_lane=threadIdx.x%32;
 offset=scan_lane<chunk ? int(sizes[scan_lane]) : 0;
 #pragma unroll
 for(int delta=16;delta;delta>>=1)offset+=__shfl_xor(offset,delta,32);
#else
 for(int j=0;j<chunk;j++)offset+=sizes[j];
#endif
 int length=sizes[chunk];
 if(*reinterpret_cast<const int64_t*>(frame)!=24*CS||length<2||length>CS||56+offset+length>h[4]||(chunk==23&&56+offset+length!=h[4])){if(threadIdx.x==0)atomicExch(error,11);return;}
 alignas(16) __shared__ long long input[CS/8];__shared__ long long work[4096/8];
 byte* a=reinterpret_cast<byte*>(input);byte* temp=reinterpret_cast<byte*>(work);
 p0_ingress_load<INGRESS_MODE>(a,frame+56+offset,length);__syncthreads();
 byte* codes=a;bool registers=(key?REGISTER_KEY:REGISTER_VALUE)&&length!=CS;
 if(length!=CS){
  opt140_expand<LC_LAYOUT>(length,a,reinterpret_cast<unsigned long long*>(a),temp);__syncthreads();
  if(length!=CS){if(threadIdx.x==0)atomicExch(error,12);return;}
  if(!registers){p0_handoff_perm(reinterpret_cast<unsigned long long*>(temp),a);__syncthreads();codes=temp;}
 }
 if(registers){
 if(key)write_key_registers(a,temp,packet,bases,row,layer,signs[layer]);else if(signs[layer]>=1 && signs[layer]<=4)write_value_registers<true>(a,a,packet,bases,row,layer);else write_value_registers<false>(a,a,packet,bases,row,layer);
 }else if(key){
#if LUT_KEY
 write_key_lut(codes,codes==a?temp:a,packet,bases,row,layer,signs[layer]);
#else
 write_page<true>(codes,packet,bases,signs,row,layer);
#endif
 }else{
#if LUT_VALUE
 write_page<false>(codes,packet,bases,signs,row,layer);
#else
 write_page<false>(codes,packet,bases,signs,row,layer);
#endif
 }
 if constexpr(FusedQSA){
  if(key && threadIdx.x<256){
   auto* dst=reinterpret_cast<uint16_t*>(qsa[layer]);int i=threadIdx.x*8;
   const byte* group=packet+64+reinterpret_cast<const int*>(packet)[6]+3072+(layer*16+i/128)*66;
   // Group stride66 is only two-byte aligned. Do not issue an unaligned u32 load.
   const auto* p=reinterpret_cast<const uint16_t*>(group+(i%128)/2);
   unsigned packed=unsigned(p[0])|(unsigned(p[1])<<16);
   float peak=qwen_writeback::bf_value(*reinterpret_cast<const uint16_t*>(group+64));float scale=peak>0?peak/7.f:1.f;
   unsigned out[4]={0,0,0,0};
   #pragma unroll
   for(int j=0;j<8;j++)out[j/2]|=unsigned(qwen_writeback::bf_bits(float(int((packed>>(4*j))&15)-8)*scale))<<(16*(j%2));
   reinterpret_cast<uint4*>(dst+row*2048)[threadIdx.x]=make_uint4(out[0],out[1],out[2],out[3]);
  }
 }
}

template<bool Resident=false>
__global__ void copy_qsa(const byte* wire,const int64_t* pairs,const int64_t* qsa,int count,const int64_t* limits=nullptr,int layer_base=0,int elements=24576){
 int at=blockIdx.x*256+threadIdx.x,entry=blockIdx.y;if(at>=elements)return;
 if constexpr(Resident){
  const byte* packet=wire+pairs[entry*2];const int* h=reinterpret_cast<const int*>(packet);
  if(reinterpret_cast<const uint64_t*>(packet)[0]!=Magic||h[2]!=4||h[3]!=Frame+h[4]||h[3]>Capacity||h[4]<56||h[3]!=limits[entry])return;
 }
 int layer=layer_base+at/2048;auto* dst=reinterpret_cast<uint16_t*>(qsa[layer]);
 const auto* source=reinterpret_cast<const uint16_t*>(wire+pairs[entry*2]+15424);
 dst[pairs[entry*2+1]*2048+at%2048]=qsa_value(wire+pairs[entry*2],layer,at%2048);
}
}
extern "C" int lc67_restore(const byte* wire,const int64_t* pairs,const int64_t* bases,
 const int64_t* qsa,const uint16_t* signs,int* error,int count,hipStream_t stream){
 if(count<1||count>8192)return -1;
 page67::restore<false><<<dim3(24,count),TPB,0,stream>>>(wire,pairs,bases,signs,error,count);
 page67::copy_qsa<false><<<dim3(96,count),256,0,stream>>>(wire,pairs,qsa,count);
 return int(hipGetLastError());}

extern "C" int lc67_restore_resident(const byte* wire,const int64_t* pairs,const int64_t* limits,const int64_t* bases,
 const int64_t* qsa,const uint16_t* signs,int* error,int count,hipStream_t stream){
 if(count<1||count>8192||!limits)return -1;
 page67::restore<true><<<dim3(24,count),TPB,0,stream>>>(wire,pairs,bases,signs,error,count,limits);
 page67::copy_qsa<true><<<dim3(96,count),256,0,stream>>>(wire,pairs,qsa,count,limits);
 return int(hipGetLastError());}

extern "C" int lc67_restore_resident_layers(const byte* wire,const int64_t* pairs,const int64_t* limits,const int64_t* bases,
 const int64_t* qsa,const uint16_t* signs,int* error,int count,int first_layer,int layer_count,hipStream_t stream){
 if(count<1||count>8192||!limits||first_layer<0||layer_count<1||first_layer+layer_count>12)return -1;
 page67::restore<true><<<dim3(layer_count*2,count),TPB,0,stream>>>(wire,pairs,bases,signs,error,count,limits,first_layer);
 page67::copy_qsa<true><<<dim3(layer_count*8,count),256,0,stream>>>(wire,pairs,qsa,count,limits,first_layer,layer_count*2048);
 return int(hipGetLastError());}

extern "C" int lc67_restore_resident_layers_fused(const byte* wire,const int64_t* pairs,const int64_t* limits,const int64_t* bases,
 const int64_t* qsa,const uint16_t* signs,int* error,int count,int first_layer,int layer_count,hipStream_t stream){
 if(count<1||count>8192||!limits||!qsa||first_layer<0||layer_count<1||first_layer+layer_count>12)return -1;
 page67::restore<true,true><<<dim3(layer_count*2,count),TPB,0,stream>>>(wire,pairs,bases,signs,error,count,limits,first_layer,qsa);
 return int(hipGetLastError());}

extern "C" int lc67_restore_fused(const byte* wire,const int64_t* pairs,const int64_t* bases,
 const int64_t* qsa,const uint16_t* signs,int* error,int count,hipStream_t stream){
 if(count<1||count>8192)return -1;
 page67::restore<false,true><<<dim3(24,count),TPB,0,stream>>>(wire,pairs,bases,signs,error,count,nullptr,0,qsa);
 return int(hipGetLastError());}
