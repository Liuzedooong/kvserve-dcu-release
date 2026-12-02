#include "qwen-opt67-tuned.hip"
namespace p0_chunk_stage {
template<int Flags=1663, int PageSide=-1>
__global__ __launch_bounds__(TPB, 3) void qwen_encode_chunk_direct(
        const byte* symbols, byte* payload, unsigned short* sizes,int padded) {
    alignas(16) __shared__ long long abuf[CS/8];
    __shared__ long long tbuf[((Flags&8)?FX_SLOT_OFF:FX_TEMP_BYTES)/8];
    auto* a=reinterpret_cast<byte*>(abuf);
    auto* temp=reinterpret_cast<byte*>(tbuf);
    static_assert(PageSide >= -1 && PageSide <= 1, "Invalid page side");
    // Keep the original LC arithmetic; select disjoint K/V chunks per page.
    const int chunk = PageSide < 0 ? int(blockIdx.x)
        : int(blockIdx.x) / 12 * 24 + PageSide * 12 + int(blockIdx.x) % 12;
    const int tid = threadIdx.x;
    const auto* from=reinterpret_cast<const uint4*>(symbols+(int(blockIdx.x)%12*padded+int(blockIdx.x)/12)*CS)+2*tid;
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
}

// Adapter only: the LC1663 codec and inline prefix/compact algorithm are unchanged.
// Each independent 64-token object holds 12 K chunks followed by 12 V chunks.
namespace page67 {
constexpr int Layers=12, Page=64, Dim=256, Chunks=24;
constexpr int Frame=28480, Capacity=421760;
constexpr uint64_t Magic=0x33434c383357514bULL;
__global__ void gather(const int64_t* bases,const int64_t* rows,uint16_t* dst,int count,int padded) {
 int part=blockIdx.y, ix=blockIdx.x*256+threadIdx.x;
 if(ix>=padded*16384)return;
 int slot=ix/16384, at=ix%16384, token=at/256,col=at%256;
 int64_t row=rows[slot<count?slot:count-1];
 auto* source=reinterpret_cast<const uint16_t*>(bases[part]);
 int physical=(part&1)?col*64+token:at;
 dst[int64_t(part)*padded*16384+ix]=source[row*16384+physical];
}
__global__ void split(const byte* k,const byte* v,byte* page_symbols,int count,int padded) {
 int slot=blockIdx.y, ix=blockIdx.x*256+threadIdx.x;
 if(slot>=count || ix>=Chunks*CS)return;
 int part=ix/(Layers*CS), layer=ix/CS%Layers, at=ix%CS;
 page_symbols[int64_t(slot)*Chunks*CS+ix]=(part?v:k)[int64_t(layer)*padded*CS+slot*CS+at];
}
__global__ void metadata(byte* wire,const uint16_t* km,const uint16_t* ks,
 const uint16_t* vm,const uint16_t* vs,const int64_t* qsa,const int64_t* rows,int count,int padded) {
 int slot=blockIdx.y, ix=blockIdx.x*256+threadIdx.x;
 if(slot>=count)return;
 byte* packet=wire+int64_t(slot)*Capacity;
 // One thread owns the entire header: avoid zeroing racing magic/version stores.
 if(ix==0){for(int j=0;j<32;j++)reinterpret_cast<uint16_t*>(packet)[j]=0;
  reinterpret_cast<uint64_t*>(packet)[0]=Magic;reinterpret_cast<int*>(packet)[2]=1;}
 if(ix<7680){
  int layer,at;uint16_t value;
  if(ix<6144){int side=ix/3072;layer=ix/256%12;at=ix%256;
   value=(side?ks:km)[(layer*(padded/4)+slot/4)*256+at];
  }else{int side=(ix-6144)/768;layer=(ix-6144)/64%12;at=ix%64;
   value=(side?vs:vm)[layer*padded*64+slot*64+at];}
  reinterpret_cast<uint16_t*>(packet+64)[ix]=value;
 }

}
__global__ void qsa_int4(byte* wire,const int64_t* qsa,const int64_t* rows,int count){
 int slot=blockIdx.y,group=blockIdx.x,layer=group/16,g=group%16,lane=threadIdx.x;
 if(slot>=count)return;
 const auto* src=reinterpret_cast<const uint16_t*>(qsa[layer])+rows[slot]*2048+g*128;
 float x=__uint_as_float(uint32_t(src[lane])<<16),peak=fabsf(x);
 for(int step=32;step;step>>=1)peak=fmaxf(peak,__shfl_xor(peak,step,64));
 __shared__ float peaks[2];if(lane%64==0)peaks[lane/64]=peak;__syncthreads();
 float maximum=fmaxf(peaks[0],peaks[1]);
 float scale=maximum>0?maximum/7.f:1.f;
 // Exact BF16 threshold comparisons avoid rounded-scale and division tie errors.
 int code=0;
 if(maximum>0){
  double lhs=double(fabsf(x))*14.0;
  #pragma unroll
  for(int k=0;k<7;k++)code+=lhs>=double(maximum)*double(2*k+1);
 }
 int v=min(7,max(-7,x<0?-code:code))+8;
 int hi=__shfl_down(v,1,64);
 byte* dst=wire+int64_t(slot)*Capacity+15424+group*68;
 if((lane&1)==0)dst[lane/2]=byte(v|(hi<<4));
 if(lane==0)*reinterpret_cast<float*>(dst+64)=scale;
}
__global__ __launch_bounds__(128) void compact_pages(const byte* slots,const unsigned short* sizes,byte* wire,int* used,int count) {
 int object=blockIdx.y,chunk=blockIdx.x,tid=threadIdx.x,lane=tid%64;
 sizes+=object*Chunks;slots+=int64_t(object)*Chunks*CS;
 byte* packet=wire+int64_t(object)*Capacity;byte* frame=packet+Frame;
 int prefix=0;
 const auto* pairs=reinterpret_cast<const uint32_t*>(sizes);
 for(int i=lane;i<Chunks/2;i+=64){uint32_t p=pairs[i];prefix+=(2*i<chunk?int(p&65535u):0)+(2*i+1<chunk?int(p>>16):0);}
 for(int step=32;step;step/=2)prefix+=__shfl_xor(prefix,step,64);
 int length=sizes[chunk];
 if(tid==0){
  if(chunk==0)*reinterpret_cast<int64_t*>(frame)=int64_t(Chunks)*CS;
  reinterpret_cast<unsigned short*>(frame+8)[chunk]=length;
  if(chunk==Chunks-1){int bytes=56+prefix+length;used[object]=Frame+bytes;reinterpret_cast<int*>(packet)[3]=Frame+bytes;reinterpret_cast<int*>(packet)[4]=bytes;}
 }
 p0_chunk_stage::p0_compact_copy<16,128>(frame+56+prefix,slots+chunk*CS,length);
}
}
extern "C" int lc67_gather(const int64_t* bases,const int64_t* rows,uint16_t* dst,int count,int padded,hipStream_t stream){
 if(count<1||count>32||padded<count||padded%4)return -1;
 page67::gather<<<dim3(padded*64,24),256,0,stream>>>(bases,rows,dst,count,padded);return int(hipGetLastError());}
extern "C" int lc67_packet(const byte* k,const byte* v,byte* symbols,byte* slots,unsigned short* sizes,
 byte* wire,int* used,const uint16_t* km,const uint16_t* ks,const uint16_t* vm,const uint16_t* vs,
 const int64_t* qsa,const int64_t* rows,int count,int padded,hipStream_t stream){
 if(count<1||count>32||padded<count||padded%4)return -1;
 page67::split<<<dim3(24*64,count),256,0,stream>>>(k,v,symbols,count,padded);
 page67::metadata<<<dim3(96,count),256,0,stream>>>(wire,km,ks,vm,vs,qsa,rows,count,padded);
 page67::qsa_int4<<<dim3(192,count),128,0,stream>>>(wire,qsa,rows,count);
 p0_chunk_stage::qwen_encode_chunk<1663><<<24*count,TPB,0,stream>>>(symbols,slots,sizes);
 page67::compact_pages<<<dim3(24,count),128,0,stream>>>(slots,sizes,wire,used,count);
 return int(hipGetLastError());}

// Independent branches retain the same page-local [12 K, 12 V] wire format.
namespace page67 {
__global__ void gather_value(const int64_t* bases,const int64_t* rows,uint16_t* dst,int padded) {
 int layer=blockIdx.y,ix=blockIdx.x*256+threadIdx.x;
 if(ix>=padded*16384)return;
 int slot=ix/16384,at=ix%16384;
 const auto* source=reinterpret_cast<const uint16_t*>(bases[layer*2+1]);
 dst[int64_t(layer)*padded*16384+ix]=source[rows[slot]*16384+(at%256)*64+at/256];
}
__global__ void split_side(const byte* codes,byte* symbols,int count,int padded,int side) {
 int slot=blockIdx.y,ix=blockIdx.x*256+threadIdx.x;
 if(slot>=count||ix>=12*CS)return;
 int layer=ix/CS,at=ix%CS;
 symbols[int64_t(slot)*24*CS+side*12*CS+ix]=codes[int64_t(layer)*padded*CS+slot*CS+at];
}
}
extern "C" int lc67_gather_value(const int64_t* bases,const int64_t* rows,uint16_t* dst,int padded,hipStream_t stream){
 if(padded<4||padded>32||padded%4)return -1;
 page67::gather_value<<<dim3(padded*64,12),256,0,stream>>>(bases,rows,dst,padded);
 return int(hipGetLastError());
}
extern "C" int lc67_encode_side(const byte* codes,byte* symbols,byte* slots,unsigned short* sizes,
 int count,int padded,int side,hipStream_t stream){
 if(count<1||count>32||padded<count||padded>32||padded%4||side<0||side>1)return -1;
 // Read the original layer-major quantization codes directly; packet layout unchanged.
 if(side==0)p0_chunk_stage::qwen_encode_chunk_direct<1663,0><<<12*count,TPB,0,stream>>>(codes,slots,sizes,padded);
 else p0_chunk_stage::qwen_encode_chunk_direct<1663,1><<<12*count,TPB,0,stream>>>(codes,slots,sizes,padded);
 return int(hipGetLastError());
}
extern "C" int lc67_finish_packet(const byte* slots,const unsigned short* sizes,byte* wire,int* used,
 const uint16_t* km,const uint16_t* ks,const uint16_t* vm,const uint16_t* vs,
 const int64_t* qsa,const int64_t* rows,int count,int padded,hipStream_t stream){
 if(count<1||count>32||padded<count||padded>32||padded%4)return -1;
 page67::metadata<<<dim3(96,count),256,0,stream>>>(wire,km,ks,vm,vs,qsa,rows,count,padded);
 page67::qsa_int4<<<dim3(192,count),128,0,stream>>>(wire,qsa,rows,count);
 page67::compact_pages<<<dim3(24,count),128,0,stream>>>(slots,sizes,wire,used,count);
 return int(hipGetLastError());
}
