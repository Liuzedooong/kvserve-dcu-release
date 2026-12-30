#define KV_FUSE 3
#define KV_SPLIT 2
#define KV_UP 2
#define KV_DOWN 2

// Candidate flags. The wide precision fallback keeps the delivery codec.
#ifndef S5_PAIR
#define S5_PAIR 0
#endif
#ifndef S5_DSPLIT
#define S5_DSPLIT 0
#endif
static_assert(S5_PACK==1,"specialised LC two-plane pack only");
#ifndef S5_SPLIT
#define S5_SPLIT 0
#endif
#ifndef S5_BANK
#define S5_BANK 0
#endif
#ifndef S5_HEADER
#define S5_HEADER 0
#endif
#ifndef S5_LUT
#define S5_LUT 0
#endif
#ifndef S5_KSTAT
#define S5_KSTAT 0
#endif
#ifndef S5_FASTQ
#define S5_FASTQ 0
#endif
#ifndef S5_PACK
#define S5_PACK 0
#endif
#ifndef S5_DIRECT
#define S5_DIRECT 0
#endif
#ifndef S5_COMPACT
#define S5_COMPACT 0
#endif
#ifndef S5_BOUNDS
#define S5_BOUNDS 2
#endif
#ifndef S5_BASELINE
#define S5_BASELINE 0
#endif
// Step-5 paged FP8 pipeline, built with the pinned KVServe LC67/70 + selected153.
#include "kv_lc.hpp"
namespace s5 {
static_assert(CS==16384 && WS==64 && TPB==512);
using ull = unsigned long long;
constexpr int C=192, T=64, H=64;
#ifndef S5_LAYOUT
#define S5_LAYOUT 0
#endif
static_assert(S5_LAYOUT>=0 && S5_LAYOUT<=3,"unrecognised bit layout");
static_assert(!S5_LAYOUT || S5_PACK<2,"TUPL is required for this layout");
__device__ __forceinline__ unsigned layout_pos(unsigned t){
    if constexpr (S5_LAYOUT==3)return 64*(t&7)+(t>>3);
    if constexpr (S5_LAYOUT==1 || S5_LAYOUT==2)return (t&7)<6?6*(t>>3)+(t&7):384+2*(t>>3)+(t&1);
    return t;
}
__device__ __forceinline__ void packed_store(byte* dst, const ull (&raw)[4]){
    auto* out=(unsigned*)dst;
    int lane=layout_pos(threadIdx.x);
    if constexpr (S5_BANK&1)lane^=((lane>>6)&7)*8;
    p0_tupl_byte_pair<0>(out,raw[0],raw[1],raw[2],raw[3],lane);
    p0_tupl_byte_pair<2>(out,raw[0],raw[1],raw[2],raw[3],lane);
    out+=4*(CS/32);
    p0_tupl_byte_pair<0>(out,raw[0]>>32,raw[1]>>32,raw[2]>>32,raw[3]>>32,lane);
    p0_tupl_byte_pair<2>(out,raw[0]>>32,raw[1]>>32,raw[2]>>32,raw[3]>>32,lane);
}
__device__ __forceinline__ void packed_load(const byte* q,unsigned (&result)[8]){
    const auto* src=(const unsigned*)q;unsigned words[8],lohi[4][2];
    #pragma unroll
    for(int i=0;i<8;i++)words[i]=src[i*(CS/32)+layout_pos(threadIdx.x)];
    #pragma unroll
    for(int i=0;i<4;i++){
        lohi[i][0]=__builtin_amdgcn_perm(words[2*i+1],words[2*i],0x05010400u);
        lohi[i][1]=__builtin_amdgcn_perm(words[2*i+1],words[2*i],0x07030602u);
    }
    #pragma unroll
    for(int i=0;i<4;i++){
        unsigned sel=(i&1)?0x07060302u:0x05040100u;
        result[2*i]=__builtin_amdgcn_perm(lohi[1][i/2],lohi[0][i/2],sel);
        result[2*i+1]=__builtin_amdgcn_perm(lohi[3][i/2],lohi[2][i/2],sel);
    }
}
constexpr unsigned MAGIC=0x53354c4bu;
struct Row {long long k,v,sk,sv,g,first,count,nlev;};
static_assert(sizeof(Row)==64);
struct __align__(16) Header {
  unsigned bytes, errors, n, groups, magic, pads[11];
};
struct Pair {unsigned offset,n;};
static_assert(sizeof(Header)==H);
__host__ __device__ static inline unsigned head_size(int n,int groups){
    return H+16*n+4*(groups*C+n*T);
}
__device__ __forceinline__ float e4(unsigned b){
    b&=255;
    if((b&127)==127) return 0.f;
    return __half2float(__ushort_as_half((unsigned short)(((b&127)<<7)|((b&128)<<8))))*256.f;
}
__device__ __forceinline__ unsigned to4(float f){
    unsigned sign=(__float_as_uint(f)>>24)&128;
    float a=fminf(fabsf(f),448.0f);
    if(a<0.015625f)return sign|unsigned(__float2int_rn(a*512.0f));
    unsigned i=__float_as_uint(a)-(120u<<23);
    return sign|((i+0x7ffff+((i>>20)&1))>>20);
}
__device__ __forceinline__ unsigned quantparam(float lo,float hi,int l){
    float invs=br(fmaxf(br(hi-lo),br(1e-5f))/float(l-1));
    return unsigned(bf(lo))|(unsigned(bf(invs))<<16);
}
__device__ __forceinline__ float decode_sym(unsigned q,unsigned meta){
    return br(br(float(q)*fv(meta>>16))+fv(meta&65535));
}
__global__ void init(byte* pkt,int n,int groups){
    if(threadIdx.x<16)reinterpret_cast<unsigned*>(pkt)[threadIdx.x]=0;
    __syncthreads();
    if(!threadIdx.x){
        auto* hd=(Header*)pkt;
        hd->n=n;hd->groups=groups;hd->magic=MAGIC;hd->bytes=head_size(n,groups);
    }
}
#ifndef S5_CUTS
#define S5_CUTS 0
#endif
#if S5_CUTS
#include "best280h/thresholds.inc"
__device__ __forceinline__ unsigned ord4(unsigned x){
    constexpr unsigned hi=0x80808080u;
    unsigned mag=x&0x7f7f7f7fu;
    unsigned inf=(mag+0x01010101u)&hi;
    x&=~((inf>>7)*255u);
    unsigned sign=x&hi;
    return (x^hi)^(sign-(sign>>7));
}
__device__ __forceinline__ unsigned permord4(unsigned x){
    unsigned mark=(x&0x7f7f7f7fu)+0x01010101u;
    unsigned sel=(((x>>1)&0x40404040u)|(mark&0x80808080u))>>6u;
    return x^__builtin_amdgcn_perm(0u,0x7fffff80u,sel);
}
__device__ __forceinline__ unsigned cmp4(unsigned x,unsigned y){
    const unsigned t=(x|0x80808080u)-(y&0x7f7f7f7fu);
    const unsigned bit=t^((t^x)&(x^y));
    return (bit>>7)&0x01010101u;
}
__device__ __forceinline__ unsigned limits(float lo,float hi,int lev){
    unsigned a=ord4(to4(lo))&255, b=ord4(to4(hi))&255;
    unsigned v=S5_CUT[(a<<8)|b];
    return lev==2?((v&255)|0xff00u):v>>8;
}
__device__ __forceinline__ uint16_t* cuts_addr(byte* pkt,int n,unsigned cap){
    unsigned off=head_size(n,n)+n*2*CS;
    return cap>=off+unsigned(2*n*C)?(uint16_t*)(pkt+off):nullptr;
}
#endif

// Keep the K reduction across 256 tokens, including short final groups. Read
// original NHD pages directly. No zero padding participates in min/max.
// Monotonic signed representation of a finite E4M3 field. Both NaN encodings
// map to zero, agreeing with e4(). Comparisons do not require FP32 conversion.
__device__ __forceinline__ int sort8(unsigned b){
    int v=int(int8_t(b));
    if ((b&127)==127) return 0;
    return v^((v>>31)&127);
}
__device__ __forceinline__ float undo8(int v){
    return e4(unsigned(v^((v>>31)&127)));
}
__host__ __device__ static inline unsigned small_head(int n,int g){
    return ((H+8*n+127)&~127)+2*(g*C+n*T);
}
__device__ __forceinline__ uint16_t* limits_area(byte* pkt,int n){
    return (uint16_t*)(pkt+(16u<<20));
}
#include "zdecode.inc"
__device__ __forceinline__ unsigned make_table(unsigned l,unsigned h,unsigned lev){
    unsigned x=ZTABLE[256*l+h];
    return lev==2?x:__builtin_amdgcn_perm(x,x,0x03010200u);
}
__device__ __forceinline__ unsigned mini4(unsigned v){
    return (v*0x01020408u)>>24;
}
__device__ __forceinline__ unsigned widen4(unsigned v){
    return ((v&15u)*0x00204081u)&0x01010101u;
}
__device__ __forceinline__ unsigned pack_two(unsigned v){
    return (v*0x01041040u)>>24;
}
__device__ __forceinline__ unsigned widen_two(unsigned v){
    // Shift each 2-bit lane to the low position of its own byte without overlap.
    return (v&3)|((v&12)<<6)|((v&48)<<12)|((v&192)<<18);
}
__device__ __forceinline__ unsigned div_three(unsigned v){
    // floor(a/3) = (171*a)>>9 for each uint8.
    unsigned a=((v&0x00ff00ffu)*171u>>9)&0x007f007fu;
    unsigned b=(((v>>8)&0x00ff00ffu)*171u>>1)&0x7f007f00u;
    return a|b;
}
__device__ __forceinline__ unsigned word_col(int lane,int i){
    return i<4 ? 16*lane+4*i : 128+8*lane+4*(i-4);
}
__device__ __forceinline__ unsigned ordered_selector(unsigned lo,unsigned hi,int levels){
    unsigned z=S5_CUT[(lo<<8)|hi];
    return levels==2?((z&255)|0xff00u):z>>8;
}
__device__ __forceinline__ void reduce24(const unsigned (&ord)[6],unsigned& l,unsigned& h) {
    using Vec=unsigned short __attribute__((ext_vector_type(2)));
    Vec lo={65535,65535},hi={0,0};
    #pragma unroll
    for(int i=0;i<6;i++){
        Vec a=__builtin_bit_cast(Vec,(ord[i]<<8u));
        Vec b=__builtin_bit_cast(Vec,ord[i]);
        Vec u=(a<b)?a:b,v=(a>b)?a:b;
        lo=(u<lo)?u:lo;hi=(v>hi)?v:hi;
    }
    l=min(unsigned(lo[0]),unsigned(lo[1]))>>8u;h=max(unsigned(hi[0]),unsigned(hi[1]))>>8u;
    unsigned red=l|((255u-h)<<16);
    #pragma unroll
    for(int k=0;k<3;k++){
        unsigned y=k==0?__builtin_amdgcn_mov_dpp(red,0xb1,15,15,false):
                   k==1?__builtin_amdgcn_mov_dpp(red,0x4e,15,15,false):__builtin_amdgcn_ds_swizzle(red,0x101f);
        Vec a=__builtin_bit_cast(Vec,red),b=__builtin_bit_cast(Vec,y);
        Vec c=(a<b)?a:b;
        red=__builtin_bit_cast(unsigned,c);
    }
    l=red&255u;h=255u-(red>>16);
}
__device__ __forceinline__ int bank_pos(int i){
    return i+(i>>5);
}
__device__ __forceinline__ unsigned applyk(const unsigned* p,unsigned sel){
    unsigned x=__builtin_amdgcn_perm(p[1],p[0],(sel&65535u)+0x0400u);
    unsigned y=__builtin_amdgcn_perm(p[3],p[2],(sel>>16)+0x0400u);
    return __builtin_amdgcn_perm(y,x,0x05040100u);
}
__device__ __forceinline__ void report7(unsigned* fault,volatile unsigned* mirror){
    if(!mirror){atomicAdd(fault,1u);return;}
    if(!atomicExch(fault,1u))*mirror=1u;
}
// KVServe Step5. Only the lossless LC payload layout below differs from S5L4.
// Real input always uses the same ordered E4M3 thresholds, grouping and centroids.
// Adapted LC-ZE prefix scan: 256 threads instead of 512 (4 wave64).
#ifndef ZCFG
#define ZCFG 0
#endif
constexpr unsigned TAGLC=0x31435A4Du; // MZC1
using ui=unsigned;
__device__ __forceinline__ ui zmeta(ui n){return (64+20*n+127u)&~127u;}
__device__ __forceinline__ ui zbase(ui n,ui g){return zmeta(n)+2*(g*C+n*T);}
__device__ __forceinline__ ui zlim(ui n,ui g){return zbase(n,g)+n*3072;}
__device__ __forceinline__ byte* zlow(byte* pkt,ui j,ui n,ui g,ui section){
    return pkt+zbase(n,g)+3072*j+(section<3?512*section:1536+768*(section-3));
}
__device__ __forceinline__ int zscan(int value,int* work,int &total){
    constexpr int Waves=4;unsigned lane=threadIdx.x&63,wave=threadIdx.x>>6;
    int inclusive=value;
    inclusive+=__builtin_amdgcn_update_dpp(0,inclusive,0x111,0xf,0xf,false);
    inclusive+=__builtin_amdgcn_update_dpp(0,inclusive,0x112,0xf,0xf,false);
    inclusive+=__builtin_amdgcn_update_dpp(0,inclusive,0x114,0xf,0xf,false);
    inclusive+=__builtin_amdgcn_update_dpp(0,inclusive,0x118,0xf,0xf,false);
    inclusive+=__builtin_amdgcn_update_dpp(0,inclusive,0x142,0xa,0xf,false);
    inclusive+=__builtin_amdgcn_update_dpp(0,inclusive,0x143,0xc,0xf,false);
    if(lane==63)work[wave]=inclusive;
    __syncthreads();
    int before=0;total=0;
    #pragma unroll
    for(int w=0;w<Waves;w++){int nv=work[w];before+=w<wave?nv:0;total+=nv;}
    return inclusive+before-value;
}
#ifdef ORIGINAL_SCAN
namespace zlc {
template<bool Dpp>
__device__ __forceinline__ int p0_lc_ze_exclusive(int count,int* work,int& total) {
    constexpr int Waves=256/WS;
    const int lane=threadIdx.x%WS,wave=threadIdx.x/WS;
    int inclusive=count;
    if constexpr (Dpp) {
        inclusive+=__builtin_amdgcn_update_dpp(0,inclusive,0x111,0xf,0xf,false);
        inclusive+=__builtin_amdgcn_update_dpp(0,inclusive,0x112,0xf,0xf,false);
        inclusive+=__builtin_amdgcn_update_dpp(0,inclusive,0x114,0xf,0xf,false);
        inclusive+=__builtin_amdgcn_update_dpp(0,inclusive,0x118,0xf,0xf,false);
        const int group=lane/16;
        const int a=__shfl(inclusive,15,WS),b=__shfl(inclusive,31,WS),c=__shfl(inclusive,47,WS);
        inclusive+=(group>=1?a:0)+(group>=2?b:0)+(group>=3?c:0);
    } else {
        inclusive=fx_wave_scan(count);
    }
    if (lane==WS-1) work[wave]=inclusive;
    __syncthreads();
    int before=0;
    total=0;
    #pragma unroll
    for (int w=0;w<Waves;++w) {
        const int n=work[w];
        before+=w<wave?n:0;
        total+=n;
    }
    return inclusive+before-count;
}

}
#define zscan zlc::p0_lc_ze_exclusive<true>
#endif
// Generic 4-symbol tables for LC zero removal and expansion. No KV-derived values in these tables.
__device__ __constant__ unsigned ZENC[256]={0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1,0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3,0,0,0,0,1,1,1,1,0,0,0,0,1,1,1,1,0,1,0,1,2,3,2,3,0,1,0,1,2,3,2,3,0,0,1,1,2,2,3,3,0,0,1,1,2,2,3,3,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,0,1,0,1,0,1,0,1,2,3,2,3,2,3,2,3,0,0,1,1,0,0,1,1,2,2,3,3,2,2,3,3,0,1,2,3,0,1,2,3,4,5,6,7,4,5,6,7,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,0,1,0,1,2,3,2,3,4,5,4,5,6,7,6,7,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
__device__ __constant__ unsigned ZDEC[256]={16843009,16843009,16843009,16843009,16843009,16843009,16843009,16843009,16843009,16843009,16843009,16843009,16843009,16843009,16843009,16843009,16843008,16843010,16843008,16843010,16843008,16843010,16843008,16843010,16843008,16843010,16843008,16843010,16843008,16843010,16843008,16843010,16842753,16843265,16842753,16843265,16842753,16843265,16842753,16843265,16842753,16843265,16842753,16843265,16842753,16843265,16842753,16843265,16842752,16842754,16843264,16843266,16842752,16842754,16843264,16843266,16842752,16842754,16843264,16843266,16842752,16842754,16843264,16843266,16777473,16908545,16777473,16908545,16777473,16908545,16777473,16908545,16777473,16908545,16777473,16908545,16777473,16908545,16777473,16908545,16777472,16777474,16908544,16908546,16777472,16777474,16908544,16908546,16777472,16777474,16908544,16908546,16777472,16777474,16908544,16908546,16777217,16777729,16908289,16908801,16777217,16777729,16908289,16908801,16777217,16777729,16908289,16908801,16777217,16777729,16908289,16908801,16777216,16777218,16777728,16777730,16908288,16908290,16908800,16908802,16777216,16777218,16777728,16777730,16908288,16908290,16908800,16908802,65793,33620225,65793,33620225,65793,33620225,65793,33620225,65793,33620225,65793,33620225,65793,33620225,65793,33620225,65792,65794,33620224,33620226,65792,65794,33620224,33620226,65792,65794,33620224,33620226,65792,65794,33620224,33620226,65537,66049,33619969,33620481,65537,66049,33619969,33620481,65537,66049,33619969,33620481,65537,66049,33619969,33620481,65536,65538,66048,66050,33619968,33619970,33620480,33620482,65536,65538,66048,66050,33619968,33619970,33620480,33620482,257,131329,33554689,33685761,257,131329,33554689,33685761,257,131329,33554689,33685761,257,131329,33554689,33685761,256,258,131328,131330,33554688,33554690,33685760,33685762,256,258,131328,131330,33554688,33554690,33685760,33685762,1,513,131073,131585,33554433,33554945,33685505,33686017,1,513,131073,131585,33554433,33554945,33685505,33686017,0,2,512,514,131072,131074,131584,131586,33554432,33554434,33554944,33554946,33685504,33685506,33686016,33686018};
__device__ __constant__ ui WEIGHT[16]={16843009,33686017,33685761,67371521,33620225,67240449,67240193,134480385,16843009,33686017,33685761,67371521,33620225,67240449,67240193,134480385};


using LcResource=unsigned __attribute__((ext_vector_type(4)));
__device__ void put8(unsigned char,LcResource,ui,ui,ui) __asm("llvm.amdgcn.raw.buffer.store.i8");
__device__ void put16(unsigned short,LcResource,ui,ui,ui) __asm("llvm.amdgcn.raw.buffer.store.i16");
__device__ __forceinline__ LcResource lcslot(const byte* p,ui n,ui g){
    const auto a=(unsigned long long)p;
    return LcResource{ui(a),ui(a>>32),zlim(n,g),0x00020000u};
}
__device__ __forceinline__ ui zrank8(ui v0,ui v1,ui a0,ui a1,ui &bits){
    ui mask=__builtin_amdgcn_udot4(v0|(v1<<4),0x08040201u,0,false);
    ui s0=v0*0x01010100u;
    ui s1=v1*0x01010100u+__popc(v0)*0x01010101u;
    ui w0=__builtin_amdgcn_perm(0x80402010u,0x08040201u,s0);
    ui w1=__builtin_amdgcn_perm(0x80402010u,0x08040201u,s1);
    ui sign=__builtin_amdgcn_udot4(a0,w0,0,false);
    sign=__builtin_amdgcn_udot4(a1,w1,sign,false);
    bits=mask;
    return sign;
}
template<int G>
__device__ __forceinline__ void vsymbols(byte* pkt,int n,int g,int j,int part,int levels,const ui (&seq)[G],ui vlim,ui& bp,ui& extra){
    constexpr int N=256*G*4;

    const ui t=threadIdx.x;ui bitset=0; bp=0;extra=0;
    const ui loq=(vlim&255u)*0x01010101u;
    const ui hiq=(vlim>>8)*0x01010101u;
    const auto cb=[] __device__ (ui x,ui y){
        const ui t=(x|0x80808080u)-(y&0x7f7f7f7fu);
        return (t^((t^x)&(x^y)));};
    const auto pick=[] __device__ (ui x){return (x>>7)&0x01010101u;};
    if(levels==2){
        #pragma unroll
        for(int i=0;i<G;i+=2){
            ui x=cmp4(seq[i],loq)|(cmp4(seq[i+1],loq)<<4);
            bitset|=__builtin_amdgcn_udot4(x,0x08040201u,0,false)<<(4*i);
        }
        byte* dst=zlow(pkt,j,n,g,part);
        __builtin_nontemporal_store(uint16_t(bitset),((uint16_t*)dst)+t);
        if constexpr(G==6)__builtin_nontemporal_store(byte(bitset>>16),dst+512+t);
        if(!t)((ui*)(pkt+H))[5*j+part]=0;
        return;
    }
    if(__all((vlim&0x8080u)==0x8000u)){
    const ui bias=0x8080u-(vlim&0x7f7fu);
    const auto detect=[=] __device__ (ui w,ui& sign){
        const ui bias4=__builtin_amdgcn_perm(0u,bias,pick(w));
        const ui gt=(w&0x7f7f7f7fu)+bias4;
        sign=pick(gt&w);
        return pick(~(gt^w));
    };
    #pragma unroll
    for(int i=0;i<G;i+=2){
        const ui a=seq[i],b=seq[i+1];
        ui hi0,hi1;
        const ui v0=detect(a,hi0),v1=detect(b,hi1);
        ui m,x=zrank8(v0,v1,hi0,hi1,m);
        extra|=x<<__popc(bitset); bitset|=m<<(4*i);
    }
    }else{
    #pragma unroll
    for(int i=0;i<G;i+=2){
        const ui a=seq[i],b=seq[i+1];
        ui hi0=cb(a,hiq),hi1=cb(b,hiq);
        const ui v0=pick((~cb(a,loq))|hi0),v1=pick((~cb(b,loq))|hi1);
        ui m,x=zrank8(v0,v1,pick(hi0),pick(hi1),m);
        extra|=x<<__popc(bitset); bitset|=m<<(4*i);
    }
    }
    bp=__popc(bitset);
    byte* dst=zlow(pkt,j,n,g,part);
    __builtin_nontemporal_store(uint16_t(bitset),((uint16_t*)dst)+t);
    if constexpr(G==6)__builtin_nontemporal_store(byte(bitset>>16),dst+512+t);
    
}
template<int G>
__device__ __forceinline__ void zget(byte* pkt,ui n,ui g,ui j,ui part,int lev,ui actual,ui* err,ui (&q)[G]){
    ui t=threadIdx.x; const byte* src=zlow(pkt,j,n,g,part);
    ui mask=((const uint16_t*)src)[t];
    if constexpr(G==6)mask|=ui(src[512+t])<<16;
    ui tag=((const ui __attribute__((address_space(4))) *)(pkt+H))[5*j+part];
    if(lev==2){
        if(!t&&tag)report7(err,nullptr);
        #pragma unroll
        for(int i=0;i<G;i++)q[i]=widen4(mask>>(4*i));
        return;
    }
    __shared__ int tmp[8];ui ct=__popc(mask);
    int total,pos=zscan(ct,tmp,total);
    ui bytes=(tag>>20)*16,off=(tag&0xfffff)*16;
    if(bytes!=((total+127)/128)*16 || off<zlim(n,g)||off>actual||bytes>actual-off){
        if(!t)report7(err,nullptr);
        #pragma unroll
        for(int i=0;i<G;i++)q[i]=0;
        return;
    }
    const ui* stream=(const ui*)(pkt+off);ui s=pos&31u,idx=ui(pos)>>5;
    ui last=bytes?bytes/4-1:0;
    ui x=bytes?stream[min(idx,last)]:0;
    ui y=bytes?stream[min(idx+1,last)]:0;
    ui extra=__builtin_amdgcn_alignbit(y,x,s);
    #pragma unroll
    for(int i=0;i<G;i++){
        ui b=(mask>>(4*i))&15;
        ui live=widen4(b);
        ui select=live*0x010100fcu+0x04040404u;
        q[i]=__builtin_amdgcn_perm(0x01010101u,widen4(extra>>__popc(mask&((1u<<(4*i))-1u)))<<1,select);

    }
}


__device__ __forceinline__ void mhead(const Row* rows,byte* pkt,int n,int groups){
    const int t=threadIdx.x;
    if(blockIdx.y==0&&t<16)((ui*)pkt)[t]=t==0?zlim(n,groups):(t==2?ui(n):(t==3?ui(groups):(t==4?TAGLC:0u)));
    if(blockIdx.y==0&&t*4u+64+20*n<zmeta(n))((ui*)(pkt+64+20*n))[t]=0;
    int j=blockIdx.y*blockDim.x+t;
    if(j<n){
        auto a=rows[j];
        if(a.first==j)((ui*)limits_area(pkt,n))[a.g]=j|(ui(a.count)<<16)|(ui(a.nlev)<<24);
    }
}

using Desc4=unsigned __attribute__((ext_vector_type(4)));
using PairU=unsigned __attribute__((ext_vector_type(2)));
__device__ unsigned  rawq(Desc4, unsigned, unsigned, unsigned) __asm("llvm.amdgcn.raw.buffer.load.i32");
__device__ Desc4    raw4q(Desc4, unsigned, unsigned, unsigned) __asm("llvm.amdgcn.raw.buffer.load.v4i32");
__device__ PairU    raw2q(Desc4, unsigned, unsigned, unsigned) __asm("llvm.amdgcn.raw.buffer.load.v2i32");
__device__ __forceinline__ Desc4 lim64(long long at, unsigned step){
    // Only the 192 contiguous channel bytes in each of 64 rows are addressed.
    return Desc4{unsigned(at),unsigned((unsigned long long)at>>32),unsigned(63u*step+192u),0x00020000u};
}
__device__ __forceinline__ void vpaired(const Row* rows,byte* pkt,int n,int groups,int j){
    const Row d=rows[j];
    const int levels=d.nlev;
    const auto desc=lim64(d.v,ui(d.sv));
    const ui t=threadIdx.x;
    ui width[2],signs[2];
    #pragma unroll
    for(int half=0;half<2;half++){
    const bool val=true;
    const int t=threadIdx.x+half*256,r=t>>3,u=t&7;
    const ui vox=r*ui(d.sv);
    auto a=raw4q(desc,vox+u*16u,0u,0u);
    auto b=raw2q(desc,vox+u*8u+128u,0u,0u);
    unsigned tmp[6]={a[0],a[1],a[2],a[3],b[0],b[1]},ord[6];
    int levels=d.nlev;
    #pragma unroll
    for(int i=0;i<6;i++)ord[i]=permord4(tmp[i]);
    unsigned vlim=0;
    if(val){
        unsigned lo,hi;
        reduce24(ord,lo,hi);
        vlim=ordered_selector(lo,hi,levels);
        if(!u)((uint16_t*)(pkt+zmeta(n)))[groups*C+j*T+r]=(lo<<8)|hi;
    }
        vsymbols<6>(pkt,n,groups,j,3+half,levels,ord,vlim,width[half],signs[half]);
    }
    if(levels==2)return;
    // 6144 signs per half-page at most. Neither packed prefix carries into its neighbor.
    __shared__ int tmp[8];
    __shared__ __align__(16) ui bits[2][192];
    __shared__ ui base;
    if(t<192){bits[0][t]=0;bits[1][t]=0;}
    int total;
    const ui pos=ui(zscan(int(width[0]|(width[1]<<16u)),tmp,total));
    const ui b0=((ui(total)&65535u)+127u)>>7;
    const ui b1=((ui(total)>>16)+127u)>>7;
    if(!t){
        const ui off=atomicAdd(&((Header*)pkt)->bytes,(b0+b1)*16u);
        base=off;
        auto entry=(ui*)(pkt+H)+5*j+3;
        entry[0]=(off>>4)|(b0<<20);
        entry[1]=((off>>4)+b0)|(b1<<20);
    }
    #pragma unroll
    for(int i=0;i<2;i++){
        ui q=(pos>>(16*i))&65535u,sh=q&31u;
        if(signs[i]){
            atomicOr(&bits[i][q>>5],signs[i]<<sh);
            if(sh+width[i]>32)atomicOr(&bits[i][(q>>5)+1],signs[i]>>(32-sh));
        }
    }
    __syncthreads();
    if(t<b0)((uint4*)(pkt+base))[t]=((const uint4*)bits[0])[t];
    if(t<b1)((uint4*)(pkt+base+16*b0))[t]=((const uint4*)bits[1])[t];
}

// Each half of a scan value contains the bit count for a different LC segment.
// Tile capacity is 4096 bits, so the two fields cannot overflow or interact.
__device__ __forceinline__ unsigned zprefix(unsigned value){
    unsigned x=value;
    x+=__builtin_amdgcn_update_dpp(0,x,0x111,15,15,false);
    x+=__builtin_amdgcn_update_dpp(0,x,0x112,15,15,false);
    x+=__builtin_amdgcn_update_dpp(0,x,0x114,15,15,false);
    x+=__builtin_amdgcn_update_dpp(0,x,0x118,15,15,false);
    x+=__builtin_amdgcn_update_dpp(0,x,0x142,10,15,false);
    x+=__builtin_amdgcn_update_dpp(0,x,0x143,12,15,false);
    return x;
}
__device__ __forceinline__ void zfour(byte* pkt,int n,int groups,int j,int b,int count,int level,ui low,ui hi,const ui (&regs)[4][4]){
    const ui t=threadIdx.x, lane=t&63, wave=__builtin_amdgcn_readfirstlane(t>>6);
    ui extra[4]={},nb[4]={};
    __shared__ ui bits[4][129],sums[4],reserve[4];
    ui* table=(ui*)(pkt+H)+5*j+b;
    if(level==2){
        #pragma unroll
        for(int p=0;p<4;p++)if(wave<count){
            ui m=0;
            #pragma unroll
            for(int i=0;i<4;i+=2){
                ui x=cmp4(regs[p][i],low)|(cmp4(regs[p][i+1],low)<<4);
                m|=__builtin_amdgcn_udot4(x,0x08040201u,0,false)<<(i*4);
            }
            put16(uint16_t(m),lcslot(pkt,n,groups),2u*(lane+64u*p)+wave*3072u,zbase(n,groups)+3072u*j+512u*b,2u);
            if(!lane && p==0)table[wave*5]=0;
        }
        return;
    }
    #pragma unroll
    for(int p=0;p<4;p++){
        if(wave<count){
            ui mask=0;
            #pragma unroll
            for(int i=0;i<4;i+=2){
                ui a=regs[p][i],d=regs[p][i+1],a0=cmp4(a,hi),a1=cmp4(d,hi);
                ui v0=(cmp4(a,low)^0x01010101u)|a0,v1=(cmp4(d,low)^0x01010101u)|a1;
                ui m=0,x=zrank8(v0,v1,a0,a1,m);
                extra[p]|=x<<__popc(mask); mask|=m<<(4*i);
            }
            nb[p]=__popc(mask);
            put16(uint16_t(mask),lcslot(pkt,n,groups),2u*(lane+64u*p)+wave*3072u,zbase(n,groups)+3072u*j+512u*b,2u);

        }
    }

    ui* my=bits[wave];
    my[lane]=0;my[lane+64]=0;
    ui pos[4];
    ui total=0;
    #pragma unroll
    for(int i=0;i<2;++i){
        const ui pair=nb[2*i]|(nb[2*i+1]<<16);
        const ui prefix=zprefix(pair);
        const ui full=__builtin_amdgcn_readlane(prefix,63);
        const ui before=prefix-pair;
        pos[2*i]=total+(before&65535u);
        total+=full&65535u;
        pos[2*i+1]=total+(before>>16);
        total+=full>>16;
    }
    const ui len=((total+127u)>>7u)<<4u;
    ui myoff=0;
    if(!lane && wave<count)myoff=atomicAdd(&((Header*)pkt)->bytes,len);
    __syncthreads();
    #pragma unroll
    for(int p=0;p<4;p++){
        ui a=pos[p]>>5,sh=pos[p]&31,x=extra[p];
        if(x){
            atomicOr(my+a,x<<sh);
            if(sh+nb[p]>32)atomicOr(my+a+1,x>>(32-sh));
        }
    }
    __syncthreads();
    if(wave<count){
        const ui off=__builtin_amdgcn_readfirstlane(myoff);
        if(lane<len/4)((ui*)(pkt+off))[lane]=my[lane];
        if(lane+64<len/4)((ui*)(pkt+off))[lane+64]=my[lane+64];
        if(!lane)table[5*wave]=(off>>4)|(len<<16);
    }
}
__device__ __forceinline__ void kpackM(const Row* rows,byte* pkt,int n,int groups,int idxg,int b,volatile unsigned* reply){
    const unsigned code=((const unsigned*)limits_area(pkt,n))[idxg];
    const int t=threadIdx.x,j=code&65535u, level=code>>24;
    const unsigned count=(code>>16)&255u;
    if(count<1 || count>4 || j+count>n){
        if(!t && !atomicAdd(&((Header*)pkt)->errors,1u) && reply)reply[1]=1u;
        return;
    }
    const int u=t&15,r=t>>4,c=64*b+u*4;
    using V=unsigned short __attribute__((ext_vector_type(2)));
    V lo0{65535,65535},lo1{65535,65535},hi0{0,0},hi1{0,0};
    unsigned regs[4][4]={};
    const ui page=t>>6;
    if(page<count){
        auto pg=rows[j+page];
        const auto addr=static_cast<unsigned long long>(pg.k);
        const ui loa=static_cast<ui>(__builtin_amdgcn_readfirstlane(ui(addr)));
        const ui hia=static_cast<ui>(__builtin_amdgcn_readfirstlane(ui(addr>>32u)));
        const ui step=static_cast<ui>(__builtin_amdgcn_readfirstlane(ui(pg.sk)));
        const Desc4 desc={loa,hia,63u*step+192u,0x00020000u};
        constexpr int W=1;
        const ui vox=((r&3)+(u&(W-1))*4)*step+(c&~(4*W-1));
        ui batch[16];
        if(step==768u||step==1536u){
            #pragma unroll
            for(ui k=0;k<16;k++)batch[k]=rawq(desc,vox,(3u*k)<<((step==768u)?10u:11u),3u);
        }else{
            #pragma unroll
            for(ui k=0;k<16;k++)batch[k]=rawq(desc,vox,4u*step*k,3u);
        }
        #pragma unroll
        for(int i=0;i<4;i++){
            #pragma unroll
            for(int start=0;start<4;start+=W){
                unsigned part[1]={batch[start+4*i]};
                #pragma unroll
                for(int k=0;k<W;k++){
                const int p=start+k;
                unsigned v=permord4(part[k]);
                regs[p][i]=v;
                V x=__builtin_bit_cast(V,(v<<8u));
                V y=__builtin_bit_cast(V,v);
                lo0=(x<lo0)?x:lo0;lo1=(y<lo1)?y:lo1;
                hi0=(x>hi0)?x:hi0;hi1=(y>hi1)?y:hi1;
                }
            }
        }
    }
    __shared__ unsigned mm[8][128];
    __shared__ __align__(16) byte cuts[2][64];
    const auto xrow=[] __device__ (V x){
        unsigned v=__builtin_bit_cast(unsigned,x);
        return __builtin_bit_cast(V,__builtin_amdgcn_ds_swizzle(v,0x401f));
    };
    V ownL=(r&1)?lo1:lo0,ownH=(r&1)?hi1:hi0;
    V peerL=xrow((r&1)?lo0:lo1),peerH=xrow((r&1)?hi0:hi1);
    V lo=(ownL<peerL)?ownL:peerL,xxhi=(ownH>peerH)?ownH:peerH;
    #pragma unroll
    for(int i=0;i<2;i++){
        mm[r>>1][4*u+2*i+(r&1)]=(unsigned(lo[i])|((65535u-unsigned(xxhi[i]))<<16u));
    }
    __syncthreads();
    if(t<64){
        V both{65535,65535};
        #pragma unroll
        for(int i=0;i<8;i++){
            V a=__builtin_bit_cast(V,mm[i][t]);
            both=(both<a)?both:a;
        }
        unsigned l=unsigned(both[0])>>8u,h=255u-(unsigned(both[1])>>8u);
        int idx=idxg*C+64*b+t;
        ((uint16_t*)(pkt+zmeta(n)))[idx]=(l<<8)|h;
        unsigned z=ordered_selector(l,h,level);
        cuts[0][t]=z;cuts[1][t]=z>>8;
    }
    __syncthreads();
    unsigned low=((unsigned*)cuts[0])[u],hi=((unsigned*)cuts[1])[u];
    zfour(pkt,n,groups,j,b,count,level,low,hi,regs);
}


__device__ __forceinline__ void active_k4(byte* pkt,ui n,ui g,ui actual,ui* err,ui tag,ui mask,ui pos,ui total, ui(&q)[4],const ui* stage){
    constexpr int G=4;
    const ui t=threadIdx.x;
    ui bytes=(tag>>20)*16,off=(tag&0xfffff)*16;
    if(bytes!=((total+127)/128)*16 || off<zlim(n,g)||off>actual||bytes>actual-off){
        if(!t)report7(err,nullptr);
        #pragma unroll
        for(int i=0;i<G;i++)q[i]=0;
        return;
    }
    const ui* stream=stage;ui s=pos&31u,idx=ui(pos)>>5;
    ui last=bytes?bytes/4-1:0;
    ui x=bytes?stream[min(idx,last)]:0;
    ui y=bytes?stream[min(idx+1,last)]:0;
    ui extra=__builtin_amdgcn_alignbit(y,x,s);
    #pragma unroll
    for(int i=0;i<G;i++){
        ui b=(mask>>(4*i))&15;
        ui live=widen4(b);
        ui select=live*0x010100fcu+0x04040404u;
        q[i]=__builtin_amdgcn_perm(0x01010101u,widen4(extra>>__popc(mask&((1u<<(4*i))-1u)))<<1,select);

    }
}
template<int Pages>
__device__ __forceinline__ void zreceive_k(const Row* rows,byte* pkt,ui n,ui groups,ui actual,ui* err,ui start,ui part){
    static_assert(Pages==2,"two pages only");
    const ui t=threadIdx.x,r=t>>4,u=t&15;
    const auto* hd=(const Header __attribute__((address_space(4))) *)pkt;
    bool two=start+1<n;
    auto a=rows[start];auto b=rows[two?start+1:start];
    ui la=a.nlev,lb=b.nlev;
    if(hd->n!=n || hd->groups!=groups || hd->magic!=TAGLC || hd->errors ||
       hd->bytes!=actual || actual<zlim(n,groups) || actual>(16u<<20) ||
       (la!=2&&la!=3)||(lb!=2&&lb!=3)||ui(a.g)>=groups||ui(b.g)>=groups||
       (a.g==b.g && la!=lb)){
        if(!t)report7(err,nullptr);
        return;
    }
    const auto* meta=(const uint16_t*)(pkt+zmeta(n));
    __shared__ __align__(16) unsigned tab[2][64];
    const ui second=a.g!=b.g;
    if(t<64+second*64){
        const ui d=t>>6,j=t&63;
        const ui v=meta[(d?b.g:a.g)*C+part*64+j],l=v>>8,h=v&255;
        if(!l||h==255||l>h)report7(err,nullptr);
        tab[d][j]=make_table(l,h,d?lb:la);
    }
    const ui m0=((const uint16_t*)zlow(pkt,start,n,groups,part))[t];
    const ui m1=two?((const uint16_t*)zlow(pkt,start+1,n,groups,part))[t]:0u;
    const auto* tags=(const ui __attribute__((address_space(4))) *)(pkt+H)+5*start+part;
    const ui tag0=tags[0],tag1=two?tags[5]:0u;
    int tt=0,pp=0;
    __shared__ int tmp[8];
    __shared__ ui cacheQ[2][128];
    if((la==3)||(lb==3)){
        unsigned slot=t>>7, ii=t&127;
        ui tg=slot?tag1:tag0, bytes=(tg>>20)*16, off=(tg&0xfffff)*16;
        if((slot?lb:la)==3 && bytes<=512 && off>=zlim(n,groups) && off<=actual && bytes<=actual-off && ii<bytes/4){
            cacheQ[slot][ii]=((const ui*)(pkt+off))[ii];
        }
        // zscan's block barrier also publishes tab. No second table/scan sync.
        pp=zscan(__popc(m0)|(__popc(m1)<<16),tmp,tt);
    }else __syncthreads();
    ui saved[4];
    #pragma unroll
    for(int c=0;c<4;c++)saved[c]=tab[0][4*u+c];
    #pragma unroll
    for(int i=0;i<2;i++){
        if(!i||two){
            ui mask=i?m1:m0,tag=i?tag1:tag0,lev=i?lb:la;
            if(i&&second){
                #pragma unroll
                for(int c=0;c<4;c++)saved[c]=tab[1][4*u+c];
            }
            const ui* lut=saved;
            ui q[4];
            if(lev==2){
                if(!t&&tag)report7(err,nullptr);
                #pragma unroll
                for(int k=0;k<4;k++)q[k]=widen4(mask>>(4*k));
            }else active_k4(pkt,n,groups,actual,err,tag,mask,(ui(pp)>>(16*i))&65535u,(ui(tt)>>(16*i))&65535u,q,cacheQ[i]);
            const auto d=i?b:a;
            byte* dst=(byte*)d.k+r*d.sk+part*64+4*u;
            #pragma unroll
            for(int k=0;k<4;k++)__builtin_nontemporal_store(applyk(lut,q[k]),(ui __attribute__((address_space(1))) *)(dst+k*16*d.sk));
        }
    }
}
template<bool Val>
__device__ __forceinline__ void zpull(const Row* rows,byte* pkt,ui n,ui groups,ui actual,ui* err,ui j,ui part){
    const ui t=threadIdx.x;const auto d=rows[j];ui lev=d.nlev;
    const auto* hd=(const Header __attribute__((address_space(4))) *)pkt;
    if((lev!=2&&lev!=3)||hd->n!=n||hd->groups!=groups||hd->magic!=TAGLC||hd->errors||
       hd->bytes!=actual||actual<zlim(n,groups)||actual>(16u<<20)){
        if(!t)report7(err,nullptr);return;
    }
    const auto* meta=(const uint16_t*)(pkt+zmeta(n));
    __shared__ unsigned tab[66];
    ui lut=0;
    if constexpr(Val){
        const ui r=t>>3;
        if(true){
            const ui v=meta[groups*C+j*T+(part-3)*32+r],l=v>>8,h=v&255;
            if(!l||h==255||l>h)report7(err,nullptr);
            lut=make_table(l,h,lev);
        }
        
    }else if(t<64){
        const ui v=meta[d.g*C+part*64+t],l=v>>8,h=v&255;
        if(!l||h==255||l>h)report7(err,nullptr);
        tab[bank_pos(t)]=make_table(l,h,lev);
    }
    constexpr int G=Val?6:4;
    ui q[G],y[G];
    zget<G>(pkt,n,groups,j,part,lev,actual,err,q);
    if constexpr(!Val)__syncthreads();
    if constexpr(Val){
        ui r=t>>3,u=t&7;
        #pragma unroll
        for(int i=0;i<6;i++)y[i]=__builtin_amdgcn_perm(lut,lut,q[i]);
        auto* dst=(byte*)d.v+(r+(part-3)*32)*d.sv;
        using Vec=unsigned __attribute__((ext_vector_type(4)));
        using Duo=unsigned __attribute__((ext_vector_type(2)));
        Vec a{y[0],y[1],y[2],y[3]};Duo b{y[4],y[5]};
        __builtin_nontemporal_store(a,((Vec __attribute__((address_space(1))) *)dst)+u);
        __builtin_nontemporal_store(b,((Duo __attribute__((address_space(1))) *)(dst+128))+u);
    }else{
        ui r=t>>4,u=t&15;
        auto* dst=(byte*)d.k+r*d.sk+part*64+4*u;
        #pragma unroll
        for(int i=0;i<4;i++)__builtin_nontemporal_store(applyk(tab+bank_pos(4*u),q[i]),(ui*)(dst+i*16*d.sk));
    }
}
}

// Step5: mode 4 for DSA vectors only. Frozen MixHQ+LC and exact T11.
namespace s5 {
namespace sx {
using ptr=unsigned long long;
using u=unsigned;
using U=unsigned long long;
constexpr u ID=0x39584153u;  // SAX9, protocol independent from main S5L9
struct Job {
    const Row* send;
    const Row* recv;
    byte* main;
    const ptr* pg;
    const ptr* dest;
    byte* side;
    u* err;
    u n,g,np,who,mb,ib;
};
static_assert(sizeof(Job)==80);
constexpr u FAN=4u;
struct alignas(16) Side {
    u spill,magic,mode,pages,who,pad[11];
};
static_assert(sizeof(Side)==64);
__host__ __device__ inline u fixed(int mode,int pages) {
    return mode==4?64+1032*pages:0;
}
__host__ __device__ inline u room(int mode,int pages) {
    return fixed(mode,pages);
}
__device__ __forceinline__ void err_out(u* err,volatile u* mirror){
    report7(err,mirror);
}
__device__ __forceinline__ void fail_side(byte* packet,volatile u* mirror){
    u* f=&((Header*)packet)->errors;
    if (!atomicExch(f,1u) && mirror)mirror[1]=1;
}
__device__ __forceinline__ void sideHead(byte* dst, int mode,int pages,u who){
    int t=threadIdx.x;
    if(t<16)((u*)dst)[t]=t==1?ID:t==2?u(mode):t==3?u(pages):t==4?who:0u;
}
__device__ __forceinline__ u below(U a,u t){return __builtin_amdgcn_mbcnt_hi(u(a>>32),__builtin_amdgcn_mbcnt_lo(u(a),0u));}
#include "cuts28.inc"
__device__ __forceinline__ u four_from(u z,u lo,u hi){
    // Expand four 4-bit fields, one per byte, then use the 8-byte centroid table.
    u y=__builtin_amdgcn_perm(z>>4,z,0x05010400u);
    u v=__builtin_amdgcn_perm(hi,lo,y&0x07070707u);
    // Preserve canonical +0 for small numbers rounded to zero.
    u nz=(((v&0x7f7f7f7fu)+0x7f7f7f7fu)&0x80808080u);
    return v|((y<<4)&nz);
}
template<int G>
__device__ __forceinline__ void pack4fast(const ptr* pg,byte* s,int np,int wave){
    const u t=threadIdx.x&63,idx=64*wave+t;
    const uint4 p=((const uint4*)pg[wave>>1])[(wave&1)*64+t];
    u z[4]={p.x,p.y,p.z,p.w};
    using V=unsigned short __attribute__((ext_vector_type(2)));
    V acc={0,0};
    #pragma unroll
    for(int k=0;k<4;k++){
        u a=z[k]&0x7f7f7f7fu;
        V x=__builtin_bit_cast(V,a&0x00ff00ffu),h=__builtin_bit_cast(V,(a>>8)&0x00ff00ffu);
        x=x>h?x:h;acc=acc>x?acc:x;
    }
    u mx=max(unsigned(acc[0]),unsigned(acc[1]));

    if constexpr(G>=256)mx=max(mx,(u)__builtin_amdgcn_mov_dpp(mx,0x140,15,15,false));
    if constexpr(G>=128)mx=max(mx,(u)__builtin_amdgcn_mov_dpp(mx,0x141,15,15,false));
    if constexpr(G>=64)mx=max(mx,(u)__builtin_amdgcn_mov_dpp(mx,0x4e,15,15,false));
    if constexpr(G>=32)mx=max(mx,(u)__builtin_amdgcn_mov_dpp(mx,0xb1,15,15,false));
    if(!(t&(G/16-1)))s[64+idx/(G/16)]=mx;

    uint2 piv=((const uint2*)qs_pivots)[mx];
    // Seven cut points, three decision levels, four magnitudes in parallel.
    #pragma unroll 4
    for(int i=0;i<4;i++){
        u v=z[i]&0x7f7f7f7fu;
        u hi=(v+(piv.x&255u)*0x01010101u)&0x80808080u;
        u mi=(v+__builtin_amdgcn_perm(piv.x,piv.x,0x01010101u+(hi>>7)))&0x80808080u;
        u lo=(v+__builtin_amdgcn_perm(piv.y,piv.y,(hi>>6)|(mi>>7)))&0x80808080u;
        u n=((z[i]&0x80808080u)>>4)|(hi>>5)|(mi>>6)|(lo>>7);
        z[i]=n|(n>>4);
    }
    ((uint2*)(s+64+np*(2048/G)))[idx]=make_uint2(__builtin_amdgcn_perm(z[1],z[0],0x06040200u),__builtin_amdgcn_perm(z[3],z[2],0x06040200u));
}
__device__ __forceinline__ void encode(const ptr* pg,byte* dst,int np,int wave,int mode){
    #pragma unroll 2
    for (int h=0;h<2;h++)pack4fast<256>(pg,dst,np,2*wave+h);
}

using I4vec=unsigned __attribute__((ext_vector_type(4)));
__device__ __forceinline__ I4vec unpack16(uint2 v, uint2 lut) {
    return I4vec{four_from(v.x,lut.x,lut.y),four_from(v.x>>16,lut.x,lut.y),
        four_from(v.y,lut.x,lut.y),four_from(v.y>>16,lut.x,lut.y)};
}
__device__ __forceinline__ void decode(const Job* group,const byte* src,int np,int wave,int mode,u who,u bytes,u* err,volatile u* mirror){
    auto h=(const Side*)src;
    if(h->magic!=ID||h->mode!=4||h->spill!=0||h->pages!=np||h->who!=who||bytes!=fixed(mode,np)){if(!(threadIdx.x&63))err_out(err,mirror);return;}
    const u lane=threadIdx.x&63u, row=lane>>3, col=(row<<4)+(lane&7);
    u mx=src[64+wave*8+row];
    auto p=((const uint2*)(src+64+8*np))+wave*128;
    uint2 a=p[col],b=p[col+8];
    if(__any(mx>=127)){if(!lane)err_out(err,mirror);return;}
    uint2 lut=((const uint2*)qs_lut)[mx];
    auto u0=unpack16(a,lut),u1=unpack16(b,lut);
    #pragma unroll
    for (int j=0;j<FAN;j++){
        I4vec* out=((I4vec*)group[j].dest[wave])+col;
        out[0]=u0;
        out[8]=u1;
    }
}
constexpr u TMAG=0x31314254u;
constexpr u e0=123u;
__host__ __device__ __forceinline__ u tmin(u rows){return 64u+356*rows;}
__device__ __forceinline__ const ptr* tail_port(const Job* jobs,u h){
    return (const ptr*)(jobs+4)+4*h;
}
__device__ __forceinline__ void head_tail(const Job* jobs,u rows,u who){
    u i=threadIdx.x;
    if(i<16)((u*)tail_port(jobs,0)[2])[i]=i==0?tmin(rows):i==1?TMAG:i==2?rows:i==3?who:i==4?e0:0u;
}
__device__ __forceinline__ void save_tail(const Job* jobs,u row,u rows){
    const ptr* p=tail_port(jobs,0);
    const u t=threadIdx.x&63;
    uint2 v=((const uint2*)p[0])[64*row+t];
    u* meta=(u*)p[2];
    u* data=meta+16+rows+88*row;
    u a=(v.x&0x007f007fu)|((v.x>>8)&0x00800080u);
    u b=(v.y&0x007f007fu)|((v.y>>8)&0x00800080u);
    u s=__builtin_amdgcn_perm(b,a,0x06040200u);
    u ex=__builtin_amdgcn_perm(v.y>>7,v.x>>7,0x06040200u);
    data[t]=s;

    // Inline 7 exact exponent bins. If a row contains >=160 escapes, store all
    // 256 exponent bytes verbatim using the same fixed space and a 160 B extension.
    u code=0,ne=0,off=0;U esc[4];
    #pragma unroll
    for(int i=0;i<4;i++){
        u r=((ex>>(i*8))&255u)-e0;
        u a=min(7u,r);
        esc[i]=__ballot(a==7);
        ne+=__popcll(esc[i]);
        code|=a<<(i*3);
    }
    u bytes=min((ne+3)&~3u,160u);
    if(!t&&bytes)off=atomicAdd(meta,bytes);
    off=__shfl(off,0,64);
    if(!t)meta[16+row]=off|((ne>=160)?0x80000000u:0u);
    if(ne>=160){
        if(t<24)data[64+t]=ex;
        else ((u*)((byte*)meta+off))[t-24]=ex;
    }else{
        byte* b=(byte*)(data+64);
        b[t]=code;
        u hi=code>>8;
        u adj=__shfl_xor(hi,1);
        if(!(t&1))b[64+t/2]=hi|(adj<<4);
        u k=0;
        #pragma unroll
        for(int i=0;i<4;i++){
            if(((code>>(3*i))&7)==7)((byte*)meta)[off+k+below(esc[i],t)]=ex>>(8*i);
            k+=__popcll(esc[i]);
        }
        if(ne+t<bytes)((byte*)meta)[off+ne+t]=0;
    }

}
__device__ __forceinline__ void load_tail(const Job* jobs,u h,u row,u rows,u who,u* err,volatile u* mirror=nullptr){
    const ptr* p=tail_port(jobs,h);
    const u t=threadIdx.x&63;
    const u* m=(const u*)p[2];
    u sz=m[0],tag=m[16+row],loc=tag&0x7fffffffu;
    const u mn=tmin(rows);
    if(sz!=p[3] || m[1]!=TMAG || m[2]!=rows || m[3]!=who || m[4]!=e0 ||
       sz<mn || sz>mn+160*rows || (sz&3u) || (loc&&(loc<mn||loc>=sz||(loc&3u)))){
        if(!t)err_out(err,mirror);return;
    }
    const u* data=m+16+rows+row*88;
    u v=data[t],e=0;
    if(tag>>31){
        if(!loc||sz-loc<160){if(!t)err_out(err,mirror);return;}
        e=t<24?data[64+t]:((const u*)((const byte*)m+loc))[t-24];
    }else{
        const byte* b=(const byte*)(data+64);
        u code=b[t]|(((u(b[64+t/2])>>((t&1)*4))&15u)<<8);
        u ne=0;U esc[4];
        #pragma unroll
        for(int i=0;i<4;i++){
            esc[i]=__ballot(((code>>(3*i))&7)==7);
            ne+=__popcll(esc[i]);
        }
        if(ne>=160||((ne!=0)!=(loc!=0))||ne>sz-loc){if(!t)err_out(err,mirror);return;}
        u k=0;
        #pragma unroll
        for(int i=0;i<4;i++){
            u a=(code>>(3*i))&7;
            u exp=a==7?((const byte*)m)[loc+k+below(esc[i],t)]:e0+a;
            e|=exp<<(i*8);
            k+=__popcll(esc[i]);
        }
    }
    u low=((e&0x01010101u)<<7)|(v&0x7f7f7f7fu);
    u high=((e&0xfefefefeu)>>1)|(v&0x80808080u);
    uint2 z=make_uint2(__builtin_amdgcn_perm(high,low,0x05010400u),
                       __builtin_amdgcn_perm(high,low,0x07030602u));
    #pragma unroll
    for(int r=0;r<FAN;r++){
        auto target=tail_port(jobs,h+r);
        ((uint2*)target[1])[64*row+t]=z;
    }
}

template<unsigned L,unsigned G>
__device__ __forceinline__ u spread(u t,u leaves){
    constexpr u distance=1u<<L,block=1u<<G;
    const u p=t/(distance*block)*block;
    const u w=t&(distance*block-1);
    if(p>=leaves)return t;
    const u depth=min(block,leaves-p);
    return w<depth?p+w:leaves+t-p-depth;
}

__global__ void side_init(const Job* j0,const Job* j1){
    const Job* a=blockIdx.x?j1:j0;
    auto t=a[0];
    sideHead(t.side,4,t.np,t.who);head_tail(a,t.np*14/64,t.who);
}
template<bool Rx,int waves>
__device__ __forceinline__ void side_tile(const Job* j0,const Job* j1,u j){
    // Aligned after the end of each segment, so a wave can never cross into the next segment.
    constexpr u a0=(704+154+waves-1)/waves, a1=(768+168+waves-1)/waves;
    const u hi=Rx?(4/FAN):1;
    const Job* a=j>=a0*hi?j1:j0;
    u k=j>=a0*hi?j-a0*hi:j, stride=j>=a0*hi?a1:a0;
    u hh=Rx?k/stride:0,h=hh*FAN;auto t=a[h];
    u w=(k-hh*stride)*waves+threadIdx.x/64;
    if(w>=t.np){
        u n=t.np*14/64;
        if(w-t.np<n){
            if constexpr(Rx)load_tail(a,h,w-t.np,n,t.who,t.err);
            else save_tail(a,w-t.np,n);
        }
    }else{
        if constexpr(Rx)decode(a+h,t.side,t.np,w,4,t.who,t.ib,t.err,nullptr);
        else encode(t.pg,t.side,t.np,w,4);
    }
}
template<bool Rx,int waves>
__global__ __launch_bounds__(waves*64) void sides(const Job* a,const Job* b){side_tile<Rx,waves>(a,b,blockIdx.x);}
extern "C" int onlyaux(const Job* a,const Job* b,int rx,hipStream_t s){
    if(!rx){
        side_init<<<2,64,0,s>>>(a,b);
        sides<false,4><<<449,256,0,s>>>(a,b);
    }else{
        sides<true,8><<<(4/FAN)*(108+117),512,0,s>>>(a,b);
    }
    return hipGetLastError();
}
extern "C" int sx_tailgroup(){return 11;}
extern "C" int sx_room(int mode,int np){return room(mode,np);}
}} // s5::sx


namespace s5 {
using sx::Job;
#ifndef KV_FUSE
#define KV_FUSE 0
#endif
#ifndef KV_SPLIT
#define KV_SPLIT 0
#endif
#ifndef KV_UP
#define KV_UP 2
#endif
#ifndef KV_DOWN
#define KV_DOWN 2
#endif
__global__ __launch_bounds__(128) void mf(const Job* j0,const Job* j1,int full){
    const int h=blockIdx.x&3;
    auto *a=blockIdx.x>=4?j1:j0;
    auto j=a[h];
    mhead(j.send,j.main,j.n,j.g);
    if(!blockIdx.y&&!h&&full){
        sx::sideHead(j.side,4,j.np,j.who);
        sx::head_tail(a,j.np*14/64,j.who);
    }
}
template<int Slice>
__global__ __launch_bounds__(256,KV_UP) void me(const Job* j0,const Job* j1,int full){
    const int h=blockIdx.y&3;unsigned x=blockIdx.x;
    if constexpr((KV_FUSE&1)&&Slice<=0){
        if(full&&x<57){
            x=x*8+blockIdx.y;
            if(x<449)sx::side_tile<false,4>(j0,j1,x);
            return;
        }
        if(full)x-=57;
    }
    auto j=(blockIdx.y>=4?j1:j0)[h];
    if constexpr(Slice<=0){
      if(x<3*j.g) {kpackM(j.send,j.main,j.n,j.g,x/3,x%3,nullptr);return;}
      x-=3*j.g;
    }
    if constexpr(Slice!=0)if(x<j.n)vpaired(j.send,j.main,j.n,j.g,x);
}

template<int Slice>
__global__ __launch_bounds__(256,KV_DOWN) void md(const Job* j0,const Job* j1,int full){
    const int h=blockIdx.y&3;unsigned x=blockIdx.x;
    if constexpr((KV_FUSE&2)&&Slice<=0){
        if(full&&x<57){
            ui b=x*8+blockIdx.y;
            if(b<449)sx::side_tile<true,4>(j0,j1,b);
            return;
        }
        if(full)x-=57;
    }
    auto j=(blockIdx.y>=4?j1:j0)[h];
    if constexpr(Slice<=0){
      if((x/3)*2<j.n){zreceive_k<2>(j.recv,j.main,j.n,j.g,j.mb,j.err,(x/3)*2,x%3);return;}
      x-=3*j.n;
    }
    if constexpr(Slice!=0)if(x<2*j.n)zpull<true>(j.recv,j.main,j.n,j.g,j.mb,j.err,x>>1,3+(x&1));
}
// Scope: one device, one stream per host caller. Input page pointers never leave the caller.
struct CodecPair {
    hipStream_t aux=nullptr;
    hipEvent_t begin=nullptr,end=nullptr;
    int device=-1;
    hipError_t ready(){
        int id=-1; hipError_t e=hipGetDevice(&id);
        if(e!=hipSuccess)return e;
        if(device!=-1 && id!=device)return hipErrorInvalidDevice;
        device=id;
        if(!aux) { e=hipStreamCreateWithFlags(&aux,hipStreamNonBlocking); if(e!=hipSuccess)return e; }
        if(!begin) { e=hipEventCreateWithFlags(&begin,hipEventDisableTiming);if(e!=hipSuccess)return e; }
        if(!end) { e=hipEventCreateWithFlags(&end,hipEventDisableTiming);if(e!=hipSuccess)return e; }
        return hipSuccess;
    }
    hipError_t fork(hipStream_t s){
        hipError_t e=ready(); if(e!=hipSuccess)return e;
        e=hipEventRecord(begin,s);if(e!=hipSuccess)return e;
        return hipStreamWaitEvent(aux,begin,0);
    }
    hipError_t join(hipStream_t s){
        hipError_t e=hipEventRecord(end,aux);if(e!=hipSuccess)return e;
        return hipStreamWaitEvent(s,end,0);
    }
    ~CodecPair(){
        if(aux)(void)hipStreamDestroy(aux);
        if(begin)(void)hipEventDestroy(begin);
        if(end)(void)hipEventDestroy(end);
    }
};
static thread_local CodecPair cc;
extern "C" int mix(const Job* j0,const Job* j1,int full,int rx,hipStream_t s){
    int et=(full&&(KV_FUSE&1))?57:0,dt=(full&&(KV_FUSE&2))?57:0;
    if(!rx){
        mf<<<dim3(8,9),128,0,s>>>(j0,j1,full);
        if constexpr(KV_SPLIT&1){
            me<0><<<dim3(3*294+et,8),256,0,s>>>(j0,j1,full);
            me<1><<<dim3(1074,8),256,0,s>>>(j0,j1,full);
        }else me<-1><<<dim3(3*294+1074+et,8),256,0,s>>>(j0,j1,full);
        if(full&&!et)sx::sides<false,4><<<449,256,0,s>>>(j0,j1);
    }else{
        if constexpr(KV_SPLIT&2){
           if(hipError_t e=cc.fork(s))return e;
            md<0><<<dim3(1611+dt,8),256,0,s>>>(j0,j1,full);
            if(hipError_t e=hipGetLastError())return e;
            md<1><<<dim3(1074*2,8),256,0,cc.aux>>>(j0,j1,full);
            if(hipError_t e=hipGetLastError())return e;
            if(hipError_t e=cc.join(s))return e;
        }else md<-1><<<dim3(1074*5+dt,8),256,0,s>>>(j0,j1,full);
        if(full&&!dt)sx::sides<true,8><<<225,512,0,s>>>(j0,j1);
    }
    return hipGetLastError();
}
}


// Diagnostic only: called AFTER the owner stream is synchronized, outside timed regions.
extern "C" int independent_completion_check(){
    if(!s5::cc.aux||!s5::cc.end)return -1;
    hipError_t e=hipEventQuery(s5::cc.end);
    if(e!=hipSuccess)return int(e);
    return int(hipStreamQuery(s5::cc.aux));
}
