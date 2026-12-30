// Bounded exact LC-plane equality. This is not a hash comparison.
// All pointers belong to the same DCU and stay live on the caller's stream.
#include <hip/hip_runtime.h>
#include <cstdint>
using u=uint32_t;
__global__ void cmp_plane(const uint4* a,const uint4* b,u* fail,u count) {
    const u n = count/sizeof(uint4);
    u bad=0;
    for (u j=blockIdx.x*256+threadIdx.x;j<n;j+=1024*256) {
        uint4 x=a[j], y=b[j];
        bad|=(x.x^y.x)|(x.y^y.y)|(x.z^y.z)|(x.w^y.w);
    }
    auto miss=__ballot(bad!=0);
    if(miss && (threadIdx.x&63)==0) atomicOr(fail,1u);
    return;
}
extern "C" int plane78(const void* a,const void* b,u n,u* flag,u* pinned,hipStream_t s) {
    if(!a||!b||!flag||!pinned||!s||!n||n>(64u<<20)||(n&15u)
       ||((uintptr_t(a)|uintptr_t(b))&15u)||((uintptr_t(flag)|uintptr_t(pinned))&3u)) return hipErrorInvalidValue;
    auto rc=hipMemsetAsync(flag,0,sizeof(u),s);
    if(rc!=hipSuccess)return rc;
    cmp_plane<<<1024,256,0,s>>>((const uint4*)a,(const uint4*)b,flag,n);
    rc=hipGetLastError();
    if(rc!=hipSuccess)return rc;
    rc=hipMemcpyAsync(pinned,flag,sizeof(u),hipMemcpyDeviceToHost,s);
    return rc==hipSuccess?hipStreamSynchronize(s):rc;
}

// h88 Step5, gfx936. Dedicated KVServe auxiliary directory. Pair with the same h88 receiver.
// Source ABI / previous encoder: h15/direct613/squeeze.hip.
// W27 pairs with v2/densecodes.py. Decoder also accepts W26 and h15 frames.
// One tile can carry a verbatim 64-byte LC directory segment adjacent
// to its symbols. A single bit in the tile descriptor means all zeros.
// The body begins at byte 128, leaving the first RDMA span untouched.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstddef>

using u=uint32_t;
using d=uint16_t;
using b=uint8_t;
using U=unsigned long long;
namespace tiny88 {
constexpr u RAW=1u<<31;
constexpr u W26=0x60000000u, MASK=0xe0000000u, OFF=(1u<<21)-1;
constexpr u W27=0x20000000u, HAS_LC=1u<<31;
constexpr u LC_MASK=0x60000000u, LC_START=128u, LC_WORDS=16u;
constexpr u LANES=64, WAVES=4, THREADS=LANES*WAVES;
static_assert(6u*(1u<<20)/4u<OFF);
static_assert(WAVES*64==256);

__device__ __forceinline__ u lane(){return threadIdx.x&63;}
__device__ __forceinline__ u scan(u x){
    // Same packed inclusive scan as zprefix in the pinned pdchunk.hip.
    x+=__builtin_amdgcn_update_dpp(0,x,0x111,15,15,false);
    x+=__builtin_amdgcn_update_dpp(0,x,0x112,15,15,false);
    x+=__builtin_amdgcn_update_dpp(0,x,0x114,15,15,false);
    x+=__builtin_amdgcn_update_dpp(0,x,0x118,15,15,false);
    x+=__builtin_amdgcn_update_dpp(0,x,0x142,10,15,false);
    x+=__builtin_amdgcn_update_dpp(0,x,0x143,12,15,false);
    return x;
}
__device__ __forceinline__ u count(U f){return __popcll(f);}
__device__ __forceinline__ u before(U f){
    return __builtin_amdgcn_mbcnt_hi(u(f>>32),__builtin_amdgcn_mbcnt_lo(u(f),0u));
}
__device__ __forceinline__ void fail(u* err){if(!lane()) atomicAdd(err,1u);return;}

__global__ void init(u* meta,u groups,u* aux,u chunks,const u* pkt){
    if(pkt[0]>(118u<<20))return;
    if(!threadIdx.x){
        meta[0]=1+2*((groups+3)/4);
        aux[0]=1+chunks/2;
    }
}

// 4 waves of 64 (high,low) pairs share one 8-byte block directory.
// Directory[0] = has_LC:1 | 01 | (meta halfwords - 1):8 | base word index:21.
// Directory[1] = 4 descriptors. Per-wave units are 16-bit halfwords.
// Tag 0 is raw. 1..30 keep h15 pair escape. Higher tags use a
// per-coordinate sentinel + verbatim escaped bytes (low bytes first).
struct Mode { u bits, cnt, units; };
__device__ __forceinline__ Mode decode_tag(u tag){
    if(tag==0) return {0,0,64};
    if(tag<=30) return {8,tag-1,32+tag};
    u bits=tag<91?4:tag<155?3:tag<199?5:2;
    u n=tag-(tag<91?31:tag<155?91:tag<199?155:199);
    return {bits,n,1+8*bits+((n+1)>>1)};
}
struct Best { u tag, units; };
template<u Bits,u Base,u Limit>
__device__ __forceinline__ void choose(Best& best,u dx,u dy){
    const u z=(1u<<(Bits-1))-1;
    const u ex=count(__ballot(dx>z))+count(__ballot(dy>z));
    const u size=1+8*Bits+((ex+1)>>1);
    if(ex<=Limit && size<best.units) best={Base+ex,size};
    return;
}
__device__ __forceinline__ Best select(u x,u y,u ax,u ay){
    // Do not approximate the h15 decision. In particular, id==255
    // must escape, and the old base is clamped to zero near the edge.
    u a=ax>=7?ax-7:0,c=ay>=7?ay-7:0;
    u i=x-a,j=y-c;
    u many=count(__ballot(i>=16 || j>=16 || (i|(j<<4))>=255));
    Best best=many>=30?Best{0,64}:Best{1+many,33+many};
    u dx=u(abs(int(x)-int(ax))),dy=u(abs(int(y)-int(ay)));
    choose<4,31,59>(best,dx,dy);
    choose<3,91,63>(best,dx,dy);
    choose<5,155,43>(best,dx,dy);
    choose<2,199,45>(best,dx,dy);
    return best;
}
// W48: test alternate integer centers for the two independent metadata bytes.
// Codes and tags are identical to W27. Costs are the exact #uint16,
// not scale estimates. Original wins ties, so no tile can grow.
__device__ __forceinline__ u nudge(u x,u center,u radius){
    const int a=int(x)-int(center), k=int(radius);
    const u old=count(__ballot(abs(a)>k));
    const u left=count(__ballot(abs(a+1)>k));
    const u right=count(__ballot(abs(a-1)>k));
    if(center>0 && left<old && left<=right) return center-1;
    if(center<255 && right<old) return center+1;
    return center;
}
__device__ __forceinline__ void refine(u x, u y, u& ax, u& ay, Best& best){
    u tag=best.tag;
    // Only uniform per-wave branches. One byte holds either member of the pair.
    u radius=tag==0?15:(tag<91?7:(tag<155?3:(tag<199?15:1)));
    u a=nudge(x,ax,radius),c=nudge(y,ay,radius);
    if((ax!=a)||(ay!=c)){
        Best candidate=select(x,y,a,c);
        if(candidate.units<best.units){ax=a;ay=c;best=candidate;}
    }
}
// W68: price the adjacent centres at each *other* bit width.
// A narrow outlier band can be profitable even when W48 picked a wider tag.
// q carries the exact escape count, including separate literal padding.
// Strictly beat W48 before updating, so the existing halfword and tile
// bounds remain valid for *every* input.  No tag, precision or decoder changes.
struct Choice68 { u value, misses; };
template<u Cost>
__device__ __forceinline__ Choice68 center68(u value,u center){
    const int delta=int(value)-int(center);
    const u c0=count(__ballot(abs(delta)>Cost));
    const u cl=count(__ballot(abs(delta+1)>Cost));
    const u cr=count(__ballot(abs(delta-1)>Cost));
    Choice68 r{center,c0};
    if(center>0 && cl<r.misses)r={center-1,cl};
    if(center<255 && cr<r.misses)r={center+1,cr};
    return r;
}
template<u Bits,u Base,u Limit>
__device__ __forceinline__ void price68(u x,u y,u ox,u oy,u& ax,u& ay,Best& best){
    if(best.units<=1+8*Bits)return;
    constexpr u Cost=(1u<<(Bits-1))-1;
    Choice68 a=center68<Cost>(x,ox), c=center68<Cost>(y,oy);
    u misses=a.misses+c.misses, size=1+8*Bits+((misses+1)>>1);
    if(misses<=Limit && size<best.units){
        best={Base+misses,size};ax=a.value;ay=c.value;
    }
}
__device__ __forceinline__ void put_codes(b* bytes,u bits,u code){
    u t=lane();
    if(bits>=4)bytes[t]=b(code);
    else{
        u next=__shfl_xor(code,32,64);
        if(t<32)bytes[t]=b((code&15)|(next<<4));
    }
    if(bits&1){
        u n=bits==3?32:64, sh=bits==3?4:8;
        U lo=__ballot((code>>sh)&1), hi=__ballot((code>>(sh+1))&1);
        if(t<8){
            bytes[n+t]=b(lo>>(8*t));
            bytes[n+8+t]=b(hi>>(8*t));
        }
    }
    return;
}
__device__ __forceinline__ u get_codes(const b* bytes,u bits){
    u t=lane();
    u ans=bits>=4 ? bytes[t] : (bytes[t&31]>>(4*(t>>5)))&15;
    if(bits&1){
        u n=bits==3?32:64, sh=bits==3?4:8;
        u a=bytes[n+(t>>3)],c=bytes[n+8+(t>>3)];
        ans|=(((a>>(t&7))&1)|(((c>>(t&7))&1)<<1))<<sh;
    }
    return ans;
}

__global__ __launch_bounds__(THREADS) void meta_send(const d* src,u* target,const u* pkt,u m,u chunks){
    if(pkt[0]>(118u<<20))return;
    const u t=lane(), w=threadIdx.x>>6, i=blockIdx.x*4+w;
    const bool carries=(blockIdx.x<chunks && threadIdx.x<LC_WORDS);
    const u lc=carries?pkt[LC_START/4+blockIdx.x*LC_WORDS+t]:0;
    const bool nonzero=__any(lc!=0);
    const u pair=i<m ? src[i*64+t] : 0;
    u x=pair&255,y=pair>>8;
    u sum=__shfl(scan(x|(y<<16)),63,64);
    u ax=((sum&65535)+32)>>6,ay=((sum>>16)+32)>>6;
    Best best=select(x,y,ax,ay);
    const u ox=ax,oy=ay;
    refine(x,y,ax,ay,best);
    price68<2,199,45>(x,y,ox,oy,ax,ay,best);
    price68<3,91,63>(x,y,ox,oy,ax,ay,best);
    price68<4,31,59>(x,y,ox,oy,ax,ay,best);
    price68<5,155,43>(x,y,ox,oy,ax,ay,best);
    if(i>=m)best={0,0};
    __shared__ u tags[4], sizes[4], base;
    if(!t){tags[w]=best.tag;sizes[w]=best.units;}
    __syncthreads();
    u skip=0,total=0;
    #pragma unroll
    for(u k=0;k<4;k++){
        u q=sizes[k]; total+=q;skip+=w>k?q:0;
    }
    if(!threadIdx.x){
        const u at=atomicAdd(target,((total+1)>>1)+(nonzero?LC_WORDS:0));
        base=at;
        target[1+2*blockIdx.x]=W27|(nonzero?HAS_LC:0)|((total-1)<<21)|at;
        target[2+2*blockIdx.x]=tags[0]|(tags[1]<<8)|(tags[2]<<16)|(tags[3]<<24);
        if(total&1)((d*)(target+at))[total]=0;
    }
    __syncthreads();
    if(carries && nonzero)target[base+((total+1)>>1)+t]=lc;
    if(i>=m)return;
    d* p=((d*)(target+base))+skip;
    if(!best.tag){p[t]=pair;return;}
    if(best.tag<=30){
        u a=ax>=7?ax-7:0,c=ay>=7?ay-7:0;
        u ix=x-a,iy=y-c,id=ix|(iy<<4);
        bool ex=ix>=16 || iy>=16 || id>=255;
        U flags=__ballot(ex);
        if(!t)p[0]=d(a|(c<<8));
        ((b*)(p+1))[t]=b(ex?255:id);
        if(ex)p[33+before(flags)]=d(pair);
        return;
    }
    Mode f=decode_tag(best.tag);
    const u z=(1u<<f.bits)-1;
    // Store means, not lower bounds. Unsigned wrap maps negatives to escape.
    u dx=x+(z>>1)-ax,dy=y+(z>>1)-ay;
    U fx=__ballot(dx>=z),fy=__ballot(dy>=z);
    u id=(dx>=z?z:dx)|((dy>=z?z:dy)<<f.bits);
    if(!t)p[0]=d(ax|(ay<<8));
    put_codes((b*)(p+1),f.bits,id);
    b* literals=(b*)(p+1+8*f.bits);
    if(dx>=z)literals[before(fx)]=b(x);
    if(dy>=z)literals[count(fx)+before(fy)]=b(y);
    if((f.cnt&1)&&!t)literals[f.cnt]=0;
}

// Legacy decode permits safe receive of already queued h15 frames.
__device__ __forceinline__ void legacy_recv(d* dst,const u* src,u words,u* err,u i,u m){
    const u t=lane(),off=src[1+i],at=off&~RAW;
    if(at<=m||at>words||words-at<(off&RAW?32u:17u)){fail(err);return;}
    const u* p=src+at;
    if(off&RAW){dst[64*i+t]=((const d*)p)[t];return;}
    u ref=p[0],cnt=ref>>16;
    u id=((const b*)(p+1))[t];
    U flags=__ballot(id==255);
    if(cnt!=count(flags)||cnt>29||17+((cnt+1)>>1)>words-at){fail(err);return;}
    dst[i*64+t]=id==255?((const d*)(p+17))[before(flags)]:(ref&65535)+(id&15)+((id&240)<<4);
}

__global__ __launch_bounds__(THREADS) void meta_recv(d* dst,const u* src,u words,u* err,u m,u* pkt,u chunks){
    const u t=lane(),w=threadIdx.x>>6,i=blockIdx.x*4+w;
    if(i>=m)return;
    const bool cuts=(src[1]&LC_MASK)==W27;
    if(cuts)words+=chunks*LC_WORDS;
    if(src[0]!=words){fail(err);return;}
    if(!cuts && (src[1]&MASK)!=W26){legacy_recv(dst,src,words,err,i,m);return;}
    const u desc=src[1+2*blockIdx.x], tags=src[2+2*blockIdx.x];
    const u at=desc&OFF, units=1+((desc>>21)&255);
    const bool carried=cuts && (desc&HAS_LC);
    const u body=(units+1)/2;
    if((cuts?(desc&LC_MASK)!=W27:(desc&MASK)!=W26) || (carried && blockIdx.x>=chunks) ||
       at<1+2*gridDim.x || at>words || body+(carried?LC_WORDS:0)>words-at){
        fail(err);return;
    }
    u skip=0,total=0;
    #pragma unroll
    for(u k=0;k<4;k++){
        u tag=(tags>>(8*k))&255;
        bool valid=4*blockIdx.x+k<m;
        if(tag>244||(!valid&&tag)){fail(err);return;}
        u n=valid?decode_tag(tag).units:0;
        skip+=k<w?n:0;
        total+=n;
    }
    if(total!=units){fail(err);return;}
    if(cuts && blockIdx.x<chunks && threadIdx.x<LC_WORDS)
        pkt[LC_START/4+blockIdx.x*LC_WORDS+t]=carried?src[at+body+t]:0;
    const d* p=((const d*)(src+at))+skip;
    u tag=(tags>>(8*w))&255;
    Mode f=decode_tag(tag);
    if(!tag){dst[64*i+t]=p[t];return;}
    u ref=p[0],x=ref&255,y=ref>>8;
    if(tag<=30){
        u id=((const b*)(p+1))[t];
        U flags=__ballot(id==255);
        if(count(flags)!=f.cnt){fail(err);return;}
        u a=x+(id&15),c=y+(id>>4);
        if(__any(id!=255 && (a>255||c>255))){fail(err);return;}
        dst[64*i+t]=id==255?p[33+before(flags)]:(a|(c<<8));
        return;
    }
    u id=get_codes((const b*)(p+1),f.bits),z=(1u<<f.bits)-1;
    u dx=id&z,dy=id>>f.bits;
    U fx=__ballot(dx==z),fy=__ballot(dy==z);
    if(count(fx)+count(fy)!=f.cnt){fail(err);return;}
    const b* literals=(const b*)(p+1+8*f.bits);
    u a=dx==z?literals[before(fx)]:x+dx-(z>>1);
    u c=dy==z?literals[count(fx)+before(fy)]:y+dy-(z>>1);
    if(__any(a>255||c>255)){fail(err);return;}
    dst[64*i+t]=d(a|(c<<8));
}

// Keep the h15 index syntax exactly. Group four allocation requests into
// one global atomic and use the packed DPP scan above. No early return
// between barriers since each of the four waves may choose a different mode.
__device__ __forceinline__ void deposit(u* ptr,u bit,u value,u n){
    if(!n)return;
    u r=bit&31,idx=bit>>5;
    atomicOr(ptr+idx,value<<r);
    if(r+n>32)atomicOr(ptr+idx+1,value>>(32-r));
}
__device__ __forceinline__ u window(const u* p,u at,u n,u limit){
    if(!n||at+n>limit)return 0;
    u i=at>>5,r=at&31;
    u ans=p[i]>>r;
    if(r+n>32)ans|=p[i+1]<<(32-r);
    return ans&((1u<<n)-1);
}
__global__ __launch_bounds__(THREADS) void aux_send(const u* input,u* dst,const u* pkt){
    if(pkt[0]>(118u<<20))return;
    const u t=lane(),w=threadIdx.x>>6,i=blockIdx.x*4+w;
    u x=input[i*64+t],main=0,lo=0,hi=0,l=0,h=0;
    #pragma unroll
    for(int j=0;j<8;j++){
        u k=(x>>(j*4))&15,a=k&7;
        main|=((k>>3)|((a!=1)<<1))<<(j*2);
        u e=(a==0)?0:(a>=4?3:a-1);
        lo|=(a!=1?e:0u)<<l;
        hi|=(a>=4?a-4:0u)<<h;
        l+=2*(a!=1);h+=2*(a>=4);
    }
    u z=scan(l+(h<<16)),all=__shfl(z,63,64),L=all&65535,H=all>>16;
    u words=32+((L+H+31)>>5);
    bool direct=words>=64;
    __shared__ u bits[4][32],lens[4],base;
    if(t<32)bits[w][t]=0;
    if(!t)lens[w]=direct?64:words;
    __syncthreads();
    if(!threadIdx.x)base=atomicAdd(dst,lens[0]+lens[1]+lens[2]+lens[3]);
    if(!direct){
        deposit(bits[w],(z&65535)-l,lo,l);
        deposit(bits[w],(z>>16)-h+L,hi,h);
    }
    u offset=(w>=1?lens[0]:0)+(w>=2?lens[1]:0)+(w>=3?lens[2]:0);
    __syncthreads();
    u at=base+offset;
    // Four waves already have a single consecutive allocation.
    // Keep its exact word offset, plus each of the four encoded word lengths.
    // 64 is unambiguously a raw wave (encoder selects direct at >=64).
    if(!threadIdx.x){
        dst[1+2*blockIdx.x]=base|0x40000000u;
        dst[2+2*blockIdx.x]=lens[0]|(lens[1]<<8)|(lens[2]<<16)|(lens[3]<<24);
    }
    u* ptr=dst+at;
    if(direct){ptr[t]=x;return;}
    ((d*)ptr)[t]=main;
    if(t+32<words)ptr[t+32]=bits[w][t];
}
__global__ __launch_bounds__(THREADS) void aux_recv(u* dst,const u* src,u words,u* err){
    const u t=lane(),i=4*blockIdx.x+(threadIdx.x>>6);
    const u tile=blockIdx.x, w=threadIdx.x>>6;
    const u base=src[1+2*tile], lens=src[2+2*tile];
    const u first=base&0x00ffffffu;
    const u a0=lens&255,a1=(lens>>8)&255,a2=(lens>>16)&255,a3=lens>>24;
    const u count=(lens>>(8*w))&255;
    if(src[0]!=words||(base>>24)!=0x40||first<=2*gridDim.x||
       a0<32||a1<32||a2<32||a3<32||a0>64||a1>64||a2>64||a3>64||
       first>words||words-first<a0+a1+a2+a3){fail(err);return;}
    const u at=first+(w>=1?a0:0)+(w>=2?a1:0)+(w>=3?a2:0);
    const u* p=src+at;
    if(count==64){dst[64*i+t]=p[t];return;}
    u main=((const d*)p)[t],l=__popc(main&0xaaaau)*2;
    u a=scan(l),L=__shfl(a,63,64);
    if(L>992||32+((L+31)>>5)>count){fail(err);return;}
    u lo=window(p+32,a-l,l,L);
    u h=2*__popc(lo&(lo>>1)&0x5555u),z=scan(h),H=__shfl(z,63,64);
    if(L+H>992||32+((L+H+31)>>5)!=count){fail(err);return;}
    u hi=window(p+32,L+z-h,h,L+H),ans=0;
    #pragma unroll
    for(int j=0;j<8;j++){
        u q=main&3;main>>=2;
        u e=lo&3;lo>>=2*(q>>1);
        u code=(q<2)?1:(e==0?0:(e==3?4+(hi&3):e+1));
        hi>>=2*((q>=2)&(e==3));
        ans|=(code|((q&1)<<3))<<(j*4);
    }
    dst[i*64+t]=ans;
}
}

extern "C" int squeeze88(b* slot,int pp,int mode,int rx,u mbytes,u ibytes,u* status,hipStream_t stream){
    if(!slot||!status||pp<0||pp>1||mode<1||mode>3||rx<0||rx>1)return hipErrorInvalidValue;
    u n=(11+pp)*2044,g=n/4,m=n+3*g,a=n*4;
    const u start=(64+20*n+127)&~127u;
    const u prefix=start-tiny88::LC_START,chunks=prefix/(tiny88::LC_WORDS*4);
    const u max_bytes=(1+2*((m+3)/4)+32*m)*4+prefix;
    if(prefix%64 || chunks>(m+3)/4 || max_bytes>(6u<<20) ||
       (1+2*((m+3)/4))*4+34*m <= prefix+4*m)return hipErrorInvalidValue;
    auto src=(d*)(slot+start);
    auto index=(u*)(slot+(161u<<20)+64+8*n);
    auto meta=(u*)(slot+(118u<<20)),ix=(u*)(slot+(124u<<20));
    if(((m*33+1)*4)>(6u<<20)||((a*65+1)*4)>(28u<<20))return hipErrorInvalidValue;
    if(rx){
        if((mode&1)&&((mbytes&3)||mbytes<=m*4||mbytes>=m*128))return hipErrorInvalidValue;
        if((mode&2)&&((ibytes&3)||ibytes<=a*4||ibytes>=a*256))return hipErrorInvalidValue;
        if(auto e=hipMemsetAsync(status,0,4,stream))return e;
        if(mode&1)tiny88::meta_recv<<<(m+3)/4,256,0,stream>>>(src,meta,mbytes/4,status,m,(u*)slot,chunks);
        if(mode&2)tiny88::aux_recv<<<a/4,256,0,stream>>>(index,ix,ibytes/4,status);
    }else{
        tiny88::init<<<1,1,0,stream>>>(meta,m,ix,a,(const u*)slot);
        if(mode&1)tiny88::meta_send<<<(m+3)/4,256,0,stream>>>(src,meta,(const u*)slot,m,chunks);
        if(mode&2)tiny88::aux_send<<<a/4,256,0,stream>>>(index,ix,(const u*)slot);
    }
    return hipGetLastError();
}
