#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>
__device__ __forceinline__ float headmix_value(uint8_t b){
 uint32_t sign=uint32_t(b&128)<<24;int exponent=(b>>2)&31,mantissa=b&3;
 if(exponent==0){float x=float(mantissa)*0x1p-16f;return (b&128)?-x:x;}
 if(exponent==31)return __uint_as_float(sign|0x7f800000u|(uint32_t(mantissa)<<21));
 return __uint_as_float(sign|(uint32_t(exponent+112)<<23)|(uint32_t(mantissa)<<21));
}
__device__ __forceinline__ uint8_t headmix_fp8(float x){
 if(isnan(x))return 0x7f;
 uint32_t b=__float_as_uint(x),sgn=(b>>24)&128;float a=fminf(fabsf(x),57344.0f);
 if(a<0x1p-14f)return uint8_t(sgn|__float2int_rn(a*65536.0f));
 b=__float_as_uint(a);int e=int((b>>23)&255)-112;
 uint32_t m=b&0x7fffff,top=m>>21,rem=m&0x1fffff;
 top+=(rem>0x100000u||(rem==0x100000u&&(top&1)));
 return uint8_t(sgn|uint32_t((e<<2)+top));
}
