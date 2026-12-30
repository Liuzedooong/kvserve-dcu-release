// P0 链的融合实现：BIT_8 与 RZE_2 合并，数据在寄存器里完成位转置与非零压缩。
//
// 本文件由 bench/opt/gen_fused_p0.py 生成，勿手改。
//
// 位流与 d_BIT_8 / d_RZE_2（及逆）逐字节一致：
//  * 位转置网络与 d_BIT_8 / d_iBIT_8 逐位等价（默认为 32 位指令改写，--orig-net 时逐行取自原代码）；
//  * 零消除产生的紧凑数据、bitmap、datasize 与 d_ZEencodebyteshort<ushort> 一致；
//  * 第 1 级位图重复消除（RE，1024 字节）沿用 d_REencode / d_REdecode 原实现；
//  * 第 2、3 级 RE（128、16 字节）与末级 bitmap：语义同 d_REencode1wordperthread /
//    d_REdecode1wordperthread（"与前一字节不同"记 1，首字节与 0 比较；解码取不晚于当前位置的
//    最近一个非重复值，没有则为 0），改由单个 wave 用 shuffle / ballot 完成。
//
// 原实现的问题：
//  * d_BIT_8 写 out_l[i/64 + sublane*32]：同一 subwarp 的 32 个 lane 落在同一 LDS bank，
//    32 路冲突；d_iBIT_8 的读同理；
//  * 零消除每线程读连续 32 B（lane 间 stride 32 B），64 位 LDS 读 16 路冲突；
//  * 16 KiB 数据在 LDS 里多走两趟（读入 LDS、BIT_8 输出），各带一次全块同步；
//  * RE 第 2、3 级只有 128、16 字节，却各要 2~3 次全块同步，每 CU 只驻留 1 个 block 时
//    这些同步无法被别的 block 掩盖。
// 融合后：
//  * 编码直接从全局（或 TUPL 之后的 LDS）读进寄存器转置，只把非零 ushort 写进 LDS；
//  * 解码从紧凑数据直接拼回 64 位字、转置后写全局（或 LDS），省掉 ZE 输出与 iBIT_8 输入两趟；
//  * 线程间只交换每个 64 位字的 4 bit 掩码 / 偏移，槽位按 XOR 交错，读写两侧都无 bank 冲突。
//
// 只处理满块（16 KiB），其他尺寸仍走原组件。

#ifndef LC_FUSED_P0_H
#define LC_FUSED_P0_H

// 分段计时钩子：默认为空；LC_PROF 构建时由 lc_runtime_opt.hip 预先定义。
#ifndef FX_HOOK
#define FX_HOOK_DECL
#define FX_HOOK(k)
#endif

// 临时区布局（字节）：[0, 2048) temp_w 与各级 bitmap（实际用到约 1.43 KiB）；
// [FX_RED_OFF, +64) 解码求偏移用的规约缓冲；[FX_SLOT_OFF, +8 KiB) 掩码 / 偏移交换槽。
#define FX_RED_OFF 1536
#define FX_SLOT_OFF 2048
#define FX_TEMP_BYTES (FX_SLOT_OFF + 2048 * 4)

// 64x64 位转置网络：与 d_BIT_8 / d_iBIT_8 的网络逐位等价，改写为 32 位指令序列。
//
// 原网络每级对 64 位的 a0、a1 做：
//   (sublane & k) == 0：a = (a & ~M) | ((b >> k) & M)
//   否则：               a = (a &  M) | ((b << k) & ~M)
// 其中 b 为 xor k 的伙伴 lane 的同名值，M 为周期 2k、低 k 位为 1 的掩码（64 位为 32 位掩码重复两遍）。
// 因 M 的最高 k 位为 0、最低 k 位为 1，64 位移位跨越高低半的那些位都会被掩掉，
// 所以高低两个 32 位半字互相独立；并且
//   (b >> k) & M  == rotr(b, k) & M
//   (b << k) & ~M == rotr(b, 32 - k) & ~M
// 于是每级每个 32 位值只需：伙伴值 1 次 lane 交换 + v_alignbit 循环移位 + v_bfi 位插入。
// 原实现每级每个 64 位值约 16 条 VALU（两分支都算再选择）且交换走 ds_bpermute。
// 首步（k = 32）只是 a0.lo 与 a1.hi 互换，不需要指令。
template <int K>
static __device__ __forceinline__ unsigned int fx_xor_lane(const unsigned int v)
{
  if constexpr (K == 1) {
    return (unsigned int)__builtin_amdgcn_update_dpp(0, (int)v, 0xB1, 0xF, 0xF, false);  // quad_perm [1,0,3,2]
  } else if constexpr (K == 2) {
    return (unsigned int)__builtin_amdgcn_update_dpp(0, (int)v, 0x4E, 0xF, 0xF, false);  // quad_perm [2,3,0,1]
  } else {
    return (unsigned int)__builtin_amdgcn_ds_swizzle((int)v, (K << 10) | 0x1F);  // 32 lane 内 xor K
  }
}

template <int K>
static __device__ __forceinline__ void fx_net_stage(unsigned int (&x)[4], const int sublane)
{
  constexpr unsigned int M = (K == 16) ? 0x0000FFFFu : (K == 8) ? 0x00FF00FFu : (K == 4) ? 0x0F0F0F0Fu
                           : (K == 2) ? 0x33333333u : 0x55555555u;
  const bool hi = (sublane & K) != 0;
  const unsigned int msel = hi ? ~M : M;
  const unsigned int rsh = hi ? (32 - K) : K;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const unsigned int b = fx_xor_lane<K>(x[j]);
    const unsigned int t = __builtin_amdgcn_alignbit(b, b, rsh);
    x[j] = (msel & t) | (~msel & x[j]);
  }
}

static __device__ __forceinline__ void fx_bit8_net(unsigned long long& a0, unsigned long long& a1, const int sublane)
{
  // 首步 k = 32：a0.lo <-> a1.hi
  unsigned int x[4] = {(unsigned int)(a1 >> 32), (unsigned int)(a0 >> 32), (unsigned int)a1, (unsigned int)a0};
  fx_net_stage<16>(x, sublane);
  fx_net_stage<8>(x, sublane);
  fx_net_stage<4>(x, sublane);
  fx_net_stage<2>(x, sublane);
  fx_net_stage<1>(x, sublane);
  a0 = (unsigned long long)x[0] | ((unsigned long long)x[1] << 32);
  a1 = (unsigned long long)x[2] | ((unsigned long long)x[3] << 32);
}


// 掩码 / 偏移交换槽：64 位字 L 记作 (k = L % 32, j = L / 32)。
// 写入方 lane 沿 j 变化、读取方沿 k 变化；XOR 交错让两侧 32 个 lane 都落在不同 bank。
static __device__ __forceinline__ int fx_slot(const int k, const int j)
{
  return k * 64 + (j ^ ((k >> 2) << 2));
}

static __device__ __forceinline__ int fx_nz4(const unsigned long long v)
{
  return (int)(((v & 0xFFFFULL) != 0) | ((((v >> 16) & 0xFFFFULL) != 0) << 1) |
               ((((v >> 32) & 0xFFFFULL) != 0) << 2) | ((((v >> 48) & 0xFFFFULL) != 0) << 3));
}

// wave 内包含式前缀和（64 lane）
static __device__ __forceinline__ int fx_wave_scan(int v)
{
  const int lane = threadIdx.x % WS;
#pragma unroll
  for (int d = 1; d < WS; d <<= 1) {
    const int t = __shfl_up(v, d);
    if (lane >= d) v += t;
  }
  return v;
}

// 编码 RE 第 2 级（128 字节）、第 3 级（16 字节）与末级 bitmap（2 字节），由 wave 0 执行。
// bm2 为第 2 级输入（即第 1 级输出的 bitmap），结果依次追加到 out[wpos..]。
// 返回新的 wpos；任一级超出容量返回 -1（与原实现的 check 语义相同）。
static __device__ inline int fx_re_tail_encode_wave(const byte* const bm2, byte* const out, int wpos, const int avail)
{
  const int lane = threadIdx.x % WS;

  // 第 2 级：每 lane 2 个元素
  const int e0 = 2 * lane;
  const int b0 = bm2[e0];
  const int b1 = bm2[e0 + 1];
  const int p0 = (lane == 0) ? 0 : bm2[e0 - 1];
  const int nr0 = (b0 != p0);
  const int nr1 = (b1 != b0);
  const int c = nr0 + nr1;
  const int s = fx_wave_scan(c);
  const int total2 = __shfl(s, WS - 1);
  if (total2 > avail - wpos) return -1;
  int loc = wpos + s - c;
  if (nr0) out[loc++] = (byte)b0;
  if (nr1) out[loc] = (byte)b1;
  wpos += total2;
  // 第 2 级的 bitmap：字节 b 覆盖元素 8b..8b+7，即 lane 4b..4b+3
  int v = (nr0 | (nr1 << 1)) << (2 * (lane & 3));
  v |= __shfl_xor(v, 1);
  v |= __shfl_xor(v, 2);

  // 第 3 级：输入为上面的 16 个 bitmap 字节，元素 l 在 lane 4l
  const int x = __shfl(v, 4 * (lane & 15)) & 0xFF;
  const int px = (lane == 0) ? 0 : (__shfl(v, 4 * ((lane - 1) & 15)) & 0xFF);
  const bool nr = (lane < 16) && (x != px);
  const int m3 = (int)(__ballot(nr) & 0xFFFFULL);
  const int total3 = __popc(m3);
  if (total3 > avail - wpos) return -1;
  if (nr) out[wpos + __popc(m3 & ((1 << lane) - 1))] = (byte)x;
  wpos += total3;

  // 末级 bitmap（2 字节）
  if (wpos >= avail - 2) return -1;
  if (lane < 2) out[wpos + lane] = (byte)(m3 >> (8 * lane));
  wpos += 2;
  return wpos;
}

// 解码末级、第 3、2 级，由 wave 0 执行：rpos 指向末级 bitmap 之后。
// 解出第 1 级 bitmap（128 字节）写入 bm1，返回第 1 级数据的起点。
static __device__ inline int fx_re_tail_decode_wave(const byte* const in, int rpos, byte* const bm1)
{
  const int lane = threadIdx.x % WS;

  rpos -= 2;
  const int m3 = (int)in[rpos] | ((int)in[rpos + 1] << 8);  // 第 3 级 bitmap（16 位）
  rpos -= __popc(m3);
  const byte* const d3 = &in[rpos];

  // 第 2 级 bitmap 的 16 个字节，字节 l 在 lane l
  int x = 0;
  if (lane < 16) {
    const int k = __popc(m3 & ((2 << lane) - 1));
    x = (k > 0) ? d3[k - 1] : 0;
  }
  const int pc = (lane < 16) ? __popc(x) : 0;
  const int s = fx_wave_scan(pc);
  rpos -= __shfl(s, WS - 1);
  const byte* const d2 = &in[rpos];

  // 第 2 级：每 lane 2 个元素，元素 e 的 bitmap 位在字节 e/8 = lane/4
  const int src = lane >> 2;
  const int xb = __shfl(x, src);
  const int before = __shfl(s, src) - __shfl(pc, src);
  const int bit0 = 2 * (lane & 3);
  const int k0 = before + __popc(xb & ((2 << bit0) - 1));
  const int k1 = before + __popc(xb & ((2 << (bit0 + 1)) - 1));
  const int v0 = (k0 > 0) ? d2[k0 - 1] : 0;
  const int v1 = (k1 > 0) ? d2[k1 - 1] : 0;
  bm1[2 * lane] = (byte)v0;
  bm1[2 * lane + 1] = (byte)v1;

  // 第 1 级数据长度 = 第 1 级 bitmap 中 1 的个数
  const int t = fx_wave_scan(__popc(v0) + __popc(v1));
  rpos -= __shfl(t, WS - 1);
  return rpos;
}

// 编码第 1 步要用的 4 个 64 位字（与 d_BIT_8 的访问顺序一致）；拆出来便于提前预取下一块。
static __device__ __forceinline__ void fx_bit8_load(const unsigned long long* const src, unsigned long long (&raw)[4])
{
  const int tid = threadIdx.x;
  const int subwarp = tid / 32;
  const int sublane = tid % 32;
#pragma unroll
  for (int it = 0; it < 2; it++) {
    const int i = subwarp * 64 + sublane + it * TPB * 2;
    raw[2 * it] = src[i];
    raw[2 * it + 1] = src[i + 32];
  }
}

// 编码：raw 为 fx_bit8_load 读入的原始数据，结果写 out；等价于 d_BIT_8 后接 d_RZE_2。
// 可原地（raw 取自 out 所在 LDS）：raw 在调用前已全部读进寄存器，写 out 发生在两次全块同步之后。
static __device__ inline bool fx_bit8_rze2_encode_regs(int& csize, const unsigned long long (&raw)[4],
                                                        byte* const out, byte* const temp)
{
  const int tid = threadIdx.x;
  const int subwarp = tid / 32;
  const int sublane = tid % 32;
  const int extra = 0;
  const int avail = CS - 2 - extra;
  int* const temp_w = (int*)temp;
  byte* const bitmap = (byte*)&temp_w[WS + 1];
  int* const slot = (int*)(temp + FX_SLOT_OFF);
  unsigned short* const dataout = (unsigned short*)out;
  FX_HOOK_DECL

  // 1) 转置，每线程持有 4 个输出 64 位字
  unsigned long long v[4];
  int s[4];
#pragma unroll
  for (int it = 0; it < 2; it++) {
    const int i = subwarp * 64 + sublane + it * TPB * 2;
    unsigned long long a0 = raw[2 * it];
    unsigned long long a1 = raw[2 * it + 1];
    fx_bit8_net(a0, a1, sublane);
    const int k = i / 64;
    v[2 * it] = a0;
    s[2 * it] = fx_slot(k, sublane);
    v[2 * it + 1] = a1;
    s[2 * it + 1] = fx_slot(k, sublane + 32);
  }
#pragma unroll
  for (int r = 0; r < 4; r++) slot[s[r]] = fx_nz4(v[r]);
  __syncthreads();
  FX_HOOK(0)

  // 2) 线程 t 负责 bitmap 字 t（words 16t..16t+15 = 64 位字 4t..4t+3），同 d_ZEencodebyteshort
  const int j = tid / 8;
  int sidx[4];
  int bmp = 0;
#pragma unroll
  for (int r = 0; r < 4; r++) {
    sidx[r] = fx_slot(4 * (tid % 8) + r, j);
    bmp |= slot[sidx[r]] << (4 * r);
  }
  ((unsigned short*)bitmap)[tid] = (unsigned short)bmp;
  const int cnt = __popc(bmp);
  int pos = block_prefix_sum(cnt, temp_w);
  if (tid == TPB - 1) temp_w[WS] = pos;
  pos -= cnt;
#pragma unroll
  for (int r = 0; r < 4; r++) slot[sidx[r]] = pos + __popc(bmp & ((1 << (4 * r)) - 1));
  __syncthreads();
  FX_HOOK(1)

  // 3) 写出非零 ushort，顺序与原实现一致
#pragma unroll
  for (int r = 0; r < 4; r++) {
    int p = slot[s[r]];
#pragma unroll
    for (int w = 0; w < 4; w++) {
      const unsigned short val = (unsigned short)(v[r] >> (16 * w));
      if (val != 0) dataout[p++] = val;
    }
  }
  FX_HOOK(2)
  int wpos = temp_w[WS];

  // 4) 位图重复消除与长度字段（d_RZE<unsigned short> 中零消除之后的步骤）
  wpos *= sizeof(unsigned short);
  if (wpos >= avail) return false;
  __syncthreads();
  FX_HOOK(3)

  // check if not all zeros
  if (wpos != 0) {
    // 第 1 级（1024 字节）：原实现
    int cnt = avail - wpos;
    if (!d_REencode<byte, 2048 / sizeof(unsigned short), true>(&bitmap[0], 2048 / sizeof(unsigned short), &out[wpos], cnt, &bitmap[2048 / sizeof(unsigned short)], temp_w)) return false;
    wpos += cnt;
    __syncthreads();
    FX_HOOK(4)

    // 第 2、3 级与末级 bitmap：单个 wave 完成，结果经 LDS 广播（省掉约 5 次全块同步）
    if (tid < WS) {
      const int r = fx_re_tail_encode_wave(&bitmap[2048 / sizeof(unsigned short)], out, wpos, avail);
      if (tid == 0) temp_w[WS] = r;
    }
    __syncthreads();
    wpos = temp_w[WS];
    if (wpos < 0) return false;
    FX_HOOK(5)
  }
  FX_HOOK(6)

  // output old csize and update csize
  const int new_size = wpos + 2 + extra;
  if (tid == 0) {
    out[new_size - 2] = csize;  // bottom byte
    out[new_size - 1] = csize >> 8;  // second byte
  }
  csize = new_size;
  return true;
}

// 编码（从指针读入）：src 为 16 KiB 原始数据（全局或 LDS）。
static __device__ inline bool fx_bit8_rze2_encode(int& csize, const unsigned long long* const src,
                                                   byte* const out, byte* const temp)
{
  unsigned long long raw[4];
  fx_bit8_load(src, raw);
  return fx_bit8_rze2_encode_regs(csize, raw, out, temp);
}

// 解码出口：由 bitmap 与紧凑数据直接拼出 64 位字，做 iBIT_8 转置后写 dst（全局或 LDS）。
// INPLACE：dst 与紧凑数据同一块 LDS 时，先把 4 个字全部读进寄存器再同步写回。
template <bool INPLACE>
static __device__ inline void fx_ze_ibit8_expand(const byte* const in, const byte* const bitmap,
                                                 unsigned long long* const dst, int* const temp_w, int* const slot)
{
  const int tid = threadIdx.x;
  const int subwarp = tid / 32;
  const int sublane = tid % 32;
  const unsigned short* const data = (const unsigned short*)in;
  FX_HOOK_DECL

  const int bmp = ((const unsigned short*)bitmap)[tid];
  const int cnt = __popc(bmp);
  const int pos = block_prefix_sum(cnt, temp_w) - cnt;
  const int j = tid / 8;
#pragma unroll
  for (int r = 0; r < 4; r++) {
    const int off = pos + __popc(bmp & ((1 << (4 * r)) - 1));
    slot[fx_slot(4 * (tid % 8) + r, j)] = (off << 4) | ((bmp >> (4 * r)) & 0xF);
  }
  __syncthreads();
  FX_HOOK(9)

  unsigned long long a[4];
#pragma unroll
  for (int it = 0; it < 2; it++) {
    const int k = subwarp + it * (TPB * 2 / 64);
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int e = slot[fx_slot(k, sublane + 32 * h)];
      int p = e >> 4;
      unsigned long long val = 0;
#pragma unroll
      for (int w = 0; w < 4; w++) {
        if ((e >> w) & 1) val |= (unsigned long long)data[p++] << (16 * w);
      }
      a[2 * it + h] = val;
    }
  }
  if constexpr (INPLACE) __syncthreads();
#pragma unroll
  for (int it = 0; it < 2; it++) {
    const int i = subwarp * 64 + sublane + it * TPB * 2;
    fx_bit8_net(a[2 * it], a[2 * it + 1], sublane);
    dst[i] = a[2 * it];
    dst[i + 32] = a[2 * it + 1];
  }
  FX_HOOK(10)
}

// 解码：in 为 RZE_2 压缩块，结果（已做 iBIT_8）写 dst；等价于 d_iRZE_2 后接 d_iBIT_8。
template <bool INPLACE>
static __device__ inline void fx_irze2_ibit8_decode(int& csize, byte* const in, unsigned long long* const dst,
                                                    byte* const temp)
{
  FX_HOOK_DECL
  const int tid = threadIdx.x;
  int rpos = csize;
  csize = (int)in[--rpos] << 8;  // second byte
  csize |= in[--rpos];  // bottom byte
  // 满块：csize == CS，ushort 无剩余字节

  if (rpos == 0) {
    // 全零块：iBIT_8(0) = 0，直接写 0 到目标
    // 原地时先同步：保证所有线程都已读完末尾 2 字节的长度字段
    if constexpr (INPLACE) __syncthreads();
    for (int i = tid; i < CS / 8; i += TPB) {
      dst[i] = 0;
    }
  } else {
    int* const temp_w = (int*)temp;
    byte* const bitmap = (byte*)&temp_w[WS];
    int* const shared_rpos = (int*)(temp + FX_RED_OFF);

    // 末级、第 3、2 级：单个 wave 解出第 1 级 bitmap（128 字节）并定位第 1 级数据
    if (tid < WS) {
      const int r = fx_re_tail_decode_wave(in, rpos, &bitmap[2048 / sizeof(unsigned short)]);
      if (tid == 0) *shared_rpos = r;
    }
    __syncthreads();
    rpos = *shared_rpos;

    // 第 1 级（1024 字节）：原实现
    d_REdecode<byte, 2048 / sizeof(unsigned short)>(2048 / sizeof(unsigned short), &in[rpos], &bitmap[2048 / sizeof(unsigned short)], &bitmap[0], temp_w);
    __syncthreads();

    FX_HOOK(8)
    // 融合出口：替代 d_ZEdecode + d_iBIT_8
    fx_ze_ibit8_expand<INPLACE>(in, bitmap, dst, temp_w, (int*)(temp + FX_SLOT_OFF));
  }
}

#endif
