// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPException.h>

using at::Tensor;
using BF = at::BFloat16;

namespace {
void check_section(const Tensor& x, const Tensor& q, const Tensor& minimum,
                   const Tensor& scale, bool channel) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && q.scalar_type() == at::kByte &&
                x.dim() == 4 && x.size(3) == 128 && x.sizes() == q.sizes() && x.numel() > 0,
                "expected nonempty BF16 and uint8 sections [B,T,H,128]");
    for (const auto& tensor : {x, q}) {
        TORCH_CHECK(tensor.device() == x.device() && tensor.stride(3) == 1 &&
                    tensor.stride(2) == 128 && tensor.stride(1) >= tensor.size(2)*128 &&
                    (tensor.size(0) == 1 || tensor.stride(0) == tensor.size(1)*tensor.stride(1)),
                    "expected dense heads and uniform token stride");
    }
    const int64_t groups = channel ? x.size(2)*128 : x.size(0)*x.size(1);
    for (const auto& meta : {minimum, scale}) {
        TORCH_CHECK(meta.device() == x.device() && meta.scalar_type() == at::kBFloat16 &&
                    meta.is_contiguous() && meta.numel() >= groups &&
                    meta.numel() == minimum.numel() && (!channel || meta.numel() == groups),
                    "invalid min/scale capacity");
    }
}

// Four adjacent channel groups share a block. Token groups use a whole block each.
template<bool Channel>
__global__ void quantize(BF* x, uint8_t* q, BF* minimum, BF* scale, BF* maximum,
                         BF* work, int rows, int cols, int64_t sx, int64_t sq, int levels) {
    constexpr int groups = Channel ? 4 : 1;
    const int lane = threadIdx.x / groups;
    const int group = blockIdx.x * groups + threadIdx.x % groups;
    if (!Channel && group >= rows) {
        if (lane == 0) minimum[group] = scale[group] = BF(0.f);
        return;
    }
    const int count = Channel ? rows : cols;
    const int64_t start = Channel ? group : group * sx;
    const int64_t stride = Channel ? sx : 1;
    float lo = INFINITY, hi = -INFINITY;
    for (int i = lane; i < count; i += 256 / groups) {
        float v = float(x[start + i * stride]);
        lo = fminf(lo, v);
        hi = fmaxf(hi, v);
    }
    __shared__ float low[256], high[256];
    low[threadIdx.x] = lo;
    high[threadIdx.x] = hi;
    for (int step = 128; step >= groups; step /= 2) {
        __syncthreads();
        if (threadIdx.x < step) {
            low[threadIdx.x] = fminf(low[threadIdx.x], low[threadIdx.x + step]);
            high[threadIdx.x] = fmaxf(high[threadIdx.x], high[threadIdx.x + step]);
        }
    }
    __syncthreads();
    lo = low[threadIdx.x % groups];
    hi = high[threadIdx.x % groups];
    float span = fmaxf(float(BF(hi - lo)), float(BF(1e-5f)));
    BF s(span / float(levels - 1));
    if (lane == 0) {
        minimum[group] = BF(lo);
        maximum[group] = BF(hi);
        work[group] = scale[group] = s;
    }
    for (int i = lane; i < count; i += 256 / groups) {
        const int64_t offset = start + i * stride;
        BF difference(float(x[offset]) - lo);
        BF ratio(float(difference) / float(s));
        int code = min(levels, max(0, __float2int_rn(float(ratio))));
        x[offset] = BF(float(code));
        q[Channel ? i * sq + group : group * sq + i] = static_cast<uint8_t>(code);
    }
}
}  // namespace

void mixhq_quantize_out(Tensor x, Tensor q, Tensor minimum, Tensor scale, Tensor maximum, Tensor work, bool channel, int64_t levels) {
    check_section(x, q, minimum, scale, channel);
    const int64_t rows = x.size(0)*x.size(1), cols = x.size(2)*128;
    TORCH_CHECK(rows <= 1024 && cols <= INT_MAX && minimum.numel() <= INT_MAX &&
                levels >= 2 && levels <= 256, "unsupported quantization geometry or levels");
    for (const auto& meta : {maximum, work}) {
        TORCH_CHECK(meta.device() == x.device() && meta.scalar_type() == at::kBFloat16 &&
                    meta.is_contiguous() && meta.numel() >= (channel ? cols : rows),
                    "invalid scratch capacity");
    }
    c10::DeviceGuard guard(x.device());
    const auto stream = at::hip::getCurrentHIPStream();
    auto launch = [&](auto direction) {
        constexpr bool by_channel = decltype(direction)::value;
        quantize<by_channel><<<by_channel ? cols/4 : minimum.numel(), 256, 0, stream>>>(
            x.data_ptr<BF>(), q.data_ptr<uint8_t>(), minimum.data_ptr<BF>(), scale.data_ptr<BF>(),
            maximum.data_ptr<BF>(), work.data_ptr<BF>(), rows, cols, x.stride(1), q.stride(1), levels);
    };
    if (channel) launch(std::true_type{});
    else launch(std::false_type{});
    C10_HIP_CHECK(hipGetLastError());
}

namespace {
__global__ void dequantize(const uint8_t* q, const BF* minimum, const BF* scale,
                           BF* out, int64_t count, int64_t cols, int64_t sq, int64_t sx,
                           bool channel) {
    int64_t i = blockIdx.x * 256LL + threadIdx.x;
    if (i >= count) return;
    int64_t row = i / cols, col = i % cols;
    int64_t group = channel ? col : row;
    BF product(float(q[row*sq + col]) * float(scale[group]));
    out[row*sx + col] = BF(float(product) + float(minimum[group]));
}
}  // namespace

void mixhq_dequantize_out(Tensor q, Tensor minimum, Tensor scale, bool channel, Tensor out) {
    check_section(out, q, minimum, scale, channel);
    c10::DeviceGuard guard(out.device());
    dequantize<<<(q.numel()+255)/256, 256, 0, at::hip::getCurrentHIPStream()>>>(
        q.data_ptr<uint8_t>(), minimum.data_ptr<BF>(), scale.data_ptr<BF>(), out.data_ptr<BF>(),
        q.numel(), q.size(2)*128, q.stride(1), out.stride(1), channel);
    C10_HIP_CHECK(hipGetLastError());
}
